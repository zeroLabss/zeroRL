"""Proximal Policy Optimization (PPO) standalone functions.

Provides gae_compute(), ppo_loss(), and ppo_func() for computing GAE
advantages, computing the clipped surrogate loss, and running the PPO
optimization step.
Reference: Schulman et al., "Proximal Policy Optimization Algorithms" (2017)
"""

import torch
from typing import Callable
from torch import nn
from torch import Tensor
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR
from zerorl.buffer import Buffer
from zerorl.helpers.agent import BaseAgent, eval_action
from zerorl.config import AlgoConfig
from zerorl.functions import get_buffer_params_model, is_recurrent
from zerorl.compiler import fast_compile
from zerorl.errors import assert_agent_contract


def gae_compute(rewards: Tensor, values: Tensor, final_value: Tensor,
                terminated: Tensor, truncated: Tensor, buffer:Buffer, algo_config: AlgoConfig):
    """Compute Generalized Advantage Estimation.

    Works backwards through the trajectory, accumulating TD errors
    with exponentially decaying weights. Writes "advantage" and "return"
    directly into buffer.data.

    Termination vs truncation contract (do not conflate):
        - terminated (natural episode end): next_value = 0. No bootstrap.
        - truncated (time-limit cut): next_value = final_value for that
          step, so the value of the cut observation still counts. Passing
          terminated | truncated here instead of true terminated would
          treat time-limit cuts as terminal and bias the value targets.

    Args:
        rewards: Rewards for each timestep, shape (T, num_envs).
        values: Value estimates for each timestep, shape (T, num_envs).
        final_value: Bootstrap values for the state after selected steps,
            shape (T, num_envs) for mid-rollout truncations plus the last
            step (row -1 is used as the bootstrap after the final step).
        terminated: True termination flags (episode naturally ended),
            shape (T, num_envs).
        truncated: Time-limit truncation flags, shape (T, num_envs).
        buffer: Buffer to write "advantage" and "return" into.
        algo_config: Algorithm configuration (gamma, gae_lambda).
    """
    next_values = torch.cat((values[1:], torch.zeros_like(values[0:1])), 0)
    next_values[-1] = final_value[-1]
    is_trunc = truncated > 0
    is_term = terminated > 0
    next_values[is_trunc] = final_value[is_trunc]
    next_values[is_term] = 0.0
    delta = rewards + algo_config.gamma * next_values - values
    mask_trace = 1.0 - (is_term | is_trunc).float()
    gae = torch.zeros_like(rewards[0])
    advantages = torch.empty_like(delta)
    for step in reversed(range(rewards.shape[0])):
        gae = delta[step] + algo_config.gamma * algo_config.gae_lambda * mask_trace[step] * gae
        advantages[step] = gae
    returns = advantages + values
    buffer.data["advantage"][:buffer.size] = advantages
    buffer.data["return"][:buffer.size] = returns


def build_sequences(episode_end: Tensor, sequence_length: int) -> tuple[Tensor, Tensor]:
    """Split a rollout into padded sequences for truncated BPTT.

    A sequence covers at most sequence_length consecutive steps of one env and
    never crosses an episode end, so the recurrent state stored at its first
    step is the only one needed to replay it.

    Args:
        episode_end: terminated | truncated flags, shape (T, num_envs).
        sequence_length: Maximum sequence length L.

    Returns:
        (index, mask), both (num_sequences, L). index points into the rollout
        flattened as (T * num_envs); mask is False on padding.
    """
    if sequence_length < 1:
        raise ValueError(f"sequence_length must be >= 1, got {sequence_length}")
    steps, num_envs = episode_end.shape
    device = episode_end.device
    t = torch.arange(steps, device=device).unsqueeze(1).expand(steps, num_envs)
    episode_start = torch.zeros_like(t)
    episode_start[1:] = torch.where(episode_end[:-1], t[1:], 0)
    episode_start = episode_start.cummax(dim=0).values
    is_start = (t - episode_start) % sequence_length == 0
    sequence_id = is_start.long().cumsum(dim=0)

    start_t, start_env = is_start.nonzero(as_tuple=True)
    step_t = start_t.unsqueeze(1) + torch.arange(sequence_length, device=device)
    env = start_env.unsqueeze(1).expand_as(step_t)
    inside = step_t < steps
    same_sequence = sequence_id[step_t.clamp(max=steps - 1), env] == sequence_id[start_t, start_env].unsqueeze(1)
    mask = inside & same_sequence
    # Padding repeats the first step; the mask removes it from the loss.
    index = torch.where(mask, step_t, start_t.unsqueeze(1)) * num_envs + env
    return index, mask


def ppo_loss(agent: BaseAgent, params: dict, buffers: dict,
            hyper_params: AlgoConfig, data: dict, idx: Tensor) -> dict[str, Tensor]:
    """Compute PPO clipped surrogate loss, value loss, and entropy bonus.

    Args:
        agent: The policy network.
        params: Named parameters dict from get_buffer_params_model().
        buffers: Named buffers dict from get_buffer_params_model().
        hyper_params: Algos Hyper params
        data: Buffer dict
        idx: Transition indices of the minibatch. When data holds "seq_index"
            and "seq_mask" (recurrent agents, see build_sequences), sequence
            indices instead; padded steps are dropped before the loss.

    Returns:
        Dict with keys "loss", "policy_loss", "value_loss", "entropy_loss".
    """
    if "seq_index" in data:
        seq_index = data["seq_index"][idx]
        mask = data["seq_mask"][idx].reshape(-1)
        flat_index = seq_index.reshape(-1)
        logits, new_values, _ = torch.func.functional_call(
                agent, (params, buffers), (data["state"][flat_index],),
                {"rnn_state": data["rnn_state"][seq_index[:, 0]], "seq_len": seq_index.shape[1]})
        logits, new_values, idx = logits[mask], new_values[mask], flat_index[mask]
    else:
        logits, new_values = torch.func.functional_call(agent, (params, buffers), (data["state"][idx],))

    actions = data["action"][idx]
    old_log_prob = data["log_prob"][idx]
    old_values = data["value"][idx]
    advantages =  data["adv_norm"][idx]
    returns  = data["return"][idx]

    value_coef = hyper_params.value_coef
    ent_coef = hyper_params.ent_coef
    clip_eps = hyper_params.clip_eps
    clip_vf = getattr(hyper_params, 'clip_vf', False)

    dist = agent.build_distribution(logits) #type: ignore[operator]
    new_log_probs, dist_entropy = eval_action(dist, actions)

    idx_adv = advantages.view(-1)
    idx_return = returns.view(-1)
    new_values = new_values.view(-1)
    old_values = old_values.view(-1)
    old_log_prob = old_log_prob.view(-1)

    logratio = new_log_probs - old_log_prob
    ratio = torch.exp(logratio)

    surr1 = ratio * idx_adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * idx_adv
    policy_loss = -torch.min(surr1, surr2).mean()

    if clip_vf:
        value_pred_clipped = old_values + (new_values - old_values).clamp(-clip_eps, clip_eps)
        value_loss = 0.5 * torch.max((idx_return - new_values).pow(2), (value_pred_clipped - idx_return).pow(2)).mean()
    else:
        value_loss = 0.5 * nn.functional.mse_loss(new_values, idx_return)

    entropy_loss = dist_entropy.mean()
    loss = policy_loss + (value_coef * value_loss) - (ent_coef * entropy_loss)
    return {'loss': loss,
            'policy_loss': policy_loss,
            'value_loss': value_loss,
            'entropy_loss':entropy_loss}

def ppo_func(agent: BaseAgent,
        optimizer: Optimizer,
        buffer: Buffer,
        algo_config: AlgoConfig,
        scheduler: LambdaLR,
        *,
        ppo_loss_func: Callable = ppo_loss) ->  dict[str, Tensor]:
    """Run a full PPO update on collected rollout data.

    Normalizes advantages into "adv_norm" (zero mean, unit std), then runs
    minibatch SGD epochs with clipped surrogate loss and gradient clipping
    (max-norm 0.5). The learning-rate scheduler is stepped once, at the end.

    Recurrent agents are trained on sequences of algo_config.sequence_length
    steps (truncated BPTT): a minibatch holds batch_size // sequence_length
    sequences, replayed from the stored "rnn_state".

    Args:
        agent: The policy network (must have forward + build_distribution).
        optimizer: Optimizer for the agent parameters.
        buffer: Buffer containing rollout data with keys "state", "action",
            "log_prob", "value", "advantage", "return".
        algo_config: Algorithm configuration (batch_size, epochs, clip_eps,
            and optionally clip_vf for clipped value loss).
        scheduler: Learning rate scheduler (stepped once per call).
        ppo_loss_func: Injectable loss function, defaults to ppo_loss.
            Must accept the same signature as ppo_loss and return a dict
            with at least a "loss" tensor.

    Returns:
        Dict of averaged loss metrics ("loss", "policy_loss", "value_loss",
        "entropy_loss").
    """
    assert_agent_contract(agent,
         {"forward": "Your agent should have the method `forward`",
          "build_distribution": "Your agent should have the method `build_distribution`"})

    params, buffers = get_buffer_params_model(agent)
    flat_data = buffer.get_all(reshape=True)
    mb_advantages = flat_data["advantage"]
    adv_norm = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)
    flat_data["adv_norm"] = adv_norm

    is_debug = getattr(algo_config, "_debug_mode", False)

    recurrent = is_recurrent(agent)
    if recurrent:
        rollout = buffer.get_all()
        episode_end = (rollout["terminated"] > 0) | (rollout["truncated"] > 0)
        flat_data["seq_index"], flat_data["seq_mask"] = build_sequences(episode_end, algo_config.sequence_length)
        dataset_size = flat_data["seq_index"].size(0)
        batch_size = max(algo_config.batch_size // algo_config.sequence_length, 1)
    else:
        dataset_size = flat_data["action"].size(0)
        batch_size = algo_config.batch_size
    final_metrics: dict[str, Tensor] = {}

    # Recurrent updates stay eager: the number of valid steps changes with every
    # minibatch, and torch.compile rejects nn.LSTM / nn.GRU by default
    # (experimental torch._dynamo.config.allow_rnn).
    @fast_compile(debug=is_debug or recurrent, mode="reduce-overhead") #type: ignore
    def ppo_backward(agent: BaseAgent, params: dict, buffers: dict,
                     hyper_params: AlgoConfig, data: dict, idx: Tensor) -> dict[str, Tensor]:
        """Compute PPO loss and call backward()."""
        global_losses = ppo_loss_func(agent, params, buffers, hyper_params, data, idx)
        loss_tensor = global_losses["loss"]
        loss_tensor.backward()
        return global_losses

    def update() -> list[dict[str, Tensor]]:
        """Run multiple epochs of minibatch SGD on rollout data.
        Shuffles data each epoch, splits into minibatches, and updates weights
        with gradient clipping.
        """
        history = []
        for _ in range(algo_config.epochs):
            shuffle_index = torch.randperm(dataset_size, device=flat_data["return"].device)
            # Drop the last incomplete minibatch: a smaller batch triggers a
            # torch.compile recompilation (one minibatch of the whole set is kept
            # when dataset_size < batch_size).
            last_start = max(dataset_size - batch_size, 0)
            for start in range(0, last_start + 1, batch_size):
                end = start + batch_size
                idx = shuffle_index[start:end]
                optimizer.zero_grad(set_to_none=True)
                torch.compiler.cudagraph_mark_step_begin()
                global_losses: dict[str, Tensor] = ppo_backward(agent, params, buffers, algo_config, flat_data, idx)
                nn.utils.clip_grad_norm_(agent.parameters(), getattr(algo_config, "max_grad_norm", 0.5))
                optimizer.step()
                history.append({k: v.clone().detach() for k, v in global_losses.items()})
        return history

    history = update()
    scheduler.step()
    # Return average losses over all actual updates ([:index_loss] excludes
    # any unused pre-allocated entries)
    if history:
        keys = history[0].keys()
        for key in keys:
            stacked = torch.stack([h[key] for h in history])
            final_metrics[key] = stacked.mean()
    return final_metrics
