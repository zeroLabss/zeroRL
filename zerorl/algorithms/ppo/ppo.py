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
from zerorl.functions import get_buffer_params_model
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


def ppo_loss(agent: BaseAgent, params: dict, buffers: dict,
            hyper_params: AlgoConfig, data: dict, idx: Tensor) -> dict[str, Tensor]:
    """Compute PPO clipped surrogate loss, value loss, and entropy bonus.

    Args:
        agent: The policy network.
        params: Named parameters dict from get_buffer_params_model().
        buffers: Named buffers dict from get_buffer_params_model().
        hyper_params: Algos Hyper params
        data: Buffer dict
        idx:index

    Returns:
        Dict with keys "loss", "policy_loss", "value_loss", "entropy_loss".
    """
    states = data["state"][idx]
    actions = data["action"][idx]
    old_log_prob = data["log_prob"][idx]
    old_values = data["value"][idx]
    advantages =  data["adv_norm"][idx]
    returns  = data["return"][idx]

    value_coef = hyper_params.value_coef
    ent_coef = hyper_params.ent_coef
    clip_eps = hyper_params.clip_eps
    clip_vf = getattr(hyper_params, 'clip_vf', False)

    logits, new_values = torch.func.functional_call(agent, (params, buffers), (states,))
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

    dataset_size = flat_data["action"].size(0)
    final_metrics: dict[str, Tensor] = {}

    @fast_compile(debug=is_debug, mode="reduce-overhead") #type: ignore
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
            last_start = max(dataset_size - algo_config.batch_size, 0)
            for start in range(0, last_start + 1, algo_config.batch_size):
                end = start + algo_config.batch_size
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
