import torch
from typing import Callable
from torch import Tensor
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from zerorl.helpers.agent import BaseAgent
from zerorl.errors import assert_agent_contract
from zerorl.functions import get_buffer_params_model
from zerorl.compiler import fast_compile
from zerorl.config import AlgoConfig


def metric_diganostic(dist: Tensor, logits: Tensor, actions:Tensor) -> dict[str, Tensor]:
    metrics: dict[str, Tensor] = {}
    if torch.is_floating_point(actions):
        pred = dist.mean()
        err = (pred - actions).detach()
        metrics["action_rmse"] = err.pow(2).mean().sqrt()
        metrics["accuracy"] = err.abs().float().mean()
    else:
        pred = dist.mode() if hasattr(dist, "mode") else logits.argmax(dim=-1) #type: ignore
        pred = pred.reshape(actions.shape[0], -1)
        act = actions.reshape(actions.shape[0], -1)
        correct = (pred == act).float()
        metrics["accuracy"] = correct.mean()
    return metrics


def bc_loss(agent: BaseAgent, params: dict, buffers: dict, data: dict, metrics: dict) -> dict[str, Tensor]:
    states = data["states"]
    actions = data["actions"]
    output = torch.func.functional_call(agent, (params, buffers), (states, ))
    logits = output[0] if isinstance(output, tuple) else output
    dist = agent.build_distribution(logits)
    log_prob = dist.log_prob(actions)
    if log_prob.ndim > 1: log_prob = log_prob.sum(dim=-1)
    metrics = {"loss": -log_prob.mean()}
    metrics.update(metric_diganostic(dist, logits, actions))
    return metrics


def bc_func(agent: BaseAgent, optimizer: Optimizer, algo_config: AlgoConfig,
            dataset: DataLoader, log: Callable[[dict, int], None] | None = None,
            loss_func: Callable = bc_loss) -> dict[str, Tensor]:
    assert_agent_contract(agent, {
        "forward": "Your agent should have the method `forward`",
        "build_distribution": "Your agent should have the method `build_distribution`"})
    params, buffers = get_buffer_params_model(agent)
    is_debug = getattr(algo_config, "_debug_mode", False)
    final_metrics: dict[str, Tensor] = {}
    device = next(agent.parameters()).device

    @fast_compile(debug=is_debug, mode="reduce-overhead")
    def bc_backward(agent, params: dict, buffers: dict, data: dict) -> dict[str, Tensor]:
        global_loss = loss_func(agent, params, buffers, data)
        global_loss["loss"].backward()
        return global_loss

    def update() -> list[dict[str, Tensor]]:
        # algo_config.epochs is the ONLY epoch source (same convention as PPO).
        # Each epoch is one full pass over the DataLoader; shuffle=True re-shuffles
        # per pass, so repeated epochs see a different batch order.
        global_steps = 0
        history: list[dict[str, Tensor]] = []
        for _ in range(algo_config.epochs):
            for batch in dataset:
                data = {key: value.to(device, non_blocking=True)
                         if isinstance(value, Tensor)
                         else value for key, value in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                torch.compiler.cudagraph_mark_step_begin()
                global_loss: dict[str, Tensor] = bc_backward(agent, params, buffers, data)
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()
                global_steps += 1
                history.append({k: v.clone().detach() for k, v in global_loss.items()})
                if log is not None:
                    log({f"bc/{k}": v for k, v in global_loss.items()}, global_steps)
        return history

    history = update()
    if history:
        keys = history[0].keys()
        for key in keys:
            stacked = torch.stack([h[key] for h in history])
            final_metrics[key] = stacked.mean()
    return final_metrics
