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


def metric_diagnostic(dist: Tensor, logits: Tensor, actions:Tensor, eps: float = 0.05) -> dict[str, Tensor]:
    metrics: dict[str, Tensor] = {}
    if isinstance(dist, torch.distributions.Categorical):
        pred = torch.argmax(logits, dim=-1)
        metrics["accuracy"] = (pred == actions.long()).float().mean()
    else:
        pred = dist.mean #type:ignore
        if pred.shape != actions.shape:
                raise ValueError(f"Prediction shape {pred.shape} "
                                 f"does not match actions shape {actions.shape}")
        err = (pred - actions).detach()
        metrics["action_rmse"] = err.pow(2).mean().sqrt()
        metrics[f"action_acc@{eps}"] = (err.abs() <= eps).float().mean()
    return metrics


def bc_loss(agent: BaseAgent, params: dict, buffers: dict, data: dict, metric_func: Callable = metric_diagnostic) -> dict[str, Tensor]:
    states = data["states"]
    actions = data["actions"]
    output = torch.func.functional_call(agent, (params, buffers), (states, ))
    logits = output[0] if isinstance(output, tuple) else output
    dist = agent.build_distribution(logits)
    log_prob = dist.log_prob(actions)
    if log_prob.ndim > 1: log_prob = log_prob.sum(dim=-1)
    metrics: dict = {"loss": -log_prob.mean()}
    metrics.update(metric_func(dist, logits, actions))
    return metrics


def bc_func(agent: BaseAgent, optimizer: Optimizer, algo_config: AlgoConfig,
            dataset: DataLoader, *, log: Callable | None = None,
            loss_func: Callable = bc_loss, step_offset: int = 0) -> dict[str, Tensor]:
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
        history: list[dict[str, Tensor]] = []
        n_batches = len(dataset)
        for epoch in range(algo_config.epochs):
            for batch in dataset:
                data = {key: value.to(device, non_blocking=True)
                         if isinstance(value, Tensor)
                         else value for key, value in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                torch.compiler.cudagraph_mark_step_begin()
                global_loss: dict[str, Tensor] = bc_backward(agent, params, buffers, data)
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()
                history.append({k: v.clone().detach() for k, v in global_loss.items()})
            if log is not None:
                epoch_hist = history[-n_batches:]
                epoch_metrics = {k: torch.stack([h[k] for h in epoch_hist]).mean()
                                 for k in epoch_hist[0]}
                log({f"bc/{k}": v for k, v in epoch_metrics.items()}, step_offset + epoch)
        return history

    history = update()
    if history:
        keys = history[0].keys()
        for key in keys:
            stacked = torch.stack([h[key] for h in history])
            final_metrics[key] = stacked.mean()
    return final_metrics
