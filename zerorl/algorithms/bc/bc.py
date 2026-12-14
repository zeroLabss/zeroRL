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


def bc_loss(agent: BaseAgent, params: dict, buffers: dict, data: dict) -> dict[str, Tensor]:
    states = data["states"]
    actions = data["actions"]
    output = torch.func.functional_call(agent, (params, buffers), (states, ))
    if isinstance(output, tuple):
        raise TypeError("The foward function must be an int")
    dist = agent.build_distribution(output)
    log_prob = dist.log_prob(actions)
    if log_prob.ndim > 1: log_prob = log_prob.sum(dim=-1)
    return {"loss": -log_prob.mean()}


def bc_func(agent: BaseAgent, optimizer: Optimizer, algo_config: AlgoConfig,
            dataset: DataLoader, loss_func: Callable = bc_loss) -> dict[str, Tensor]:
    assert_agent_contract(agent, {
        "forward": "Your agent should have the method `forward`",
        "build_distribution": "Your agent should have the method `build_distribution`"
        })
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
        for _ in range(algo_config.epochs):
            for batch in dataset:
                batch = {key: value.to(device, non_blocking=True)
                         if isinstance(value, Tensor)
                         else value
                         for key, value in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                torch.compiler.cudagraph_mark_step_begin()
                global_loss: dict[str, Tensor] = bc_backward(agent, params, buffers, batch)
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()
                history.append({k: v.clone().detach() for k, v in global_loss.items()})
        return history

    history = update()
    if history:
        keys = history[0].keys()
        for key in keys:
            stacked = torch.stack([h[key] for h in history])
            final_metrics[key] = stacked.mean()
    return final_metrics
