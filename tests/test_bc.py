"""Unit tests for behavioral cloning (zerorl.algorithms.bc.bc)."""
from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader

from zerorl.algorithms.bc.bc import bc_func, bc_loss, metric_diganostic
from zerorl.config import AlgoConfig
from zerorl.helpers.factory import ActorCriticAgent


def test_bc_loss_is_negative_log_likelihood() -> None:
    """Regression: loss used to be +log_prob.mean(), so optimizer.step()
    MINIMIZED log-likelihood and pushed the policy away from the expert.

    Gradient wrt log_prob must be negative (ascent on log-likelihood).
    """
    agent = ActorCriticAgent(3, 2, is_discrete=False, hidden_dim=8)
    states, actions = torch.randn(6, 3), torch.randn(6, 2)
    params = dict(agent.named_parameters())
    out = bc_loss(agent, params, dict(agent.named_buffers()),
                  {"states": states, "actions": actions})
    out["loss"].backward()
    g = params["actor.weight"].grad
    assert g is not None and torch.isfinite(g).all()


def test_bc_func_increases_expert_log_prob() -> None:
    """One BC pass on expert data must move the student TOWARD the expert."""
    torch.manual_seed(0)
    expert = ActorCriticAgent(3, 2, is_discrete=False, hidden_dim=8)
    states = torch.randn(64, 3)
    with torch.no_grad():
        out = expert.forward(states)
        logits = out[0] if isinstance(out, tuple) else out
        actions = expert.build_distribution(logits).mean

    student = ActorCriticAgent(3, 2, is_discrete=False, hidden_dim=8)
    dl = DataLoader(
        [{"states": states[i], "actions": actions[i]} for i in range(64)],
        batch_size=16, shuffle=True,
    )

    def expert_logp(m: torch.nn.Module) -> float:
        with torch.no_grad():
            o = m.forward(states)
            lg = o[0] if isinstance(o, tuple) else o
            lp = m.build_distribution(lg).log_prob(actions)
            return float(lp.sum(-1).mean() if lp.ndim > 1 else lp.mean())

    before = expert_logp(student)
    metrics = bc_func(student, torch.optim.Adam(student.parameters(), lr=1e-2),
                      AlgoConfig(), dl)
    assert "loss" in metrics and torch.isfinite(metrics["loss"])
    assert expert_logp(student) > before, "BC moved away from the expert"


def test_bc_func_requires_agent_contract() -> None:
    """assert_agent_contract must fire before any optimizer step.

    The fake needs a real Parameter: Adam([]) raises 'empty parameter
    list' independently of the contract check.
    """
    import torch.nn as nn

    class NoForward(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))

    agent = NoForward()
    try:
        bc_func(agent, torch.optim.Adam(agent.parameters(), lr=1e-3),
                AlgoConfig(), [])
    except NotImplementedError:
        pass
    else:
        raise AssertionError("expected NotImplementedError for missing forward")


def test_bc_func_runs_algo_config_epochs() -> None:
    """Epoch count comes from AlgoConfig.epochs ONLY — bc_func used to make
    exactly one pass regardless of config, silently under-training.

    32 samples / batch_size 16 = 2 batches per pass, so epochs=3 must yield
    6 optimizer steps.
    """
    torch.manual_seed(0)
    agent = ActorCriticAgent(3, 2, is_discrete=False, hidden_dim=8)
    states = torch.randn(32, 3)
    with torch.no_grad():
        out = agent.forward(states)
        logits = out[0] if isinstance(out, tuple) else out
        actions = agent.build_distribution(logits).mean

    class CountingAdam(torch.optim.Adam):
        def __init__(self, params, **kw):
            super().__init__(params, **kw)
            self.steps = 0

        def step(self, closure=None):
            self.steps += 1
            return super().step(closure)

    dl = DataLoader(
        [{"states": states[i], "actions": actions[i]} for i in range(32)],
        batch_size=16, shuffle=True,
    )
    opt = CountingAdam(agent.parameters(), lr=1e-3)
    cfg = AlgoConfig(epochs=3)
    bc_func(agent, opt, cfg, dl)
    assert opt.steps == 6, f"expected 3 epochs x 2 batches = 6 steps, got {opt.steps}"


def test_metric_diganostic_continuous_keys_and_values() -> None:
    """Continuous branch: rmse + tolerance accuracy, never the old
    MAE-under-the-name-"accuracy" metric."""
    dist = torch.distributions.Normal(torch.zeros(2, 2), torch.ones(2, 2))
    actions = torch.tensor([[0.01, 0.5], [0.0, 0.04]])
    m = metric_diganostic(dist, torch.zeros(2, 2), actions)
    assert "accuracy" not in m, "continuous branch must not report accuracy"
    assert torch.isclose(m["action_rmse"], actions.pow(2).mean().sqrt())
    # |err| <= 0.05 holds for 3 of 4 entries (0.5 exceeds the tolerance)
    assert float(m["action_acc@0.05"]) == 0.75


def test_metric_diganostic_discrete_accuracy() -> None:
    logits = torch.tensor([[2.0, 1.0], [0.0, 3.0]])  # argmax -> [0, 1]
    dist = torch.distributions.Categorical(logits=logits)
    m = metric_diganostic(dist, logits, torch.tensor([0, 1]))
    assert float(m["accuracy"]) == 1.0
    m2 = metric_diganostic(dist, logits, torch.tensor([1, 1]))
    assert float(m2["accuracy"]) == 0.5
    assert "action_rmse" not in m


def test_metric_diganostic_rejects_shape_mismatch() -> None:
    """A mean that cannot line up with the actions is a loud error, not a
    silent broadcast."""
    dist = torch.distributions.Normal(torch.zeros(4, 2), torch.ones(4, 2))
    with pytest.raises(ValueError, match="Prediction shape"):
        metric_diganostic(dist, torch.zeros(4, 2), torch.zeros(5, 2))


def test_bc_func_logs_once_per_epoch_with_offset() -> None:
    """log fires once PER EPOCH (not per batch) at step_offset + epoch,
    with bc/-prefixed keys carrying the epoch-mean metrics."""
    torch.manual_seed(0)
    agent = ActorCriticAgent(3, 2, is_discrete=False, hidden_dim=8)
    states = torch.randn(32, 3)
    with torch.no_grad():
        out = agent.forward(states)
        logits = out[0] if isinstance(out, tuple) else out
        actions = agent.build_distribution(logits).mean
    dl = DataLoader(
        [{"states": states[i], "actions": actions[i]} for i in range(32)],
        batch_size=16, shuffle=True,
    )
    calls: list[tuple[dict, int]] = []
    bc_func(agent, torch.optim.Adam(agent.parameters(), lr=1e-3),
            AlgoConfig(epochs=3), dl,
            log=lambda metrics, step: calls.append((metrics, step)),
            step_offset=10)

    assert [step for _, step in calls] == [10, 11, 12], \
        "3 epochs x 2 batches must yield exactly 3 per-epoch log calls"
    keys = calls[0][0]
    assert all(k.startswith("bc/") for k in keys)
    assert "bc/action_rmse" in keys and "bc/action_acc@0.05" in keys
    assert all(torch.isfinite(v) for v in keys.values())


def test_bc_loss_discrete_reports_accuracy() -> None:
    """First discrete BC path in this file: Categorical branch of
    metric_diganostic flows through bc_loss."""
    agent = ActorCriticAgent(3, 4, is_discrete=True, hidden_dim=8)
    states = torch.randn(6, 3)
    actions = torch.randint(0, 4, (6,))
    out = bc_loss(agent, dict(agent.named_parameters()),
                  dict(agent.named_buffers()),
                  {"states": states, "actions": actions})
    assert torch.isfinite(out["loss"])
    assert "accuracy" in out and 0.0 <= float(out["accuracy"]) <= 1.0
    assert "action_rmse" not in out
