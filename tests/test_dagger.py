"""Unit tests for zerorl.functions.collect_dagger_round (DAgger rounds)."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
from pathlib import Path

from zerorl.demonstration import (
    ActionSpec,
    DemonstrationStore,
    TensorSpec,
)
from zerorl.functions import collect_dagger_round
from zerorl.helpers.factory import ActorCriticAgent


# Nonzero on purpose: ActorCriticAgent zero-inits biases (orthogonal-init
# convention), so an all-zero observation makes EVERY deterministic policy
# emit exactly 0.0 and a "who produced this label" test degenerates.
_OBS = np.array([0.5, -0.25, 0.75], dtype=np.float32)


class _Arm(gym.Env):
    """3-dim obs / 1-dim action toy env; optionally terminates at step N."""

    observation_space = gym.spaces.Box(-1.0, 1.0, (3,), dtype=np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)

    def __init__(self, terminate_at: int | None = None) -> None:
        self.terminate_at = terminate_at
        self.t = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return _OBS.copy(), {}

    def step(self, action):
        self.t += 1
        term = self.terminate_at is not None and self.t >= self.terminate_at
        obs = (_OBS * (1.0 + 0.01 * self.t)).astype(np.float32)
        return obs, 0.0, term, False, {}


def _store(root: Path) -> DemonstrationStore:
    return DemonstrationStore(
        root, TensorSpec((3,), torch.float32),
        ActionSpec("continuous", (1,)), demo_name="d",
    )


def _agent(seed: int) -> ActorCriticAgent:
    torch.manual_seed(seed)
    return ActorCriticAgent(3, 1, is_discrete=False, hidden_dim=8)


def _run(store: DemonstrationStore, learner, expert, **kw) -> None:
    kw.setdefault("episodes", 1)
    kw.setdefault("max_steps", 4)
    collect_dagger_round(_Arm, learner, expert, store,
                         device=torch.device("cpu"), **kw)


def test_learner_training_mode_restored(tmp_path: Path) -> None:
    """Regression: restore used `if was_e and was_l`, so an eval-mode expert
    left the LEARNER stuck in eval mode after the round."""
    learner, expert = _agent(0), _agent(1)
    expert.eval()
    assert learner.training and not expert.training
    _run(_store(tmp_path), learner, expert, dagger_round=0)
    assert learner.training, "learner left in eval mode after DAgger round"
    assert not expert.training, "expert must stay in eval mode"


def test_both_training_modules_restored(tmp_path: Path) -> None:
    learner, expert = _agent(2), _agent(3)
    _run(_store(tmp_path), learner, expert, dagger_round=0)
    assert learner.training and expert.training


def test_max_steps_cutoff_marks_truncated(tmp_path: Path) -> None:
    """Regression: the collector's own cutoff must be recorded as TRUNCATED
    (2), not left as 0, matching collect_expert_demos."""
    store = _store(tmp_path)
    _run(store, _agent(4), _agent(5), dagger_round=0, max_steps=4)
    dt = store.get_episode(store.list_episodes()[0]).done_type
    assert dt.shape == (4,)
    assert dt[-1].item() == 2, f"expected truncated=2, got {dt[-1].item()}"
    assert dt[:-1].sum().item() == 0


def test_env_termination_is_not_overwritten(tmp_path: Path) -> None:
    store = _store(tmp_path)
    collect_dagger_round(lambda: _Arm(terminate_at=3), _agent(6), _agent(7),
                         store, device=torch.device("cpu"), dagger_round=0,
                         episodes=1, max_steps=100)
    ep = store.get_episode(store.list_episodes()[0])
    assert ep.done_type.tolist() == [0, 0, 1], ep.done_type.tolist()
    assert ep.observations.shape[0] == 3


def test_labels_come_from_expert_not_learner(tmp_path: Path) -> None:
    """DAgger invariant: the learner EXECUTES, the expert LABELS the state the
    learner visited. Stored actions must match the expert's deterministic
    action and must NOT match the learner's."""
    learner, expert = _agent(8), _agent(9)
    store = _store(tmp_path)
    _run(store, learner, expert, dagger_round=0)
    ep = store.get_episode(store.list_episodes()[0])

    def mean_action(model) -> torch.Tensor:
        with torch.no_grad():
            out = model.forward(ep.observations)
            logits = out[0] if isinstance(out, tuple) else out
            return model.build_distribution(logits).mean

    assert torch.allclose(ep.actions, mean_action(expert), atol=1e-5), \
        "stored label is not the expert's action"
    assert not torch.allclose(ep.actions, mean_action(learner), atol=1e-3), \
        "stored label came from the learner, not the expert"


def test_rounds_and_source_are_filterable(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _run(store, _agent(10), _agent(11), dagger_round=0, episodes=2)
    _run(store, _agent(12), _agent(13), dagger_round=1, episodes=1)

    r0 = store.list_episodes(dagger_round=0)
    r1 = store.list_episodes(dagger_round=1)
    assert len(r0) == 2 and len(r1) == 1
    assert not set(r0) & set(r1), "rounds must be disjoint"
    assert store.list_episodes() == r0 + r1, "aggregate must cover all rounds"
    assert store.list_episodes(source="dagger") == r0 + r1
    assert store.list_episodes(source="ppo_expert") == []
    assert store.list_episodes(dagger_round=99) == []
