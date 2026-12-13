"""Unit tests for zerorl.demonstration (DemonstrationStore / Dataset)."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import DataLoader

from zerorl.demonstration import (
    ActionSpec, DemonstrationDataset, DemonstrationStore, TensorSpec,
)
from zerorl.functions import collect_expert_demos
from zerorl.helpers.factory import ActorCriticAgent
from zerorl.processing import NormMeanStd


class _ZeroObsNeverEnds(gym.Env):
    """Always returns an all-zero observation and never terminates."""

    observation_space = gym.spaces.Box(-1.0, 1.0, (3,), dtype=np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(3, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(3, dtype=np.float32), 0.0, False, False, {}


class _EndsAtStep3(_ZeroObsNeverEnds):
    def __init__(self) -> None:
        super().__init__()
        self.t = 0

    def reset(self, *, seed=None, options=None):
        self.t = 0
        return super().reset(seed=seed, options=options)

    def step(self, action):
        self.t += 1
        return np.zeros(3, dtype=np.float32), 0.0, self.t >= 3, False, {}


def _demo_store(root: Path, *, normalize: bool = False) -> DemonstrationStore:
    return DemonstrationStore(
        root, TensorSpec((3,), torch.float32),
        ActionSpec("continuous", (1,)), demo_name="d", normalize=normalize,
    )


def _agent() -> ActorCriticAgent:
    return ActorCriticAgent(3, 1, is_discrete=False, hidden_dim=8)


def _store(root: Path, name: str = "demoA") -> DemonstrationStore:
    return DemonstrationStore(
        root, TensorSpec((3,), torch.float32),
        ActionSpec("continuous", (2,)), demo_name=name,
    )


def test_episode_written_under_demo_name(tmp_path: Path) -> None:
    """Regression: path used to omit demo_name, so add_episode always raised
    'Parent directory .../episodes does not exist'."""
    s = _store(tmp_path)
    eid = s.add_episode(torch.zeros(5, 3), torch.zeros(5, 2))
    assert (tmp_path / "demoA" / "episodes" / "episode_000001.pt").exists()
    ep = s.get_episode(eid)
    assert tuple(ep.observations.shape) == (5, 3)
    assert tuple(ep.actions.shape) == (5, 2)


def test_demos_with_different_names_do_not_collide(tmp_path: Path) -> None:
    a, b = _store(tmp_path, "demoA"), _store(tmp_path, "demoB")
    a.add_episode(torch.zeros(4, 3), torch.zeros(4, 2))
    b.add_episode(torch.zeros(6, 3), torch.zeros(6, 2))  # must not FileExistsError
    assert a.stats()["episodes"] == 1 and b.stats()["episodes"] == 1
    assert (tmp_path / "demoB" / "episodes" / "episode_000001.pt").exists()


def test_dataset_keys_match_bc_loss_contract(tmp_path: Path) -> None:
    """Regression: dataset returned {'observation':{'state'},'action'} while
    bc_loss reads data['states'] / data['actions'] -> KeyError on batch 1."""
    s = _store(tmp_path)
    eid = s.add_episode(torch.randn(7, 3), torch.randn(7, 2))
    ds = DemonstrationDataset(s, [eid])
    batch = next(iter(DataLoader(ds, batch_size=4)))
    assert set(batch) >= {"states", "actions"}
    assert tuple(batch["states"].shape) == (4, 3)
    assert tuple(batch["actions"].shape) == (4, 2)


def test_default_done_marks_last_step_terminated(tmp_path: Path) -> None:
    s = _store(tmp_path)
    eid = s.add_episode(torch.zeros(3, 3), torch.zeros(3, 2))
    dt = s.get_episode(eid).done_type
    assert dt.dtype == torch.uint8 and dt.shape == (3,)
    assert dt[-1].item() == 1 and dt[:-1].sum().item() == 0


def test_rejects_wrong_obs_shape(tmp_path: Path) -> None:
    s = _store(tmp_path)
    try:
        s.add_episode(torch.zeros(5, 4), torch.zeros(5, 2))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for obs_dim mismatch")



def test_collect_stores_processed_states(tmp_path: Path) -> None:
    """Option A: the stored observation must be the PROCESSED one the agent
    acted on, not raw env output. The env always emits zeros, so any nonzero
    stored value proves normalization was applied before saving.
    """
    store = _demo_store(tmp_path, normalize=True)
    norm = NormMeanStd((3,))
    norm.update(torch.full((4, 3), 10.0))   # mean -> 10, raw obs is 0
    collect_expert_demos(_ZeroObsNeverEnds, _agent(), store,
                         source="t", episodes=1, max_steps=5, normalizer=norm)
    ep = store.get_episode(store.list_episodes()[0])
    assert tuple(ep.observations.shape) == (5, 3)
    assert float(ep.observations.abs().max()) > 1.0, \
        "stored raw zeros: normalization was not applied before saving"


def test_dataset_refuses_scale_mismatch(tmp_path: Path) -> None:
    """A normalized store read with normalize=False (the default) must raise
    instead of silently training BC on the wrong input scale."""
    store = _demo_store(tmp_path, normalize=True)
    eid = store.add_episode(torch.zeros(4, 3), torch.zeros(4, 1))
    try:
        DemonstrationDataset(store, [eid])
    except ValueError as e:
        assert "normalization mismatch" in str(e)
    else:
        raise AssertionError("expected ValueError for scale mismatch")
    # matching declaration still works
    assert len(DemonstrationDataset(store, [eid], normalize=True)) == 4


def test_collect_rejects_store_scale_mismatch(tmp_path: Path) -> None:
    """Store declares raw, caller passes a normalizer -> loud failure."""
    store = _demo_store(tmp_path, normalize=False)
    try:
        collect_expert_demos(_ZeroObsNeverEnds, _agent(), store,
                             source="t", episodes=1, max_steps=3,
                             normalizer=NormMeanStd((3,)))
    except ValueError as e:
        assert "mixing scales" in str(e)
    else:
        raise AssertionError("expected ValueError for store/normalizer mismatch")


def test_max_steps_cutoff_marks_truncated(tmp_path: Path) -> None:
    """A step-limit cutoff must be recorded as TRUNCATED (2), not left as 0,
    so a truncated end stays distinguishable from an in-progress step."""
    store = _demo_store(tmp_path)
    collect_expert_demos(_ZeroObsNeverEnds, _agent(), store,
                         source="t", episodes=1, max_steps=5)
    dt = store.get_episode(store.list_episodes()[0]).done_type
    assert dt.shape == (5,)
    assert dt[-1].item() == 2, f"expected truncated=2, got {dt[-1].item()}"
    assert dt[:-1].sum().item() == 0


def test_env_termination_is_not_overwritten(tmp_path: Path) -> None:
    """The cutoff logic must not clobber a real TERMINATED flag (1)."""
    store = _demo_store(tmp_path)
    collect_expert_demos(_EndsAtStep3, _agent(), store,
                         source="t", episodes=1, max_steps=100)
    ep = store.get_episode(store.list_episodes()[0])
    assert ep.done_type.tolist() == [0, 0, 1], ep.done_type.tolist()
    assert ep.observations.shape[0] == 3
