"""Unit tests for zerorl.demonstration (DemonstrationStore / Dataset)."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap

import gymnasium as gym
import numpy as np
import pytest
import torch
from pathlib import Path
from torch.utils.data import DataLoader

from zerorl.demonstration import (
    ActionSpec, DemonstrationDataset, DemonstrationStore, TensorSpec,
)
from zerorl.functions import collect_expert_demos
from zerorl.helpers.factory import ActorCriticAgent
from zerorl.processing import NormMeanStd
from zerorl import demonstration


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


# ---------------------------------------------------------------------------
# Regression tests for the DemonstrationStore reliability findings.
# ---------------------------------------------------------------------------


def _overwrite_store(root: Path, name: str = "demoA") -> DemonstrationStore:
    return DemonstrationStore(
        root, TensorSpec((3,), torch.float32),
        ActionSpec("continuous", (2,)), demo_name=name, overwrite=True)


def _episodes_dir(root: Path, name: str = "demoA") -> Path:
    return root / name / "episodes"


# --- Finding 1: an interrupted append must not wedge the store ---------------

def test_interrupted_append_orphan_is_recovered(tmp_path: Path) -> None:
    """An episode file published without its manifest entry is an orphan.
    Recovery must delete it so the next append reuses the id, instead of the
    store raising FileExistsError on every subsequent append forever."""
    s = _store(tmp_path)
    s.add_episode(torch.zeros(3, 3), torch.zeros(3, 2))
    orphan = _episodes_dir(tmp_path) / "episode_000002.pt"
    torch.save({"observations": torch.zeros(3, 3),
                "actions": torch.zeros(3, 2),
                "done_type": torch.zeros(3, dtype=torch.uint8)}, orphan)
    assert orphan.exists()

    reopened = _store(tmp_path)
    assert not orphan.exists(), "orphan episode file survived recovery"
    assert reopened.add_episode(torch.zeros(3, 3), torch.zeros(3, 2)) == \
        "episode_000002"
    assert reopened.stats()["episodes"] == 2


def test_manifest_publish_failure_rolls_back_episode(
        tmp_path: Path, monkeypatch) -> None:
    """Transactional step 9 fails -> the episode published in step 8 must be
    undone, leaving the store exactly as it was."""
    s = _store(tmp_path)
    s.add_episode(torch.zeros(3, 3), torch.zeros(3, 2))
    real = demonstration._atomic_write_text
    state = {"n": 0}

    def flaky(path, text):
        state["n"] += 1
        if state["n"] == 1:
            raise OSError("injected: manifest publish failed")
        return real(path, text)

    monkeypatch.setattr(demonstration, "_atomic_write_text", flaky)
    with pytest.raises(OSError, match="injected"):
        s.add_episode(torch.ones(3, 3), torch.ones(3, 2))

    assert sorted(p.name for p in _episodes_dir(tmp_path).iterdir()) == \
        ["episode_000001.pt"], "orphan episode left behind"
    assert s.stats()["episodes"] == 1, "live memory saw an uncommitted episode"
    assert s.add_episode(torch.ones(3, 3), torch.ones(3, 2)) == "episode_000002"


def test_episode_publish_failure_leaves_manifest_untouched(
        tmp_path: Path, monkeypatch) -> None:
    """Transactional step 8 fails -> the manifest must never be touched."""
    s = _store(tmp_path)
    s.add_episode(torch.zeros(3, 3), torch.zeros(3, 2))

    def boom(self, path, blob):
        raise OSError("injected: episode publish failed")

    monkeypatch.setattr(DemonstrationStore, "_save_episode", boom)
    with pytest.raises(OSError, match="injected"):
        s.add_episode(torch.ones(3, 3), torch.ones(3, 2))

    assert sorted(p.name for p in _episodes_dir(tmp_path).iterdir()) == \
        ["episode_000001.pt"]
    assert s.stats()["episodes"] == 1
    monkeypatch.undo()
    assert s.add_episode(torch.ones(3, 3), torch.ones(3, 2)) == "episode_000002"


def test_unserializable_metadata_fails_before_writing_episode(
        tmp_path: Path) -> None:
    """Transactional step 7 must prove the manifest serialises before any
    episode byte reaches the disk, so a bad metadata value costs nothing."""
    s = _store(tmp_path)
    with pytest.raises(TypeError, match="Metadata can't serialized"):
        s.add_episode(torch.zeros(3, 3), torch.zeros(3, 2),
                      metadata={"bad": object()})
    assert list(_episodes_dir(tmp_path).iterdir()) == []
    assert s.stats()["episodes"] == 0


# --- Finding 2: safe overwrite ----------------------------------------------

def test_overwrite_starts_clean_and_bumps_generation(tmp_path: Path) -> None:
    a = _store(tmp_path)
    a.add_episode(torch.full((5, 3), 1.0), torch.zeros(5, 2))
    assert a.stats()["episodes"] == 1

    b = _overwrite_store(tmp_path)
    assert b.stats()["episodes"] == 0, "overwrite did not start clean"
    assert b.manifest["generation"] == 1
    assert b.add_episode(torch.full((4, 3), 9.0), torch.zeros(4, 2)) == \
        "episode_000001"
    assert (_episodes_dir(tmp_path) / "episode_000001.pt").is_file()
    leftovers = [p.name for p in tmp_path.iterdir()
                 if p.name.startswith((".demoA.bak-", ".demoA.new-"))]
    assert leftovers == [], f"swap leftovers survived: {leftovers}"


def test_overwrite_init_failure_keeps_old_store(
        tmp_path: Path, monkeypatch) -> None:
    """If the successor cannot be built the previous store must remain intact
    and usable, with no staging directory left behind."""
    a = _store(tmp_path)
    a.add_episode(torch.full((5, 3), 1.0), torch.zeros(5, 2))

    def boom(path, text):
        raise OSError("injected: staging manifest write failed")

    monkeypatch.setattr(demonstration, "_atomic_write_text", boom)
    with pytest.raises(OSError, match="injected"):
        _overwrite_store(tmp_path)
    monkeypatch.undo()

    leftovers = [p.name for p in tmp_path.iterdir()
                 if p.name.startswith((".demoA.bak-", ".demoA.new-"))]
    assert leftovers == [], f"staging left behind: {leftovers}"
    c = _store(tmp_path)
    assert c.stats()["episodes"] == 1, "old store was not preserved"
    assert float(c.get_episode("episode_000001").observations[0, 0]) == 1.0


def test_startup_recovery_restores_interrupted_replacement(
        tmp_path: Path) -> None:
    """Swap-out happened, swap-in never did: start-up must put the old store
    back and discard the half-built successor."""
    a = _store(tmp_path)
    a.add_episode(torch.full((5, 3), 1.0), torch.zeros(5, 2))
    backup = tmp_path / ".demoA.bak-dead"
    (tmp_path / "demoA").rename(backup)
    staging = tmp_path / ".demoA.new-beef"
    (staging / "episodes").mkdir(parents=True)
    (staging / "manifest.json").write_text("{}")

    b = _store(tmp_path)
    assert b.stats()["episodes"] == 1, "backup was not restored"
    assert float(b.get_episode("episode_000001").observations[0, 0]) == 1.0
    assert not backup.exists() and not staging.exists()


def test_startup_recovery_discards_completed_replacement_leftovers(
        tmp_path: Path) -> None:
    """The swap committed but the backup was never cleaned up: start-up must
    drop it without disturbing the live store."""
    a = _store(tmp_path)
    a.add_episode(torch.full((5, 3), 1.0), torch.zeros(5, 2))
    shutil.copytree(tmp_path / "demoA", tmp_path / ".demoA.bak-dead")

    b = _store(tmp_path)
    assert b.stats()["episodes"] == 1
    assert not (tmp_path / ".demoA.bak-dead").exists()


# --- Finding 3: a stale handle must not read successor tensors ---------------

def test_stale_handle_refuses_replaced_store(tmp_path: Path) -> None:
    """A handle opened before an overwrite must never hand back the
    successor's tensors under the old episode ids."""
    a = _store(tmp_path)
    a.add_episode(torch.full((5, 3), 1.0), torch.zeros(5, 2))
    b = _overwrite_store(tmp_path)
    b.add_episode(torch.full((7, 3), 9.0), torch.zeros(7, 2))

    for op in (lambda: a.get_episode("episode_000001"),
               lambda: a.list_episodes(),
               lambda: a.stats(),
               lambda: a.add_episode(torch.zeros(3, 3), torch.zeros(3, 2))):
        with pytest.raises(demonstration.StoreIdentityError):
            op()

    assert float(b.get_episode("episode_000001").observations[0, 0]) == 9.0
    assert tuple(b.get_episode("episode_000001").observations.shape) == (7, 3)


def test_peer_append_refreshes_without_invalidating_handle(
        tmp_path: Path) -> None:
    """Another handle appending must become visible here and must NOT be
    mistaken for a store replacement."""
    a = _store(tmp_path)
    a.add_episode(torch.zeros(3, 3), torch.zeros(3, 2))
    b = _store(tmp_path)                      # second handle, same store
    b.add_episode(torch.ones(3, 3), torch.ones(3, 2))

    assert a.list_episodes() == ["episode_000001", "episode_000002"]
    assert a.add_episode(torch.zeros(4, 3), torch.zeros(4, 2)) == \
        "episode_000003"
    assert a.stats()["episodes"] == 3


# --- Manifest is authoritative ----------------------------------------------

def test_manifest_referencing_missing_file_raises(tmp_path: Path) -> None:
    s = _store(tmp_path)
    s.add_episode(torch.zeros(3, 3), torch.zeros(3, 2))
    (_episodes_dir(tmp_path) / "episode_000001.pt").unlink()

    with pytest.raises(demonstration.DemonstrationIntegrityError):
        _store(tmp_path)                       # start-up recovery detects it
    with pytest.raises(demonstration.DemonstrationIntegrityError):
        s.get_episode("episode_000001")        # and so does an open handle


def test_get_episode_holds_lock_while_loading(tmp_path: Path,
                                              monkeypatch) -> None:
    s = _store(tmp_path)
    s.add_episode(torch.zeros(3, 3), torch.zeros(3, 2))
    seen: dict = {}
    real_load = torch.load

    def spy(*args, **kwargs):
        seen["locked"] = s._lock.is_locked
        return real_load(*args, **kwargs)

    monkeypatch.setattr(demonstration.torch, "load", spy)
    s.get_episode("episode_000001")
    assert seen["locked"] is True, "lock released before tensors were loaded"


# --- Finding 4: run isolation ------------------------------------------------

def test_run_specific_directories_do_not_mix(tmp_path: Path) -> None:
    def make(root):
        return DemonstrationStore(root, TensorSpec((3,), torch.float32),
                                  ActionSpec("continuous", (2,)),
                                  demo_name="d")

    run1, run2 = tmp_path / "run-1", tmp_path / "run-2"
    s1 = make(run1)
    s1.add_episode(torch.full((3, 3), 1.0), torch.zeros(3, 2))
    s2 = make(run2)
    assert s2.stats()["episodes"] == 0, "run-2 inherited run-1's episodes"
    s2.add_episode(torch.full((3, 3), 2.0), torch.zeros(3, 2))

    assert s1.stats()["episodes"] == 1 and s2.stats()["episodes"] == 1
    assert float(s1.get_episode("episode_000001").observations[0, 0]) == 1.0
    assert float(s2.get_episode("episode_000001").observations[0, 0]) == 2.0


def test_bc_pusher_does_not_delete_shared_demo_root() -> None:
    """The example must give each execution its own directory and must never
    recursively delete the shared demonstration root."""
    src = (Path(__file__).resolve().parents[1] / "examples"
           / "bc_pusher.py").read_text()
    assert "shutil.rmtree" not in src
    assert "ignore_errors=True" not in src
    assert "RUN_ID" in src and "DEMO_RUN_ROOT" in src


# --- Finding 5: genuine cross-process appends -------------------------------

def test_concurrent_multiprocess_appends_lose_no_episodes(
        tmp_path: Path) -> None:
    """Without the lock every worker computes the same episode id and the last
    writer silently wins, so the store ends up with fewer episodes than
    were appended."""
    repo = Path(__file__).resolve().parents[1]
    script = tmp_path / "worker.py"
    script.write_text(textwrap.dedent("""\
        import sys
        import torch
        from zerorl.demonstration import (ActionSpec, DemonstrationStore,
                                          TensorSpec)
        root, worker_id, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
        store = DemonstrationStore(root, TensorSpec((3,), torch.float32),
                                   ActionSpec("continuous", (2,)),
                                   demo_name="demoA")
        for _ in range(n):
            store.add_episode(torch.full((4, 3), float(worker_id)),
                              torch.zeros(4, 2))
    """))
    workers, per_worker = 3, 4
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "",
           "PYTHONPATH": os.pathsep.join(
               [str(repo), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)}
    procs = [subprocess.Popen(
        [sys.executable, str(script), str(tmp_path), str(w), str(per_worker)],
        cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        for w in range(workers)]
    for p in procs:
        _, err = p.communicate(timeout=300)
        assert p.returncode == 0, err.decode(errors="replace")

    store = _store(tmp_path)
    ids = store.list_episodes()
    assert len(ids) == workers * per_worker, \
        f"lost episodes: {len(ids)} != {workers * per_worker}"
    assert len(set(ids)) == len(ids), "duplicate episode ids"
    for eid in ids:
        assert store.get_episode(eid).observations.shape == (4, 3)
