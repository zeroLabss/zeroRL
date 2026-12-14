"""Unit tests for zerorl.demonstration (DemonstrationStore / Dataset)."""
from __future__ import annotations

import json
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
    # Spec §4: the root holds only store directories plus the reserved
    # namespace - no locks, no prefix-named swap siblings.
    assert sorted(p.name for p in tmp_path.iterdir()) == \
        [".zerorl-internal", "demoA"]
    tx_root = _tx_root(tmp_path)
    assert not tx_root.exists() or not any(tx_root.iterdir()), \
        "transaction artifacts survived a completed overwrite"


def test_overwrite_init_failure_keeps_old_store(
        tmp_path: Path, monkeypatch) -> None:
    """If the successor cannot be built the previous store must remain intact
    and usable; the journal-less transaction it leaves behind is discarded by
    start-up recovery (spec §6: journal is persisted before any mutation)."""
    a = _store(tmp_path)
    a.add_episode(torch.full((5, 3), 1.0), torch.zeros(5, 2))

    def boom(path, text):
        raise OSError("injected: staging manifest write failed")

    monkeypatch.setattr(demonstration, "_atomic_write_text", boom)
    with pytest.raises(OSError, match="injected"):
        _overwrite_store(tmp_path)
    monkeypatch.undo()

    c = _store(tmp_path)
    assert c.stats()["episodes"] == 1, "old store was not preserved"
    assert float(c.get_episode("episode_000001").observations[0, 0]) == 1.0
    tx_root = _tx_root(tmp_path)
    assert not tx_root.exists() or not any(tx_root.iterdir()), \
        "journal-less transaction survived recovery"
    assert sorted(p.name for p in tmp_path.iterdir()) == \
        [".zerorl-internal", "demoA"]


def test_startup_recovery_restores_interrupted_replacement(
        tmp_path: Path) -> None:
    """old_moved state: live store moved to its transaction backup, successor
    never installed -> start-up restores the old store (spec §13C)."""
    a = _store(tmp_path)
    a.add_episode(torch.full((5, 3), 1.0), torch.zeros(5, 2))
    old = dict(a.manifest)
    succ = _successor_manifest(old)
    tx = _tx_root(tmp_path) / "tx-dead"
    (tx / "staging" / "episodes").mkdir(parents=True)
    (tx / "staging" / "manifest.json").write_text(json.dumps(succ))
    (tx / "transaction.json").write_text(json.dumps(_journal(
        tmp_path, "demoA", old_id=old["store_id"], new_id=succ["store_id"],
        phase="old_moved", old_gen=old["generation"],
        new_gen=succ["generation"])))
    os.replace(tmp_path / "demoA", tx / "backup")

    b = _store(tmp_path)
    assert b.stats()["episodes"] == 1, "backup was not restored"
    assert float(b.get_episode("episode_000001").observations[0, 0]) == 1.0
    assert b.manifest["generation"] == 0
    assert not tx.exists()


def test_startup_recovery_discards_completed_replacement_leftovers(
        tmp_path: Path) -> None:
    """Successor installed, backup cleanup interrupted: start-up recognizes
    the successor by its store_id (not by directory existence) and finishes
    cleanup without disturbing it."""
    a = _store(tmp_path)
    a.add_episode(torch.full((5, 3), 1.0), torch.zeros(5, 2))
    old = dict(a.manifest)
    succ = _successor_manifest(old)
    tx = _tx_root(tmp_path) / "tx-dead"
    staging = tx / "staging"
    (staging / "episodes").mkdir(parents=True)
    (staging / "manifest.json").write_text(json.dumps(succ))
    os.replace(tmp_path / "demoA", tx / "backup")
    os.replace(staging, tmp_path / "demoA")
    (tx / "transaction.json").write_text(json.dumps(_journal(
        tmp_path, "demoA", old_id=old["store_id"], new_id=succ["store_id"],
        phase="committed", old_gen=old["generation"],
        new_gen=succ["generation"])))

    b = _store(tmp_path)
    assert b.manifest["generation"] == 1, "successor not recognized"
    assert b.stats()["episodes"] == 0
    assert not tx.exists(), "committed transaction left artifacts"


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
        # Two DIFFERENT stores sharing one root: per-store locks must let the
        # same workers hit both stores without cross-store interference.
        stores = [
            DemonstrationStore(root, TensorSpec((3,), torch.float32),
                               ActionSpec("continuous", (2,)), demo_name=name)
            for name in ("demoA", "demoB")
        ]
        for _ in range(n):
            for store in stores:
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

    for name in ("demoA", "demoB"):
        store = _store(tmp_path, name)
        ids = store.list_episodes()
        assert len(ids) == workers * per_worker, \
            f"{name}: lost episodes: {len(ids)} != {workers * per_worker}"
        assert len(set(ids)) == len(ids), f"{name}: duplicate episode ids"
        for eid in ids:
            assert store.get_episode(eid).observations.shape == (4, 3)


# --- Spec §5/§9H: demo_name must be a single path component ------------------

@pytest.mark.parametrize("bad", [
    "a/b", "a\\b", "/abs/store", "..", ".", "", " ",
    ".zerorl-internal",
])
def test_rejects_invalid_demo_name(tmp_path: Path, bad: str) -> None:
    """Nested, absolute, traversal and reserved names must fail BEFORE any
    directory is created: recovery only ever searches immediate children, so a
    silently accepted nested name would be unrecoverable."""
    with pytest.raises(ValueError):
        DemonstrationStore(
            tmp_path, TensorSpec((3,), torch.float32),
            ActionSpec("continuous", (2,)), demo_name=bad)
    assert list(tmp_path.iterdir()) == [], \
        "invalid demo_name created directories before failing"


def test_nested_root_single_component_name_works(tmp_path: Path) -> None:
    """root may be nested; demo_name stays one component (spec §5 example)."""
    root = tmp_path / "demonstrations" / "robot"
    s = DemonstrationStore(
        root, TensorSpec((3,), torch.float32),
        ActionSpec("continuous", (2,)), demo_name="pusher")
    eid = s.add_episode(torch.zeros(4, 3), torch.zeros(4, 2))
    assert (root / "pusher" / "episodes" / "episode_000001.pt").is_file()
    reopened = DemonstrationStore(
        root, TensorSpec((3,), torch.float32),
        ActionSpec("continuous", (2,)), demo_name="pusher")
    assert reopened.get_episode(eid).observations.shape == (4, 3)


# --- Spec §4/§6: reserved internal namespace + journaled overwrite recovery ---

def _tx_root(root: Path, name: str = "demoA") -> Path:
    key = DemonstrationStore._store_key(root / name)
    return root / ".zerorl-internal" / "transactions" / key


def _journal(root: Path, name: str, *, old_id, new_id, phase: str,
             old_gen: int = 0, new_gen: int = 1,
             store_key: str | None = None) -> dict:
    return {
        "transaction_id": "tx-test",
        "store_key": store_key if store_key is not None
        else DemonstrationStore._store_key(root / name),
        "store_name": name,
        "old_store_id": old_id, "new_store_id": new_id,
        "old_generation": old_gen, "new_generation": new_gen,
        "phase": phase,
    }


def _successor_manifest(old: dict) -> dict:
    return {"format_version": 1, "protocol_version": 2,
            "created_at": "2026-01-01T00:00:00", "episodes": [],
            "normalize": bool(old.get("normalize", False)),
            "store_id": "f" * 32,
            "generation": int(old.get("generation", 0)) + 1,
            "next_episode_index": 1}


def test_lock_lives_in_internal_namespace(tmp_path: Path) -> None:
    """Spec §4: locks live under the reserved .zerorl-internal namespace, not
    as prefix-named files in the user-visible root."""
    _store(tmp_path, "demoA")
    assert not any(p.name.endswith(".lock") for p in tmp_path.iterdir()), \
        "lock file leaked into the store root"
    locks = tmp_path / ".zerorl-internal" / "locks"
    assert locks.is_dir() and any(locks.iterdir())


def test_opening_store_never_adopts_prefixed_sibling(tmp_path: Path) -> None:
    """Regression (spec §4): recovery used to identify backups by the prefix
    '.<name>.bak-', so opening 'robot' ADOPTED a sibling named
    '.robot.bak-important' as its own store."""
    junk = _store(tmp_path, "junk")
    junk.add_episode(torch.full((5, 3), 7.0), torch.zeros(5, 2))
    (tmp_path / "junk").rename(tmp_path / ".robot.bak-important")

    robot = _store(tmp_path, "robot")
    assert robot.stats()["episodes"] == 0, "adopted .robot.bak-important"
    assert (tmp_path / ".robot.bak-important" / "episodes"
            / "episode_000001.pt").is_file(), "sibling store was modified"


def test_similar_prefix_stores_isolate_transactions(tmp_path: Path) -> None:
    """Spec §13B: recovery of 'demo' must not scan or delete the pending
    transaction of 'demo2'; only demo2's own store_key directory recovers it."""
    demo = _store(tmp_path, "demo")
    demo.add_episode(torch.full((5, 3), 1.0), torch.zeros(5, 2))

    tx = _tx_root(tmp_path, "demo2") / "tx-1"
    shutil.copytree(tmp_path / "demo", tx / "backup")
    (tx / "transaction.json").write_text(json.dumps(_journal(
        tmp_path, "demo2", old_id=demo.manifest["store_id"],
        new_id="e" * 32, phase="old_moved")))

    d = _store(tmp_path, "demo")
    assert d.stats()["episodes"] == 1
    assert tx.exists() and (tx / "backup").exists(), \
        "demo touched demo2's transaction"

    d2 = _store(tmp_path, "demo2")
    assert d2.stats()["episodes"] == 1, "demo2 did not recover its backup"
    assert not tx.exists()


def test_recovery_fails_closed_on_foreign_store_key(tmp_path: Path) -> None:
    """Spec §4/§12: a journal whose recorded store identity does not match
    this store must be preserved, never recovered or deleted."""
    a = _store(tmp_path, "demoA")
    a.add_episode(torch.full((5, 3), 1.0), torch.zeros(5, 2))
    tx = _tx_root(tmp_path) / "tx-foreign"
    tx.mkdir(parents=True)
    (tx / "transaction.json").write_text(json.dumps(_journal(
        tmp_path, "demoA", old_id=a.manifest["store_id"],
        new_id="b" * 32, phase="old_moved", store_key="0" * 16)))

    with pytest.raises(demonstration.StoreRecoveryError):
        _store(tmp_path, "demoA")
    assert tx.exists(), "foreign transaction was deleted"
    assert (tmp_path / "demoA" / "episodes" / "episode_000001.pt").is_file()


def test_recovery_fails_closed_on_malformed_journal(tmp_path: Path) -> None:
    """Spec §6: state that cannot be determined -> preserve artifacts and
    raise an explicit recovery error."""
    a = _store(tmp_path, "demoA")
    a.add_episode(torch.full((5, 3), 1.0), torch.zeros(5, 2))
    tx = _tx_root(tmp_path) / "tx-bad"
    tx.mkdir(parents=True)
    (tx / "transaction.json").write_text("{ not json")

    with pytest.raises(demonstration.StoreRecoveryError):
        _store(tmp_path, "demoA")
    assert tx.exists(), "malformed transaction was deleted"


def test_recovery_prepared_discards_staging_keeps_old(tmp_path: Path) -> None:
    """phase=prepared, live store untouched: discard staging, keep the old
    store (never silently select an empty replacement, spec §6)."""
    a = _store(tmp_path, "demoA")
    a.add_episode(torch.full((5, 3), 1.0), torch.zeros(5, 2))
    old = dict(a.manifest)
    succ = _successor_manifest(old)
    tx = _tx_root(tmp_path) / "tx-1"
    (tx / "staging" / "episodes").mkdir(parents=True)
    (tx / "staging" / "manifest.json").write_text(json.dumps(succ))
    (tx / "transaction.json").write_text(json.dumps(_journal(
        tmp_path, "demoA", old_id=old["store_id"], new_id=succ["store_id"],
        phase="prepared", old_gen=old["generation"],
        new_gen=succ["generation"])))

    b = _store(tmp_path, "demoA")
    assert b.stats()["episodes"] == 1, "old store was not kept"
    assert b.manifest["generation"] == 0
    assert not tx.exists()


def test_recovery_old_moved_restores_backup(tmp_path: Path) -> None:
    """phase=old_moved, live absent: restore the backup (the last valid
    copy), discard the uninstalled successor."""
    a = _store(tmp_path, "demoA")
    a.add_episode(torch.full((5, 3), 1.0), torch.zeros(5, 2))
    old = dict(a.manifest)
    succ = _successor_manifest(old)
    tx = _tx_root(tmp_path) / "tx-1"
    (tx / "staging" / "episodes").mkdir(parents=True)
    (tx / "staging" / "manifest.json").write_text(json.dumps(succ))
    (tx / "transaction.json").write_text(json.dumps(_journal(
        tmp_path, "demoA", old_id=old["store_id"], new_id=succ["store_id"],
        phase="old_moved", old_gen=old["generation"],
        new_gen=succ["generation"])))
    os.replace(tmp_path / "demoA", tx / "backup")

    b = _store(tmp_path, "demoA")
    assert b.stats()["episodes"] == 1, "backup was not restored"
    assert float(b.get_episode("episode_000001").observations[0, 0]) == 1.0
    assert b.manifest["generation"] == 0
    assert not tx.exists()


def test_recovery_new_installed_finishes_cleanup(tmp_path: Path) -> None:
    """phase=new_installed, live == successor by store_id: recognize the
    successor (identity check, not directory existence) and finish cleanup."""
    a = _store(tmp_path, "demoA")
    a.add_episode(torch.full((5, 3), 1.0), torch.zeros(5, 2))
    old = dict(a.manifest)
    succ = _successor_manifest(old)
    tx = _tx_root(tmp_path) / "tx-1"
    (tx / "staging" / "episodes").mkdir(parents=True)
    (tx / "staging" / "manifest.json").write_text(json.dumps(succ))
    (tx / "transaction.json").write_text(json.dumps(_journal(
        tmp_path, "demoA", old_id=old["store_id"], new_id=succ["store_id"],
        phase="new_installed", old_gen=old["generation"],
        new_gen=succ["generation"])))
    os.replace(tmp_path / "demoA", tx / "backup")
    os.replace(tx / "staging", tmp_path / "demoA")

    b = _store(tmp_path, "demoA")
    assert b.manifest["generation"] == 1, "successor not recognized"
    assert b.stats()["episodes"] == 0
    assert not tx.exists(), "committed transaction left artifacts"
    assert not (tx.parent / "nope").exists()


def test_recovery_unexpected_live_identity_fails_closed(tmp_path: Path) -> None:
    """Spec §6/§12: a live directory whose identity matches neither the old
    nor the successor store is never overwritten or deleted."""
    a = _store(tmp_path, "demoA")
    a.add_episode(torch.full((5, 3), 1.0), torch.zeros(5, 2))
    old = dict(a.manifest)
    tx = _tx_root(tmp_path) / "tx-1"
    tx.mkdir(parents=True)
    (tx / "transaction.json").write_text(json.dumps(_journal(
        tmp_path, "demoA", old_id=old["store_id"], new_id="e" * 32,
        phase="old_moved")))
    os.replace(tmp_path / "demoA", tx / "backup")
    live = tmp_path / "demoA"
    (live / "episodes").mkdir(parents=True)
    (live / "manifest.json").write_text(json.dumps(
        {"format_version": 1, "protocol_version": 2,
         "created_at": "2026-01-01T00:00:00", "episodes": [],
         "normalize": False, "store_id": "d" * 32, "generation": 6,
         "next_episode_index": 1}))

    with pytest.raises(demonstration.StoreRecoveryError):
        _store(tmp_path, "demoA")
    assert (tx / "backup").exists(), "backup was deleted"
    assert (live / "manifest.json").exists(), "live store was deleted"


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7])
def test_overwrite_fault_at_every_boundary_recovers(
        tmp_path: Path, monkeypatch, n: int) -> None:
    """Spec §13C: inject a failure at each filesystem boundary of the overwrite
    (staging manifest, journal writes, both directory moves, validation),
    then verify start-up recovery always lands on a VALID store - the old
    dataset or the successor, never empty, never corrupt."""
    a = _store(tmp_path, "demoA")
    a.add_episode(torch.full((5, 3), 1.0), torch.zeros(5, 2))

    real_replace = os.replace
    state = {"n": 0}

    def flaky(src, dst):
        state["n"] += 1
        if state["n"] == n:
            raise OSError("injected: replace failed")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky)
    with pytest.raises(OSError, match="injected"):
        _overwrite_store(tmp_path)
    monkeypatch.undo()

    b = _store(tmp_path, "demoA")           # start-up recovery
    gen = b.manifest["generation"]
    assert gen in (0, 1), f"recovered an invalid generation {gen}"
    if gen == 0:
        assert b.stats()["episodes"] == 1, "old store data lost"
        assert float(b.get_episode("episode_000001").observations[0, 0]) == 1.0
    else:
        assert b.stats()["episodes"] == 0, "successor must start clean"
    tx_root = _tx_root(tmp_path)
    assert not tx_root.exists() or not any(tx_root.iterdir()), \
        "transaction artifacts survived recovery"


# --- Spec §4/§9H: unsafe symlink configurations are rejected ----------------

def test_symlinked_store_dir_rejected(tmp_path: Path) -> None:
    src = _store(tmp_path, "src")
    src.add_episode(torch.full((5, 3), 7.0), torch.zeros(5, 2))
    os.symlink(tmp_path / "src", tmp_path / "demoA")

    with pytest.raises(ValueError):
        _store(tmp_path, "demoA")
    assert (tmp_path / "src" / "episodes" / "episode_000001.pt").is_file()


def test_symlinked_manifest_rejected(tmp_path: Path) -> None:
    a = _store(tmp_path, "demoA")
    a.add_episode(torch.zeros(5, 3), torch.zeros(5, 2))
    ext = tmp_path / "external.json"
    ext.write_text((tmp_path / "demoA" / "manifest.json").read_text())
    (tmp_path / "demoA" / "manifest.json").unlink()
    os.symlink(ext, tmp_path / "demoA" / "manifest.json")

    with pytest.raises(demonstration.DemonstrationIntegrityError):
        _store(tmp_path, "demoA")


def test_symlinked_episodes_dir_rejected(tmp_path: Path) -> None:
    a = _store(tmp_path, "demoA")
    a.add_episode(torch.zeros(5, 3), torch.zeros(5, 2))
    ext = tmp_path / "external_episodes"
    ext.mkdir()
    shutil.move(str(tmp_path / "demoA" / "episodes" / "episode_000001.pt"),
                ext / "episode_000001.pt")
    shutil.rmtree(tmp_path / "demoA" / "episodes")
    os.symlink(ext, tmp_path / "demoA" / "episodes")

    with pytest.raises(demonstration.DemonstrationIntegrityError):
        _store(tmp_path, "demoA")


# --- Spec §5/§14: ambiguous append commit resolution -------------------------

def test_manifest_replace_then_failure_keeps_committed_episode(
        tmp_path: Path, monkeypatch) -> None:
    """Spec §14 methodology: execute the REAL os.replace() that publishes the
    manifest, then raise immediately after it. The episode is already
    committed - it must be retained, readable after reopen, and the next
    append must succeed."""
    s = _store(tmp_path)
    s.add_episode(torch.zeros(3, 3), torch.zeros(3, 2))
    real_write = demonstration._atomic_write_text

    def replace_then_fail(path, text):
        real_write(path, text)      # the real os.replace happens here
        raise OSError("injected: failure immediately after manifest replace")

    monkeypatch.setattr(demonstration, "_atomic_write_text", replace_then_fail)
    eid = s.add_episode(torch.ones(3, 3), torch.ones(3, 2))
    assert eid == "episode_000002", "already-committed append reported failure"
    assert (_episodes_dir(tmp_path) / "episode_000002.pt").is_file(), \
        "committed episode file was deleted"
    monkeypatch.undo()

    reopened = _store(tmp_path)
    assert reopened.stats()["episodes"] == 2
    assert tuple(reopened.get_episode("episode_000002").observations.shape) \
        == (3, 3)
    assert reopened.add_episode(torch.full((3, 3), 2.0),
                                torch.zeros(3, 2)) == "episode_000003"


def test_ambiguous_commit_raises_unknown_and_preserves_file(
        tmp_path: Path, monkeypatch) -> None:
    """When the commit outcome cannot be determined, nothing is deleted and a
    dedicated error is raised; the corrupted manifest fails closed on reopen
    (never reconstructed by guessing, spec §12)."""
    s = _store(tmp_path)
    s.add_episode(torch.zeros(3, 3), torch.zeros(3, 2))
    real_write = demonstration._atomic_write_text

    def publish_then_corrupt(path, text):
        real_write(path, text)      # real replace publishes the manifest
        path.write_text("{ not json")   # outcome now undeterminable
        raise OSError("injected: failure after manifest replace")

    monkeypatch.setattr(demonstration, "_atomic_write_text",
                        publish_then_corrupt)
    with pytest.raises(demonstration.CommitOutcomeUnknownError):
        s.add_episode(torch.ones(3, 3), torch.ones(3, 2))
    assert (_episodes_dir(tmp_path) / "episode_000002.pt").is_file(), \
        "episode deleted despite undetermined commit outcome"
    monkeypatch.undo()
    with pytest.raises(demonstration.DemonstrationIntegrityError):
        _store(tmp_path)           # corrupt manifest fails closed


def test_keyboard_interrupt_after_replace_is_not_swallowed(
        tmp_path: Path, monkeypatch) -> None:
    """Process-level interrupts are re-raised (never converted into a fake
    success), while in-memory state is synced with the committed manifest."""
    s = _store(tmp_path)
    s.add_episode(torch.zeros(3, 3), torch.zeros(3, 2))
    real_write = demonstration._atomic_write_text

    def replace_then_interrupt(path, text):
        real_write(path, text)
        raise KeyboardInterrupt

    monkeypatch.setattr(demonstration, "_atomic_write_text",
                        replace_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        s.add_episode(torch.ones(3, 3), torch.ones(3, 2))
    assert (_episodes_dir(tmp_path) / "episode_000002.pt").is_file(), \
        "committed episode deleted by interrupt rollback"
    assert s.manifest["next_episode_index"] == 3, \
        "in-memory state not synced with the committed manifest"


def test_idempotency_key_deduplicates_retries(tmp_path: Path) -> None:
    """A caller that survived CommitOutcomeUnknownError can re-submit with
    the same key and get the committed id back instead of a duplicate."""
    s = _store(tmp_path)
    first = s.add_episode(torch.zeros(3, 3), torch.zeros(3, 2),
                          idempotency_key="job-7")
    retry = s.add_episode(torch.full((3, 3), 9.0), torch.full((3, 2), 9.0),
                          idempotency_key="job-7")
    assert retry == first, "retry with the same key wrote a second episode"
    assert s.stats()["episodes"] == 1
    other = s.add_episode(torch.ones(3, 3), torch.ones(3, 2),
                          idempotency_key="job-8")
    assert other == "episode_000002"
    assert s.stats()["episodes"] == 2


def test_manifest_records_monotonic_episode_index(tmp_path: Path) -> None:
    """Episode ids are allocated from a monotonically increasing index stored
    IN the manifest (spec §5 step 6), not from an unlocked len() guess."""
    s = _store(tmp_path)
    s.add_episode(torch.zeros(3, 3), torch.zeros(3, 2))
    s.add_episode(torch.zeros(4, 3), torch.zeros(4, 2))
    disk = json.loads(
        (tmp_path / "demoA" / "manifest.json").read_text())
    assert disk["next_episode_index"] == 3


def test_add_episode_fsyncs_episode_and_manifest_directories(
        tmp_path: Path, monkeypatch) -> None:
    """Spec §5 steps 12 and 16: both renames are followed by a directory
    fsync so a crash cannot lose a published file or manifest entry."""
    synced: list[Path] = []
    real_fsync_dir = demonstration._fsync_dir

    def spy(path):
        synced.append(Path(path))
        return real_fsync_dir(path)

    monkeypatch.setattr(demonstration, "_fsync_dir", spy)
    s = _store(tmp_path)
    synced.clear()                  # store-creation writes are not under test
    s.add_episode(torch.zeros(3, 3), torch.zeros(3, 2))
    assert s.episodes_dir in synced, "episode directory not fsynced (step 12)"
    assert s.demo_root in synced, "manifest directory not fsynced (step 16)"


# --- Spec §12: manifest integrity is validated on every read -----------------

def _edit_manifest(tmp_path: Path, mutate) -> None:
    """Apply ``mutate`` to the on-disk manifest of the demoA store."""
    mp = tmp_path / "demoA" / "manifest.json"
    m = json.loads(mp.read_text())
    mutate(m)
    mp.write_text(json.dumps(m))


def test_unsupported_format_version_rejected(tmp_path: Path) -> None:
    s = _store(tmp_path)
    s.add_episode(torch.zeros(3, 3), torch.zeros(3, 2))
    _edit_manifest(tmp_path, lambda m: m.update(format_version=99))
    with pytest.raises(demonstration.DemonstrationIntegrityError,
                       match="format_version"):
        _store(tmp_path)


def test_unsupported_protocol_version_rejected(tmp_path: Path) -> None:
    s = _store(tmp_path)
    s.add_episode(torch.zeros(3, 3), torch.zeros(3, 2))
    _edit_manifest(tmp_path, lambda m: m.update(protocol_version=99))
    with pytest.raises(demonstration.DemonstrationIntegrityError,
                       match="protocol_version"):
        _store(tmp_path)


def test_duplicate_episode_ids_rejected(tmp_path: Path) -> None:
    s = _store(tmp_path)
    s.add_episode(torch.zeros(3, 3), torch.zeros(3, 2))
    _edit_manifest(tmp_path, lambda m: (
        m["episodes"].append(dict(m["episodes"][0])),
        m.update(next_episode_index=3)))
    with pytest.raises(demonstration.DemonstrationIntegrityError,
                       match="duplicate"):
        _store(tmp_path)


def test_path_traversal_episode_file_rejected(tmp_path: Path) -> None:
    s = _store(tmp_path)
    s.add_episode(torch.zeros(3, 3), torch.zeros(3, 2))
    # basename still resolves to a REAL file, so only an explicit traversal
    # check can reject it (the missing-file check would not fire).
    _edit_manifest(tmp_path, lambda m: m["episodes"][0].update(
        file="episodes/../episode_000001.pt"))
    with pytest.raises(demonstration.DemonstrationIntegrityError,
                       match="file"):
        _store(tmp_path)


def test_missing_required_entry_field_rejected(tmp_path: Path) -> None:
    s = _store(tmp_path)
    s.add_episode(torch.zeros(3, 3), torch.zeros(3, 2))
    _edit_manifest(tmp_path,
                   lambda m: m["episodes"][0].pop("num_steps"))
    with pytest.raises(demonstration.DemonstrationIntegrityError,
                       match="num_steps"):
        _store(tmp_path)


def test_inconsistent_next_episode_index_rejected(tmp_path: Path) -> None:
    s = _store(tmp_path)
    s.add_episode(torch.zeros(3, 3), torch.zeros(3, 2))
    _edit_manifest(tmp_path, lambda m: m.update(next_episode_index=9))
    with pytest.raises(demonstration.DemonstrationIntegrityError,
                       match="next_episode_index"):
        _store(tmp_path)


def test_invalid_store_identity_fields_rejected(tmp_path: Path) -> None:
    s = _store(tmp_path)
    s.add_episode(torch.zeros(3, 3), torch.zeros(3, 2))
    _edit_manifest(tmp_path, lambda m: m.update(store_id=42))
    with pytest.raises(demonstration.DemonstrationIntegrityError,
                       match="store_id"):
        _store(tmp_path)


def test_get_episode_detects_tensor_metadata_mismatch(
        tmp_path: Path) -> None:
    """A tensor file whose shapes disagree with the manifest metadata is
    corruption: get_episode must fail loudly, not hand back data that no
    longer matches its record (spec §12)."""
    s = _store(tmp_path)
    eid = s.add_episode(torch.zeros(5, 3), torch.zeros(5, 2))
    torch.save({"observations": torch.zeros(7, 3),
                "actions": torch.zeros(7, 2),
                "done_type": torch.zeros(7, dtype=torch.uint8)},
               _episodes_dir(tmp_path) / "episode_000001.pt")

    with pytest.raises(demonstration.DemonstrationIntegrityError):
        s.get_episode(eid)


# --- Spec §8: explicit legacy migration, no implicit adoption ----------------

def _downgrade_to_legacy(tmp_path: Path, *, full: bool = True) -> None:
    """Strip the manifest of its v2 fields, as a pre-protocol writer left it."""
    def strip(m):
        m.pop("protocol_version", None)
        m.pop("next_episode_index", None)
        if full:
            m.pop("store_id", None)
            m.pop("generation", None)
    _edit_manifest(tmp_path, strip)


def test_constructor_refuses_legacy_store(tmp_path: Path) -> None:
    """A manifest without protocol_version is a legacy store: the constructor
    must refuse to silently adopt it (old writers cannot be fenced by the new
    lock) and point at the explicit migration instead."""
    s = _store(tmp_path)
    s.add_episode(torch.zeros(5, 3), torch.zeros(5, 2))
    _downgrade_to_legacy(tmp_path)

    with pytest.raises(demonstration.LegacyMigrationRequiredError,
                       match="migrate"):
        _store(tmp_path)
    # nothing was destroyed by the refusal
    assert (_episodes_dir(tmp_path) / "episode_000001.pt").is_file()
    m = json.loads((tmp_path / "demoA" / "manifest.json").read_text())
    assert "protocol_version" not in m, "refusal rewrote the legacy manifest"


def test_migrate_legacy_store_preserves_all_data(tmp_path: Path) -> None:
    s = _store(tmp_path)
    s.add_episode(torch.full((5, 3), 1.0), torch.zeros(5, 2))
    s.add_episode(torch.full((4, 3), 2.0), torch.zeros(4, 2))
    _downgrade_to_legacy(tmp_path)

    DemonstrationStore.migrate(
        tmp_path, TensorSpec((3,), torch.float32),
        ActionSpec("continuous", (2,)), demo_name="demoA")

    b = _store(tmp_path)
    assert b.stats()["episodes"] == 2, "migration lost episodes"
    assert float(b.get_episode("episode_000001").observations[0, 0]) == 1.0
    assert float(b.get_episode("episode_000002").observations[0, 0]) == 2.0
    assert b.manifest["protocol_version"] == 2
    assert b.manifest["generation"] == 0
    assert b.manifest["next_episode_index"] == 3
    assert isinstance(b.manifest["store_id"], str) and b.manifest["store_id"]
    # the original manifest is preserved as a recoverable backup
    backup = tmp_path / "demoA" / "manifest.json.v1-backup"
    assert backup.exists()
    assert "protocol_version" not in json.loads(backup.read_text())
    # identity is stable across reopen and migrate is idempotent
    first_id = b.manifest["store_id"]
    DemonstrationStore.migrate(
        tmp_path, TensorSpec((3,), torch.float32),
        ActionSpec("continuous", (2,)), demo_name="demoA")
    c = _store(tmp_path)
    assert c.manifest["store_id"] == first_id


def test_migrate_refuses_invalid_store_without_writing(
        tmp_path: Path) -> None:
    """A legacy store with a missing referenced episode must fail WITHOUT any
    destructive cleanup or manifest rewrite."""
    s = _store(tmp_path)
    s.add_episode(torch.zeros(5, 3), torch.zeros(5, 2))
    _downgrade_to_legacy(tmp_path)
    (_episodes_dir(tmp_path) / "episode_000001.pt").unlink()

    with pytest.raises(demonstration.DemonstrationIntegrityError):
        DemonstrationStore.migrate(
            tmp_path, TensorSpec((3,), torch.float32),
            ActionSpec("continuous", (2,)), demo_name="demoA")
    m = json.loads((tmp_path / "demoA" / "manifest.json").read_text())
    assert "protocol_version" not in m, "failed migration rewrote manifest"
    assert not (tmp_path / "demoA" / "manifest.json.v1-backup").exists()


def test_interrupted_migration_preserves_original(
        tmp_path: Path, monkeypatch) -> None:
    s = _store(tmp_path)
    s.add_episode(torch.full((5, 3), 1.0), torch.zeros(5, 2))
    _downgrade_to_legacy(tmp_path)

    def boom(path, text):
        raise OSError("injected: migration write failed")

    monkeypatch.setattr(demonstration, "_atomic_write_text", boom)
    with pytest.raises(OSError, match="injected"):
        DemonstrationStore.migrate(
            tmp_path, TensorSpec((3,), torch.float32),
            ActionSpec("continuous", (2,)), demo_name="demoA")
    monkeypatch.undo()

    m = json.loads((tmp_path / "demoA" / "manifest.json").read_text())
    assert "protocol_version" not in m, "interrupted migration modified data"
    with pytest.raises(demonstration.LegacyMigrationRequiredError):
        _store(tmp_path)                       # still legacy, still refused
    # retry succeeds once the fault is gone
    DemonstrationStore.migrate(
        tmp_path, TensorSpec((3,), torch.float32),
        ActionSpec("continuous", (2,)), demo_name="demoA")
    b = _store(tmp_path)
    assert b.stats()["episodes"] == 1
    assert float(b.get_episode("episode_000001").observations[0, 0]) == 1.0


def test_overwrite_on_legacy_store_still_allowed(tmp_path: Path) -> None:
    """overwrite=True is an explicit destructive request, not adoption: it
    must keep working on a legacy store without requiring migration (R8)."""
    s = _store(tmp_path)
    s.add_episode(torch.full((5, 3), 1.0), torch.zeros(5, 2))
    _downgrade_to_legacy(tmp_path)

    b = _overwrite_store(tmp_path)
    assert b.manifest["generation"] == 1
    assert b.stats()["episodes"] == 0, "overwrite must start clean"
    assert b.manifest["protocol_version"] == 2


def test_bc_pusher_wandb_is_opt_in() -> None:
    """Spec §11: the example must not transmit metrics externally by default
    and must run without the optional wandb package. W&B only through an
    explicit ZERORL_USE_WANDB=1, with an actionable error if missing."""
    src = (Path(__file__).resolve().parents[1] / "examples"
           / "bc_pusher.py").read_text()
    assert "use_wandb=True" not in src, "W&B enabled unconditionally"
    assert "ZERORL_USE_WANDB" in src, "no explicit opt-in switch"
    assert "use_wandb=USE_WANDB" in src
    assert "import wandb" not in src, "unconditional wandb import"
    assert "find_spec" in src, "missing-package case not handled explicitly"


# --- Spec §13D: dataset generation consistency + snapshots -------------------

def test_dataset_construction_uses_consistent_generation(
        tmp_path: Path, monkeypatch) -> None:
    """If the store identity changes between two reads during dataset
    construction, the build must fail loudly instead of mixing tensors from
    two different store generations."""
    s = _store(tmp_path)
    id1 = s.add_episode(torch.zeros(4, 3), torch.zeros(4, 2))
    id2 = s.add_episode(torch.ones(4, 3), torch.ones(4, 2))
    real_get = s.get_episode
    calls = {"n": 0}

    def flaky(eid):
        calls["n"] += 1
        if calls["n"] == 2:
            # simulate a completed replacement landing on disk mid-build
            _edit_manifest(tmp_path, lambda m: m.update(store_id="a" * 32))
        return real_get(eid)

    monkeypatch.setattr(s, "get_episode", flaky)
    with pytest.raises(demonstration.StoreIdentityError):
        DemonstrationDataset(s, [id1, id2])


def test_materialized_dataset_keeps_its_tensor_snapshot(
        tmp_path: Path) -> None:
    """A dataset already materialized in memory keeps serving its own tensor
    snapshot after the store is destructively replaced (spec §7)."""
    s = _store(tmp_path)
    eid = s.add_episode(torch.full((4, 3), 5.0), torch.zeros(4, 2))
    ds = DemonstrationDataset(s, [eid])

    b = _overwrite_store(tmp_path)
    b.add_episode(torch.full((6, 3), 9.0), torch.zeros(6, 2))

    assert len(ds) == 4
    # ds[0]["states"] is one observation vector of shape (3,)
    assert float(ds[0]["states"][0]) == 5.0, \
        "materialized dataset lost its snapshot"
