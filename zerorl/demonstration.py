import json
import os
import shutil
import tempfile
import time
import uuid

import torch
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from filelock import FileLock
from torch import Tensor
from torch.utils.data import Dataset


# done_type encoding, shared with both collectors in zerorl.functions.
STEP, TERMINATED, TRUNCATED = 0, 1, 2

_INTERNAL_KEYS = {"episode_id", "file", "num_steps", "obs_dim",
                  "action_dtype", "action_dim", "created_at"}

# Every file this module writes appears under a unique name ending in _TMP_SUFFIX
# and is renamed into place only once it is complete and fsynced. Anything still
# carrying the suffix at start-up is by definition incomplete.
_TMP_SUFFIX = ".tmp"


class DemonstrationIntegrityError(RuntimeError):
    """The manifest and the files on disk disagree.

    The manifest is authoritative: an episode it references must exist on disk,
    and a file it does not reference is never promoted into an episode.
    """


class StoreIdentityError(RuntimeError):
    """This handle was opened on a store that has since been replaced."""


def _dump(obj: Any) -> str:
    """Serialise to JSON, preserving the historical error wording."""
    try:
        return json.dumps(obj)
    except TypeError as e:
        raise TypeError(f"Metadata can't serialized {e}") from e


def _atomic_write_text(path: Path, text: str) -> None:
    """Publish ``text`` at ``path`` via a unique temp file, fsync, rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.",
                               suffix=_TMP_SUFFIX)
    os.close(fd)
    tmp_path = Path(tmp)
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


@dataclass
class Episode:
    episode_id: str
    observations: Tensor
    actions: Tensor
    done_type: Tensor
    metadata: dict[str, Any]

@dataclass(frozen=True)
class ActionSpec:
    kind: Literal["continuous", "discrete"]
    shape: tuple[int, ...]
    n: int | None = None

@dataclass(frozen=True)
class TensorSpec:
    shape: tuple[int, ...]
    dtype: torch.dtype

class DemonstrationStore:
    FORMAT_VERSION = 1

    def __init__(self, root: str | Path,
                 state_spec: TensorSpec,
                 action_spec: ActionSpec,
                 demo_name: str,
                 device = torch.device("cpu"),
                 normalize: bool = False,
                 overwrite: bool = False) -> None:
        """``normalize`` declares whether ``observations`` are already
        normalized (what the agent acted on) or raw env output. It is recorded
        in the manifest so DemonstrationDataset can refuse a scale mismatch.

        ``overwrite=True`` replaces any existing store with a fresh one using a
        two-phase swap; the previous store stays recoverable until the swap has
        fully succeeded.
        """
        self.root = Path(root)
        self.demo_name = demo_name
        self.demo_root = self.root / demo_name
        self.state_spec = state_spec
        self.action_spec = action_spec
        self.episodes_dir = self.demo_root / "episodes"
        self.manifest_path = self.demo_root / "manifest.json"
        self.device = device

        # The lock lives on the PARENT of the directory an overwrite swaps out,
        # so it survives the replacement and still excludes other processes
        # from both halves of the swap.
        self.root.mkdir(parents=True, exist_ok=True)
        key = demo_name.replace("/", "_").replace("\\", "_")
        self._lock = FileLock(str(self.root / f".{key}.lock"))

        with self._lock:
            self._recover_replacement()
            if overwrite and self.demo_root.exists():
                self._replace_store(normalize)
            else:
                self._open_or_create(normalize)

    # -- helpers ------------------------------------------------------------

    def _now(self): return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())

    def _read_manifest(self) -> dict:
        try:
            text = self.manifest_path.read_text()
        except FileNotFoundError:
            raise DemonstrationIntegrityError(
                f"manifest {self.manifest_path} is gone; the store was deleted "
                "or replaced while this handle was open") from None
        return json.loads(text)

    def _validate_identity(self, disk: dict) -> None:
        sid, gen = disk.get("store_id"), disk.get("generation")
        if sid != self._store_id or gen != self._generation:
            raise StoreIdentityError(
                f"store {self.demo_root} was replaced while this handle was "
                f"open (handle store_id={self._store_id} "
                f"generation={self._generation}, disk store_id={sid} "
                f"generation={gen}); reopen it to continue")

    def _sync_manifest(self) -> dict:
        """Refresh the in-memory manifest under the lock, refusing a store that
        has been replaced underneath this handle.

        A peer's ordinary append leaves store_id/generation untouched, so it
        only refreshes the view here; it never invalidates this handle.
        """
        disk = self._read_manifest()
        self._validate_identity(disk)
        self.manifest = disk
        return disk

    @property
    def normalize(self) -> bool:
        """The store's declared normalization, read under the lock."""
        with self._lock:
            return bool(self._sync_manifest().get("normalize", False))

    def _recover_replacement(self) -> None:
        """Finish or discard an overwrite interrupted mid-swap (lock held).

        ``demo_root`` is only ever replaced together with its episodes
        directory, so its presence tells us which half of the swap completed:
        absent means the old store was moved aside but never superseded, and
        must be put back.
        """
        def siblings(tag: str) -> list[Path]:
            prefix = f".{self.demo_name}.{tag}-"
            return sorted((p for p in self.root.iterdir()
                           if p.name.startswith(prefix)),
                          key=lambda p: p.stat().st_mtime, reverse=True)

        backups, pending = siblings("bak"), siblings("new")
        if not self.demo_root.exists() and backups:
            os.replace(backups.pop(0), self.demo_root)
        for stale in backups + pending:
            if stale.is_dir():
                shutil.rmtree(stale)
            else:
                stale.unlink()

    def _replace_store(self, normalize: bool) -> None:
        """Two-phase overwrite: build a complete successor beside the live
        store, then swap. The old store stays intact (and recoverable) until
        the swap has fully succeeded."""
        previous = (json.loads(self.manifest_path.read_text())
                    if self.manifest_path.exists() else {})
        fresh = {"format_version": self.FORMAT_VERSION,
                 "created_at": self._now(), "episodes": [],
                 "normalize": bool(normalize),
                 "store_id": uuid.uuid4().hex,
                 "generation": int(previous.get("generation", 0)) + 1}

        nonce = uuid.uuid4().hex[:8]
        staging = self.root / f".{self.demo_name}.new-{nonce}"
        try:
            (staging / "episodes").mkdir(parents=True, exist_ok=False)
            _atomic_write_text(staging / "manifest.json", _dump(fresh))
        except BaseException:
            if staging.exists():
                shutil.rmtree(staging)
            raise

        backup = self.root / f".{self.demo_name}.bak-{nonce}"
        os.replace(self.demo_root, backup)
        try:
            os.replace(staging, self.demo_root)
        except BaseException:
            os.replace(backup, self.demo_root)      # roll back to the old store
            if staging.exists():
                shutil.rmtree(staging)
            raise
        shutil.rmtree(backup)                       # swap committed
        self.manifest = fresh
        self._store_id = fresh["store_id"]
        self._generation = fresh["generation"]
        self._recover_files()

    def _open_or_create(self, normalize: bool) -> None:
        if self.manifest_path.exists():
            manifest = self._read_manifest()
            migrated = False
            if "store_id" not in manifest:          # format-version-1 manifest
                manifest["store_id"] = uuid.uuid4().hex
                migrated = True
            if "generation" not in manifest:
                manifest["generation"] = 0
                migrated = True
            # legacy manifests (pre-normalize) carry no key; keep the recorded
            # value rather than the argument so re-opening never rewrites it.
            manifest.setdefault("normalize", normalize)
            self._store_id = manifest["store_id"]
            self._generation = manifest["generation"]
            if migrated:
                _atomic_write_text(self.manifest_path, _dump(manifest))
        else:
            manifest = {"format_version": self.FORMAT_VERSION,
                        "created_at": self._now(), "episodes": [],
                        "normalize": bool(normalize),
                        "store_id": uuid.uuid4().hex, "generation": 0}
            _atomic_write_text(self.manifest_path, _dump(manifest))
            self._store_id = manifest["store_id"]
            self._generation = manifest["generation"]
        self.manifest = manifest
        self._recover_files()

    def _recover_files(self) -> None:
        """Reconcile the episodes directory with the manifest (lock held).

        The manifest is authoritative: files it does not reference are leftovers
        from an interrupted append and are deleted (never promoted), while a
        file it does reference but that is absent is corruption and raises.
        """
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        referenced = {Path(e["file"]).name for e in self.manifest["episodes"]}
        missing = sorted(n for n in referenced
                         if not (self.episodes_dir / n).is_file())
        if missing:
            raise DemonstrationIntegrityError(
                f"manifest in {self.demo_root} references {len(missing)} "
                f"missing episode file(s) of {len(referenced)}; first: "
                f"{missing[0]!r}")
        for entry in sorted(self.episodes_dir.iterdir()):
            if entry.name in referenced:
                continue
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()                      # orphan or temp episode
        for entry in sorted(self.demo_root.iterdir()):
            if entry.is_file() and entry.name.endswith(_TMP_SUFFIX):
                entry.unlink()                      # half-written manifest

    def _save_episode(self, path: Path, blob: dict[str, Tensor]) -> None:
        fd, tmp = tempfile.mkstemp(dir=self.episodes_dir,
                                   prefix=f".{path.name}.",
                                   suffix=_TMP_SUFFIX)
        os.close(fd)
        tmp_path = Path(tmp)
        try:
            with open(tmp_path, "wb") as fh:
                torch.save(blob, fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    # -- public API ---------------------------------------------------------

    def _default_done(self, t: int) -> Tensor:
        """Placeholder ending for an episode with no caller-supplied ``done_type``.

        The final step is marked TERMINATED (1). A caller that knows the
        episode was cut by a step limit MUST pass ``done_type`` explicitly
        with TRUNCATED (2) — this default cannot tell the two apart.
        """
        dt = torch.full((t,), STEP, dtype=torch.uint8)
        dt[-1] = TERMINATED
        return dt

    def _validate_episode(self, observation: Tensor, actions: Tensor,
                          done_type: Tensor | None,
                          metadata: dict[str, Any] | None
                          ) -> tuple[Tensor, Tensor, Tensor, dict[str, Any]]:
        reserved = _INTERNAL_KEYS.intersection(metadata or {})
        obs = observation
        act = actions
        t = obs.shape[0]

        if reserved:
            raise ValueError(f"Metadata contains reserved keys: {sorted(reserved)}")
        if t <= 0:
            raise ValueError("An episode must contain at least one step")
        if obs.ndim < 2 or tuple(obs.shape[1:]) != self.state_spec.shape:
            raise ValueError(f"Expected observations with shape (T, self.state_spec.shape), "
                             f"got {tuple(obs.shape)}")
        if act.shape[0] != t:
            raise ValueError(f"Observation/action length mismatch: {t} != {act.shape[0]}")
        if self.action_spec.kind == "discrete":
            if act.ndim != 1:
                raise TypeError(f"discrete: expected (T,), got {tuple(act.shape)}")
            if act.dtype.is_floating_point:
                raise TypeError(f"actions type is {act.dtype}")
            act = act.to(torch.int64).clone()
            if self.action_spec.n is not None and act.max().item() >= self.action_spec.n:
                raise ValueError(f"action >= n={self.action_spec.n}")
        else:
            if act.ndim != 2 or tuple(act.shape[1:]) != self.action_spec.shape:
                raise TypeError(f"continuous: expected (T, {self.action_spec.shape})")
            act = act.to(torch.float32).clone()

        dt = (torch.as_tensor(done_type, dtype=torch.uint8, device = self.device) if done_type is not None else self._default_done(t))
        if dt.shape != (t, ):
            raise ValueError(f"Expected done_type shape ({t},), got {tuple(dt.shape)}")
        return obs, act, dt, dict(metadata or {})

    def add_episode(self, observation: Tensor,
                    actions: Tensor, done_type: Tensor|None = None,
                    metadata: dict[str, Any]|None = None) -> str:
        with self._lock:
            # 2-3. latest manifest from disk, validated against this handle.
            disk = self._sync_manifest()
            # 4. drop anything an interrupted earlier append left behind.
            self._recover_files()
            # 5. validate tensors and metadata (no shared state touched yet).
            obs, act, dt, meta = self._validate_episode(observation, actions,
                                                        done_type, metadata)
            # 6. candidate manifest built without mutating live memory.
            idx = len(disk["episodes"]) + 1
            entry = {"episode_id": f"episode_{idx:06d}",
                    "file": f"episodes/episode_{idx:06d}.pt",
                    "num_steps": obs.shape[0],
                    "obs_dim": tuple(obs.shape[1:]),
                    "action_dtype": str(act.dtype).removeprefix("torch."),
                     "action_dim": tuple(act.shape[1:]),
                     **meta,
                     "created_at": self._now()}
            candidate = dict(disk)
            candidate["episodes"] = [*disk["episodes"], entry]
            # 7. prove it serialises before a single episode byte hits disk.
            payload = _dump(candidate)
            # 8. publish the episode atomically.
            path = self.episodes_dir / Path(entry["file"]).name
            self._save_episode(path, {"observations": obs, "actions": act,
                                      "done_type": dt})
            # 9. publish the manifest atomically, undoing step 8 on failure.
            try:
                _atomic_write_text(self.manifest_path, payload)
            except BaseException:
                path.unlink(missing_ok=True)
                raise
            # 10. only now does live memory see the new episode.
            self.manifest = candidate
            return entry["episode_id"]

    def list_episodes(self, source: str | None = None,
                      dagger_round: int | None = None) -> list[str]:
        with self._lock:
            disk = self._sync_manifest()
        out = []
        for e in disk["episodes"]:
            if source is not None and e.get("source") != source: continue
            if dagger_round is not None and e.get("dagger_round") != dagger_round: continue
            out.append(e["episode_id"])
        return out

    def get_episode(self, episode_id: str) -> Episode:
        with self._lock:
            disk = self._sync_manifest()
            for e in disk["episodes"]:
                if e["episode_id"] == episode_id:
                    path = self.episodes_dir / Path(e["file"]).name
                    if not path.is_file():
                        raise DemonstrationIntegrityError(
                            f"manifest references {e['episode_id']} at "
                            f"{path} but the file is missing")
                    # the lock is held until the tensors are fully loaded, so a
                    # concurrent overwrite cannot swap them out mid-read.
                    blob = torch.load(path, map_location="cpu", weights_only=True)
                    return Episode(
                            episode_id = episode_id,
                            observations = blob["observations"],
                            actions = blob["actions"],
                            done_type = blob["done_type"],
                            metadata = {k: v for k, v in e.items()
                                        if k not in _INTERNAL_KEYS})
        raise KeyError(f"{episode_id} not in {self.root}"
                       f"{len(disk['episodes'])} episodes")

    def stats(self) -> dict[str, Any]:
        with self._lock:
            disk = self._sync_manifest()
        eps = disk["episodes"]
        return {"episodes": len(eps),
                "steps": sum(e["num_steps"] for e in eps),
                "sources": sorted({e.get("source", "?") for e in eps})}

    def split_episode_ids(self, val_frac: float = 0.1, seed: int = 0) -> tuple[list[str], list[str]]:
        ids = sorted(self.list_episodes())
        if len(ids) < 2: return ids, []
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(len(ids), generator=g).tolist()
        n_val = max(1, int(round(val_frac * len(ids))))
        val = sorted(ids[i] for i in perm[:n_val])
        train = sorted(ids[i] for i in perm[n_val:])
        return train, val

    def compute_obs_stats(self, episode_ids: list[str]) -> dict[str, Tensor]:
        obs = torch.cat([self.get_episode(e).observations for e in  episode_ids])
        return {"obs_mean": obs.mean(dim=0),
                "obs_std": obs.std(dim=0, correction=0)}


class DemonstrationDataset(Dataset):
    def __init__(self, store: DemonstrationStore, episode_ids: list[str],
                 *, normalize: bool = False):
        """``normalize`` must describe how the AGENT will consume these states.

        A mismatch is a silent-wrong-answer bug: BC would fit to a different
        input scale than the one the expert acted on and still report a
        plausible loss, so we fail loudly instead
        """
        if not episode_ids: raise ValueError("DemonstrationDataset: no episodes selected")
        stored = store.normalize
        if stored != normalize:
            raise ValueError(
                f"normalization mismatch: demonstrations in {store.root} were "
                f"collected with normalize={stored}, but this dataset is being "
                f"built with normalize={normalize}. BC must train on exactly "
                "the inputs the agent sees at rollout time.")
        obs, act = [], []
        for eid in episode_ids:
            ep = store.get_episode(eid)
            obs.append(ep.observations)
            act.append(ep.actions)
        self.obs = torch.cat(obs, dim = 0)
        self.act = torch.cat(act, dim = 0)

    def __len__(self): return len(self.obs)

    def __getitem__(self, index: int) -> dict:
        # Keys are bc_loss()'s contract: data["states"], data["actions"].
        return {"states": self.obs[index], "actions": self.act[index]}
