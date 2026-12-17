import hashlib
import json
import os
import re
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
from zerorl.errors import CommitOutcomeUnknownError, DemonstrationIntegrityError, StoreIdentityError


STEP, TERMINATED, TRUNCATED = 0, 1, 2
_FORMAT_VERSION = 1
_LOCK_DIR = ".zerorl-locks"
_EPISODE_RE = re.compile(r"^episode_(\d+)\.pt$")
_INTERNAL_KEYS = {
    "episode_id", "file", "num_steps", "obs_dim", "obs_dtype",
    "action_dtype", "action_dim", "created_at", "idempotency_key", "content_hash"}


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


def _json_dump(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise TypeError(f"Value cannot be serialized as JSON: {exc}") from exc


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass  # Not supported by every platform/filesystem.
    finally:
        os.close(fd)


def _atomic_write(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    tmp = Path(name)
    try:
        with tmp.open("wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_text(path: Path, value: str) -> None:
    data = value.encode("utf-8")
    _atomic_write(path, lambda stream: stream.write(data))


class DemonstrationStore:
    """One manifest and one ``.pt`` file per complete episode.

    In-place overwrite is intentionally unsupported. Use a new ``demo_name``
    for a new dataset; this avoids a complex directory-swap transaction.
    """
    FORMAT_VERSION = _FORMAT_VERSION

    def __init__(
        self,
        root: str | Path,
        state_spec: TensorSpec,
        action_spec: ActionSpec,
        demo_name: str,
        device: torch.device | str = torch.device("cpu"),
        normalize: bool = False,
        overwrite: bool = False,
    ) -> None:
        self._validate_specs(state_spec, action_spec)
        if not isinstance(demo_name, str) or not demo_name.strip() or demo_name in {".", "..", _LOCK_DIR} or "/" in demo_name or "\\" in demo_name:
            raise ValueError("demo_name must be one non-empty, safe path component")
        if overwrite:
            raise ValueError("overwrite=True is unsupported; use a new demo_name")

        self.root = Path(root).expanduser().resolve()
        self.demo_name = demo_name
        self.demo_root = self.root / demo_name
        self.episodes_dir = self.demo_root / "episodes"
        self.manifest_path = self.demo_root / "manifest.json"
        self.state_spec, self.action_spec = state_spec, action_spec
        self.device = torch.device(device)  # Retained for API compatibility.

        self.root.mkdir(parents=True, exist_ok=True)
        lock_dir = self.root / _LOCK_DIR
        if lock_dir.is_symlink():
            raise ValueError(f"Lock directory cannot be a symlink: {lock_dir}")
        lock_dir.mkdir(exist_ok=True)
        key = hashlib.sha256(str(self.demo_root.resolve()).encode()).hexdigest()[:24]
        lock_path = lock_dir / f"{key}.lock"
        if lock_path.is_symlink():
            raise ValueError(f"Lock file cannot be a symlink: {lock_path}")
        # Windows filelock unlinks the lock file on release; Linux leaves it.
        # The store contract is that the lock pathname stays in .zerorl-locks.
        self._lock = FileLock(str(lock_path), preserve_lock_file=True)

        with self._lock:
            self._check_paths()
            self._open_or_create(bool(normalize))
            self._recover_files()

    @staticmethod
    def _validate_specs(state: TensorSpec, action: ActionSpec) -> None:
        if not isinstance(state, TensorSpec) or not isinstance(action, ActionSpec):
            raise TypeError("state_spec and action_spec must be TensorSpec/ActionSpec")
        if (not isinstance(state.shape, tuple) or not state.shape
                or any(not isinstance(d, int) or isinstance(d, bool) or d <= 0 for d in state.shape)):
            raise ValueError("state_spec.shape must be a tuple of positive dimensions")
        if not isinstance(state.dtype, torch.dtype):
            raise TypeError("state_spec.dtype must be a torch.dtype")
        if action.kind not in {"continuous", "discrete"} or not isinstance(action.shape, tuple):
            raise ValueError("Invalid action_spec")
        if any(not isinstance(d, int) or isinstance(d, bool) or d <= 0 for d in action.shape):
            raise ValueError("action_spec.shape dimensions must be positive integers")
        if action.kind == "continuous" and (not action.shape or action.n is not None):
            raise ValueError("Continuous actions require shape and cannot define n")
        if action.kind == "discrete" and action.n is not None and (
            not isinstance(action.n, int) or isinstance(action.n, bool) or action.n <= 0
        ):
            raise ValueError("Discrete action_spec.n must be a positive integer")

    def _now(self) -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())

    def _check_paths(self) -> None:
        for path in (self.demo_root, self.manifest_path, self.episodes_dir):
            if path.is_symlink():
                raise DemonstrationIntegrityError(f"Store path cannot be a symlink: {path}")

    def _new_manifest(self, normalize: bool) -> dict[str, Any]:
        return {
            "format_version": self.FORMAT_VERSION,
            "store_id": uuid.uuid4().hex,
            "created_at": self._now(),
            "episodes": [],
            "normalize": normalize,
            "next_episode_index": 1,
            "state_spec": {"shape": list(self.state_spec.shape),
                           "dtype": str(self.state_spec.dtype).removeprefix("torch.")},
            "action_spec": {"kind": self.action_spec.kind,
                            "shape": list(self.action_spec.shape), "n": self.action_spec.n},
        }

    def _open_or_create(self, normalize: bool) -> None:
        if not self.demo_root.exists():
            self.demo_root.mkdir()
            self.episodes_dir.mkdir()
            manifest = self._new_manifest(normalize)
            self._write_manifest(manifest)
            _fsync_dir(self.root)
        else:
            if not self.demo_root.is_dir() or not self.manifest_path.is_file():
                raise DemonstrationIntegrityError(
                    f"Existing store {self.demo_root} has no manifest; refusing to "
                    f"initialize over it (possible interrupted initialization; "
                    f"remove only if it holds no data)"
                )
            manifest = self._read_manifest()
            changed = False
            # Adopt older v1 manifests without rewriting episode files.
            if "store_id" not in manifest:
                manifest["store_id"], changed = uuid.uuid4().hex, True
            if "next_episode_index" not in manifest:
                manifest["next_episode_index"], changed = self._next_index(manifest), True
            # First opener declares the observation scale; it is adopted here
            # and enforced later by dataset creation, not at open time.
            if "normalize" not in manifest:
                manifest["normalize"], changed = normalize, True
            # Existing manifests did not record the full specs. Validate their
            # indexed shapes/dtypes before adopting the current caller's specs.
            expected_action_shape = () if self.action_spec.kind == "discrete" else self.action_spec.shape
            expected_action_dtype = "int64" if self.action_spec.kind == "discrete" else "float32"
            for entry in manifest["episodes"]:
                if tuple(entry["obs_dim"]) != self.state_spec.shape:
                    raise ValueError("Existing demonstrations do not match state_spec.shape")
                if "obs_dtype" in entry and entry["obs_dtype"] != str(self.state_spec.dtype).removeprefix("torch."):
                    raise ValueError("Existing demonstrations do not match state_spec.dtype")
                if tuple(entry["action_dim"]) != expected_action_shape or entry["action_dtype"] != expected_action_dtype:
                    raise ValueError("Existing demonstrations do not match action_spec")

            expected_state = {"shape": list(self.state_spec.shape),
                              "dtype": str(self.state_spec.dtype).removeprefix("torch.")}
            expected_action = {"kind": self.action_spec.kind,
                               "shape": list(self.action_spec.shape), "n": self.action_spec.n}
            for key, expected in (("state_spec", expected_state), ("action_spec", expected_action)):
                if key not in manifest:
                    manifest[key], changed = expected, True
                elif manifest[key] != expected:
                    raise ValueError(f"{key} mismatch: store={manifest[key]}, requested={expected}")
            if changed:
                self._write_manifest(manifest)
        self._store_id, self.manifest = manifest["store_id"], manifest

    @staticmethod
    def _next_index(manifest: dict[str, Any]) -> int:
        indices = [int(m.group(1)) for e in manifest["episodes"]
                   if (m := _EPISODE_RE.match(Path(e["file"]).name))]
        return max(indices, default=0) + 1

    def _read_manifest(self) -> dict[str, Any]:
        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DemonstrationIntegrityError(f"Cannot read manifest: {exc}") from exc
        self._validate_manifest(manifest)
        return manifest

    def _validate_manifest(self, manifest: Any) -> None:
        def bad(message: str) -> None:
            raise DemonstrationIntegrityError(f"Invalid manifest: {message}")

        version = manifest.get("format_version") if isinstance(manifest, dict) else None
        if (not isinstance(manifest, dict) or not isinstance(version, int)
                or isinstance(version, bool) or version != self.FORMAT_VERSION):
            bad("expected a format_version 1 JSON object")
        if not isinstance(manifest.get("episodes"), list):
            bad("episodes must be a list")
        if "normalize" in manifest and not isinstance(manifest["normalize"], bool):
            bad("normalize must be boolean")
        if "store_id" in manifest and (not isinstance(manifest["store_id"], str) or not manifest["store_id"]):
            bad("store_id must be a non-empty string")
        next_idx = manifest.get("next_episode_index")
        if next_idx is not None and (not isinstance(next_idx, int) or isinstance(next_idx, bool) or next_idx <= 0):
            bad("next_episode_index must be a positive integer")

        required = {"episode_id", "file", "num_steps", "obs_dim", "action_dtype", "action_dim", "created_at"}
        ids, files, keys, max_idx = set(), set(), set(), 0
        for i, entry in enumerate(manifest["episodes"]):
            if not isinstance(entry, dict) or required - entry.keys():
                bad(f"episodes[{i}] is invalid or missing required fields")
            eid, filename = entry["episode_id"], entry["file"]
            match = _EPISODE_RE.match(Path(filename).name) if isinstance(filename, str) else None
            if not isinstance(eid, str) or eid in ids or not match or filename != f"episodes/{eid}.pt":
                bad(f"episodes[{i}] has an invalid ID or filename")
            ids.add(eid)
            if filename in files:
                bad(f"duplicate episode filename {filename}")
            files.add(filename)
            max_idx = max(max_idx, int(match.group(1))) #type: ignore
            steps = entry["num_steps"]
            if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
                bad(f"episodes[{i}].num_steps must be positive")
            for field in ("obs_dim", "action_dim"):
                dims = entry[field]
                if not isinstance(dims, (list, tuple)) or any(
                    not isinstance(d, int) or isinstance(d, bool) or d < 0 for d in dims
                ):
                    bad(f"episodes[{i}].{field} is invalid")
            if not isinstance(entry["action_dtype"], str) or not isinstance(entry["created_at"], str):
                bad(f"episodes[{i}] has invalid dtype/timestamp metadata")
            if "obs_dtype" in entry and not isinstance(entry["obs_dtype"], str):
                bad(f"episodes[{i}].obs_dtype must be a string")
            key = entry.get("idempotency_key")
            if key is not None:
                if not isinstance(key, str) or not key.strip() or key in keys:
                    bad(f"episodes[{i}] has invalid/duplicate idempotency_key")
                keys.add(key)
        if next_idx is not None and next_idx <= max_idx:
            bad("next_episode_index must exceed stored episode indices")

    def _write_manifest(self, manifest: dict[str, Any]) -> None:
        self._validate_manifest(manifest)
        _atomic_write_text(self.manifest_path, _json_dump(manifest))

    def _sync_manifest(self) -> dict[str, Any]:
        self._check_paths()
        disk = self._read_manifest()
        if disk.get("store_id") != self._store_id:
            raise StoreIdentityError("Store was replaced while open; reopen DemonstrationStore")
        self.manifest = disk
        return disk

    @property
    def normalize(self) -> bool:
        with self._lock:
            return bool(self._sync_manifest().get("normalize", False))

    def _default_done(self, steps: int) -> Tensor:
        done = torch.zeros(steps, dtype=torch.uint8)
        done[-1] = TERMINATED
        return done

    def _validate_episode(self, observation: Tensor, actions: Tensor,
                          done_type: Tensor | None,
                          metadata: dict[str, Any] | None) -> tuple[Tensor, Tensor, Tensor, dict[str, Any]]:
        if not isinstance(observation, Tensor) or not isinstance(actions, Tensor):
            raise TypeError("observation and actions must be torch.Tensor instances")
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("metadata must be a dictionary")
        meta = dict(metadata or {})
        if any(not isinstance(k, str) for k in meta):
            raise TypeError("metadata keys must be strings")
        reserved = _INTERNAL_KEYS.intersection(meta)
        if reserved:
            raise ValueError(f"Metadata contains reserved keys: {sorted(reserved)}")
        _json_dump(meta)

        if observation.ndim < 2 or tuple(observation.shape[1:]) != self.state_spec.shape:
            raise ValueError(f"Expected observations (T, {self.state_spec.shape}), got {tuple(observation.shape)}")
        steps = observation.shape[0]
        if steps <= 0 or observation.dtype != self.state_spec.dtype:
            raise ValueError("Empty episode or observation dtype mismatch")
        if observation.is_floating_point() and not torch.isfinite(observation).all():
            raise ValueError("Observations contain NaN or infinity")
        if actions.ndim < 1 or actions.shape[0] != steps:
            raise ValueError("Observation/action length mismatch")

        if self.action_spec.kind == "discrete":
            int_types = {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}
            if actions.ndim != 1 or actions.dtype not in int_types:
                raise TypeError("Discrete actions must be an integer tensor shaped (T,)")
            if (actions < 0).any():
                raise ValueError("Discrete actions cannot be negative")
            act = actions.to(torch.int64)
            if self.action_spec.n is not None and (act >= self.action_spec.n).any():
                raise ValueError(f"Discrete actions must be smaller than n={self.action_spec.n}")
        else:
            if tuple(actions.shape[1:]) != self.action_spec.shape or not actions.is_floating_point():
                raise TypeError(f"Continuous actions must be floating tensors shaped (T, {self.action_spec.shape})")
            if not torch.isfinite(actions).all():
                raise ValueError("Actions contain NaN or infinity")
            act = actions.to(torch.float32)

        if done_type is None: done = self._default_done(steps)
        else:
            done = torch.as_tensor(done_type, device=self.device)
            int_types = {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}
            if tuple(done.shape) != (steps,) or done.dtype not in int_types:
                raise TypeError(f"done_type must be an integer tensor shaped ({steps},)")
            if not bool(((done == STEP) | (done == TERMINATED) | (done == TRUNCATED)).all()):
                raise ValueError("done_type contains values outside STEP/TERMINATED/TRUNCATED")
        done = done.to(torch.uint8).detach().cpu().contiguous()
        if steps > 1 and not bool((done[:-1] == STEP).all()):
            raise ValueError("Only the final transition may end an episode")
        if int(done[-1]) not in {TERMINATED, TRUNCATED}:
            raise ValueError("Final transition must be TERMINATED or TRUNCATED")
        return (observation.detach().cpu().contiguous().clone(),
                act.detach().cpu().contiguous().clone(), done.clone(), meta)

    @staticmethod
    def _metadata(entry: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in entry.items() if k not in _INTERNAL_KEYS}

    def _check_blob(self, blob: Any, entry: dict[str, Any], path: Path) -> None:
        def bad(reason: str) -> None:
            raise DemonstrationIntegrityError(f"{entry['episode_id']} at {path}: {reason}")
        if not isinstance(blob, dict) or any(not isinstance(blob.get(k), Tensor)
                                             for k in ("observations", "actions", "done_type")):
            bad("expected observations/actions/done_type tensors")
        obs, act, done = blob["observations"], blob["actions"], blob["done_type"]
        t = entry["num_steps"]
        if tuple(obs.shape) != (t, *tuple(entry["obs_dim"])) or tuple(obs.shape[1:]) != self.state_spec.shape:
            bad("observation shape mismatch")
        if obs.dtype != self.state_spec.dtype:
            bad("observation dtype mismatch")
        if "obs_dtype" in entry and str(obs.dtype).removeprefix("torch.") != entry["obs_dtype"]:
            bad("manifest observation dtype mismatch")
        expected_action_shape = () if self.action_spec.kind == "discrete" else self.action_spec.shape
        if tuple(act.shape) != (t, *tuple(entry["action_dim"])) or tuple(act.shape[1:]) != expected_action_shape:
            bad("action shape mismatch")
        if str(act.dtype).removeprefix("torch.") != entry["action_dtype"]:
            bad("action dtype mismatch")
        if self.action_spec.kind == "discrete":
            if act.dtype != torch.int64 or (act < 0).any() or (self.action_spec.n is not None and (act >= self.action_spec.n).any()):
                bad("discrete action values are invalid")
        elif act.dtype != torch.float32 or not torch.isfinite(act).all():
            bad("continuous actions must be finite float32 values")
        if tuple(done.shape) != (t,) or done.dtype != torch.uint8:
            bad("done_type shape/dtype mismatch")
        if not bool(((done == STEP) | (done == TERMINATED) | (done == TRUNCATED)).all()):
            bad("done_type contains invalid values")
        if (t > 1 and not bool((done[:-1] == STEP).all())) or int(done[-1]) not in {TERMINATED, TRUNCATED}:
            bad("done_type does not describe one complete episode")

    def _load_entry(self, entry: dict[str, Any]) -> Episode:
        path = self.episodes_dir / Path(entry["file"]).name
        if path.is_symlink() or not path.is_file():
            raise DemonstrationIntegrityError(f"Missing/unsafe episode file: {path}")
        try:
            blob = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise DemonstrationIntegrityError(f"Cannot load {path}: {exc}") from exc
        self._check_blob(blob, entry, path)
        return Episode(entry["episode_id"], blob["observations"], blob["actions"],
                       blob["done_type"], self._metadata(entry))

    def _recover_files(self) -> None:
        """Check manifest references; leave unreferenced files untouched."""
        self._check_paths()
        if not self.episodes_dir.exists():
            if self.manifest["episodes"]:
                raise DemonstrationIntegrityError("Episodes directory is missing")
            self.episodes_dir.mkdir()
        for entry in self.manifest["episodes"]:
            path = self.episodes_dir / Path(entry["file"]).name
            if path.is_symlink() or not path.is_file():
                raise DemonstrationIntegrityError(f"Manifest references missing file: {path}")

    def _save_episode(self, path: Path, blob: dict[str, Tensor]) -> None:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Episode file already exists: {path}")
        _atomic_write(path, lambda stream: torch.save(blob, stream))

    def _resolve_append_error(self, eid: str, path: Path, error: BaseException) -> bool:
        try:
            disk = self._read_manifest()
        except Exception as exc:
            raise CommitOutcomeUnknownError(
                f"Cannot determine whether {eid} committed ({exc}); preserved file: {path}"
            ) from error
        if any(e["episode_id"] == eid for e in disk["episodes"]):
            if not path.is_file():
                raise CommitOutcomeUnknownError(f"Manifest references {eid}, but {path} is missing") from error
            self.manifest = disk
            return True
        return False

    def add_episode(self, observation: Tensor, actions: Tensor,
                    done_type: Tensor | None = None,
                    metadata: dict[str, Any] | None = None, *,
                    idempotency_key: str | None = None) -> str:
        if idempotency_key is not None and (not isinstance(idempotency_key, str) or not idempotency_key.strip()):
            raise ValueError("idempotency_key must be a non-empty string")

        with self._lock:
            disk = self._sync_manifest()
            obs, act, done, meta = self._validate_episode(observation, actions, done_type, metadata)
            if idempotency_key is not None:
                for entry in disk["episodes"]:
                    if entry.get("idempotency_key") == idempotency_key:
                        old = self._load_entry(entry)
                        same = (torch.equal(old.observations, obs) and torch.equal(old.actions, act)
                                and torch.equal(old.done_type, done) and old.metadata == meta)
                        if not same:
                            raise ValueError("idempotency_key was reused with different content")
                        return entry["episode_id"]

            index = int(disk.get("next_episode_index", self._next_index(disk)))
            while True:
                eid = f"episode_{index:06d}"
                path = self.episodes_dir / f"{eid}.pt"
                if not path.exists() and not path.is_symlink():
                    break
                index += 1  # A prior interrupted append may have left this file.

            entry = {
                "episode_id": eid, "file": f"episodes/{eid}.pt",
                "num_steps": int(obs.shape[0]), "obs_dim": tuple(obs.shape[1:]),
                "obs_dtype": str(obs.dtype).removeprefix("torch."),
                "action_dtype": str(act.dtype).removeprefix("torch."),
                "action_dim": tuple(act.shape[1:]), **meta, "created_at": self._now(),
            }
            if idempotency_key is not None:
                entry["idempotency_key"] = idempotency_key
            candidate = dict(disk)
            candidate["episodes"] = [*disk["episodes"], entry]
            candidate["next_episode_index"] = index + 1
            serialized = _json_dump(candidate)  # Check metadata serialization before file writes.
            self._save_episode(path, {"observations": obs, "actions": act, "done_type": done})
            try:
                _atomic_write_text(self.manifest_path, serialized)
            except BaseException as exc:
                if self._resolve_append_error(eid, path, exc):
                    if isinstance(exc, (KeyboardInterrupt, SystemExit, GeneratorExit)):
                        raise
                    return eid
                raise  # Keep the unreferenced file for inspection; never delete it blindly.
            self.manifest = candidate
            return eid

    def list_episodes(self, source: str | None = None,
                      dagger_round: int | None = None) -> list[str]:
        with self._lock:
            entries = self._sync_manifest()["episodes"]
            return [e["episode_id"] for e in entries
                    if (source is None or e.get("source") == source)
                    and (dagger_round is None or e.get("dagger_round") == dagger_round)]

    def get_episode(self, episode_id: str) -> Episode:
        with self._lock:
            for entry in self._sync_manifest()["episodes"]:
                if entry["episode_id"] == episode_id: return self._load_entry(entry)
        raise KeyError(f"{episode_id!r} is not in {self.demo_root}")

    def stats(self) -> dict[str, Any]:
        with self._lock:
            episodes = self._sync_manifest()["episodes"]
            return {"episodes": len(episodes),
                    "steps": sum(e["num_steps"] for e in episodes),
                    "sources": sorted({e.get("source", "?") for e in episodes}, key=str)}

    def split_episode_ids(self, val_frac: float = 0.1,
                          seed: int = 0) -> tuple[list[str], list[str]]:
        if not 0 <= val_frac < 1: raise ValueError("val_frac must be in [0, 1)")
        ids = sorted(self.list_episodes())
        if len(ids) < 2 or val_frac == 0: return ids, []
        order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed)).tolist()
        n_val = min(len(ids) - 1, max(1, round(val_frac * len(ids))))
        return sorted(ids[i] for i in order[n_val:]), sorted(ids[i] for i in order[:n_val])

    def compute_obs_stats(self, episode_ids: list[str]) -> dict[str, Tensor]:
        if not episode_ids:
            raise ValueError("At least one episode ID is required")
        obs = torch.cat([self.get_episode(e).observations for e in episode_ids]).float()
        return {"obs_mean": obs.mean(dim=0), "obs_std": obs.std(dim=0, correction=0)}


class DemonstrationDataset(Dataset):
    """Flatten selected episodes into transitions for ordinary BC."""

    def __init__(self, store: DemonstrationStore, episode_ids: list[str], *,
                 normalize: bool = False) -> None:
        if not episode_ids:
            raise ValueError("DemonstrationDataset: no episodes selected")
        if store.normalize != bool(normalize):
            raise ValueError(f"Normalization mismatch: store={store.normalize}, requested={bool(normalize)}")
        episodes = [store.get_episode(eid) for eid in episode_ids]
        self.obs = torch.cat([ep.observations for ep in episodes], dim=0)
        self.act = torch.cat([ep.actions for ep in episodes], dim=0)

    def __len__(self) -> int:
        return self.obs.shape[0]

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return {"states": self.obs[index], "actions": self.act[index]}
