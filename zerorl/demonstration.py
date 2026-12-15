import shutil
import json
import os
import time
import torch
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from torch.utils.data import Dataset
from torch import Tensor


# done_type encoding, shared with both collectors in zerorl.functions.
STEP, TERMINATED, TRUNCATED = 0, 1, 2

_INTERNAL_KEYS = {"episode_id", "file", "num_steps", "obs_dim",
                  "action_dtype", "action_dim", "created_at"}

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
        in the manifest so DemonstrationDataset can refuse a scale mismatch."""
        self.root = Path(root)
        self.demo_root = self.root / demo_name
        self.state_spec = state_spec
        self.action_spec = action_spec
        self.episodes_dir = self.demo_root / "episodes"
        self.manifest_path = self.demo_root / "manifest.json"
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        if overwrite: shutil.rmtree(self.demo_root, ignore_errors=True)
        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text())
            # legacy manifests (pre-normalize) carry no key; keep the recorded
            # value rather than the argument so re-opening never rewrites it.
            self.manifest.setdefault("normalize", normalize)
        else:
            self.manifest = {"format_version": self.FORMAT_VERSION,
                             "created_at": self._now(), "episodes": [],
                             "normalize": bool(normalize)}
            self._write_manifest()
        self.device = device


    def _now(self): return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())

    def _default_done(self, t: int) -> Tensor:
        """Placeholder ending for an episode with no caller-supplied ``done_type``.

        The final step is marked TERMINATED (1). A caller that knows the
        episode was cut by a step limit MUST pass ``done_type`` explicitly
        with TRUNCATED (2) — this default cannot tell the two apart.
        """
        dt = torch.full((t,), STEP, dtype=torch.uint8)
        dt[-1] = TERMINATED
        return dt

    def add_episode(self, observation: Tensor,
                    actions: Tensor, done_type: Tensor|None = None,
                    metadata: dict[str, Any]|None = None) -> str:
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

        idx = len(self.manifest["episodes"]) + 1
        entry = {"episode_id": f"episode_{idx:06d}",
                "file": f"episodes/episode_{idx:06d}.pt",
                "num_steps": t,
                "obs_dim": tuple(obs.shape[1:]),
                "action_dtype": str(act.dtype).removeprefix("torch."),
                 "action_dim": tuple(act.shape[1:]),
                **(metadata or {}),
                "created_at": self._now()}
        path = self.episodes_dir / Path(entry["file"]).name
        if path.exists():
            raise FileExistsError(f"{path.name} is already create")
        tmp = path.with_suffix(".tmp.pt")
        torch.save({"observations": obs, "actions": act, "done_type": dt}, tmp)
        os.replace(tmp, path)
        self.manifest["episodes"].append(entry)
        self._write_manifest()
        return entry["episode_id"]

    def _write_manifest(self):
        tmp = self.manifest_path.with_suffix(".json.tmp")
        try:
            tmp.write_text(json.dumps(self.manifest))
        except TypeError as e:
            raise TypeError(f"Metadata can't serialized {e}") from e
        os.replace(tmp, self.manifest_path)

    def list_episodes(self, source: str | None = None,
                      dagger_round: int | None = None) -> list[str]:
        out = []
        for e in self.manifest["episodes"]:
            if source is not None and e.get("source") != source: continue
            if dagger_round is not None and e.get("dagger_round") != dagger_round: continue
            out.append(e["episode_id"])
        return out

    def get_episode(self, episode_id: str) -> Episode:
        for e in self.manifest["episodes"]:
            if e["episode_id"] == episode_id:
                blob = torch.load(self.episodes_dir / Path(e["file"]).name,
                                     map_location="cpu", weights_only=True)
                return Episode(
                        episode_id = episode_id,
                        observations = blob["observations"],
                        actions = blob["actions"],
                        done_type = blob["done_type"],
                        metadata = {k: v for k, v in e.items()
                                    if k not in _INTERNAL_KEYS})
        raise KeyError(f"{episode_id} not in {self.root}"
                       f"{len(self.manifest['episodes'])} episodes")

    def stats(self) -> dict[str, Any]:
        eps = self.manifest["episodes"]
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
        stored = bool(store.manifest.get("normalize", False))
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
