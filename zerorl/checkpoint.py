import os, random, tempfile
import numpy as np
import torch
from typing import Any, cast, Callable
from zerorl.processing import NormMeanStd
from zerorl.helpers.agent import BaseAgent
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR
from zerorl.errors import CheckpointError


FORMAT_VERSION = 2
LegacyRngState = tuple[str, np.ndarray, int, int, float]

def save_train_checkpoint(path: str, *, agent: BaseAgent, optimizer: Optimizer,
                          scheduler: LambdaLR, step: int, normalizer: NormMeanStd | None = None,
                          rollout_state: dict, seed_base: Any | list[int], logger: Callable, extra: dict | None = None):
    def capture_rng() -> dict:
        np_s = cast(LegacyRngState, np.random.get_state())
        state = {"torch": torch.get_rng_state(),
                 "python": random.getstate(),
                 "numpy": {
                     "bit_generator": np_s[0],
                     "keys": [int(k) for k in np_s[1]],
                     "pos": int(np_s[2]),
                     "has_gauss": int(np_s[3]),
                     "cached_gaussian": float(np_s[4])}}
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()
        return state

    def _atomic_save(bundle: dict, path: str):
        directory = os.path.dirname(path) or "."
        os.makedirs(directory, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
        os.close(fd)
        try:
            torch.save(bundle, tmp)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp): os.remove(tmp)

    bundle = {"format_version": FORMAT_VERSION,
              "model_class": type(agent).__name__,
              "agent_state_dict": agent.state_dict(),
              "normalizer_state_dict": normalizer.state_dict() if normalizer else None,
              "optimizer_state_dict": optimizer.state_dict(),
              "scheduler_state_dict": scheduler.state_dict(),
              "step": step,
              "rollout_state": rollout_state,
              "rng": capture_rng(),
              "seed_base": seed_base,
              "logger":{
                    "wandb_run_id": logger.wandb_run_id,
                    "tb_logdir": logger.tb_logdir},
              "extra": extra or {}}

    _atomic_save(bundle, path)


def load_train_checkpoint(path: str, *, agent: BaseAgent, optimizer: Optimizer,
                          scheduler: LambdaLR, normalizer: NormMeanStd | None = None,
                          map_location="cpu"):
    def restore_rng(state: dict):
        torch.set_rng_state(state["torch"].cpu())
        random.setstate(state["python"])
        n = state["numpy"]
        np.random.set_state((n["bit_generator"], n["keys"], n["pos"],
                             n["has_gauss"], n["cached_gaussian"]))
        if "cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])

    bundle = torch.load(path, map_location=map_location, weights_only=True)
    if bundle.get("format_version") != FORMAT_VERSION:
        raise CheckpointError(f"checkpoint format_version={bundle.get('format_version')}, "
                              f"expected {FORMAT_VERSION}; incompatible checkpoint")
    if bundle.get("model_class") != type(agent).__name__:
        raise CheckpointError(f"checkpoint trained with {bundle.get('model_class')}, "
                              f"got {type(agent).__name__}")
    agent.load_state_dict(bundle["agent_state_dict"])
    if normalizer is not None and bundle.get("normalizer_state_dict") is not None:
        normalizer.load_state_dict(bundle["normalizer_state_dict"])
    optimizer.load_state_dict(bundle["optimizer_state_dict"])
    if scheduler is not None and bundle.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(bundle["scheduler_state_dict"])
    if bundle.get("rng"):
        restore_rng(bundle["rng"])
    return bundle
