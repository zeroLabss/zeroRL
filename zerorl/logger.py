"""Logging, profiling, and metrics utilities for RL training."""

import os
import warnings
import time
import torch
from typing import Callable
from functools import wraps
from dataclasses import dataclass
from torch import Tensor
from zerorl.config import AlgoConfig, TrainConfig

try:
    import wandb
except ImportError:
    wandb = None #type: ignore

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None #type: ignore


def create_logger(config: TrainConfig, algo_config: AlgoConfig, *,
                  use_wandb:bool = False, use_tb:bool = False,
                  wandb_run_id: str | None = None, tb_logdir: str | None = None,
                  start_step:int = 0) -> Callable:
    """Create a logging closure for wandb/tensorboard."""
    wandb_floor = -1
    if use_wandb:
        if wandb is None:
            raise ImportError("`Wandb` is not installed. Install it with: pip install wandb")
        wandb_run = wandb.init(project=config.project_name,
                   config={"Train Configs": config.__dict__,
                           "Hyper Parameters": algo_config.__dict__},
                   id = wandb_run_id, resume = "allow")
        wandb_run_id = wandb_run.id
    if wandb_run_id is not None:
        try:
            wandb_floor = int(list(wandb_run.scan_history(key=["_step"]))[-1]["_step"])
        except Exception:
            pass

    if use_tb:
        if SummaryWriter is None:
            raise ImportError("`TensorBoard` is not installed. Install it with: pip install tensorboard")
        tb_logdir = os.path.join(config.model_save_path, f"tensorboard_{config.model_name}") if tb_logdir is None else tb_logdir
        tb_writer = SummaryWriter(log_dir=tb_logdir, purge_step=start_step if start_step > 0 else None)
    

    def log(metrics:dict, step:int):
        """Convert metrics to floats and forward them to enabled backends."""
        clean_metrics: dict[str, float] = {}
        for k, v in metrics.items():
            if isinstance(v, Tensor):
                if v.numel() != 1: raise ValueError(f"Metric '{k}' must be scalar, got shape {tuple(v.shape)}")
                clean_metrics[k] = v.detach().item()
            else:
                clean_metrics[k] = float(v)

        if use_wandb and step > wandb_floor:
            # `step` is the GLOBAL update index (train() loops from start_step);
            # offsetting again would jump a resumed run to 2*start_step.
            wandb.log(clean_metrics, step=step)

        if use_tb:
            for key, value in clean_metrics.items():
                tb_writer.add_scalar(key, value, step)


    def close():
        """Flush and close wandb/tensorboard backends (attached as log.close)."""
        if use_wandb:
            try:
                wandb.finish()
            except Exception as exc:
                warnings.warn(f"wandb.finish failed ({exc!r})")
        if use_tb: tb_writer.close()

    log.close = close
    log.wandb_run_id = wandb_run_id
    log.tb_logdir = tb_logdir
    return log


@dataclass
class ProfileMetrics:
    """Profiling metrics for a single function call."""
    name: str
    duration_ms: float
    vram_peak_gb: float


def profile(name:str, is_cuda:bool = False):
    """Decorator that measures execution time and optional VRAM usage."""
    def profile_func(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs) -> tuple:
            if is_cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t_start = time.perf_counter()
            result = func(*args, **kwargs)
            
            if is_cuda:
                torch.cuda.synchronize()
                t_end = time.perf_counter()
                vram_peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            else:
                t_end = time.perf_counter()
                vram_peak_gb = 0.0

            duration_ms = (t_end - t_start) * 1000
            return (result, ProfileMetrics(name, duration_ms, vram_peak_gb))
        return wrapper
    return profile_func


@dataclass
class PhaseMetrics:
    """Aggregated metrics for a training step (rollout + update)."""
    rollout_ms: float = 0.0
    update_ms: float = 0.0
    total_ms: float = 0.0
    fps: float = 0.0
    vram_peak_gb: float = 0.0
    vram_allocated_gb: float = 0.0
    ram_mb: float = 0.0

class PhaseProfiler:
    """Context-manager-based profiler for rollout/update phases."""

    def __init__(self, config: TrainConfig, *, is_cuda: bool = False):
        self.is_cuda = is_cuda
        self.total_rollout = config.rollout_steps * config.num_envs
        self.metrics = PhaseMetrics()
        self._current_start = 0.0


    def start_phase(self):
        """Reset timers and VRAM stats before a new training step."""
        self.metrics = PhaseMetrics()
        if self.is_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self._current_start = time.perf_counter()


    def track(self, phase_name: str):
        """Context manager that times a phase and stores duration in metrics."""
        profiler = self
        class PhaseContext:
            def __enter__(self):
                if profiler.is_cuda: torch.cuda.synchronize()
                profiler._phase_start = time.perf_counter()

            def __exit__(self, exc_type, exc_val, exc_tb):
                if profiler.is_cuda: torch.cuda.synchronize()
                phase_end = time.perf_counter()
                duration = (phase_end - profiler._phase_start) * 1000
                setattr(profiler.metrics, f"{phase_name}_ms", duration)
        return PhaseContext()


    def end_phase(self):
        """Capture RAM/VRAM stats and compute total timing. Returns PhaseMetrics."""
        try:
            import psutil
            ram_bytes = psutil.Process().memory_info().rss
            self.metrics.ram_mb = ram_bytes / (1024 ** 2)
        except ImportError:
            warnings.warn("Profiles are running but they are unable to capture the state of ram, install psutil")

        if self.is_cuda:
            self.metrics.vram_allocated_gb = torch.cuda.memory_allocated() / (1024 ** 3)
            self.metrics.vram_peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        end_time = time.perf_counter()
        self.metrics.total_ms = (end_time - self._current_start) * 1000

        if self.metrics.rollout_ms > 0:
            self.metrics.fps = self.total_rollout / (self.metrics.total_ms / 1000)
        return self.metrics
