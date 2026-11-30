"""ONNX deployment primitives for trained zeroRL agents."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from zerorl.processing import NormMeanStd


def _require_export_contract(agent: Any) -> None:
    missing = [name for name in ("forward", "build_distribution") if not hasattr(agent, name)]
    if missing:
        raise TypeError(
            "ONNX export requires agent methods "
            + ", ".join(f"`{m}`" for m in missing)
            + ". Implement them like ActorCriticAgent / PolicyAgent."
        )


def _logits_from_forward(out: Any) -> Tensor:
    return out[0] if isinstance(out, tuple) else out


class DeploymentPolicy(nn.Module):
    """Exportable obs → deterministic action module.

    Discrete vs continuous is frozen at init (ONNX-safe). Continuous mean
    uses logits when they match ``dist.mean`` (factory Normal); otherwise
    falls back to ``dist.mean``.
    """

    def __init__(
        self,
        agent: nn.Module,
        normalizer: NormMeanStd | None = None,
        *,
        example_obs: Tensor | None = None,
    ):
        super().__init__()
        _require_export_contract(agent)
        self.agent = agent
        self.agent.eval()
        self._use_normalizer = normalizer is not None
        if normalizer is not None:
            self.register_buffer("norm_mean", normalizer.mean.detach().clone())
            self.register_buffer("norm_var", normalizer.var.detach().clone())
        else:
            self.register_buffer("norm_mean", torch.zeros(1))
            self.register_buffer("norm_var", torch.ones(1))

        self._is_categorical = False
        self._mean_is_logits = False
        self._branch_resolved = False
        if example_obs is not None:
            with torch.no_grad():
                logits = _logits_from_forward(self.agent.forward(self._normalize(example_obs)))
                dist = self.agent.build_distribution(logits)  # type: ignore[operator]
                self._is_categorical = isinstance(dist, Categorical)
                if not self._is_categorical:
                    self._mean_is_logits = bool(torch.allclose(dist.mean, logits))
                self._branch_resolved = True

    def _ensure_branch(self, logits: Tensor) -> None:
        """Lazy probe when ``example_obs`` was not provided at init."""
        if self._branch_resolved:
            return
        dist = self.agent.build_distribution(logits)  # type: ignore[operator]
        self._is_categorical = isinstance(dist, Categorical)
        if not self._is_categorical:
            self._mean_is_logits = bool(torch.allclose(dist.mean, logits))
        self._branch_resolved = True

    def _normalize(self, obs: Tensor) -> Tensor:
        if not self._use_normalizer:
            return obs
        return (obs - self.norm_mean) / torch.sqrt(self.norm_var + 1e-8)

    def forward(self, obs: Tensor) -> Tensor:
        obs = self._normalize(obs)
        logits = _logits_from_forward(self.agent.forward(obs))  # type: ignore[operator]
        self._ensure_branch(logits)
        if self._is_categorical:
            return torch.argmax(logits, dim=-1)
        if self._mean_is_logits:
            return logits
        return self.agent.build_distribution(logits).mean  # type: ignore[operator]


def _import_onnx() -> None:
    try:
        import onnx  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "ONNX export requires the optional deploy extra. "
            'Install with: uv pip install -e ".[deploy]"'
        ) from exc


def export_to_onnx(
    agent: nn.Module,
    path: str | Path,
    *,
    example_obs: Tensor,
    normalizer: NormMeanStd | None = None,
    opset: int = 17,
) -> Path:
    """Export a deterministic deployment policy to ONNX.

    Args:
        agent: Agent with ``forward`` and ``build_distribution``.
        path: Destination ``.onnx`` file path.
        example_obs: Batched float32 observation used for tracing.
        normalizer: Optional running obs normalizer; stats are frozen into the graph.
        opset: ONNX opset version.

    Returns:
        Path to the written ONNX file.
    """
    _import_onnx()
    _require_export_contract(agent)

    path = Path(path)
    if path.parent.as_posix() not in ("", "."):
        path.parent.mkdir(parents=True, exist_ok=True)

    # Deepcopy so caller agent stays on its original device / train mode
    export_agent = copy.deepcopy(agent).cpu().eval()
    example_obs = example_obs.detach().to(device="cpu", dtype=torch.float32)
    if example_obs.dim() == 1:
        example_obs = example_obs.unsqueeze(0)

    if normalizer is not None:
        # Freeze CPU copies so buffers match example device
        mean = normalizer.mean.detach().cpu().clone()
        var = normalizer.var.detach().cpu().clone()
        frozen = NormMeanStd(tuple(mean.shape), device=torch.device("cpu"))
        frozen.mean = mean
        frozen.var = var
        frozen.count = normalizer.count
        normalizer = frozen

    policy = DeploymentPolicy(export_agent, normalizer, example_obs=example_obs)
    policy.eval()

    # dynamo=False: more reliable for small MLP policies on current torch builds
    torch.onnx.export(
        policy,
        (example_obs,),
        str(path),
        input_names=["obs"],
        output_names=["action"],
        opset_version=opset,
        dynamo=False,
    )
    return path
