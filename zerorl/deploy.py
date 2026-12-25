"""ONNX deployment primitives for trained zeroRL agents."""

from __future__ import annotations

import copy
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from zerorl.processing import NormMeanStd

try:
    from torch.export import Dim as _ExportDim
except ImportError:  # pragma: no cover - older torch without export.Dim
    _ExportDim = None #type: ignore


def _require_export_contract(agent: Any) -> None:
    if getattr(agent, "is_recurrent", False) is True:
        raise NotImplementedError(
            "ONNX export does not support recurrent agents yet: the exported graph "
            "would drop the recurrent state between calls."
        )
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

    Discrete vs continuous is frozen when ``example_obs`` is passed at init
    (required before ONNX export). Continuous mean uses, in order:
    ``agent.deterministic_mean(logits)`` if present (tensor-only, ONNX-friendly),
    else ``logits`` when ``agent.onnx_mean_is_logits`` is true (explicit contract;
    factory continuous Normal uses this),
    else ``dist.mean`` (may require the legacy ONNX exporter).

    Does not permanently change the wrapped agent's ``training`` flag.
    """
    norm_mean: Tensor
    norm_var: Tensor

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
        self._use_normalizer = normalizer is not None
        if normalizer is not None:
            self.register_buffer("norm_mean", normalizer.mean.detach().clone())
            self.register_buffer("norm_var", normalizer.var.detach().clone())
        else:
            self.register_buffer("norm_mean", torch.zeros(1))
            self.register_buffer("norm_var", torch.ones(1))

        self._is_categorical = False
        # Explicit contract only — never infer from a single example_obs
        # (zeros can make scaled means look identical to logits).
        self._mean_is_logits = bool(getattr(agent, "onnx_mean_is_logits", False))
        self._use_deterministic_mean = hasattr(agent, "deterministic_mean")
        self._branch_resolved = False
        if example_obs is not None:
            with torch.no_grad():
                logits = _logits_from_forward(self._agent_forward(self._normalize(example_obs)))
                self._resolve_branch(logits)

    def _resolve_branch(self, logits: Tensor) -> None:
        dist = self.agent.build_distribution(logits)  # type: ignore[operator]
        self._is_categorical = isinstance(dist, Categorical)
        self._branch_resolved = True

    def _ensure_branch(self, logits: Tensor) -> None:
        """Lazy probe when ``example_obs`` was not provided at init."""
        if self._branch_resolved:
            return
        self._resolve_branch(logits)

    def _normalize(self, obs: Tensor) -> Tensor:
        if not self._use_normalizer:
            return obs
        return (obs - self.norm_mean) / torch.sqrt(self.norm_var + 1e-8)

    @contextmanager
    def _agent_eval(self) -> Iterator[None]:
        """Temporarily put the agent in eval without leaving it there."""
        if not self.agent.training:
            yield
            return
        self.agent.eval()
        try:
            yield
        finally:
            self.agent.train(True)

    def _agent_forward(self, obs: Tensor) -> Any:
        with self._agent_eval():
            return self.agent.forward(obs)  # type: ignore[operator]

    def _continuous_mean(self, logits: Tensor) -> Tensor:
        if self._use_deterministic_mean:
            return self.agent.deterministic_mean(logits)  # type: ignore[operator]
        if self._mean_is_logits:
            return logits
        with self._agent_eval():
            return self.agent.build_distribution(logits).mean  # type: ignore[operator]

    def needs_legacy_onnx_exporter(self) -> bool:
        """True when the continuous path goes through ``Distribution.mean``."""
        return (
            self._branch_resolved
            and not self._is_categorical
            and not self._mean_is_logits
            and not self._use_deterministic_mean
        )

    def forward(self, obs: Tensor) -> Tensor:
        obs = self._normalize(obs)
        logits = _logits_from_forward(self._agent_forward(obs))
        self._ensure_branch(logits)
        if self._is_categorical:
            return torch.argmax(logits, dim=-1)
        return self._continuous_mean(logits)


def _import_onnx() -> None:
    try:
        import onnx  # noqa: F401
        import onnxscript  # noqa: F401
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
    opset: int = 18,
    dynamic_batch: bool = True,
) -> Path:
    """Export a deterministic deployment policy to ONNX.

    Uses the torch.export-based ONNX exporter when possible (``dynamo=True``).
    Falls back to the legacy exporter when the continuous path must call
    ``Distribution.mean`` (exotic dists without ``deterministic_mean``).
    Requires the optional ``[deploy]`` extra.

    Args:
        agent: Agent with ``forward`` and ``build_distribution``.
        path: Destination ``.onnx`` file path.
        example_obs: Batched float32 observation used for tracing.
        normalizer: Optional running obs normalizer; stats are frozen into the graph.
        opset: ONNX opset version (default 18).
        dynamic_batch: If True, mark batch dim 0 of ``obs`` (and action when
            applicable) as dynamic so ORT accepts other batch sizes.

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

    # torch.export specializes size-1 dims; trace with batch>1 when dynamic.
    trace_obs = example_obs
    if dynamic_batch and trace_obs.shape[0] == 1:
        trace_obs = trace_obs.expand(2, *trace_obs.shape[1:]).contiguous()

    export_kwargs: dict[str, Any] = {
        "input_names": ["obs"],
        "output_names": ["action"],
        "opset_version": opset,
    }
    use_dynamo = not policy.needs_legacy_onnx_exporter()
    export_kwargs["dynamo"] = use_dynamo
    if dynamic_batch:
        if use_dynamo:
            if _ExportDim is None:
                raise ImportError(
                    "Dynamic ONNX export requires torch.export.Dim "
                    "(PyTorch >= 2.5 via zerorl[deploy])."
                )
            export_kwargs["dynamic_shapes"] = {"obs": {0: _ExportDim("batch")}}
        else:
            export_kwargs["dynamic_axes"] = {
                "obs": {0: "batch"},
                "action": {0: "batch"},
            }

    torch.onnx.export(policy, (trace_obs,), str(path), **export_kwargs)
    return path
