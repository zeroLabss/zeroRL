"""Tests for zerorl.deploy (ONNX deployment primitives)."""

import builtins
from pathlib import Path

import pytest
import torch
from torch import nn

from zerorl.helpers.factory import ActorCriticAgent
from zerorl.functions import deterministic_action, processing_state
from zerorl.processing import NormMeanStd
from zerorl.deploy import DeploymentPolicy, _import_onnx, export_to_onnx

# dynamo=False is plan-mandated; silence legacy TorchScript ONNX deprecations
_ONNX_EXPORT_FILTERS = (
    "ignore:.*legacy TorchScript-based ONNX export.*:DeprecationWarning",
    "ignore:The feature will be removed.*:DeprecationWarning:torch.onnx._internal.torchscript_exporter.utils",
)


@pytest.fixture
def device():
    return torch.device("cpu")


def test_deployment_policy_discrete_matches_deterministic_action(device):
    agent = ActorCriticAgent(input_dim=4, output_dim=2, is_discrete=True).to(device)
    agent.eval()
    obs = torch.randn(3, 4, device=device)
    policy = DeploymentPolicy(agent, normalizer=None, example_obs=obs)
    with torch.no_grad():
        got = policy(obs)
        expected = deterministic_action(agent, obs)
    assert torch.equal(got, expected)


def test_deployment_policy_continuous_matches_deterministic_action(device):
    agent = ActorCriticAgent(input_dim=3, output_dim=2, is_discrete=False).to(device)
    agent.eval()
    obs = torch.randn(2, 3, device=device)
    policy = DeploymentPolicy(agent, normalizer=None, example_obs=obs)
    with torch.no_grad():
        got = policy(obs)
        expected = deterministic_action(agent, obs)
    assert torch.allclose(got, expected, atol=1e-6)


def test_deployment_policy_with_normalizer_matches_processing_pipeline(device):
    agent = ActorCriticAgent(input_dim=4, output_dim=2, is_discrete=True).to(device)
    agent.eval()
    normalizer = NormMeanStd((4,), device=device)
    raw = torch.randn(5, 4, device=device)
    normalizer.update(raw)
    policy = DeploymentPolicy(agent, normalizer=normalizer, example_obs=raw)
    with torch.no_grad():
        got = policy(raw)
        processed = processing_state(raw, normalizer=normalizer, update=False, device=device)
        expected = deterministic_action(agent, processed)
    assert torch.equal(got, expected)


def test_deployment_policy_rejects_agent_without_build_distribution(device):
    class Bad(nn.Module):
        def forward(self, x):
            return x

    with pytest.raises((TypeError, AssertionError, ValueError)):
        DeploymentPolicy(Bad(), normalizer=None)


@pytest.mark.filterwarnings(*_ONNX_EXPORT_FILTERS)
def test_export_to_onnx_writes_file(tmp_path: Path, device):
    pytest.importorskip("onnx")
    agent = ActorCriticAgent(input_dim=4, output_dim=2, is_discrete=True).to(device)
    agent.eval()
    example = torch.zeros(1, 4, device=device)
    out = tmp_path / "agent.onnx"
    path = export_to_onnx(agent, out, example_obs=example, normalizer=None)
    assert path.exists()
    assert path.suffix == ".onnx"


@pytest.mark.filterwarnings(*_ONNX_EXPORT_FILTERS)
def test_export_to_onnx_ort_matches_pytorch(tmp_path: Path, device):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    agent = ActorCriticAgent(input_dim=4, output_dim=2, is_discrete=True).to(device)
    agent.eval()
    example = torch.randn(2, 4, device=device)
    out = tmp_path / "policy.onnx"
    export_to_onnx(agent, out, example_obs=example, normalizer=None)
    with torch.no_grad():
        expected = DeploymentPolicy(agent, None, example_obs=example)(example).cpu().numpy()
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"obs": example.cpu().numpy()})[0]
    assert (got == expected).all()


def test_export_to_onnx_missing_onnx_hints_extra(monkeypatch):
    """Exercise real ``_import_onnx`` path when ``import onnx`` fails."""
    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "onnx" or (isinstance(name, str) and name.startswith("onnx.")):
            raise ImportError("No module named 'onnx'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(ImportError, match=r"\[deploy\]"):
        _import_onnx()
