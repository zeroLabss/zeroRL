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

# Silence noisy but benign exporter chatter (torch.export / onnxscript / legacy)
_ONNX_EXPORT_FILTERS = (
    "ignore:Exporting a model while it is in training mode.*:UserWarning",
    "ignore:.*torchvision is not installed.*:UserWarning",
    "ignore:.*isinstance\\(treespec, LeafSpec\\).*:FutureWarning",
    "ignore:The model version conversion is not supported.*:UserWarning",
    "ignore:.*legacy TorchScript-based ONNX export.*:DeprecationWarning",
    "ignore:You are using the legacy TorchScript-based ONNX export.*:DeprecationWarning",
    "ignore:The feature will be removed.*:DeprecationWarning",
    "ignore:Converting a tensor to a Python boolean.*:torch.jit.TracerWarning",
)


class _ScaledMeanAgent(nn.Module):
    """Continuous agent where ``dist.mean`` is ``2 * logits`` (≠ logits)."""

    def __init__(self, obs_dim: int = 3, act_dim: int = 2):
        super().__init__()
        self.net = nn.Linear(obs_dim, act_dim)
        # Deterministic nonzero weights + zero bias: zeros → zero logits
        # (equality boundary for the zero-example regression).
        with torch.no_grad():
            self.net.weight.zero_()
            for i in range(min(act_dim, obs_dim)):
                self.net.weight[i, i] = 1.0
            self.net.bias.zero_()

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)

    def build_distribution(self, logits: torch.Tensor) -> torch.distributions.Distribution:
        return torch.distributions.Normal(logits * 2.0, torch.ones_like(logits))


class _TanhMeanAgent(nn.Module):
    """Exotic continuous agent with tensor-only ``deterministic_mean``."""

    def __init__(self, obs_dim: int = 3, act_dim: int = 2):
        super().__init__()
        self.net = nn.Linear(obs_dim, act_dim)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)

    def build_distribution(self, logits: torch.Tensor) -> torch.distributions.Distribution:
        return torch.distributions.Normal(torch.tanh(logits), torch.ones_like(logits))

    def deterministic_mean(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.tanh(logits)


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


def test_deployment_policy_exotic_mean_matches_dist_mean(device):
    agent = _ScaledMeanAgent().to(device)
    agent.eval()
    obs = torch.randn(2, 3, device=device)
    policy = DeploymentPolicy(agent, normalizer=None, example_obs=obs)
    assert policy._mean_is_logits is False
    with torch.no_grad():
        got = policy(obs)
        expected = agent.build_distribution(agent(obs)).mean
    assert torch.allclose(got, expected, atol=1e-6)


def test_deployment_policy_does_not_infer_mean_is_logits_from_zero_example(device):
    """Regression: allclose(mean, logits) on zeros falsely implies identity mean."""
    agent = _ScaledMeanAgent().to(device)
    agent.eval()
    zeros = torch.zeros(2, 3, device=device)
    ones = torch.ones(2, 3, device=device)
    with torch.no_grad():
        zero_logits = agent(zeros)
        zero_mean = agent.build_distribution(zero_logits).mean
    # Equality boundary: zeros → logits 0 → mean 0 (2*0), so allclose would
    # look like an identity mean if we still inferred from one example.
    assert torch.equal(zero_logits, zero_mean)
    policy = DeploymentPolicy(agent, normalizer=None, example_obs=zeros)
    assert policy._mean_is_logits is False
    with torch.no_grad():
        logits = agent(ones)
        got = policy(ones)
        expected = agent.build_distribution(logits).mean
    assert torch.allclose(got, expected, atol=1e-6)
    # Scaled mean is 2 * logits — must not collapse to identity logits
    assert not torch.allclose(got, logits)


def test_deployment_policy_deterministic_mean_hook(device):
    agent = _TanhMeanAgent().to(device)
    agent.eval()
    obs = torch.randn(2, 3, device=device)
    policy = DeploymentPolicy(agent, normalizer=None, example_obs=obs)
    assert policy._use_deterministic_mean is True
    with torch.no_grad():
        got = policy(obs)
        expected = agent.deterministic_mean(agent(obs))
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


def test_deployment_policy_preserves_agent_training_flag(device):
    agent = ActorCriticAgent(input_dim=4, output_dim=2, is_discrete=True).to(device)
    agent.train()
    obs = torch.randn(2, 4, device=device)
    policy = DeploymentPolicy(agent, normalizer=None, example_obs=obs)
    assert agent.training is True
    with torch.no_grad():
        _ = policy(obs)
    assert agent.training is True


@pytest.mark.filterwarnings(*_ONNX_EXPORT_FILTERS)
def test_export_to_onnx_writes_file(tmp_path: Path, device):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    agent = ActorCriticAgent(input_dim=4, output_dim=2, is_discrete=True).to(device)
    agent.eval()
    example = torch.zeros(1, 4, device=device)
    out = tmp_path / "agent.onnx"
    path = export_to_onnx(agent, out, example_obs=example, normalizer=None)
    assert path.exists()
    assert path.suffix == ".onnx"


def _ort_roundtrip(tmp_path: Path, agent, example, normalizer=None, **export_kwargs):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    out = tmp_path / "policy.onnx"
    export_to_onnx(agent, out, example_obs=example, normalizer=normalizer, **export_kwargs)
    with torch.no_grad():
        expected = DeploymentPolicy(agent, normalizer, example_obs=example)(example).cpu().numpy()
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"obs": example.cpu().numpy()})[0]
    return got, expected, sess


@pytest.mark.filterwarnings(*_ONNX_EXPORT_FILTERS)
def test_export_to_onnx_ort_matches_pytorch_discrete(tmp_path: Path, device):
    agent = ActorCriticAgent(input_dim=4, output_dim=2, is_discrete=True).to(device)
    agent.eval()
    example = torch.randn(2, 4, device=device)
    got, expected, _ = _ort_roundtrip(tmp_path, agent, example)
    assert (got == expected).all()


@pytest.mark.filterwarnings(*_ONNX_EXPORT_FILTERS)
def test_export_to_onnx_ort_matches_pytorch_continuous(tmp_path: Path, device):
    agent = ActorCriticAgent(input_dim=3, output_dim=2, is_discrete=False).to(device)
    agent.eval()
    example = torch.randn(2, 3, device=device)
    got, expected, _ = _ort_roundtrip(tmp_path, agent, example)
    assert got.shape == expected.shape
    assert (abs(got - expected) < 1e-5).all()


@pytest.mark.filterwarnings(*_ONNX_EXPORT_FILTERS)
def test_export_to_onnx_ort_matches_pytorch_with_normalizer(tmp_path: Path, device):
    agent = ActorCriticAgent(input_dim=4, output_dim=2, is_discrete=True).to(device)
    agent.eval()
    normalizer = NormMeanStd((4,), device=device)
    raw = torch.randn(3, 4, device=device)
    normalizer.update(raw)
    got, expected, _ = _ort_roundtrip(tmp_path, agent, raw, normalizer=normalizer)
    assert (got == expected).all()


@pytest.mark.filterwarnings(*_ONNX_EXPORT_FILTERS)
def test_export_to_onnx_dynamic_batch(tmp_path: Path, device):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    agent = ActorCriticAgent(input_dim=4, output_dim=2, is_discrete=True).to(device)
    agent.eval()
    example = torch.randn(1, 4, device=device)
    out = tmp_path / "dyn.onnx"
    export_to_onnx(agent, out, example_obs=example, dynamic_batch=True)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    policy = DeploymentPolicy(agent, None, example_obs=example)
    for batch in (1, 3, 5):
        obs = torch.randn(batch, 4, device=device)
        with torch.no_grad():
            expected = policy(obs).cpu().numpy()
        got = sess.run(None, {"obs": obs.cpu().numpy()})[0]
        assert got.shape[0] == batch
        assert (got == expected).all()


@pytest.mark.filterwarnings(*_ONNX_EXPORT_FILTERS)
def test_export_to_onnx_ort_cnn_agent(tmp_path: Path, device):
    agent = ActorCriticAgent(input_dim=(3, 84, 84), output_dim=4, is_discrete=True).to(device)
    agent.eval()
    example = torch.randint(0, 255, (1, 3, 84, 84), device=device, dtype=torch.float32)
    got, expected, sess = _ort_roundtrip(tmp_path, agent, example, dynamic_batch=True)
    assert (got == expected).all()
    # Different batch than the trace example
    obs = torch.randint(0, 255, (2, 3, 84, 84), device=device, dtype=torch.float32)
    with torch.no_grad():
        expected_b2 = DeploymentPolicy(agent, None, example_obs=example)(obs).cpu().numpy()
    got_b2 = sess.run(None, {"obs": obs.cpu().numpy()})[0]
    assert (got_b2 == expected_b2).all()


@pytest.mark.filterwarnings(*_ONNX_EXPORT_FILTERS)
def test_export_to_onnx_ort_exotic_distribution_mean(tmp_path: Path, device):
    agent = _ScaledMeanAgent().to(device)
    agent.eval()
    example = torch.randn(2, 3, device=device)
    got, expected, _ = _ort_roundtrip(tmp_path, agent, example)
    assert got.shape == expected.shape
    assert (abs(got - expected) < 1e-5).all()


@pytest.mark.filterwarnings(*_ONNX_EXPORT_FILTERS)
def test_export_to_onnx_ort_deterministic_mean_hook(tmp_path: Path, device):
    agent = _TanhMeanAgent().to(device)
    agent.eval()
    example = torch.randn(2, 3, device=device)
    got, expected, _ = _ort_roundtrip(tmp_path, agent, example)
    assert got.shape == expected.shape
    assert (abs(got - expected) < 1e-5).all()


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
