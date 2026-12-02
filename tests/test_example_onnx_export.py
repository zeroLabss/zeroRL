"""End-to-end ONNX export tests mirroring examples/onnx_export.py.

Covers the orchestrator hook, standalone export_to_onnx, baked normalizer,
and ORT parity against deterministic_action / DeploymentPolicy.
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from zerorl.algorithms.ppo import easy_train_ppo
from zerorl.config import AlgoConfig, TrainConfig
from zerorl.deploy import DeploymentPolicy, export_to_onnx
from zerorl.functions import deterministic_action, processing_state, vectorize_env
from zerorl.helpers.factory import ActorCriticAgent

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


@pytest.fixture
def device():
    return torch.device("cpu")


def _require_deploy():
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    return pytest.importorskip("onnxruntime")


@pytest.mark.filterwarnings(*_ONNX_EXPORT_FILTERS)
def test_example_orchestrator_export_onnx_and_ort_parity(tmp_path: Path, device: torch.device) -> None:
    """Like examples/onnx_export.py: train(export_onnx=True) then ORT check."""
    ort = _require_deploy()
    cfg = TrainConfig(
        model_name="cartpole_onnx",
        project_name="test-onnx-example",
        model_save_path=str(tmp_path),
        timestamp=128,
        rollout_steps=32,
        num_envs=2,
        normalize=True,
    )
    cfg.device = device
    trainer = easy_train_ppo("CartPole-v1", cfg, AlgoConfig(epochs=1), seed=7)
    trainer.train(save_model=True, export_onnx=True, use_wandb=False, use_tb=False)

    onnx_path = Path(cfg.model_path).with_suffix(".onnx")
    assert onnx_path.exists()
    assert Path(cfg.model_path).exists()

    env = vectorize_env("CartPole-v1", num_envs=1)
    obs, _ = env.reset(seed=123)
    obs_t = processing_state(
        obs, normalizer=trainer.normalizer, update=False, device=torch.device("cpu")
    )
    agent_cpu = trainer.agent.cpu().eval()
    with torch.no_grad():
        expected = deterministic_action(agent_cpu, obs_t).cpu().numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"obs": np.asarray(obs, dtype=np.float32)})[0]
    assert np.array_equal(got, expected)
    env.close()


@pytest.mark.filterwarnings(*_ONNX_EXPORT_FILTERS)
def test_example_standalone_export_to_onnx_batch(tmp_path: Path, device: torch.device) -> None:
    """Standalone export_to_onnx (immediate-mode style) with dynamic batch."""
    ort = _require_deploy()
    agent = ActorCriticAgent(4, 2, is_discrete=True).to(device).eval()
    out = tmp_path / "standalone.onnx"
    example = torch.zeros(1, 4, device=device)
    export_to_onnx(agent, out, example_obs=example, normalizer=None, dynamic_batch=True)

    policy = DeploymentPolicy(agent, None, example_obs=example)
    raw = torch.randn(3, 4, device=device)
    with torch.no_grad():
        expected = policy(raw).cpu().numpy()
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"obs": raw.cpu().numpy()})[0]
    assert np.array_equal(got, expected)


@pytest.mark.filterwarnings(*_ONNX_EXPORT_FILTERS)
def test_example_continuous_pendulum_export(tmp_path: Path, device: torch.device) -> None:
    """Continuous factory agent export (Pendulum dims) + ORT allclose."""
    ort = _require_deploy()
    agent = ActorCriticAgent(3, 1, is_discrete=False).to(device).eval()
    out = tmp_path / "pendulum.onnx"
    example = torch.randn(2, 3, device=device)
    export_to_onnx(agent, out, example_obs=example)

    with torch.no_grad():
        expected = deterministic_action(agent, example).cpu().numpy()
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"obs": example.cpu().numpy()})[0]
    assert got.shape == expected.shape
    assert np.allclose(got, expected, atol=1e-5)
