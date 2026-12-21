"""Train a tiny CartPole PPO agent and export a deterministic ONNX policy.

Shows both the orchestrator hook (``train(export_onnx=True)``) and a
standalone ``export_to_onnx`` call (immediate-mode style). The script then
loads the ONNX file with onnxruntime and checks actions match
``deterministic_action``.

Requires the deploy extra:
  uv pip install -e ".[deploy]"

Usage:
  CUDA_VISIBLE_DEVICES="" uv run python examples/onnx_export.py
"""

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from zerorl.algorithms.ppo import easy_train_ppo
from zerorl.config import AlgoConfig, TrainConfig
from zerorl.deploy import DeploymentPolicy, export_to_onnx
from zerorl.functions import deterministic_action, processing_state, vectorize_env
from zerorl.helpers.factory import ActorCriticAgent


def _ort_actions(onnx_path: Path, obs: np.ndarray) -> np.ndarray:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    return sess.run(None, {"obs": obs.astype(np.float32)})[0]


def main() -> None:
    out_dir = Path(".checkpoints/onnx_export_example")
    cfg = TrainConfig(
        model_name="cartpole_onnx",
        project_name="onnx-export-example",
        model_save_path=str(out_dir),
        timestamp=2_048,  # short demo budget
        rollout_steps=256,
        num_envs=2,
        normalize=True,
        device=torch.device("cpu"),
    )
    algo = AlgoConfig(epochs=2, ent_coef=0.01)

    # --- orchestrator path ---
    trainer = easy_train_ppo("CartPole-v1", cfg, algo, seed=7)
    trainer.train(save_model=True, export_onnx=True, use_wandb=False, use_tb=False)

    onnx_path = Path(cfg.model_path).with_suffix(".onnx")
    assert onnx_path.exists(), f"missing orchestrator export: {onnx_path}"
    print(f"orchestrator ONNX -> {onnx_path}")

    env = vectorize_env("CartPole-v1", num_envs=1)
    obs, _ = env.reset(seed=123)
    obs_t = processing_state(
        obs, normalizer=trainer.normalizer, update=False, device=torch.device("cpu")
    )
    with torch.no_grad():
        expected = deterministic_action(trainer.agent.cpu().eval(), obs_t).cpu().numpy()
    # Raw obs into ONNX: normalizer is baked into the graph.
    got = _ort_actions(onnx_path, np.asarray(obs, dtype=np.float32))
    assert np.array_equal(got, expected), f"ORT {got} != torch {expected}"
    print("orchestrator ORT == deterministic_action OK")
    env.close()

    # --- standalone / immediate-mode path (re-export without BaseTrain) ---
    standalone = out_dir / "cartpole_standalone.onnx"
    example = torch.zeros(1, 4)
    export_to_onnx(
        trainer.agent,
        standalone,
        example_obs=example,
        normalizer=trainer.normalizer,
    )
    policy = DeploymentPolicy(
        trainer.agent.cpu().eval(), trainer.normalizer, example_obs=example
    )
    raw = torch.randn(3, 4)
    with torch.no_grad():
        expected_b = policy(raw).cpu().numpy()
    got_b = _ort_actions(standalone, raw.numpy())
    assert np.array_equal(got_b, expected_b), f"standalone ORT {got_b} != {expected_b}"
    print(f"standalone ONNX -> {standalone}")
    print("standalone ORT (batch=3) OK")

    # Continuous factory agent can be exported the same way (Pendulum dims).
    continuous = ActorCriticAgent(3, 1, is_discrete=False).eval()
    cont_path = out_dir / "pendulum_untrained.onnx"
    export_to_onnx(continuous, cont_path, example_obs=torch.zeros(1, 3))
    print(f"continuous stub ONNX -> {cont_path}")
    print("done.")


if __name__ == "__main__":
    main()
