"""ALOHA transfer, driven by the published ACT policy.

The scene is the bimanual ViperX from gym-aloha, stepped by ``examples/aloha_sim.py``
on the MuJoCo pin of zeroRL. The policy is the Hugging Face checkpoint
``lerobot/act_aloha_sim_transfer_cube_human`` (ACT, Zhao et al.), reported at
83% success over 500 episodes. It sees the top camera and the 14 joint
positions, and it outputs a chunk of 100 absolute joint targets.

This is a closed-loop vision policy: the cube pose is not given to the
network. Reward 4 means the right arm has picked the cube up and the left
gripper is holding it clear of the table.

Requires the ``lerobot`` package (not a zeroRL dependency):
``uv pip install lerobot``.
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco.viewer
import numpy as np
import torch
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

from aloha_sim import AlohaSim

REPO = "lerobot/act_aloha_sim_transfer_cube_human"
# Seed 1001 is a success in the checkpoint's published 500-episode log.
SEED = 1001


def _observation(obs: dict) -> dict[str, torch.Tensor]:
    image = torch.from_numpy(np.ascontiguousarray(obs["pixels"]["top"]))
    image = image.permute(2, 0, 1).contiguous().float().div_(255.0)
    state = torch.from_numpy(np.ascontiguousarray(obs["agent_pos"])).float()
    return {"observation.images.top": image, "observation.state": state}


def main() -> None:
    parser = argparse.ArgumentParser(description="ACT policy on ALOHA transfer-cube")
    parser.add_argument("--live", action="store_true", help="open a MuJoCo window during the episode")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = ACTPolicy.from_pretrained(REPO)
    policy.to(device)
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        pretrained_path=REPO,
        preprocessor_overrides={"device_processor": {"device": device}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )

    env = AlohaSim("transfer_cube")
    obs, _ = env.reset(seed=args.seed)
    policy.reset()
    viewer = mujoco.viewer.launch_passive(env.model, env.data) if args.live else None
    frames: list[np.ndarray] = []
    max_reward = 0.0
    try:
        for step in range(env.max_steps):
            action = postprocessor(policy.select_action(preprocessor(_observation(obs))))
            command = action.detach().float().cpu().numpy().reshape(-1)
            obs, reward, terminated, _, info = env.step(command)
            frames.append(env.render())
            if viewer is not None:
                viewer.sync()
            max_reward = max(max_reward, reward)
            if step % 50 == 0 or terminated:
                print(f"step {step:3d}  reward {reward:.0f}  max {max_reward:.0f}", flush=True)
            if terminated or info["is_success"]:
                break
    finally:
        if viewer is not None:
            viewer.close()

    out = Path(".checkpoints/aloha")
    out.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out / "transfer_act.mp4", frames, fps=50)
    print(f"success {bool(info['is_success'])}  max_reward {max_reward:.0f}  frames {len(frames)}")
    print(out / "transfer_act.mp4")
    env.close()


if __name__ == "__main__":
    main()
