"""ALOHA bimanual tasks on the MuJoCo already shipped with zeroRL.

Two tasks, the ones published by gym-aloha (Hugging Face, Apache-2.0):

- ``transfer_cube``: the right ViperX picks up the red cube and hands it to
  the left gripper. Reward 1 touch, 2 lift, 3 contact with the left gripper,
  4 the cube is off the table in the left gripper.
- ``insertion``: the arms lift a peg and a socket and mate them in the air.
  Reward 4 is the peg touching the pin inside the socket.

gym-aloha pulls dm_control, which downgrades MuJoCo. This module drives the
same MJCF with native MuJoCo, so the rest of zeroRL stays on its pin.
Assets live in ``examples/assets/aloha``.

Action is 14-D and absolute, matching the ACT checkpoints trained on this
scene: six joint targets per arm, then a gripper command in ``[0, 1]``
(0 closed, 1 open). One action lasts 0.02 s (50 Hz). Episodes truncate
after 400 actions, which is the published evaluation length. Success is
``reward == 4``.
"""

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

ASSETS = Path(__file__).resolve().parent / "assets" / "aloha"
CONTROL_DT = 0.02
MAX_STEPS = 400
IMAGE_HEIGHT = 480
IMAGE_WIDTH = 640

# Open/closed finger span of the puppet gripper (metres). Same constants as
# gym-aloha: the 14-D action stores a normalised gripper, the MJCF stores
# the left finger slide, and the right finger is the negation.
_GRIPPER_OPEN = 0.05800
_GRIPPER_CLOSE = 0.01844

# Home pose written into qpos[:16] and ctrl. Gripper entries are raw slides.
_HOME = np.array(
    [
        0, -0.96, 1.16, 0, -0.3, 0, 0.02239, -0.02239,
        0, -0.96, 1.16, 0, -0.3, 0, 0.02239, -0.02239,
    ],
    dtype=np.float64,
)

_LEFT_FINGER = "vx300s_left/10_left_gripper_finger"
_RIGHT_FINGER = "vx300s_right/10_right_gripper_finger"
_SOCKETS = ("socket-1", "socket-2", "socket-3", "socket-4")

_TASKS = {
    "transfer_cube": "bimanual_viperx_transfer_cube.xml",
    "insertion": "bimanual_viperx_insertion.xml",
}


def _normalise_gripper(slide: float) -> float:
    return (slide - _GRIPPER_CLOSE) / (_GRIPPER_OPEN - _GRIPPER_CLOSE)


def _unnormalise_gripper(command: float) -> float:
    return command * (_GRIPPER_OPEN - _GRIPPER_CLOSE) + _GRIPPER_CLOSE


def hold_action() -> np.ndarray:
    """14-D action that repeats the home pose. Useful as a no-op."""
    grip = _normalise_gripper(float(_HOME[6]))
    return np.concatenate([_HOME[:6], [grip], _HOME[8:14], [grip]]).astype(np.float32)


def _sample_box(seed: int | None) -> np.ndarray:
    rng = np.random.RandomState(seed)
    position = rng.uniform([0.0, 0.4, 0.05], [0.2, 0.6, 0.05])
    return np.concatenate([position, [1, 0, 0, 0]])


def _sample_insertion(seed: int | None) -> np.ndarray:
    rng = np.random.RandomState(seed)
    peg = rng.uniform([0.1, 0.4, 0.05], [0.2, 0.6, 0.05])
    socket = rng.uniform([-0.2, 0.4, 0.05], [-0.1, 0.6, 0.05])
    identity = np.array([1, 0, 0, 0])
    return np.concatenate([peg, identity, socket, identity])


def _touch(pairs: set[frozenset[str]], left: str, right: str) -> bool:
    return frozenset((left, right)) in pairs


class AlohaSim(gym.Env):
    """Bimanual ALOHA. ``task`` is ``transfer_cube`` or ``insertion``."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, task: str = "transfer_cube", max_steps: int = MAX_STEPS):
        super().__init__()
        if task not in _TASKS:
            raise ValueError(f"unknown ALOHA task {task!r}")
        self.task = task
        self.max_steps = max_steps
        self.model = mujoco.MjModel.from_xml_path(str(ASSETS / _TASKS[task]))
        self.data = mujoco.MjData(self.model)
        self._n_substeps = int(round(CONTROL_DT / self.model.opt.timestep))
        self._renderer: mujoco.Renderer | None = None
        self._step_count = 0

        image = spaces.Box(0, 255, shape=(IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)
        self.observation_space = spaces.Dict(
            {
                "pixels": spaces.Dict({"top": image}),
                "agent_pos": spaces.Box(-np.inf, np.inf, shape=(14,), dtype=np.float32),
            }
        )
        self.action_space = spaces.Box(-np.inf, np.inf, shape=(14,), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:16] = _HOME
        self.data.ctrl[:] = _HOME
        if self.task == "transfer_cube":
            self.data.qpos[-7:] = _sample_box(seed)
        else:
            self.data.qpos[-14:] = _sample_insertion(seed)
        mujoco.mj_forward(self.model, self.data)
        self._step_count = 0
        return self._observe(), {"is_success": False}

    def step(self, action):
        command = np.asarray(action, dtype=np.float64).reshape(14)
        left_grip = _unnormalise_gripper(command[6])
        right_grip = _unnormalise_gripper(command[13])
        self.data.ctrl[:] = np.concatenate(
            [
                command[:6],
                [left_grip, -left_grip],
                command[7:13],
                [right_grip, -right_grip],
            ]
        )
        for _ in range(self._n_substeps):
            mujoco.mj_step(self.model, self.data)
        self._step_count += 1
        reward = self._reward()
        terminated = reward == 4.0
        truncated = self._step_count >= self.max_steps
        return self._observe(), reward, terminated, truncated, {"is_success": terminated}

    def render(self):
        return self._camera("angle")

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def _observe(self) -> dict:
        qpos = self._agent_pos()
        return {
            "pixels": {"top": self._camera("top")},
            "agent_pos": qpos,
        }

    def _agent_pos(self) -> np.ndarray:
        qpos = self.data.qpos
        return np.concatenate(
            [
                qpos[0:6],
                [_normalise_gripper(qpos[6])],
                qpos[8:14],
                [_normalise_gripper(qpos[14])],
            ]
        ).astype(np.float32)

    def _camera(self, name: str) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, IMAGE_HEIGHT, IMAGE_WIDTH)
        self._renderer.update_scene(self.data, camera=name)
        return self._renderer.render().copy()

    def _contacts(self) -> set[frozenset[str]]:
        pairs: set[frozenset[str]] = set()
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            left = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)) or ""
            right = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)) or ""
            pairs.add(frozenset((left, right)))
        return pairs

    def _reward(self) -> float:
        pairs = self._contacts()
        if self.task == "transfer_cube":
            right = _touch(pairs, "red_box", _RIGHT_FINGER)
            left = _touch(pairs, "red_box", _LEFT_FINGER)
            table = _touch(pairs, "red_box", "table")
            if left and not table:
                return 4.0
            if left:
                return 3.0
            if right and not table:
                return 2.0
            if right:
                return 1.0
            return 0.0
        right = _touch(pairs, "red_peg", _RIGHT_FINGER)
        left = any(_touch(pairs, name, _LEFT_FINGER) for name in _SOCKETS)
        peg_table = _touch(pairs, "red_peg", "table")
        socket_table = any(_touch(pairs, name, "table") for name in _SOCKETS)
        peg_socket = any(_touch(pairs, "red_peg", name) for name in _SOCKETS)
        if _touch(pairs, "red_peg", "pin"):
            return 4.0
        if peg_socket and not peg_table and not socket_table:
            return 3.0
        if left and right and not peg_table and not socket_table:
            return 2.0
        if left and right:
            return 1.0
        return 0.0
