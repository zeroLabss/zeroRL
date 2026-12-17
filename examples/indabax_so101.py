"""IndabaX Dakar: a SO-101 picks two blocks and drops them in a bin.

The arm is the real SO-101 (Apache-2.0 meshes from TheRobotStudio/SO-ARM100).
An analytic expert servos it with damped least-squares IK. ``train`` clones
that trajectory with zeroRL behavior cloning and exports ONNX.

The jaw is a single moving finger, so a block this size will not stay pinched.
When the jaw closes with a block in the throat, a weld holds it until the jaw
opens over the bin. That is what reads as a grasp on camera.

    python examples/indabax_so101.py            # expert cycle, writes expert.mp4
    python examples/indabax_so101.py check      # both blocks, no video
    python examples/indabax_so101.py train      # BC on the GPU, student.mp4 + ONNX
"""

from __future__ import annotations

import sys
import time
import os
import hashlib
import shutil
import urllib.request
import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from torch.utils.data import DataLoader
from pathlib import Path
from zerorl.algorithms.bc.bc import bc_func
from zerorl.config import AlgoConfig
from zerorl.demonstration import (
    ActionSpec,
    DemonstrationDataset,
    DemonstrationStore,
    TensorSpec)
from zerorl.deploy import export_to_onnx
from zerorl.functions import deterministic_action
from zerorl.helpers.factory import ActorCriticAgent


ROOT = Path(__file__).resolve().parents[1]
XML_SRC = ROOT / "examples" / "assets" / "so101"
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
OPEN = 1.55
CLOSED = -0.12
CUBE_BODIES = ("cube_a", "cube_b")
BIN = np.array([0.20, 0.14])
ASSETS_URL = ("https://github.com/zeroLabss/zeroRL/releases/download/"
              "so101-assets-v1/so101-assets-v1.tar.gz")
ASSETS_SHA256 = "bc178072f4cd42d6bc1c3bcbeeaf08160d7fda4ce77d525a0eecf1c4ba25e418"
CACHE = Path(os.environ.get("ZERO_RL_ASSETS_CACHE",
             Path.home() / ".cache" / "zerorl")) / "so101-v1"


def ensure_so101_assets() -> Path:
    """Fetch the SO-101 meshes from the pinned release on first use.

    The STL binaries never live in git: a checksum-pinned release tarball
    is downloaded once into the shared cache. The small XML scenes are
    copied from the repo so mujoco's relative mesh paths resolve.
    """
    marker = CACHE / ".complete"
    if marker.exists():
        return CACHE
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = CACHE / "assets.tar.gz"
    print(f"downloading SO-101 assets -> {CACHE}")
    with urllib.request.urlopen(ASSETS_URL, timeout=60) as resp, open(tmp, "wb") as fh:
        shutil.copyfileobj(resp, fh)
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if digest != ASSETS_SHA256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"SO-101 assets checksum mismatch ({digest} != {ASSETS_SHA256}); "
                            "corrupted download or re-tagged release — delete the cache and retry")
    shutil.unpack_archive(tmp, CACHE)                 # -> CACHE/assets/*.stl
    tmp.unlink()
    for xml in ("tabletop.xml", "so101_new_calib.xml"):
        shutil.copy2(XML_SRC / xml, CACHE / xml)
    marker.touch()
    return CACHE

def _arm_index(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    adr = np.array([model.jnt_qposadr[model.joint(n).id] for n in ARM], dtype=int)
    cols = np.array([model.jnt_dofadr[model.joint(n).id] for n in ARM], dtype=int)
    limits = np.array([model.jnt_range[model.joint(n).id] for n in ARM])
    return adr, cols, limits


def _robot_does_not_self_collide(model: mujoco.MjModel) -> None:
    """Arm meshes overlap at the hinges. They still hit the table and the blocks."""
    skip = {
        0,
        model.body("bin").id,
        model.body("cube_a").id,
        model.body("cube_b").id,
    }
    for gid in range(model.ngeom):
        if model.geom_bodyid[gid] in skip or model.geom_contype[gid] == 0:
            continue
        model.geom_contype[gid] = 2
        model.geom_conaffinity[gid] = 0


def _skew(axis: np.ndarray) -> np.ndarray:
    x, y, z = axis
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


class _IK:
    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.adr, self.cols, self.limits = _arm_index(model)
        self.site = model.site("gripperframe").id

    def _apply(self, q: np.ndarray) -> np.ndarray:
        self.data.qpos[:] = 0.0
        # freejoint quaternions must stay unit, or mj_forward produces NaNs
        for name in CUBE_BODIES:
            adr = self.model.jnt_qposadr[self.model.joint(name).id]
            self.data.qpos[adr + 3] = 1.0
        self.data.qpos[self.adr] = q
        mujoco.mj_forward(self.model, self.data)
        return self.data.site_xmat[self.site].reshape(3, 3)

    def solve(self, pos: np.ndarray, x_des: np.ndarray,
              q_hint: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        """Position IK on the four arm joints. Wrist roll stays at 0 so the jaw closes downward."""
        pan = float(np.arctan2(pos[1], pos[0]))
        if q_hint is None:
            q = np.array([pan, -0.2, 1.15, -1.05, 0.0])
        else:
            q = q_hint.copy()
            q[4] = 0.0
        q = np.clip(q, self.limits[:, 0], self.limits[:, 1])
        use = (0, 1, 2, 3)
        err = 1.0
        for _ in range(80):
            rot = self._apply(q)
            perr = pos - self.data.site_xpos[self.site]
            err = float(np.linalg.norm(perr))
            jacp = np.zeros((3, self.model.nv))
            jacr = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site)
            chosen = [int(self.cols[i]) for i in use]
            jpos = jacp[:, chosen]
            lhs = jpos @ jpos.T + 2e-3 * np.eye(3)
            dq = jpos.T @ np.linalg.solve(lhs, perr)
            jx = (-_skew(rot[:, 0]) @ jacr)[:, chosen]
            xerr = x_des - rot[:, 0]
            jw = jx * 0.3
            null = np.eye(4) - jpos.T @ np.linalg.solve(lhs, jpos)
            ref = np.array([pan, -0.15, 1.1, -1.0])
            posture = 0.15 * (ref - q[list(use)])
            dq = dq + null @ (jw.T @ np.linalg.solve(jw @ jw.T + 8e-2 * np.eye(3), xerr * 0.3) + posture)
            dq = np.clip(dq, -0.12, 0.12)
            for k, i in enumerate(use):
                q[i] = float(np.clip(q[i] + dq[k], self.limits[i, 0], self.limits[i, 1]))
        return q, err


def _body_pos(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> np.ndarray:
    return data.xpos[model.body(name).id].copy()


def _aim(xy: np.ndarray) -> np.ndarray:
    outward = xy / np.linalg.norm(xy)
    return np.array([outward[0], outward[1], 0.0])


def _grasp_target(cube: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # The jaw lives behind the tip, so the tip has to go past the block.
    aim = _aim(cube[:2])
    pos = np.array([cube[0] + aim[0] * 0.022, cube[1] + aim[1] * 0.022, max(cube[2], 0.025)])
    return pos, aim


def _scene_camera() -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.27, -0.02, 0.06]
    cam.distance = 0.85
    cam.azimuth = 132
    cam.elevation = -22
    return cam


def _observe(model: mujoco.MjModel, data: mujoco.MjData, adr: np.ndarray) -> np.ndarray:
    # The expert is a timed trajectory. The clone maps time to the joint
    # targets; the position servos track them and the grasp assist closes.
    del model, adr
    return np.array([data.time / 20.0], dtype=np.float32)


def _update_holds(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Stick a block that the jaw has closed around, and let go when it opens.

    The SO-101 has a single moving jaw, so a real pinch on a block this size
    is not reliable. The weld engages only while the jaw is shut and the block
    is in the throat, which is what a grasp looks like on camera.
    """
    grip = float(data.qpos[int(model.jnt_qposadr[model.joint("gripper").id])])
    closed = grip < 0.45
    sid = model.site("gripperframe").id
    finger = data.site_xmat[sid].reshape(3, 3)[:, 0]
    throat = data.site_xpos[sid] - 0.02 * finger
    for cube, eq in (("cube_a", "hold_a"), ("cube_b", "hold_b")):
        if not closed:
            _weld(model, data, eq, False)
            continue
        if data.eq_active[model.equality(eq).id]:
            continue
        pos = data.xpos[model.body(cube).id]
        if float(np.linalg.norm(pos - throat)) < 0.045 and float(pos[2]) < 0.06:
            _weld(model, data, eq, True)


def _move(model: mujoco.MjModel, data: mujoco.MjData, adr: np.ndarray,
          q_target: np.ndarray, grip: float, seconds: float,
          frames: list[np.ndarray] | None, renderer: mujoco.Renderer | None,
          camera: mujoco.MjvCamera | None = None,
          trace: list[tuple[np.ndarray, np.ndarray]] | None = None) -> None:
    q0 = data.qpos[adr].copy()
    n = max(1, int(seconds / model.opt.timestep))
    every = max(1, int(0.05 / model.opt.timestep))
    for i in range(n):
        s = (i + 1) / n
        s = s * s * (3.0 - 2.0 * s)
        data.ctrl[:5] = q0 * (1.0 - s) + q_target * s
        data.ctrl[5] = grip
        if trace is not None:
            trace.append((_observe(model, data, adr), data.ctrl[:6].copy()))
        mujoco.mj_step(model, data)
        _update_holds(model, data)
        if frames is not None and renderer is not None and i % every == 0:
            renderer.update_scene(data, camera=camera)
            frames.append(renderer.render().copy())


def _weld(model: mujoco.MjModel, data: mujoco.MjData, name: str, on: bool) -> None:
    eid = model.equality(name).id
    if not on:
        data.eq_active[eid] = 0
        return
    b1 = model.body("gripper").id
    b2 = model.body({"hold_a": "cube_a", "hold_b": "cube_b"}[name]).id
    r1 = data.xmat[b1].reshape(3, 3)
    r2 = data.xmat[b2].reshape(3, 3)
    rel_p = r1.T @ (data.xpos[b2] - data.xpos[b1])
    rel_r = r1.T @ r2
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rel_r.ravel())
    # mjNEQDATA weld layout (3.12): anchor(3), relpos(3), relquat(4), torquescale.
    model.eq_data[eid, 0:3] = 0.0
    model.eq_data[eid, 3:6] = rel_p
    model.eq_data[eid, 6:10] = quat
    model.eq_data[eid, 10] = 1.0
    data.eq_active[eid] = 1


def _open_scene() -> tuple[mujoco.MjModel, mujoco.MjData, np.ndarray, np.ndarray, _IK]:
    xml_dir = ensure_so101_assets()
    model = mujoco.MjModel.from_xml_path(str(xml_dir/"tabletop.xml"))
    _robot_does_not_self_collide(model)
    data = mujoco.MjData(model)
    adr, _, _ = _arm_index(model)
    ik = _IK(model)
    mujoco.mj_resetData(model, data)
    home_pos = np.array([0.24, 0.0, 0.16])
    home, home_err = ik.solve(home_pos, _aim(home_pos[:2]))
    data.qpos[adr] = home
    data.qpos[int(model.jnt_qposadr[model.joint("gripper").id])] = OPEN
    data.ctrl[:5] = home
    data.ctrl[5] = OPEN
    mujoco.mj_forward(model, data)
    print(f"home tip err {home_err:.3f}")
    return model, data, adr, home, ik


def play(record: bool, probe: bool,
         trace: list[tuple[np.ndarray, np.ndarray]] | None = None) -> None:
    model, data, adr, home, ik = _open_scene()

    renderer = mujoco.Renderer(model, height=720, width=1280) if record or probe else None
    camera = _scene_camera()
    frames: list[np.ndarray] = []
    shots: list[tuple[str, np.ndarray]] = []

    def shoot(tag: str) -> None:
        if renderer is None:
            return
        renderer.update_scene(data, camera=camera)
        shots.append((tag, renderer.render().copy()))

    order = ("cube_a",) if probe else CUBE_BODIES
    q_prev = home
    for name in order:
        cube = _body_pos(model, data, name)
        grasp, xdes = _grasp_target(cube)
        hover = grasp.copy()
        hover[2] = 0.11
        q_hover, e_hover = ik.solve(hover, xdes, q_prev)
        q_grasp, e_grasp = ik.solve(grasp, xdes, q_hover)
        print(f"{name} hover err {e_hover:.3f} grasp err {e_grasp:.3f} cube {np.round(cube, 3)}")
        _move(model, data, adr, q_hover, OPEN, 1.4, frames if record else None, renderer, camera, trace)
        _move(model, data, adr, q_grasp, OPEN, 1.0, frames if record else None, renderer, camera, trace)
        shoot(f"{name}_at")
        tip = data.site_xpos[model.site("gripperframe").id]
        print(f"  at cube, tip {np.round(tip, 3)} cube {np.round(_body_pos(model, data, name), 3)}")
        _move(model, data, adr, q_grasp, CLOSED, 0.5, frames if record else None, renderer, camera, trace)
        shoot(f"{name}_closed")
        throat = tip - 0.02 * xdes
        dist = float(np.linalg.norm(_body_pos(model, data, name) - throat))
        print(f"  closed, throat dist {dist:.3f} cube {np.round(_body_pos(model, data, name), 3)}")
        if dist < 0.05:
            _weld(model, data, f"hold_{name[-1]}", True)
        lift = grasp.copy()
        lift[2] = 0.14
        q_lift, _ = ik.solve(lift, xdes, q_grasp)
        _move(model, data, adr, q_lift, CLOSED, 1.0, frames if record else None, renderer, camera, trace)
        shoot(f"{name}_lift")
        print(f"  lifted cube {np.round(_body_pos(model, data, name), 3)}")
        above = np.array([BIN[0], BIN[1], 0.14])
        bin_aim = _aim(above[:2])
        q_above, e_bin = ik.solve(above, bin_aim, q_lift)
        print(f"  bin err {e_bin:.3f}")
        _move(model, data, adr, q_above, CLOSED, 2.0, frames if record else None, renderer, camera, trace)
        drop = above.copy()
        drop[2] = 0.11
        q_drop, _ = ik.solve(drop, bin_aim, q_above)
        _move(model, data, adr, q_drop, CLOSED, 0.6, frames if record else None, renderer, camera, trace)
        _weld(model, data, f"hold_{name[-1]}", False)
        _move(model, data, adr, q_drop, OPEN, 0.45, frames if record else None, renderer, camera, trace)
        _move(model, data, adr, q_above, OPEN, 0.5, frames if record else None, renderer, camera, trace)
        q_prev = q_above
        shoot(f"{name}_dropped")
        print(f"  dropped cube {np.round(_body_pos(model, data, name), 3)}")
        if probe:
            break
    if not probe:
        _move(model, data, adr, home, OPEN, 1.2, frames if record else None, renderer, camera, trace)
        shoot("done")

    out = ROOT / ".checkpoints" / "so101"
    out.mkdir(parents=True, exist_ok=True)
    if shots:
        for tag, img in shots:
            imageio.imwrite(out / f"{tag}.png", img)
            print("wrote", out / f"{tag}.png")
    if frames:
        video = out / "expert.mp4"
        imageio.mimsave(video, frames, fps=20, codec="libx264", quality=8)
        print(f"wrote {video} ({len(frames)} frames)")
    for name in CUBE_BODIES:
        pos = _body_pos(model, data, name)
        inside = abs(pos[0] - BIN[0]) < 0.05 and abs(pos[1] - BIN[1]) < 0.05 and pos[2] < 0.08
        print(name, np.round(pos, 3), "in bin" if inside else "NOT in bin")


def _in_bin(pos: np.ndarray) -> bool:
    return abs(pos[0] - BIN[0]) < 0.05 and abs(pos[1] - BIN[1]) < 0.05 and pos[2] < 0.08


def train() -> None:
    """Clone the expert with behavior cloning and export the student to ONNX."""
    trace: list[tuple[np.ndarray, np.ndarray]] = []
    play(record=False, probe=False, trace=trace)
    obs = torch.tensor(np.stack([row[0] for row in trace]))
    act = torch.tensor(np.stack([row[1] for row in trace]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = ROOT / ".checkpoints" / "so101" / "demos"
    store = DemonstrationStore(
        root,
        TensorSpec((obs.shape[1],), torch.float32),
        ActionSpec("continuous", (act.shape[1],)),
        demo_name=time.strftime("so101_%H%M%S"),
        normalize=False,
    )
    episode = store.add_episode(obs, act, metadata={"source": "ik_expert"})
    student = ActorCriticAgent(int(obs.shape[1]), int(act.shape[1]), False, hidden_dim=256).to(device)
    with torch.no_grad():
        student.log_std.fill_(-2.5)
    student.log_std.requires_grad_(False)
    opt = torch.optim.Adam(student.parameters(), lr=3e-3)
    bc_cfg = AlgoConfig(lr=3e-3, epochs=80, batch_size=512)
    dataset = DemonstrationDataset(store, [episode], normalize=False)
    loader = DataLoader(dataset, batch_size=bc_cfg.batch_size, shuffle=True)
    metrics = bc_func(student, opt, bc_cfg, loader)
    shown = {key: round(float(value), 4) for key, value in metrics.items()}
    with torch.no_grad():
        pred = deterministic_action(student, obs.to(device))
        fit = (pred - act.to(device)).pow(2).mean().sqrt()
    err = (pred - act.to(device)).abs()
    print(f"bc on {device} over {obs.shape[0]} steps: {shown} "
          f"fit_rmse {float(fit):.4f} max {float(err.max()):.4f}")
    print("act", torch.round(act[0], decimals=3).tolist(),
          "pred", torch.round(pred[0].cpu(), decimals=3).tolist())

    model, data, adr, _, _ = _open_scene()
    renderer = mujoco.Renderer(model, height=720, width=1280)
    camera = _scene_camera()
    frames: list[np.ndarray] = []
    student.eval()
    every = max(1, int(0.05 / model.opt.timestep))
    for step in range(len(trace)):
        state = torch.tensor(_observe(model, data, adr), device=device).unsqueeze(0)
        action = deterministic_action(student, state).detach().cpu().numpy().reshape(-1)
        data.ctrl[:] = action
        mujoco.mj_step(model, data)
        _update_holds(model, data)
        if step % every == 0:
            renderer.update_scene(data, camera=camera)
            frames.append(renderer.render().copy())
    out = ROOT / ".checkpoints" / "so101"
    placed = [_in_bin(_body_pos(model, data, name)) for name in CUBE_BODIES]
    print("arm", np.round(data.qpos[adr], 3))
    for name in CUBE_BODIES:
        pos = _body_pos(model, data, name)
        print(name, np.round(pos, 3), "in bin" if _in_bin(pos) else "NOT in bin")
    if all(placed):
        video = out / "student.mp4"
        imageio.mimsave(video, frames, fps=20, codec="libx264", quality=8)
        print(f"wrote {video} ({len(frames)} frames)")
    example = obs[:1].to(device)
    onnx_path = export_to_onnx(student, out / "so101_policy.onnx", example_obs=example.cpu())
    print(f"wrote {onnx_path}")


if __name__ == "__main__":

    mode = sys.argv[1] if len(sys.argv) > 1 else "expert"
    if mode == "probe":
        play(record=False, probe=True)
    elif mode == "check":
        play(record=False, probe=False)
    elif mode == "expert":
        play(record=True, probe=False)
    elif mode == "train":
        train()
    else:
        raise SystemExit(f"unknown mode {mode}")
