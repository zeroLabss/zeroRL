"""Live session: a sentence in, the ALOHA arms do the task, the window stays open.

The 3D view is the MuJoCo window. Drag to look around the two arms while
they move. The policy does not use that view. It reads the fixed overhead
camera and the 14 joint positions, then sends absolute joint targets.

Commands, typed in French while the window is open:

- ``passe le cube`` — right arm picks up the red cube and hands it to the left gripper
- ``passe le cube ailleurs`` — same task, cube in another place
- ``repos`` — arms back to the home pose
- ``quitter``

``--command`` runs one sentence and exits. That is how the session is checked
without a person at the keyboard. The published ACT checkpoint is
``lerobot/act_aloha_sim_transfer_cube_human``.
"""

import argparse
import queue
import threading
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

from aloha_sim import AlohaSim

REPO = "lerobot/act_aloha_sim_transfer_cube_human"
# Seeds that succeed in the checkpoint's published 500-episode log.
# 1001 also succeeds in this MuJoCo port.
SEEDS = (1001, 1002, 1003, 1004, 1006, 1007, 1008)
STAGES = {
    1: "Le bras droit touche le cube.",
    2: "Le cube est soulevé.",
    3: "Le cube touche la main gauche.",
    4: "C'est passé. Le cube est dans la main gauche, au-dessus de la table.",
}
GUIDE = """
zeroRL — session en direct

La fenêtre reste ouverte. Cliquez dedans et faites glisser la souris pour tourner autour des bras.
La politique regarde la caméra fixée au-dessus de la table, puis elle choisit les articulations.

Écrivez une phrase, puis Entrée :
  passe le cube
  passe le cube ailleurs
  repos
  quitter
""".strip()


def _observation(obs: dict) -> dict[str, torch.Tensor]:
    image = torch.from_numpy(np.ascontiguousarray(obs["pixels"]["top"]))
    image = image.permute(2, 0, 1).contiguous().float().div_(255.0)
    state = torch.from_numpy(np.ascontiguousarray(obs["agent_pos"])).float()
    return {"observation.images.top": image, "observation.state": state}


def _interpret(line: str) -> str:
    text = line.strip().lower()
    if text in {"q", "quit", "quitter", "exit"}:
        return "quit"
    if any(word in text for word in ("aide", "help", "?")):
        return "help"
    if any(word in text for word in ("repos", "reset", "home")):
        return "home"
    if any(word in text for word in ("ailleurs", "autre", "nouveau", "nouvelle", "bouge")):
        return "again"
    if any(word in text for word in ("lot", "ordre", "série", "serie", "fabrique")):
        return "lot"
    if any(word in text for word in ("passe", "cube", "donne", "transfert", "transfer", "go")):
        return "transfer"
    if text in {"stop", "arrête", "arrete"}:
        return "stop"
    return "unknown"


def _frame_camera(viewer: mujoco.viewer.Handle) -> None:
    viewer.cam.lookat[:] = (0.0, 0.5, 0.12)
    viewer.cam.distance = 1.15
    viewer.cam.azimuth = 90
    viewer.cam.elevation = -28


class Session:
    def __init__(self, device: str) -> None:
        self.device = device
        self.policy = ACTPolicy.from_pretrained(REPO)
        self.policy.to(device)
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            self.policy.config,
            pretrained_path=REPO,
            preprocessor_overrides={"device_processor": {"device": device}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
        self.env = AlohaSim("transfer_cube")
        self.seed_index = 0
        self._place(SEEDS[0])

    def _place(self, seed: int) -> None:
        self.seed = seed
        self.obs, _ = self.env.reset(seed=seed)
        self.policy.reset()
        cube = self.env.data.qpos[-7:-4]
        print(f"Cube sur la table, position {cube[0]:+.2f} {cube[1]:+.2f}.", flush=True)

    def home(self) -> None:
        self._place(self.seed)
        print("Les bras sont au repos.", flush=True)

    def elsewhere(self) -> None:
        self.seed_index = (self.seed_index + 1) % len(SEEDS)
        self._place(SEEDS[self.seed_index])

    def begin(self, seed: int) -> None:
        self.seed_index = SEEDS.index(seed)
        self._place(seed)

    def step_policy(self) -> tuple[float, bool]:
        """One control step. Returns the stage reward and whether the handoff is done."""
        action = self.postprocessor(self.policy.select_action(self.preprocessor(_observation(self.obs))))
        command = action.detach().float().cpu().numpy().reshape(-1)
        self.obs, reward, terminated, _, info = self.env.step(command)
        return float(reward), bool(terminated or info["is_success"])

    def transfer(self, viewer: mujoco.viewer.Handle | None, commands: queue.Queue[str]) -> str:
        self.policy.reset()
        print("La politique regarde la table et commence.", flush=True)
        announced = 0
        started = time.perf_counter()
        success = False
        for step in range(self.env.max_steps):
            if viewer is not None and not viewer.is_running():
                return "quit"
            incoming = _drain(commands)
            if "quit" in incoming:
                print("Session fermée.", flush=True)
                return "quit"
            if "stop" in incoming:
                print("Arrêté.", flush=True)
                return "stop"
            action = self.postprocessor(self.policy.select_action(self.preprocessor(_observation(self.obs))))
            command = action.detach().float().cpu().numpy().reshape(-1)
            self.obs, reward, terminated, _, info = self.env.step(command)
            level = int(reward)
            if level > announced:
                for stage in range(announced + 1, level + 1):
                    if stage in STAGES:
                        print(STAGES[stage], flush=True)
                announced = level
            if viewer is not None:
                viewer.sync()
            if terminated or info["is_success"]:
                success = True
                break
            elapsed = time.perf_counter() - started
            target = (step + 1) * 0.02
            if elapsed < target:
                time.sleep(target - elapsed)
        seconds = time.perf_counter() - started
        if success:
            print(f"Tâche réussie en {seconds:.1f} s. Tournez autour de la scène pour la montrer.", flush=True)
            return "ok"
        print(f"La tentative s'arrête après {seconds:.1f} s, récompense {announced}/4.", flush=True)
        print("Écrivez « passe le cube ailleurs » pour un autre essai.", flush=True)
        return "fail"

    def close(self) -> None:
        self.env.close()


def _drain(commands: queue.Queue[str]) -> set[str]:
    found: set[str] = set()
    while True:
        try:
            found.add(_interpret(commands.get_nowait()))
        except queue.Empty:
            return found


def _listen(commands: queue.Queue[str]) -> None:
    while True:
        try:
            line = input("\n> ")
        except EOFError:
            commands.put("quitter")
            return
        commands.put(line)


def main() -> None:
    parser = argparse.ArgumentParser(description="Session ALOHA en direct")
    parser.add_argument("--command", default=None, help="une phrase, puis la session se ferme")
    parser.add_argument("--no-window", action="store_true", help="sans fenêtre, pour vérifier un essai")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    session = Session(device)
    viewer = None if args.no_window else mujoco.viewer.launch_passive(session.env.model, session.env.data)
    if viewer is not None:
        _frame_camera(viewer)
        viewer.sync()

    commands: queue.Queue[str] = queue.Queue()
    try:
        if args.command is not None:
            _run_one(session, viewer, _interpret(args.command), commands)
            return
        print(GUIDE, flush=True)
        threading.Thread(target=_listen, args=(commands,), daemon=True).start()
        while viewer is None or viewer.is_running():
            try:
                line = commands.get(timeout=0.05)
            except queue.Empty:
                if viewer is not None:
                    viewer.sync()
                continue
            if not _run_one(session, viewer, _interpret(line), commands):
                break
            if viewer is not None:
                viewer.sync()
    finally:
        if viewer is not None:
            viewer.close()
        session.close()


def _run_one(
    session: Session,
    viewer: mujoco.viewer.Handle | None,
    action: str,
    commands: queue.Queue[str],
) -> bool:
    """Run one command. Return False when the session should close."""
    if action == "quit":
        return False
    if action == "help":
        print(GUIDE, flush=True)
    elif action == "home":
        session.home()
    elif action == "again":
        session.elsewhere()
        return session.transfer(viewer, commands) != "quit"
    elif action == "transfer":
        return session.transfer(viewer, commands) != "quit"
    elif action == "lot":
        print("Le lot de pièces se lance dans la console : examples/indabax_console.py", flush=True)
    elif action == "stop":
        print("Rien n'est en cours.", flush=True)
    else:
        print("Phrase non reconnue. « passe le cube », « passe le cube ailleurs », « repos », « quitter ».", flush=True)
    return True


if __name__ == "__main__":
    main()
