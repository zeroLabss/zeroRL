"""Imitation learning: PPO expert -> demonstrations -> BC -> DAgger.

Phase 1 trains a PPO expert on Pusher-v5 (MuJoCo arm manipulation) with
normalize=True, so the expert acts on normalized observations.
Phase 2 rolls that expert out with collect_expert_demos, storing the PROCESSED
observations the expert saw; the store declares normalize=True to match.
Phase 3 fits a student with bc_func on the expert episodes, then runs DAgger
rounds: the STUDENT acts and the EXPERT labels the same states via
collect_dagger_round, and the student is re-fit on the whole aggregate after
each round.
Phase 4 scores expert / bc-only / dagger student with evaluate_policy on
identical seeds, so the DAgger gain (or lack of it) is visible directly.

Pusher's reward is distance-shaped (all returns negative): compare the rows
rather than reading them absolute. BC success means student ~= expert.

Weights & Biases is OPT-IN: nothing is transmitted externally by default and
the example runs without the optional `wandb` package. Enable logging with
ZERORL_USE_WANDB=1 (requires `pip install wandb`).
"""

import copy
import importlib.util
import os
import time
import uuid
import torch
from torch.utils.data import DataLoader
from zerorl.algorithms.bc.bc import bc_func
from zerorl.algorithms.ppo import easy_train_ppo
from zerorl.config import AlgoConfig, TrainConfig
from zerorl.helpers.factory import ActorCriticAgent
from zerorl.logger import create_logger
from zerorl.demonstration import (
    ActionSpec,
    DemonstrationDataset,
    DemonstrationStore,
    TensorSpec)
from zerorl.functions import (
    collect_dagger_round,
    collect_expert_demos,
    evaluate_policy,
    get_obs_act,
    set_seed,
    vectorize_env,
    try_agent)

ENV = "Pusher-v5"
DEMO_ROOT = ".checkpoints/bc_demos"
EVAL_SEEDS = [0, 1, 2, 3, 4]
SEED = 22
DAGGER_ROUNDS = 3
EPISODES = 80

# W&B is explicitly opt-in (spec §11): no config or metrics leave the machine
# unless the user sets ZERORL_USE_WANDB=1. If they do and the optional
# package is missing, fail with an actionable message instead of a traceback
# from deep inside the logger.
USE_WANDB = os.environ.get("ZERORL_USE_WANDB", "").strip().lower() in \
    {"1", "true", "yes"}
if USE_WANDB and importlib.util.find_spec("wandb") is None:
    raise ImportError(
        "ZERORL_USE_WANDB=1 but the optional 'wandb' package is not "
        "installed. Install it (uv pip install wandb) or unset "
        "ZERORL_USE_WANDB to run locally without external logging.")

# ---- Phase 1: train the expert ------------------------------------------------
cfg = TrainConfig(
    model_name="BC-expert",
    project_name="bc_pusher",
    timestamp=2_000_000,
    num_envs=4,
    normalize=True,   # the normalizer is what makes phase 2 non-trivial
    device=torch.device("cpu"))
algo_cfg = AlgoConfig()
print(f"[1/4] PPO expert: {cfg.timestamp:,} steps on {cfg.num_envs} envs "
      f"({cfg.num_update} updates)", flush=True)
trainer = easy_train_ppo(ENV, cfg, algo_cfg, seed=SEED)
trainer.train(use_wandb=USE_WANDB)
expert, normalizer = trainer.agent, trainer.normalizer
print(f"[1/4] done: normalizer={'on' if normalizer is not None else 'off'}",flush=True)

# ---- Phase 2: collect demonstrations ---------------------------------------
probe = vectorize_env(ENV, num_envs=1)
obs_dim, act_dim, obs_n, act_n, is_discrete = get_obs_act(probe)
probe.close()

# The store APPENDS within a run (episode ids are len(manifest)+1), and a
# shared root would silently train BC on stale episodes from an earlier run.
# Give every execution its own directory instead of deleting the shared root:
# runs then never mix, and an interrupted run stays inspectable.
RUN_ID = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
DEMO_RUN_ROOT = f"{DEMO_ROOT}/{RUN_ID}"
store = DemonstrationStore(
    DEMO_RUN_ROOT,
    TensorSpec(obs_dim, torch.float32),
    ActionSpec("continuous", act_dim),
    demo_name="pusher_expert",
    normalize=normalizer is not None)

print(f"[2/4] collecting {EPISODES} expert episodes", flush=True)
collect_expert_demos(
    ENV, expert, store,
    source="ppo_expert", seed=SEED,
    episodes=EPISODES, max_steps=100,  # Pusher's own episode limit
    normalizer=normalizer,
)
print(f"[2/4] done: {store.stats()}", flush=True)

# ---- Phase 3: BC, then DAgger rounds --------------------------------
total_epochs = 0
log = create_logger(cfg, algo_cfg, use_wandb=USE_WANDB)
set_seed(SEED + 1, 1)
student = ActorCriticAgent(obs_n, act_n, is_discrete, hidden_dim=64).to(cfg.device)
bc_cfg = AlgoConfig(lr=1e-4, epochs=50)  # bc_func reads epochs only
opt = torch.optim.Adam(student.parameters(), lr=bc_cfg.lr)

def fit(ids: list[str]) -> float:
    # normalize=True must repeat the store's declaration: the student
    # trains on exactly the scale the expert acted on.
    global total_epochs
    ds = DemonstrationDataset(store, ids, normalize=normalizer is not None)
    dl = DataLoader(ds, batch_size=algo_cfg.batch_size, shuffle=True)
    loss = float(bc_func(student, opt, bc_cfg, dl, log=log, step_offset=total_epochs)["loss"])
    total_epochs += bc_cfg.epochs
    return loss

seed_ids = store.list_episodes(source="ppo_expert")
print(f"[3/4] BC round 0 on {len(seed_ids)} expert episodes", flush=True)
print(f"loss {fit(seed_ids):.4f}", flush=True)
bc_only = copy.deepcopy(student)   # snapshot for the round-0 comparison
for k in range(DAGGER_ROUNDS):
    print(f"[3/4] DAgger round {k}: learner acts, expert labels", flush=True)
    collect_dagger_round(
        ENV, student, expert, store,
        device=cfg.device, dagger_round=k,
        seed=SEED + 100 * (k + 1),
        episodes=EPISODES, max_steps=100,   # Pusher's own limit
        normalizer=normalizer,
    )
    ids = store.list_episodes()   # aggregate: expert + every round so far
    print(f"re-BC on {len(ids)} episodes -> loss {fit(ids):.4f}",flush=True)
print(f"[3/4] done: {store.stats()}", flush=True)

# ---- Phase 4: compare ------------------------------------------------
print("[4/4] evaluating expert / bc-only / dagger student", flush=True)
for name, ag in (("expert", expert), ("bc-only", bc_only),
                 (f"dagger({DAGGER_ROUNDS})", student)):
    r = evaluate_policy(ENV, ag, EVAL_SEEDS, normalizer, False, cfg.device)
    print(f"  {name:12s} {r['mean']:9.1f} +- {r['std']:.1f}  "
          f"returns={['%.1f' % x for x in r['returns']]}", flush=True)

log.close()
trainer.try_agent(gif_path = "./expert")
try_agent(ENV, student, cfg, gif_path = "./student.gif")
