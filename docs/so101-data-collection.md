# Design: SO-101 manipulation data collection

**Date:** 2026-11-30  
**ClickUp:** [1245xawk96r](https://app.clickup.com/t/90152569530/1245xawk96r)  
**Related:** [Imitation Learning Integration](https://app.clickup.com/t/1245xawk96k) (BC / DAgger)  
**Status:** Research + smoke-check complete (no zeroRL code in this task)  
**Robot docs:** [LeRobot SO-101](https://huggingface.co/docs/lerobot/so101)

## Goal

Find and validate public datasets of **manipulation tasks** for the SO-101 robot (Hugging Face and related sources), ready to feed future imitation learning in zeroRL. Produce:

1. Curated shortlists: **train IL** vs **eval/bench** (separate to avoid leakage)
2. Smoke-check evidence on 2 representative datasets (1 real, 1 sim)

## Decisions

| Topic | Choice |
|-------|--------|
| Deliverable | Inventory spec + smoke-check of 2 datasets |
| Downstream use | Train IL (BC/DAgger) **and** eval/bench shortlists |
| Domain | Mix real teleop + simulation |
| Licenses | Prefer Apache-2.0 / MIT; CC-BY allowed if needed; **exclude CC-BY-NC** from shortlists |
| Modalities | List vision + state + action; smoke-check datasets that include cameras |
| Code in zeroRL | **Out of scope** (loaders / BC orchestrator = IL task) |

## Non-goals

- Full Hub crawl / automated scraper
- Downloading full video corpora for every candidate
- Integrating LeRobot loaders into `zerorl/`
- Training BC / DAgger
- Using gated datasets unless access + per-source licenses are verified

## Selection criteria

**Include (train) when:**
- Embodiment SO-101 or clearly compatible SO-100 follower (same 6-DoF joint layout)
- Manipulation task (pick-place, cleanup, stack, etc.)
- Licence Apache-2.0 / MIT (CC-BY only as fallback)
- LeRobotDataset format with `action` + `observation.state` (cameras optional but preferred)
- Enough volume: **≥ ~20 episodes** (ignore `so101_test*` noise)

**Eval/bench when:**
- Documented multi-task protocol and/or held-out evaluation trajectories
- Kept **off** the primary train shortlist

**Exclude:**
- 1–5 episode toy repos
- Non-commercial licences (e.g. CC-BY-NC DecisionFacts sets) from official shortlists
- Aggregates that mix unknown licences without a clear per-source map

## Shortlist — train IL

| Dataset | Domain | Episodes / frames | Licence | Notes |
|---------|--------|-------------------|---------|-------|
| [lerobot/svla_so101_pickplace](https://huggingface.co/datasets/lerobot/svla_so101_pickplace) | real | 50 / 11 939 | Apache-2.0 | Official-ish LeRobot pick-place. **`robot_type`: `so100_follower`** despite name (compatible 6D joints). Cams: `up`, `side`. v3.0 |
| [youliangtan/so101-table-cleanup](https://huggingface.co/datasets/youliangtan/so101-table-cleanup) | real | 80 / 47 513 | Apache-2.0 | `so101_follower`, 4 tasks, cams `front`/`wrist`. Hub card text can under-report episode count — trust `meta/info.json` |
| [1006labs/so101-table-clean-mujoco](https://huggingface.co/datasets/1006labs/so101-table-clean-mujoco) | sim | 14 413 / ~2.0M | Apache-2.0 | MuJoCo scripted + DAgger expert, `so101_follower`, cams `front`/`wrist`, v2.1. Large (videos heavy) |
| [Cache-SCA/SO101-teleop_stack_RGBblock_on_bluedish_100epi_more](https://huggingface.co/datasets/Cache-SCA/SO101-teleop_stack_RGBblock_on_bluedish_100epi_more) | real | 100 / 22 522 | Apache-2.0 | RGB block stack, 10 fps, cams `left_wrist`/`top`, `robot_type`: `so_follower`, v3.0 |

**Volume fallback (verify before use):**
- [lerobot/community_dataset_v3](https://huggingface.co/datasets/lerobot/community_dataset_v3) — community aggregate; filter by robot/task/licence
- [dongyoonkim/so101-pi05-base-dataset](https://huggingface.co/datasets/dongyoonkim/so101-pi05-base-dataset) — ~150 sources unified; **gated**; only if access + licence chain OK

## Shortlist — eval / bench

| Dataset | Licence | Notes |
|---------|---------|-------|
| [armnet/armnetbench_v01_lerobot_so101](https://huggingface.co/datasets/armnet/armnetbench_v01_lerobot_so101) | Apache-2.0 | 8 single-arm tasks; teleop refs + policy eval trajectories; LeRobot v3.0 |
| [armnet/armnetbench_v01_lerobot_bimanual_so101](https://huggingface.co/datasets/armnet/armnetbench_v01_lerobot_bimanual_so101) | Apache-2.0 | Optional bimanual variant (**action/state dim 12**, not 6) |

Do **not** train BC on ArmnetBench eval trajectories if those splits are used for reported metrics.

## Format caveats (important for IL)

- **Camera key names differ** across datasets (`up`/`side` vs `front`/`wrist` vs `left_wrist`/`top`) — any future loader must map keys, not hardcode one layout
- **LeRobot v2.1 vs v3.0** path layouts differ (`episode_*.parquet` vs `file-*.parquet`)
- **`robot_type` strings vary** (`so101_follower`, `so100_follower`, `so_follower`) — treat as labels; check action/state dim (**6** single-arm, **12** bimanual ArmnetBench) and joint name lists
- Joint units: typically degrees + gripper 0–100 in LeRobot SO docs; confirm per dataset README when mixing real/sim

## Smoke-check results (2026-11-30)

Method: download `meta/info.json` + **first parquet only** via `huggingface_hub` (no full video download). Artifacts under `.data/so101-smoke/` (local, not for git).

### 1. `lerobot/svla_so101_pickplace` (real) — PASS

| Check | Result |
|-------|--------|
| Licence | Apache-2.0 |
| Episodes / frames | 50 / 11 939 |
| `robot_type` | `so100_follower` (name says so101) |
| Action / state | shape `[6]`, float32 |
| Cameras in meta | `observation.images.up`, `observation.images.side` (480×640) |
| Parquet load | `data/chunk-000/file-000.parquet`, 11 939 rows; columns include `action`, `observation.state` |
| Sample shapes | action `[6]`, state `[6]` |

### 2. `1006labs/so101-table-clean-mujoco` (sim) — PASS

| Check | Result |
|-------|--------|
| Licence | Apache-2.0 |
| Episodes / frames | 14 413 / 2 043 077 |
| `robot_type` | `so101_follower` |
| Action / state | shape `[6]`, float32 |
| Cameras in meta | `observation.images.front`, `observation.images.wrist` |
| Parquet load | `data/chunk-000/episode_000000.parquet`, 166 rows; `action`/`observation.state` OK |
| Sample shapes | action `[6]`, state `[6]` |

**Not verified in smoke:** video decode / frame sync (deferred until IL loader work).

## Recommended next steps (outside this task)

1. Prefer **train starter set**: `svla_so101_pickplace` (small real) + subset of `so101-table-clean-mujoco` (sim volume)
2. Hold **ArmnetBench** for eval protocols only
3. On IL task: define a thin LeRobot → tensor batch adapter with camera-key remapping
4. Optionally smoke-check one video key when BC vision path is designed

## Out of shortlist (examples)

- `DecisionFacts/Physical_AI_SO101_*` — CC-BY-NC
- Most `*/so101_test*` — too few episodes
- Gated aggregates without verified licence chain
