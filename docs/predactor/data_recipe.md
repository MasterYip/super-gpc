# PredActorV2 data recipe for super-gpc (BONES-SEED, no Dollhouse datasets)

The Dollhouse prepared datasets (`dollhouserobotics/*` on Hugging Face) are private. We build the prepared motion
directories ourselves from the public BONES-SEED G1 CSV archive, for three robots, with the same clip list for all of
them. Scripts are in `tools/predactor/data/`. All outputs use the prepared-motion format the motion library reads
(`qpos.npy` (T, 7+NJ), `qvel.npy` (T, 6+NJ), `clips.json`, `manifest.json`), 50 Hz, joints in action order.

## Source
- `bones-studio/seed` G1 archive `g1.tar.gz` (23.5 GB, 142 220 Unitree G1 29-DoF CSVs at 120 fps, sha256 `52580ea8bced72ea…`),
  plus its `local-changes/g1/` override. CSV columns: `Frame`, root translate X/Y/Z (cm), root rotate X/Y/Z
  (ZYX Euler, deg), 29 joint angles (deg).
- Upstream `docs/removed-shaking-motions.csv` (173 BONES-SEED clips removed for convulsing / acted shaking).

## Per-clip conversion (all robots)
cm → m; ZYX Euler (deg) → WXYZ quaternion; deg → rad; resample 120 → 50 Hz (linear for positions / joints, slerp for
orientation); velocities as in `motion_library.resample_shard`: central differences for linear and joint velocities,
body-frame quaternion-log differences for angular velocity. Clips with a one-frame joint jump ≥ 1.5 rad or shorter
than 1 s are dropped (`bones_to_sgpc.py`, `convert`).

## Clip list
1. Random 50 h subset of source groups (a take and its `_M` mirror stay together), seed 0 → 24 705 clips
   (`bones_to_sgpc.py --hours 50 --seed 0`, the `bones_g1_27_50h` set).
2. Plus the get-down AMP reference takes `spread_out_R_001__A428 / A428_M / A430 / A430_M` (the random subset had only
   A429 / A429_M) → `bones_g1_27_50h_v2`, 24 709 clips, 50.02 h (`add_clips.py`).
3. Minus the clips in `docs/removed-shaking-motions.csv` (35 of them are in the list) → **24 674 clips, 49.96 h**. This is the
   clip list of the G1-29 and RP1 sets below (the G1-27 v2 set predates the upstream list and still contains them).

## Robots
| Set | Robot (`SGPC_ROBOT`) | Joints | How | Clips / h | qpos / qvel / clips sha256 (16) |
|---|---|---|---|---|---|
| `bones_g1_27_50h_v2` | `dollhouse_g1` (27, head) | 29 → 27: drop wrist pitch / yaw, head pan / tilt = 0 | `bones_to_sgpc.py` + `add_clips.py` | 24 709 / 50.02 | `d3c9ab0c7707e125` / `dbadf8cf6deee4de` / `864d4404912f7717` |
| `bones_g1_29_50h_v2` | `unitree_g1_29` (29, headless) | all 29 in CSV order (= MJLab `unitree_g1` order) | `bones_to_sgpc_g1_29.py --subset-from <g1_27 v2> --exclude-csv docs/removed-shaking-motions.csv` | 24 674 / 49.96 | `a5ff024b7f265fb6` / `077d57379cc08b15` / `070c9a652aef41e9` |
| `bones_rp1_28_50h_v2` | `rp1_28` (28, headless) | R2R retarget G1 → RP1 (below) | `bones_to_r2r_csv.py` → `r2r.sh` → `rp1_motions.py motion --floor` → `rp1_to_sgpc.py` | 24 674 / 49.96 | `b69dba2079ab4025` / `930e4c98495ffd65` / `44f14d521a211b4a` |

### RP1 retargeting
- human-humanoid-tools R2R pinned at `ed8b350` (the version PartyMimic uses), `batch_r2r_retarget.py --source-robot g1
  --target-robot rp1 --profile mimic --backend newton --ik-iterations 24`, zero-pose calibration from PartyMimic's
  `assets/hhtools_robots/rp1`, 50 fps in and out (`r2r.sh`). Input CSVs: root position (m), WXYZ quaternion, 29 G1 joints
  in G1 MJCF order at 50 Hz (`bones_to_r2r_csv.py`; the four get-down takes were written from the G1-29 all-clips cache,
  identical to the streamed conversion to 6e-7).
- R2R skips any folder containing `object_*.csv` (it treats it as an interaction scene); the ten BONES
  `object_looking_at_*` clips were renamed `bones_object_*` for the run and renamed back.
- `rp1_motions.py motion --floor`: MuJoCo FK on the RP1 MJCF (`rp1_28dof_mjlab/rp1_28dof.xml`, sha256 `744311192e9a8ecf…`)
  and PartyMimic's constant per-clip root-height floor fix (median +0.41 cm; clips on the floor or upside down are lifted
  back above it).
- QA (`qa_rp1.py`): 0 joint-limit frames, FK error < 1e-6 m; 253 clips have frames more than 2 cm below the floor (worst
  −15 cm). 63 clips use props (root above 1.25 m: boxes, stairs, ladders); they are flagged, not removed.
- Clip names, order and metadata are copied from the G1 set, so the three robots train on the same motions.

## Known gaps vs the Dollhouse data
- No `bones-floor` / `g1-getups` sets: a random 50 h subset holds few floor motions (lying, rolling, getting up). This is
  the likely cause of the get-down CoLA oscillating between lying down and standing still on the G1 (PredActorV2 X-0116).
- Our G1-27 set is retargeted by dropping joints from the Unitree 29-DoF CSV, not by Dollhouse's own retargeting / cleaning.
- RP1 get-down references: `spread_out_R_001__A428_M` re-rises above the lying gate while rolling after R2R, so the RP1
  uses the A429 / A430 pairs only (`RobotSpec.GETDOWN_REFERENCE_CLIPS`).
