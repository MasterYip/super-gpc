# PredActorV2 tooling for the super-gpc port

- `render_getdown.py`: renders exported get-down CoLA checkpoints in native MuJoCo with the bundle's own
  `policy.py` + ONNX model (same starts, pushes and controller as `get_down_export.closed_loop_check`).
  `--eval-starts` replays the 144 seeded evaluation starts (16 bank states x 9 pushes, as `get_down.eval_starts`),
  records every outcome and renders a random sample of failures and successes.
- `check_robotspec.py`: asserts that every width, slice, body index and height the default robot
  (`SGPC_ROBOT=dollhouse_g1`) now takes from its `RobotSpec` equals the literal it replaced; `--mjcf`
  also resolves the names against the pinned MJCF and builds the env configs (CPU, no simulation).

Run from the repo root with `uv run python tools/predactor/render_getdown.py --help`.

## Data (`tools/predactor/data/`)
Prepared-motion builders for the three robots from the BONES-SEED G1 CSV archive; see `docs/predactor/data_recipe.md`.
`bones_to_sgpc.py` + `add_clips.py` (Dollhouse G1 27), `bones_to_sgpc_g1_29.py` (Unitree G1 29), and the RP1 chain
`bones_to_r2r_csv.py` → `r2r.sh` → `rp1_motions.py motion --floor` → `rp1_to_sgpc.py` (+ `qa_rp1.py`). The RP1 scripts
keep the absolute paths of our hosts (R2R / PartyMimic checkouts, RP1 MJCF); adjust them for another machine.
