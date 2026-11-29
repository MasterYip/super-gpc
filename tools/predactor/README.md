# PredActorV2 tooling for the super-gpc port

- `render_getdown.py`: renders exported get-down CoLA checkpoints in native MuJoCo with the bundle's own
  `policy.py` + ONNX model (same starts, pushes and controller as `get_down_export.closed_loop_check`).
  `--eval-starts` replays the 144 seeded evaluation starts (16 bank states x 9 pushes, as `get_down.eval_starts`),
  records every outcome and renders a random sample of failures and successes.
- `check_robotspec.py`: asserts that every width, slice, body index and height the default robot
  (`SGPC_ROBOT=dollhouse_g1`) now takes from its `RobotSpec` equals the literal it replaced; `--mjcf`
  also resolves the names against the pinned MJCF and builds the env configs (CPU, no simulation).

Run from the repo root with `uv run python tools/predactor/render_getdown.py --help`.
