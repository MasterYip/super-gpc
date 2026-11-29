"""Render get-down CoLA checkpoints to MP4 in native MuJoCo (T-0118 diagnostic; not part of super-gpc).

Uses the exported bundle's own policy.py + ONNX model exactly as get_down_export.closed_loop_check does (same start
states, pushes and controller), and renders frames. Each rollout is one tile; several checkpoints/starts/pushes go into
one grid video with labels. Prints per-rollout peak floor force and final torso height as JSON.

usage: render_getdown.py --run-dir RUN --iters 2000,2200 --out OUT.mp4 [--starts stand,walking forward] [--pushes stand,fwd_1]
       [--seconds 6] [--width 480 --height 360]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from super_gpc.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
from super_gpc.tasks.get_down.rl import get_down_export as X
from super_gpc.tasks.get_down.rl.get_down import load_bank, push_conditions
from super_gpc.tasks.tracking.rl import export as E
from super_gpc.tasks.tracking.rl import stage2_export as S2
from super_gpc.tasks.tracking.tracking_env_cfg import DECIMATION


def rollout(bundle: Path, start: int, push: int, seconds: float, w: int, h: int, label: str, init_override=None, render=True):
  spec = mujoco.MjSpec.from_file(str(bundle / "embodiment" / "robot.xml"))
  spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.0, 0.0, 0.05])
  model = spec.compile()
  floor = model.geom("floor").id
  data = mujoco.MjData(model)
  torso = model.body("torso_link").id
  sess = S2._session(bundle / "models" / "policy.onnx")

  class Model:
    def run(self, feeds):
      names = [o.name for o in sess.get_outputs()]
      return dict(zip(names, sess.run(names, feeds), strict=True))

  class StepResult:
    def __init__(self, actuation, metrics=None, **_):
      self.actuation, self.metrics = actuation, metrics or {}

  scope = dict(np=np, ControllerInitialState=dict, StepResult=StepResult)
  exec(compile((bundle / "policy.py").read_text(), "policy.py", "exec"), scope)
  view = E._Slices(model)
  ctrl = scope["Policy"]()
  ctrl.initialize(type("Ctx", (), dict(models={"policy": Model()}))())
  commands = {"start": [float(start)], "push": [float(push)], "controller": [0.0]}
  init = ctrl.reset_state(commands) if init_override is None else init_override
  mujoco.mj_resetData(model, data)
  data.qpos[0:3] = init["root_position"]
  x, y, z, wq = init["root_rotation"]
  data.qpos[3:7] = (wq, x, y, z)
  data.qvel[0:3] = init["root_linear_velocity"]
  data.qvel[3:6] = init["root_angular_velocity"]
  for n in G1.ACTION_JOINT_NAMES:
    data.qpos[view.joint_slice(n)] = init["joint_positions"][n]
    data.qvel[view.joint_slice(n, True)] = init["joint_velocities"][n]
  mujoco.mj_forward(model, data)
  model.vis.global_.offwidth = max(model.vis.global_.offwidth, w)
  model.vis.global_.offheight = max(model.vis.global_.offheight, h)
  model.vis.headlight.ambient[:] = 0.45
  model.vis.headlight.diffuse[:] = 0.6
  plane = model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
  model.geom_rgba[plane] = (0.62, 0.64, 0.68, 1.0)
  r = mujoco.Renderer(model, h, w) if render else None
  cam = mujoco.MjvCamera()
  font = ImageFont.load_default(size=16)
  frames, peak, heights = [], 0.0, []
  start_xy = data.qpos[:2].copy()
  for i in range(round(seconds * 50)):
    res = ctrl.step(E._Step(data, view, commands, i))
    data.ctrl[:] = res.actuation
    for _ in range(DECIMATION):
      mujoco.mj_step(model, data)
      peak = max(peak, X._floor_force(model, data, floor))
    heights.append(float(data.xpos[torso, 2]))
    if render and i % 2 == 0:
      cam.lookat[:] = (data.qpos[0], data.qpos[1], 0.5)
      cam.distance, cam.elevation, cam.azimuth = 3.0, -15.0, 135.0
      r.update_scene(data, cam)
      im = Image.fromarray(r.render())
      d = ImageDraw.Draw(im)
      d.rectangle((0, 0, w, 40), fill=(0, 0, 0))
      d.text((8, 3), label, fill=(255, 255, 255), font=font)
      d.text((8, 21), f"t={i / 50:4.1f}s torso z={heights[-1]:.2f} m  peak force {peak / 1000:.2f} kN",
             fill=(255, 220, 120), font=font)
      frames.append(np.asarray(im))
  if r is not None: r.close()
  q = data.xquat[torso]; R = np.zeros(9); mujoco.mju_quat2Mat(R, q); chest_up = float(R.reshape(3, 3)[2, 0])
  return frames, dict(label=label, peak_floor_force_kn=peak / 1000, final_torso_height_m=float(np.mean(heights[-50:])),
                      chest_up=chest_up, on_back=bool(np.mean(heights[-50:]) < 0.2 and chest_up > 0.8),
                      min_torso_height_m=float(min(heights)), drift_m=float(np.linalg.norm(data.qpos[:2] - start_xy)))


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--run-dir", type=Path, required=True); p.add_argument("--iters", required=True)
  p.add_argument("--out", type=Path, required=True); p.add_argument("--starts", default="")
  p.add_argument("--pushes", default="stand"); p.add_argument("--seconds", type=float, default=6.0)
  p.add_argument("--width", type=int, default=480); p.add_argument("--height", type=int, default=360)
  p.add_argument("--eval-starts", action="store_true", help="run the 144 seeded evaluation starts (16 bank states x 9 pushes, "
                 "as get_down.eval_starts), print each outcome, then render --show-fail failures and --show-ok successes")
  p.add_argument("--show-fail", type=int, default=6); p.add_argument("--show-ok", type=int, default=3)
  a = p.parse_args()
  torch.set_num_threads(8)
  binding = json.loads((a.run_dir / "miniverse.json").read_text())
  bank = load_bank(Path(binding["provenance"]["starts"]["path"]))
  names, _ = X.named_starts(bank)
  cfg = json.loads((a.run_dir / "config.json").read_text())
  pushes = [q[0] for q in push_conditions(cfg["eval_push_mps"])]
  starts = [s for s in a.starts.split(",") if s] or names
  tiles, report = [], []
  if a.eval_starts:
    from super_gpc.tasks.get_down import mdp as Md
    from super_gpc.tasks.get_down.rl.get_down import eval_starts
    from super_gpc.tasks.get_down.rl.get_down_cfg import GetDownCfg
    from dataclasses import fields
    gc = GetDownCfg(**{f.name: (tuple(cfg[f.name]) if isinstance(cfg.get(f.name), list) else cfg[f.name]) for f in fields(GetDownCfg) if f.name in cfg})
    st, cond = eval_starts(gc, bank)
    conds = push_conditions(gc.eval_push_mps)
    it = int(a.iters.split(",")[0]); bundle = a.run_dir / "exports" / f"iter_{it:07d}"
    per = gc.eval_envs // len(conds)
    def as_init(v):
      v = v.double().tolist(); q = v[3:7]
      return dict(root_position=v[0:3], root_rotation=[q[1], q[2], q[3], q[0]], root_linear_velocity=v[7:10],
                  root_angular_velocity=v[10:13],
                  joint_positions={n: [float(x)] for n, x in zip(G1.ACTION_JOINT_NAMES, v[13:40], strict=True)},
                  joint_velocities={n: [float(x)] for n, x in zip(G1.ACTION_JOINT_NAMES, v[40:67], strict=True)})
    outcomes = []
    for k in range(len(st)):
      lab = f"iter {it} | eval env {k} (start {k % per}, push {conds[int(cond[k])][0]})"
      _, rep = rollout(bundle, 0, 0, gc.eval_steps / 50, a.width, a.height, lab, init_override=as_init(st[k]), render=False)
      rep["env"] = k; outcomes.append(rep); print(json.dumps(rep), flush=True)
    ok = [o for o in outcomes if o["on_back"]]; bad = [o for o in outcomes if not o["on_back"]]
    print(json.dumps(dict(summary=True, on_back=len(ok), total=len(outcomes))), flush=True)
    rng = np.random.default_rng(0)
    pick = list(rng.permutation(bad)[:a.show_fail]) + list(rng.permutation(ok)[:a.show_ok])
    for o in pick:
      k = o["env"]; tag = "FAIL" if not o["on_back"] else "OK"
      fr, rep = rollout(bundle, 0, 0, gc.eval_steps / 50, a.width, a.height, f"[{tag}] " + o["label"], init_override=as_init(st[k]))
      tiles.append(fr); report.append(rep)
    starts = []
  for it in ([] if a.eval_starts else [int(x) for x in a.iters.split(",")]):
    bundle = a.run_dir / "exports" / f"iter_{it:07d}"
    for s in starts:
      for pu in a.pushes.split(","):
        fr, rep = rollout(bundle, names.index(s), pushes.index(pu), a.seconds, a.width, a.height,
                          f"iter {it} | start: {s} | push: {pu}")
        tiles.append(fr); report.append(rep); print(json.dumps(rep), flush=True)
  n = len(tiles); cols = min(n, 3); rows = (n + cols - 1) // cols; T = max(len(t) for t in tiles)
  blank = np.zeros_like(tiles[0][0])
  video = []
  for k in range(T):
    cells = [t[min(k, len(t) - 1)] for t in tiles] + [blank] * (rows * cols - n)
    video.append(np.concatenate([np.concatenate(cells[r * cols:(r + 1) * cols], 1) for r in range(rows)], 0))
  a.out.parent.mkdir(parents=True, exist_ok=True)
  imageio.mimwrite(a.out, video, fps=25, codec="libx264", quality=7)
  print(json.dumps(dict(video=str(a.out), tiles=n, frames=T, starts=names, pushes=pushes)))


if __name__ == "__main__":
  main()
