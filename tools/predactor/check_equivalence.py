"""Numerical old-vs-new check for the RobotSpec refactor (Dollhouse G1, CPU, float64).

Run twice with different PYTHONPATH (pre-refactor tree, refactored tree) and the same arguments; each run dumps the
outputs of the robot-dependent pure functions on real motion frames to an .npz. Then compare the two dumps:

  PYTHONPATH=<old>/src python check_equivalence.py dump <motions dir> old.npz
  PYTHONPATH=<new>/src python check_equivalence.py dump <motions dir> new.npz
  python check_equivalence.py compare old.npz new.npz

Only module names that exist in both trees are used (the pre-refactor dollhouse_g1_constants public API).
"""
from __future__ import annotations

import sys

import numpy as np


def dump(motions: str, out: str, n: int = 512, seed: int = 0) -> None:
  import mujoco
  import torch

  from super_gpc.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
  from super_gpc.rl import state_increments as SI
  from super_gpc.tasks.tracking.mdp import kinematics as K
  from super_gpc.tasks.tracking.mdp import observations as O
  from super_gpc.tasks.tracking.mdp import rewards as R

  torch.set_default_dtype(torch.float64)
  qpos = np.load(f"{motions}/qpos.npy", mmap_mode="r"); qvel = np.load(f"{motions}/qvel.npy", mmap_mode="r")
  rng = np.random.default_rng(seed)
  idx = np.sort(rng.choice(len(qpos) - 20, n, replace=False))
  def state_at(i):
    qp, qv = np.asarray(qpos[i], np.float64), np.asarray(qvel[i], np.float64)
    return torch.from_numpy(np.concatenate([qp[..., :7], qv[..., :6], qp[..., 7:], qv[..., 6:]], -1))
  s = state_at(idx); s1 = state_at(idx + 1)
  fut = torch.stack([state_at(idx + k) for k in range(1, 11)], 1)
  noise = torch.from_numpy(rng.normal(size=s.shape) * 0.05); robot = s + noise
  robot[:, 3:7] = K.normalize(robot[:, 3:7])
  nj = len(G1.ACTION_JOINT_NAMES)
  prev = torch.from_numpy(rng.normal(size=(n, nj)) * 0.3); bias = torch.from_numpy(rng.normal(size=(n, nj)) * 0.01)
  default_q = torch.tensor([G1.DEFAULT_JOINT_POS[j] for j in G1.ACTION_JOINT_NAMES]) if isinstance(G1.DEFAULT_JOINT_POS, dict) \
    else torch.as_tensor(np.asarray(G1.DEFAULT_JOINT_POS, np.float64))
  mj = mujoco.MjModel.from_xml_path(str(G1.mjcf_path()))
  kin = K.Kinematics(mj, G1.ACTION_JOINT_NAMES, G1.TRACKED_BODIES).double()
  torso = K.Kinematics(mj, G1.ACTION_JOINT_NAMES, (G1.ANCHOR_BODY,)).double()
  out_d = {}
  with torch.no_grad():
    b = kin(robot); br = kin(s)
    out_d |= dict(kin_pos=b.pos, kin_quat=b.quat, kin_lin=b.lin_vel, kin_ang=b.ang_vel)
    out_d["actor_obs"] = O.actor_observation(robot, prev, bias, default_q)
    out_d["local_state"] = O.local_state(robot)
    out_d["encoder"] = O.encoder_features(torso, robot, s, fut)
    out_d["increment"] = SI.increment(s, s1); out_d["state_error"] = SI.state_error(s, s1)
    out_d["compose"] = SI.compose(s, SI.increment(s, s1))
    def flat(name, v):
      if isinstance(v, torch.Tensor): out_d[name] = v.double()
      elif isinstance(v, (tuple, list)):
        for i, x in enumerate(v): flat(f"{name}{i}", x)
      elif hasattr(v, "pos"):
        for f in ("pos", "quat", "lin_vel", "ang_vel"): flat(f"{name}_{f}", getattr(v, f))
      else: out_d[name] = torch.as_tensor(float(v), dtype=torch.float64)
    flat("soft_failure", R.soft_failure(robot, s)); flat("physical_failure", R.physical_failure(robot, s))
    flat("align_ref", R.align_reference(b, br))
    out_d["anchor_feet"] = torch.tensor([R.ANCHOR, *R.FEET], dtype=torch.float64)
  np.savez(out, **{k: v.cpu().numpy() for k, v in out_d.items()})
  print("dumped", out, {k: tuple(v.shape) for k, v in out_d.items()})


def compare(a: str, b: str) -> None:
  A, B = np.load(a), np.load(b); bad = 0
  for k in sorted(set(A) | set(B)):
    if k not in A or k not in B: print("MISSING", k); bad += 1; continue
    x, y = A[k], B[k]
    if x.shape != y.shape: print("SHAPE", k, x.shape, y.shape); bad += 1; continue
    d = float(np.abs(x - y).max()) if x.size else 0.0
    print(f"{'OK ' if d == 0.0 else 'DIFF'} {k:16s} {str(x.shape):18s} max|diff| {d:.3g}")
    bad += d != 0.0
  print("EQUIVALENCE_OK" if bad == 0 else f"EQUIVALENCE_FAIL {bad}")
  sys.exit(1 if bad else 0)


if __name__ == "__main__":
  if sys.argv[1] == "dump": dump(sys.argv[2], sys.argv[3])
  else: compare(sys.argv[2], sys.argv[3])
