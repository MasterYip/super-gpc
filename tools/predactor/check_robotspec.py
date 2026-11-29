"""Check the RobotSpec refactor against the literals it replaced (Dollhouse G1).

Run on the training host from the repo root with the default robot:

  uv run python tools/predactor/check_robotspec.py            # constants only
  uv run python tools/predactor/check_robotspec.py --mjcf     # plus MJCF lookups

The first mode imports every module that used a hard-coded joint count, state
slice, body index or robot height and asserts the value the spec now supplies
equals the pre-refactor literal. ``--mjcf`` also loads the pinned MJCF, builds
the forward-kinematics objects and the tracking / steering / get-down env
configs (no simulation, CPU only) and checks that every name resolves to the
indices the code used before. Prints OK on success.

Other robots (``--robot`` sets ``SGPC_ROBOT``; Unitree G1 29-DoF, headless):

  uv run python tools/predactor/check_robotspec.py --robot unitree_g1_29          # widths
  uv run python tools/predactor/check_robotspec.py --robot unitree_g1_29 --mjcf   # plus MJCF

checks the derived widths, the headless steering / get-down widths and the
headless Miniverse controller; ``--mjcf`` loads the installed MJLab g1.xml,
checks the 29 joints resolve in action order with kinematics-compatible
hinges, every named body and the foot geoms exist, builds the forward
kinematics, the three env configs and the exported embodiment (generated
actuators). ``--motions <dir>`` (any robot) loads a prepared motion directory
and checks the qpos / qvel widths and the first frame's FK (pelvis 0.5-1.0 m,
both feet below 0.15 m).
"""

from __future__ import annotations

import argparse
import math
import os
import re
from pathlib import Path


def check(name: str, got, want) -> None:
  if got != want:
    raise AssertionError(f"{name}: {got!r} != {want!r}")
  print(f"  {name} = {got!r}")


def check_constants() -> None:
  assert os.environ.get("SGPC_ROBOT", "dollhouse_g1") == "dollhouse_g1", "run with the default"
  from super_gpc.asset_zoo.robots import ROBOT
  from super_gpc.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1

  print(f"robot {ROBOT.ROBOT_ID}")
  check("ROBOT is DOLLHOUSE_G1", ROBOT is G1.DOLLHOUSE_G1, True)
  check("ROBOT_ID", ROBOT.ROBOT_ID, "g1_body25_head2")
  check("ROBOT.NJ", ROBOT.NJ, 27)
  check("ROBOT.STATE_DIM", ROBOT.STATE_DIM, 67)
  check("ROBOT.Q", ROBOT.Q, slice(13, 40))
  check("ROBOT.QD", ROBOT.QD, slice(40, 67))
  check("ROBOT.JOINT_STATE", ROBOT.JOINT_STATE, slice(13, 67))
  check("ROBOT.OBS_DIM", ROBOT.OBS_DIM, 87)
  check("ROBOT.PREV_ACTION", ROBOT.PREV_ACTION, slice(60, 87))
  check("ROBOT.ENCODER_FRAME_DIM", ROBOT.ENCODER_FRAME_DIM, 69)
  check("ROBOT.LOCAL_STATE_DIM", ROBOT.LOCAL_STATE_DIM, 64)
  check("ROBOT.INCREMENT_DIM", ROBOT.INCREMENT_DIM, 33)
  check("ROBOT.STATE_ERROR_DIM", ROBOT.STATE_ERROR_DIM, 66)
  check("ROBOT.QPOS_DIM", ROBOT.QPOS_DIM, 34)
  check("ROBOT.QVEL_DIM", ROBOT.QVEL_DIM, 33)
  check("ROBOT.NECK", ROBOT.NECK, slice(25, 27))
  check("ROBOT.WAIST_YAW", ROBOT.WAIST_YAW, 12)
  check("ROBOT.HAS_HEAD", ROBOT.HAS_HEAD, True)
  check("ROBOT.FREE_JOINT", ROBOT.FREE_JOINT, "floating_base_joint")
  check("ROBOT.INIT_POS", ROBOT.INIT_POS, (0.0, 0.0, 0.76))
  check("G1.INIT_STATE.pos", tuple(G1.INIT_STATE.pos), (0.0, 0.0, 0.76))
  head_scale = ROBOT.ACTION_SCALE["head_pan_joint"]
  check("ACTION_SCALE[head_pan_joint] ~ 0.1", math.isclose(head_scale, 0.1), True)
  check("module aliases", (G1.ACTION_JOINT_NAMES, G1.DEFAULT_JOINT_POS, G1.ACTION_SCALE),
        (ROBOT.ACTION_JOINT_NAMES, ROBOT.DEFAULT_JOINT_POS, ROBOT.ACTION_SCALE))

  from super_gpc.rl import replay
  from super_gpc.rl import state_increments as SI
  from super_gpc.tasks.tracking.mdp import events
  from super_gpc.tasks.tracking.mdp import kinematics as K
  from super_gpc.tasks.tracking.mdp import observations as O
  from super_gpc.tasks.tracking.mdp import rewards as R

  check("K.NJ", K.NJ, 27)
  check("K.STATE_DIM", K.STATE_DIM, 67)
  check("K.Q / K.QD / K.JOINT_STATE", (K.Q, K.QD, K.JOINT_STATE),
        (slice(13, 40), slice(40, 67), slice(13, 67)))
  check("O.ACTION_DIM", O.ACTION_DIM, 27)
  check("O.OBS_DIM", O.OBS_DIM, 87)
  check("O.PREV_ACTION", O.PREV_ACTION, slice(60, 87))
  check("O.HISTORY_DIM", O.HISTORY_DIM, 870)
  check("O.ENCODER_FRAME_DIM", O.ENCODER_FRAME_DIM, 69)
  check("O.ENCODER_DIM", O.ENCODER_DIM, 690)
  check("O.LOCAL_STATE_DIM", O.LOCAL_STATE_DIM, 64)
  check("SI.INCREMENT_DIM", SI.INCREMENT_DIM, 33)
  check("SI.STATE_ERROR_DIM", SI.STATE_ERROR_DIM, 66)
  check("replay.FIELDS", dict(replay.FIELDS),
        dict(state=67, next_state=67, obs=87, action=27, context=113))
  check("events.NJ / CONTEXT_DIM", (events.NJ, events.CONTEXT_DIM), (27, 113))
  check("R.ANCHOR", R.ANCHOR, 1)
  check("R.FEET", R.FEET, (5, 8))
  check("R.CONTACT_Z", R.CONTACT_Z, 0.045)

  import torch

  s = torch.randn(4, 67)
  s[:, 3:7] = torch.nn.functional.normalize(s[:, 3:7], dim=-1)
  check("local_state width", O.local_state(s).shape[-1], 64)
  check("noise_scale width", O.noise_scale("cpu").shape[-1], 87)
  obs = O.actor_observation(s, torch.zeros(4, 27), torch.zeros(4, 27), torch.zeros(27))
  check("actor_observation width", obs.shape[-1], 87)
  check("increment width", SI.increment(s, s).shape[-1], 33)
  check("state_error width", SI.state_error(s, s).shape[-1], 66)
  check("compose width", SI.compose(s, torch.zeros(4, 33)).shape[-1], 67)

  from super_gpc.tasks.tracking.rl import standing, stage2_quality
  from super_gpc.tasks.tracking.tracking_env_cfg import NCONMAX, NJMAX

  feet = ("left_ankle_roll_link", "right_ankle_roll_link")
  check("standing.FEET", standing.FEET, feet)
  check("stage2_quality.FEET", stage2_quality.FEET, feet)
  check("stage2_quality.FALL_HEIGHT_M", stage2_quality.FALL_HEIGHT_M, 0.45)
  check("NCONMAX / NJMAX (unchanged)", (NCONMAX, NJMAX), (64, 512))

  from super_gpc.tasks.steering import mdp as SM
  from super_gpc.tasks.steering.rl.cola_cfg import ColaCfg

  check("steering NECK", SM.NECK, slice(25, 27))
  check("steering WAIST_YAW", SM.WAIST_YAW, 12)
  check("ColaCfg.fallen_height", ColaCfg().fallen_height, 0.45)
  check("ColaCfg.command_dim", ColaCfg().command_dim, 7)

  from super_gpc.tasks.get_down import mdp as GM
  from super_gpc.tasks.get_down.rl.get_down_cfg import GetDownCfg

  check("get_down BODIES", GM.BODIES, ("pelvis", "torso_link", "head_tilt_link"))
  check("get_down PELVIS/TORSO/HEAD", (GM.PELVIS, GM.TORSO, GM.HEAD), (0, 1, 2))
  check("get_down TORSO_CONTACT_BODIES", GM.TORSO_CONTACT_BODIES, ("torso_link",))
  check("get_down WRIST_CONTACT_BODIES", GM.WRIST_CONTACT_BODIES, (
    "left_wrist_roll_link", "left_wrist_hand_link", "right_wrist_roll_link", "right_wrist_hand_link"
  ))
  check("get_down AMP_BODIES", GM.AMP_BODIES, (
    "torso_link", "head_tilt_link", "left_wrist_hand_link", "right_wrist_hand_link",
    "left_ankle_roll_link", "right_ankle_roll_link",
  ))
  check("get_down AMP_FRAME_DIM / AMP_DIM", (GM.AMP_FRAME_DIM, GM.AMP_DIM), (85, 170))
  cfg = GetDownCfg()
  check("GetDownCfg lying_height / pelvis_low / pelvis_stand",
        (cfg.lying_height, cfg.pelvis_low, cfg.pelvis_stand), (0.2, 0.10, 0.78))

  from super_gpc.tasks.steering.steering_env_cfg import FOOT_BODIES

  check("steering FOOT_BODIES", FOOT_BODIES, feet)

  from super_gpc.tasks.steering.rl import cola_env

  check("cola_env GAZE_BODIES", cola_env.GAZE_BODIES, ("head_tilt_link", *feet))

  from super_gpc.tasks.get_down.rl import get_down_export as GX
  from super_gpc.tasks.steering.rl import cola_export as CX
  from super_gpc.tasks.tracking.rl import export as E
  from super_gpc.tasks.tracking.rl import stage2_export as X

  check("export.FREE_JOINT", E.FREE_JOINT, "floating_base_joint")
  check("export INPUTS[0] / OUTPUTS", (E.INPUTS[0], E.OUTPUTS), (
    ("robot_state", "float32", [1, 67]),
    (("position_targets", 27), ("action", 27), ("history", 870), ("fsq_codes", 16),
     ("reference", 67)),
  ))
  check("stage2_export INPUTS[0] / OUTPUTS[0]", (X.INPUTS[0], X.OUTPUTS[0]),
        (("robot_state", "float32", [1, 67]), ("position_targets", 27)))
  check("cola_export command input", CX.INPUTS[-1], ("command", "float32", [1, 7]))
  check("get_down_export INPUTS[0]", GX.INPUTS[0], ("robot_state", "float32", [1, 67]))
  check("cola initial_state root_position", CX.initial_state()["root_position"], [0.0, 0.0, 0.76])

  # Miniverse templates with the constants the exporters prepend.
  import numpy as np
  from pathlib import Path

  root = Path(E.__file__).parents[2]
  base = dict(NJ=27, STATE_DIM=67, ROOT_BODY="pelvis", JOINT_NAMES=list(ROBOT.ACTION_JOINT_NAMES))
  extra = {
    "tracking/rl/miniverse_policy.py": {},
    "tracking/rl/miniverse_prior_policy.py": {},
    "get_down/rl/miniverse_get_down_policy.py": {},
    "steering/rl/miniverse_cola_policy.py": dict(
      WAIST_YAW_JOINT="waist_yaw_joint", HEAD_PAN_JOINT="head_pan_joint", COMMAND_DIM=7
    ),
  }
  for rel, more in extra.items():
    scope = dict(np=np, ControllerInitialState=dict, StepResult=dict) | base | more
    exec(compile((root / rel).read_text(), rel, "exec"), scope)
    if "WAIST_YAW" in scope:
      check(f"{rel} WAIST_YAW / HEAD_PAN", (scope["WAIST_YAW"], scope["HEAD_PAN"]), (12, 25))
    for literal in ("reshape(1, 67)", "reshape(27)", "np.zeros(27)", "13:40", '"pelvis"'):
      assert literal not in (root / rel).read_text(), (rel, literal)
  print("  Miniverse templates compile with the prepended constants")


def check_mjcf() -> None:
  import mujoco
  import torch

  from super_gpc.asset_zoo.robots import ROBOT
  from super_gpc.tasks.get_down import mdp as GM
  from super_gpc.tasks.steering import mdp as SM
  from super_gpc.tasks.steering.rl.cola_env import GAZE_BODIES
  from super_gpc.tasks.tracking.mdp import rewards as R
  from super_gpc.tasks.tracking.mdp.kinematics import Kinematics

  print(f"MJCF {ROBOT.mjcf_path()}")
  check("verify_asset", ROBOT.verify_asset(), ROBOT.MJCF_SHA256)
  mj = mujoco.MjModel.from_xml_path(str(ROBOT.mjcf_path()))
  hinges = [mj.joint(i).name for i in range(1, mj.njnt)]
  check("free joint", (mj.joint(0).name, int(mj.jnt_type[0])),
        (ROBOT.FREE_JOINT, int(mujoco.mjtJoint.mjJNT_FREE)))
  check("hinge count (prepare_motions dps width)", len(hinges), 27)
  check("body count without world (prepare_motions gts rows)", mj.nbody - 1, 32)
  check("action joints are the MJCF hinges", sorted(hinges), sorted(ROBOT.ACTION_JOINT_NAMES))
  names = ROBOT.ACTION_JOINT_NAMES
  check("NECK joints", names[SM.NECK], ("head_pan_joint", "head_tilt_joint"))
  check("WAIST_YAW joints", names[SM.WAIST_YAW : SM.WAIST_YAW + 3],
        ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"))
  bodies = {mj.body(i).name for i in range(mj.nbody)}
  for label, group in (
    ("TRACKED_BODIES", ROBOT.TRACKED_BODIES),
    ("FOOT_BODIES", ROBOT.FOOT_BODIES),
    ("TORSO_CONTACT_BODIES", ROBOT.TORSO_CONTACT_BODIES),
    ("WRIST_CONTACT_BODIES", ROBOT.WRIST_CONTACT_BODIES),
    ("GET_DOWN_AMP_BODIES", ROBOT.GET_DOWN_AMP_BODIES),
    ("other bodies", (ROBOT.PELVIS_BODY, ROBOT.TORSO_BODY, ROBOT.ANCHOR_BODY, ROBOT.HEAD_BODY)),
  ):
    missing = [b for b in group if b not in bodies]
    check(f"{label} in MJCF (missing)", missing, [])
  geoms = [mj.geom(i).name for i in range(mj.ngeom)]
  foot = sum(bool(re.match(ROBOT.FOOT_GEOMS, g)) for g in geoms)
  check("FOOT_GEOMS matches some geoms", foot > 0, True)
  kin = Kinematics(mj, names, ROBOT.TRACKED_BODIES)
  check("tracked kinematics bodies", tuple(kin.body_names), ROBOT.TRACKED_BODIES)
  tracked = [mj.body(kin.order[k]).name for k in kin.out_slots]
  check("R.ANCHOR body", tracked[R.ANCHOR], "torso_link")
  check("R.FEET bodies", tuple(tracked[i] for i in R.FEET), ROBOT.FOOT_BODIES)
  check("R.FEET / R.ANCHOR", (R.FEET, R.ANCHOR), ((5, 8), 1))
  check("pelvis is tracked body 0", tracked[0], "pelvis")
  s = torch.zeros(2, ROBOT.STATE_DIM)
  s[:, 3] = 1.0
  check("tracked FK shape", tuple(kin(s).pos.shape), (2, 15, 3))
  for label, group in (("get_down BODIES", GM.BODIES), ("AMP_BODIES", GM.AMP_BODIES),
                       ("GAZE_BODIES", GAZE_BODIES)):
    k = Kinematics(mj, names, group)
    check(f"{label} FK shape", tuple(k(s).pos.shape), (2, len(group), 3))

  from super_gpc.tasks.get_down.get_down_env_cfg import dollhouse_g1_get_down_env_cfg
  from super_gpc.tasks.steering.steering_env_cfg import dollhouse_g1_steering_env_cfg
  from super_gpc.tasks.tracking.config.dollhouse_g1.env_cfgs import dollhouse_g1_tracking_env_cfg

  cfg = dollhouse_g1_tracking_env_cfg(num_envs=1)
  scale = cfg.actions["joint_pos"].scale
  check("tracking action scale keys", list(scale), [f"^{n}$" for n in names])
  check("viewer body", cfg.viewer.body_name, "torso_link")
  check("init pos", tuple(cfg.scene.entities["robot"].init_state.pos), (0.0, 0.0, 0.76))
  dollhouse_g1_steering_env_cfg(1, 20.0, 0.02)
  dollhouse_g1_get_down_env_cfg(1, 8.0)
  print("  tracking / steering / get-down env configs build")


# --- Unitree G1 29-DoF (headless) ---------------------------------------------
G1_29_WIDTHS = dict(
  NJ=29, STATE_DIM=71, OBS_DIM=93, ENCODER_FRAME_DIM=73, LOCAL_STATE_DIM=68,
  INCREMENT_DIM=35, STATE_ERROR_DIM=70, QPOS_DIM=36, QVEL_DIM=35,
)


def check_constants_g1_29() -> None:
  import numpy as np
  import torch

  from super_gpc.asset_zoo.robots import ROBOT
  from super_gpc.asset_zoo.robots.unitree_g1_29 import unitree_g1_29_constants as G

  print(f"robot {ROBOT.ROBOT_ID}")
  check("ROBOT is UNITREE_G1_29", ROBOT is G.UNITREE_G1_29, True)
  for name, want in G1_29_WIDTHS.items():
    check(f"ROBOT.{name}", getattr(ROBOT, name), want)
  check("ROBOT.Q / QD", (ROBOT.Q, ROBOT.QD), (slice(13, 42), slice(42, 71)))
  check("ROBOT.PREV_ACTION", ROBOT.PREV_ACTION, slice(64, 93))
  check("ROBOT.WAIST_YAW", ROBOT.WAIST_YAW, 12)
  check("ROBOT.HAS_HEAD / HEAD_BODY", (ROBOT.HAS_HEAD, ROBOT.HEAD_BODY), (False, None))
  scales = {}
  for n in ROBOT.ACTION_JOINT_NAMES:
    a = ROBOT.ACTUATION[n]
    scales.setdefault((round(a.kp, 4), round(a.kd, 4), a.effort_limit, a.armature), []).append(n)
  for (kp, kd, effort, arm), names in scales.items():
    print(f"  kp {kp} kd {kd} effort {effort} armature {arm} "
          f"scale {0.25 * effort / kp:.4f}: {len(names)} joints, e.g. {names[0]}")
  wrist = ROBOT.ACTUATION["left_wrist_pitch_joint"]
  check("wrist pitch effort / armature", (wrist.effort_limit, wrist.armature), (5.0, 0.00425))

  from super_gpc.tasks.tracking.mdp import observations as O
  from super_gpc.tasks.tracking.mdp import rewards as R

  check("O.OBS_DIM / ENCODER_FRAME_DIM", (O.OBS_DIM, O.ENCODER_FRAME_DIM), (93, 73))
  check("R.ANCHOR / R.FEET", (R.ANCHOR, R.FEET), (1, (4, 7)))

  from super_gpc.tasks.steering import mdp as SM
  from super_gpc.tasks.steering.rl import cola_env
  from super_gpc.tasks.steering.rl.cola_cfg import ColaCfg

  cfg = ColaCfg()
  check("steering HAS_GAZE / NECK", (SM.HAS_GAZE, SM.NECK), (False, None))
  check("ColaCfg.command_dim / mdp.COMMAND_DIM", (cfg.command_dim, SM.COMMAND_DIM), (4, 4))
  check("cola_env PRIVILEGED_DIM", cola_env.PRIVILEGED_DIM, 6)
  check("cola_env GAZE_BODIES", cola_env.GAZE_BODIES, ("torso_link", *ROBOT.FOOT_BODIES))
  commands = SM.SteeringCommands(8, "cpu", cfg, 0)
  yaw = torch.zeros(8)
  commands.sample(torch.arange(8), yaw, reset=True)
  for _ in range(300):
    commands.advance(yaw)
  check("headless command width", tuple(commands.local(yaw).shape), (8, 4))
  check("headless gaze stays zero", bool((commands.gaze == 0).all()), True)
  z = torch.zeros(8)
  v2, v3 = torch.zeros(8, 2), torch.zeros(8, 3)
  _, terms = SM.steering_reward(
    z, v2, v2, torch.ones(8, 2), v3, v3, torch.zeros(8, 2, 3), torch.zeros(8, ROBOT.NJ),
    torch.zeros(8, ROBOT.NJ), -torch.ones(ROBOT.NJ), torch.ones(ROBOT.NJ), z,
    torch.zeros(8, 4), cfg,
  )
  check("steering reward terms (no gaze)", sorted(terms), sorted(
    ("facing", "direction", "speed", "action_rate", "joint_limit", "contact", "still",
     "foot_slip", "arm_pose")
  ))

  from super_gpc.tasks.get_down import mdp as GM
  from super_gpc.tasks.get_down.rl.get_down_env import PRIVILEGED_DIM

  check("get_down BODIES", GM.BODIES, ("pelvis", "torso_link"))
  check("get_down PELVIS/TORSO/HEAD", (GM.PELVIS, GM.TORSO, GM.HEAD), (0, 1, 1))
  check("get_down PRIVILEGED_DIM", PRIVILEGED_DIM, 9)
  check("get_down AMP_FRAME_DIM / AMP_DIM", (GM.AMP_FRAME_DIM, GM.AMP_DIM), (86, 172))

  from super_gpc.tasks.steering.rl import cola_export as CX
  from super_gpc.tasks.tracking.rl import export as E

  check("export INPUTS[0]", E.INPUTS[0], ("robot_state", "float32", [1, 71]))
  check("cola_export command input", CX.INPUTS[-1], ("command", "float32", [1, 4]))

  # The headless Miniverse joystick controller (constants as build_bundle prepends them).
  rel = "steering/rl/miniverse_cola_policy.py"
  scope = dict(
    np=np, ControllerInitialState=dict, StepResult=dict, NJ=29, STATE_DIM=71,
    ROOT_BODY="pelvis", JOINT_NAMES=list(ROBOT.ACTION_JOINT_NAMES),
    WAIST_YAW_JOINT="waist_yaw_joint", HEAD_PAN_JOINT=None, COMMAND_DIM=4, GAZE=None,
    SPEED_MAX=1.5, OBS_DIM=93, ACTION_DIM=29, HISTORY=10, NUM_TOKENS=4,
  )
  root = Path(E.__file__).parents[2]
  exec(compile((root / rel).read_text(), rel, "exec"), scope)
  ctrl = scope["Policy"]()
  ctrl.initialize(type("Ctx", (), dict(models={"policy": None}))())
  state = np.zeros((1, 71), dtype=np.float32)
  state[0, 3] = 1.0
  cmd, _ = ctrl.command({"movement": [0.0, 0.5], "facing": [0.3]}, state, True)
  check("headless controller command", (cmd.shape, scope["HEAD_PAN"]), ((1, 4), None))
  c, s = np.cos(0.3), np.sin(0.3)  # forward 0.5 m/s in the commanded facing frame, at yaw 0
  check("headless controller command values",
        bool(np.allclose(cmd, [[0.5 * c, 0.5 * s, c, s]], atol=1e-6)), True)


def _named_bodies(robot) -> tuple:
  return (
    ("TRACKED_BODIES", robot.TRACKED_BODIES),
    ("FOOT_BODIES", robot.FOOT_BODIES),
    ("TORSO_CONTACT_BODIES", robot.TORSO_CONTACT_BODIES),
    ("WRIST_CONTACT_BODIES", robot.WRIST_CONTACT_BODIES),
    ("GET_DOWN_AMP_BODIES", robot.GET_DOWN_AMP_BODIES),
    ("other bodies", tuple(
      b for b in (robot.PELVIS_BODY, robot.TORSO_BODY, robot.ANCHOR_BODY, robot.HEAD_BODY) if b
    )),
  )


def check_mjcf_g1_29() -> None:
  import tempfile

  import mujoco
  import numpy as np
  import torch

  from super_gpc.asset_zoo.robots import ROBOT
  from super_gpc.tasks.get_down import mdp as GM
  from super_gpc.tasks.steering.rl.cola_env import GAZE_BODIES
  from super_gpc.tasks.tracking.mdp import rewards as R
  from super_gpc.tasks.tracking.mdp.kinematics import Kinematics

  print(f"MJCF {ROBOT.mjcf_path()}")
  check("verify_asset", ROBOT.verify_asset(), ROBOT.MJCF_SHA256)
  mj = mujoco.MjModel.from_xml_path(str(ROBOT.mjcf_path()))
  check("free joint", (mj.joint(0).name, int(mj.jnt_type[0])),
        (ROBOT.FREE_JOINT, int(mujoco.mjtJoint.mjJNT_FREE)))
  hinges = tuple(mj.joint(i).name for i in range(1, mj.njnt))
  check("MJCF hinges = action joints, in order", hinges, ROBOT.ACTION_JOINT_NAMES)
  check("MJCF actuators (none; the exporter generates them)", mj.nu, 0)
  bad = []
  for b in range(1, mj.nbody):
    jn, j = int(mj.body_jntnum[b]), int(mj.body_jntadr[b])
    if int(mj.body_parentid[b]) == 0:
      continue  # the pelvis carries the free joint
    if jn != 1 or mj.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
      bad.append(f"{mj.body(b).name}: {jn} joints")
    elif np.abs(mj.jnt_pos[j]).max() > 0 or mj.qpos0[mj.jnt_qposadr[j]] != 0:
      bad.append(f"{mj.body(b).name}: hinge off origin or nonzero qpos0")
  check("kinematics structure problems", bad, [])
  check("body count without world", mj.nbody - 1, 30)
  bodies = {mj.body(i).name for i in range(mj.nbody)}
  for label, group in _named_bodies(ROBOT):
    check(f"{label} in MJCF (missing)", [b for b in group if b not in bodies], [])
  foot = [i for i in range(mj.ngeom) if re.match(ROBOT.FOOT_GEOMS, mj.geom(i).name)]
  check("FOOT_GEOMS matches", len(foot), 14)
  check("foot geoms on FOOT_BODIES",
        sorted({mj.body(int(mj.geom_bodyid[i])).name for i in foot}), sorted(ROBOT.FOOT_BODIES))
  names = ROBOT.ACTION_JOINT_NAMES
  Kinematics(mj, names, tuple(mj.body(i).name for i in range(1, mj.nbody)))  # every body
  kin = Kinematics(mj, names, ROBOT.TRACKED_BODIES)
  tracked = [mj.body(kin.order[k]).name for k in kin.out_slots]
  check("tracked kinematics bodies", tuple(tracked), ROBOT.TRACKED_BODIES)
  check("R.ANCHOR body", tracked[R.ANCHOR], "torso_link")
  check("R.FEET bodies", tuple(tracked[i] for i in R.FEET), ROBOT.FOOT_BODIES)
  s = torch.zeros(2, ROBOT.STATE_DIM)
  s[:, 2], s[:, 3] = ROBOT.INIT_POS[2], 1.0
  s[:, ROBOT.Q] = torch.tensor([ROBOT.DEFAULT_JOINT_POS[n] for n in names])
  body = kin(s)
  check("tracked FK shape", tuple(body.pos.shape), (2, 14, 3))
  feet = [float(body.pos[0, i, 2]) for i in R.FEET]
  print(f"  default pose at INIT_POS: foot-body origin heights {feet[0]:.4f} / {feet[1]:.4f} m "
        f"(FOOT_CONTACT_Z {ROBOT.FOOT_CONTACT_Z})")
  check("default-pose feet below 0.15 m", max(feet) < 0.15, True)
  for label, group in (("get_down BODIES", GM.BODIES), ("AMP_BODIES", GM.AMP_BODIES),
                       ("GAZE_BODIES", GAZE_BODIES)):
    k = Kinematics(mj, names, group)
    check(f"{label} FK shape", tuple(k(s).pos.shape), (2, len(group), 3))
  check("get_down estimated_features width",
        GM.estimated_features(Kinematics(mj, names, GM.BODIES)(s), s).shape[-1], 6)

  from super_gpc.tasks.get_down.get_down_env_cfg import dollhouse_g1_get_down_env_cfg
  from super_gpc.tasks.steering.steering_env_cfg import dollhouse_g1_steering_env_cfg
  from super_gpc.tasks.tracking.config.dollhouse_g1.env_cfgs import dollhouse_g1_tracking_env_cfg

  cfg = dollhouse_g1_tracking_env_cfg(num_envs=1)
  scale = cfg.actions["joint_pos"].scale
  check("tracking action scale keys", list(scale), [f"^{n}$" for n in names])
  check("init pos", tuple(cfg.scene.entities["robot"].init_state.pos), (0.0, 0.0, 0.76))
  dollhouse_g1_steering_env_cfg(1, 20.0, 0.02)
  dollhouse_g1_get_down_env_cfg(1, 8.0)
  print("  tracking / steering / get-down env configs build")

  from super_gpc.tasks.tracking.rl import export as E

  with tempfile.TemporaryDirectory() as tmp:
    actuators = E.write_embodiment(Path(tmp) / "embodiment")
    check("embodiment actuators", actuators, [f"{n}_actuator" for n in names])
  print("  exported embodiment matches the training entity")


def check_motions(motions: Path) -> None:
  import mujoco
  import numpy as np
  import torch

  from super_gpc.asset_zoo.robots import ROBOT
  from super_gpc.tasks.tracking.mdp.kinematics import Kinematics

  print(f"motions {motions} ({ROBOT.ROBOT_ID})")
  qpos = np.load(motions / "qpos.npy", mmap_mode="r")
  qvel = np.load(motions / "qvel.npy", mmap_mode="r")
  check("qpos width = 7 + NJ", qpos.shape[1], ROBOT.QPOS_DIM)
  check("qvel width = 6 + NJ", qvel.shape[1], ROBOT.QVEL_DIM)
  check("qpos / qvel frames", qpos.shape[0], qvel.shape[0])
  qp, qv = np.asarray(qpos[0], np.float64), np.asarray(qvel[0], np.float64)
  s = torch.from_numpy(np.concatenate([qp[:7], qv[:6], qp[7:], qv[6:]]))[None].float()
  mj = mujoco.MjModel.from_xml_path(str(ROBOT.mjcf_path()))
  kin = Kinematics(mj, ROBOT.ACTION_JOINT_NAMES, (ROBOT.PELVIS_BODY, *ROBOT.FOOT_BODIES))
  z = kin(s, velocities=False).pos[0, :, 2].tolist()
  print(f"  first frame: pelvis {z[0]:.3f} m, feet {z[1]:.3f} / {z[2]:.3f} m")
  check("first-frame pelvis height in 0.5-1.0 m", 0.5 <= z[0] <= 1.0, True)
  check("first-frame feet below 0.15 m", max(z[1:]) < 0.15, True)


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawTextHelpFormatter
  )
  parser.add_argument("--robot", default="dollhouse_g1", choices=("dollhouse_g1", "unitree_g1_29"),
                      help="robot to check (sets SGPC_ROBOT)")
  parser.add_argument("--mjcf", action="store_true", help="also check MJCF name lookups")
  parser.add_argument("--motions", type=Path, help="prepared motion directory to check")
  args = parser.parse_args()
  if os.environ.get("SGPC_ROBOT", args.robot) != args.robot:
    raise SystemExit(f"SGPC_ROBOT={os.environ['SGPC_ROBOT']} conflicts with --robot {args.robot}")
  os.environ["SGPC_ROBOT"] = args.robot  # before any super_gpc import
  if args.robot == "dollhouse_g1":
    check_constants()
    if args.mjcf:
      check_mjcf()
  else:
    check_constants_g1_29()
    if args.mjcf:
      check_mjcf_g1_29()
  if args.motions is not None:
    check_motions(args.motions)
  print("OK")


if __name__ == "__main__":
  main()
