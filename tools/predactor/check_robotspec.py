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

Headless robots (``--robot`` sets ``SGPC_ROBOT``): Unitree G1 29-DoF
(``unitree_g1_29``) and RoboParty RP1 28-DoF (``rp1_28``, MJCF from
``$SGPC_RP1_MJCF`` or its documented default):

  uv run python tools/predactor/check_robotspec.py --robot rp1_28          # widths
  uv run python tools/predactor/check_robotspec.py --robot rp1_28 --mjcf   # plus MJCF

checks the derived widths, the actuation groups and action scales, the waist
indices, the headless steering / get-down widths and the headless Miniverse
controller; ``--mjcf`` loads the pinned MJCF, checks the joints resolve in
action order with kinematics-compatible hinges, the MJCF actuators (none for
the G1; the RP1's torque motors, which ``get_spec`` strips), every named body
and the foot geoms exist, compares the torch forward kinematics with MuJoCo
at random poses, prints the default-pose heights, builds the three env
configs and the exported embodiment (generated actuators). ``--motions <dir>``
(any robot) loads a prepared motion directory and checks the qpos / qvel
widths and the first frame's FK (pelvis 0.5-1.0 m, both feet below 0.15 m).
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


# --- headless robots: Unitree G1 29-DoF, RoboParty RP1 28-DoF ------------------
HEADLESS = {
  "unitree_g1_29": dict(
    widths=dict(
      NJ=29, STATE_DIM=71, OBS_DIM=93, ENCODER_FRAME_DIM=73, LOCAL_STATE_DIM=68,
      INCREMENT_DIM=35, STATE_ERROR_DIM=70, QPOS_DIM=36, QVEL_DIM=35,
    ),
    Q=slice(13, 42), QD=slice(42, 71), PREV_ACTION=slice(64, 93), WAIST_YAW=12,
    waist_yaw_roll_pitch=slice(12, 15),
    # joint -> (effort, armature) spot checks
    actuation={"left_wrist_pitch_joint": (5.0, 0.00425)},
    root="pelvis", torso="torso_link", amp=(86, 172),
    motors=0, bodies=30, foot_geoms=14, init_pos=(0.0, 0.0, 0.76), frictionloss=None,
  ),
  "rp1_28": dict(
    widths=dict(
      NJ=28, STATE_DIM=69, OBS_DIM=90, ENCODER_FRAME_DIM=71, LOCAL_STATE_DIM=66,
      INCREMENT_DIM=34, STATE_ERROR_DIM=68, QPOS_DIM=35, QVEL_DIM=34,
    ),
    Q=slice(13, 41), QD=slice(41, 69), PREV_ACTION=slice(62, 90), WAIST_YAW=13,
    waist_yaw_roll_pitch=None,  # roll, yaw: no neck chain
    actuation={
      "waist_roll_joint": (140.0, 0.0290856),
      "left_hip_yaw_joint": (55.0, 0.00884),
      "right_ankle_roll_joint": (64.0, 0.006266268),
      "left_wrist_pitch_joint": (32.0, 0.00313313),
    },
    root="base_link", torso="waist_yaw_link", amp=(84, 168),
    motors=28, bodies=29, foot_geoms=14, init_pos=(0.0, 0.0, 0.78), frictionloss=0.1,
  ),
}


def check_constants_headless(key: str) -> None:
  import numpy as np
  import torch

  from super_gpc.asset_zoo.robots import ROBOT, load_robot

  exp = HEADLESS[key]
  nj, state_dim, obs_dim = (exp["widths"][k] for k in ("NJ", "STATE_DIM", "OBS_DIM"))
  print(f"robot {ROBOT.ROBOT_ID}")
  check(f"ROBOT is {key}", ROBOT is load_robot(key), True)
  for name, want in exp["widths"].items():
    check(f"ROBOT.{name}", getattr(ROBOT, name), want)
  check("ROBOT.Q / QD", (ROBOT.Q, ROBOT.QD), (exp["Q"], exp["QD"]))
  check("ROBOT.PREV_ACTION", ROBOT.PREV_ACTION, exp["PREV_ACTION"])
  check("ROBOT.WAIST_YAW", ROBOT.WAIST_YAW, exp["WAIST_YAW"])
  check("waist yaw joint", ROBOT.ACTION_JOINT_NAMES[ROBOT.WAIST_YAW], "waist_yaw_joint")
  try:
    yrp = ROBOT.WAIST_YAW_ROLL_PITCH
  except NotImplementedError:
    yrp = None
  check("ROBOT.WAIST_YAW_ROLL_PITCH", yrp, exp["waist_yaw_roll_pitch"])
  check("ROBOT.HAS_HEAD / HEAD_BODY", (ROBOT.HAS_HEAD, ROBOT.HEAD_BODY), (False, None))
  check("ROBOT.JOINT_FRICTIONLOSS", ROBOT.JOINT_FRICTIONLOSS, exp["frictionloss"])
  check("ROBOT.INIT_POS", ROBOT.INIT_POS, exp["init_pos"])
  check("ACTUATION / ACTION_SCALE / DEFAULT_JOINT_POS keys",
        (tuple(ROBOT.ACTUATION), tuple(ROBOT.ACTION_SCALE), tuple(ROBOT.DEFAULT_JOINT_POS)),
        (ROBOT.ACTION_JOINT_NAMES,) * 3)
  scales = {}
  for n in ROBOT.ACTION_JOINT_NAMES:
    a = ROBOT.ACTUATION[n]
    scales.setdefault((round(a.kp, 4), round(a.kd, 4), a.effort_limit, a.armature), []).append(n)
  for (kp, kd, effort, arm), names in scales.items():
    print(f"  kp {kp} kd {kd} effort {effort} armature {arm} "
          f"scale {0.25 * effort / kp:.4f}: {len(names)} joints, e.g. {names[0]}")
  for joint, want in exp["actuation"].items():
    a = ROBOT.ACTUATION[joint]
    check(f"{joint} effort / armature", (a.effort_limit, a.armature), want)
    check(f"{joint} action scale = 0.25 effort / kp",
          math.isclose(ROBOT.ACTION_SCALE[joint], 0.25 * a.effort_limit / a.kp), True)
  print("  thresholds: " + ", ".join(f"{k} {getattr(ROBOT, k)}" for k in (
    "FOOT_CONTACT_Z", "STANDING_PELVIS_HEIGHT", "UPRIGHT_PELVIS_HEIGHT", "FALLEN_PELVIS_HEIGHT",
    "LYING_TORSO_HEIGHT", "LYING_PELVIS_HEIGHT")))

  from super_gpc.tasks.tracking.mdp import observations as O
  from super_gpc.tasks.tracking.mdp import rewards as R

  check("O.OBS_DIM / ENCODER_FRAME_DIM", (O.OBS_DIM, O.ENCODER_FRAME_DIM),
        (obs_dim, exp["widths"]["ENCODER_FRAME_DIM"]))
  check("R.ANCHOR / R.FEET", (R.ANCHOR, R.FEET), (1, (4, 7)))

  from super_gpc.tasks.steering import mdp as SM
  from super_gpc.tasks.steering.rl import cola_env
  from super_gpc.tasks.steering.rl.cola_cfg import ColaCfg

  cfg = ColaCfg()
  check("steering HAS_GAZE / NECK", (SM.HAS_GAZE, SM.NECK), (False, None))
  check("steering WAIST_YAW / WAIST_YAW_ROLL_PITCH", (SM.WAIST_YAW, SM.WAIST_YAW_ROLL_PITCH),
        (exp["WAIST_YAW"], None))
  check("ColaCfg.command_dim / mdp.COMMAND_DIM", (cfg.command_dim, SM.COMMAND_DIM), (4, 4))
  check("cola_env PRIVILEGED_DIM", cola_env.PRIVILEGED_DIM, 6)
  check("cola_env GAZE_BODIES", cola_env.GAZE_BODIES, (exp["torso"], *ROBOT.FOOT_BODIES))
  check("cola_env ARM_JOINTS", len(cola_env.ARM_JOINTS), 14)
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

  check("get_down BODIES", GM.BODIES, (exp["root"], exp["torso"]))
  check("get_down PELVIS/TORSO/HEAD", (GM.PELVIS, GM.TORSO, GM.HEAD), (0, 1, 1))
  check("get_down PRIVILEGED_DIM", PRIVILEGED_DIM, 9)
  check("get_down AMP_FRAME_DIM / AMP_DIM", (GM.AMP_FRAME_DIM, GM.AMP_DIM), exp["amp"])

  from super_gpc.tasks.steering.rl import cola_export as CX
  from super_gpc.tasks.tracking.rl import export as E

  check("export INPUTS[0]", E.INPUTS[0], ("robot_state", "float32", [1, state_dim]))
  check("export.FREE_JOINT", E.FREE_JOINT, ROBOT.FREE_JOINT)
  check("cola_export command input", CX.INPUTS[-1], ("command", "float32", [1, 4]))
  check("cola initial_state root_position", CX.initial_state()["root_position"],
        list(exp["init_pos"]))

  # The headless Miniverse joystick controller (constants as build_bundle prepends them).
  rel = "steering/rl/miniverse_cola_policy.py"
  scope = dict(
    np=np, ControllerInitialState=dict, StepResult=dict, NJ=nj, STATE_DIM=state_dim,
    ROOT_BODY=ROBOT.PELVIS_BODY, JOINT_NAMES=list(ROBOT.ACTION_JOINT_NAMES),
    WAIST_YAW_JOINT=ROBOT.WAIST_YAW_JOINT, HEAD_PAN_JOINT=None, COMMAND_DIM=4, GAZE=None,
    SPEED_MAX=1.5, OBS_DIM=obs_dim, ACTION_DIM=nj, HISTORY=10, NUM_TOKENS=4,
  )
  root = Path(E.__file__).parents[2]
  exec(compile((root / rel).read_text(), rel, "exec"), scope)
  check("Miniverse WAIST_YAW", scope["WAIST_YAW"], exp["WAIST_YAW"])
  ctrl = scope["Policy"]()
  ctrl.initialize(type("Ctx", (), dict(models={"policy": None}))())
  state = np.zeros((1, state_dim), dtype=np.float32)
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


def check_mjcf_headless(key: str) -> None:
  import importlib
  import tempfile

  import mujoco
  import numpy as np
  import torch

  from super_gpc.asset_zoo.robots import ROBOT, ROBOTS
  from super_gpc.tasks.get_down import mdp as GM
  from super_gpc.tasks.steering.rl.cola_env import GAZE_BODIES
  from super_gpc.tasks.tracking.mdp import rewards as R
  from super_gpc.tasks.tracking.mdp.kinematics import Kinematics

  exp = HEADLESS[key]
  print(f"MJCF {ROBOT.mjcf_path()}")
  check("verify_asset", ROBOT.verify_asset(), ROBOT.MJCF_SHA256)
  mj = mujoco.MjModel.from_xml_path(str(ROBOT.mjcf_path()))
  check("free joint", (mj.joint(0).name, int(mj.jnt_type[0])),
        (ROBOT.FREE_JOINT, int(mujoco.mjtJoint.mjJNT_FREE)))
  check("root body", mj.body(int(mj.jnt_bodyid[0])).name, ROBOT.PELVIS_BODY)
  hinges = tuple(mj.joint(i).name for i in range(1, mj.njnt))
  check("MJCF hinges = action joints, in order", hinges, ROBOT.ACTION_JOINT_NAMES)
  check("MJCF actuators (the exporter generates position actuators)", mj.nu, exp["motors"])
  if mj.nu:
    check("MJCF actuators are torque motors on the action joints, in order",
          [(mj.joint(int(mj.actuator_trnid[i, 0])).name, int(mj.actuator_biastype[i]))
           for i in range(mj.nu)],
          [(n, int(mujoco.mjtBias.mjBIAS_NONE)) for n in ROBOT.ACTION_JOINT_NAMES])
  module = importlib.import_module(ROBOTS[key].split(":")[0])
  stripped = module.get_spec().compile()  # the training entity's spec_fn (before MJLab)
  check("get_spec strips the MJCF actuators", stripped.nu, 0)
  if exp["frictionloss"] is not None:
    check("get_spec hinge frictionloss", sorted(set(stripped.dof_frictionloss[6:].tolist())),
          [exp["frictionloss"]])
  bad = []
  for b in range(1, mj.nbody):
    jn, j = int(mj.body_jntnum[b]), int(mj.body_jntadr[b])
    if int(mj.body_parentid[b]) == 0:
      continue  # the root carries the free joint
    if jn != 1 or mj.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
      bad.append(f"{mj.body(b).name}: {jn} joints")
    elif np.abs(mj.jnt_pos[j]).max() > 0 or mj.qpos0[mj.jnt_qposadr[j]] != 0:
      bad.append(f"{mj.body(b).name}: hinge off origin or nonzero qpos0")
  check("kinematics structure problems", bad, [])
  axes = {}
  for i in range(1, mj.njnt):
    axes.setdefault(tuple(round(float(x), 3) for x in mj.jnt_axis[i]), []).append(mj.joint(i).name)
  print(f"  {len(axes)} distinct hinge axes (FK uses the MJCF axis): "
        + "; ".join(f"{a} {v[0]}" for a, v in axes.items()))
  check("body count without world", mj.nbody - 1, exp["bodies"])
  bodies = {mj.body(i).name for i in range(mj.nbody)}
  for label, group in _named_bodies(ROBOT):
    check(f"{label} in MJCF (missing)", [b for b in group if b not in bodies], [])
  foot = [i for i in range(mj.ngeom) if re.match(ROBOT.FOOT_GEOMS, mj.geom(i).name)]
  check("FOOT_GEOMS matches", len(foot), exp["foot_geoms"])
  check("foot geoms on FOOT_BODIES",
        sorted({mj.body(int(mj.geom_bodyid[i])).name for i in foot}), sorted(ROBOT.FOOT_BODIES))
  check("only foot geoms match FOOT_GEOMS",
        all("foot" in mj.geom(i).name for i in foot), True)
  shoulders = {mj.body(int(mj.body_parentid[mj.body(f"{s}_shoulder_pitch_link").id])).name
               for s in ("left", "right")}
  check("shoulder parent (torso)", shoulders, {ROBOT.TORSO_BODY})
  names = ROBOT.ACTION_JOINT_NAMES
  every = tuple(mj.body(i).name for i in range(1, mj.nbody))
  Kinematics(mj, names, every)  # every body
  kin = Kinematics(mj, names, ROBOT.TRACKED_BODIES)
  tracked = [mj.body(kin.order[k]).name for k in kin.out_slots]
  check("tracked kinematics bodies", tuple(tracked), ROBOT.TRACKED_BODIES)
  check("R.ANCHOR body", tracked[R.ANCHOR], ROBOT.ANCHOR_BODY)
  check("R.FEET bodies", tuple(tracked[i] for i in R.FEET), ROBOT.FOOT_BODIES)

  # Torch FK against MuJoCo at random joint angles (exercises every hinge axis sign).
  rng = np.random.default_rng(0)
  data = mujoco.MjData(mj)
  lo, hi = mj.jnt_range[1:, 0], mj.jnt_range[1:, 1]
  worst = 0.0
  kin_all = Kinematics(mj, names, every)
  for _ in range(4):
    qpos = np.zeros(mj.nq)
    qpos[:3] = rng.normal(size=3) * [0.5, 0.5, 0.1] + [0.0, 0.0, 0.8]
    quat = rng.normal(size=4)
    qpos[3:7] = quat / np.linalg.norm(quat)
    qpos[7:] = rng.uniform(lo, hi)
    data.qpos[:] = qpos
    mujoco.mj_kinematics(mj, data)
    s = torch.zeros(1, ROBOT.STATE_DIM, dtype=torch.float64)
    s[0, :7] = torch.from_numpy(qpos[:7])
    s[0, ROBOT.Q] = torch.from_numpy(qpos[7:])  # MJCF hinge order = action order
    got = kin_all.double()(s, velocities=False).pos[0].numpy()
    ref = np.stack([data.xpos[mj.body(n).id] for n in every])
    worst = max(worst, float(np.abs(got - ref).max()))
  print(f"  torch FK vs MuJoCo, all {len(every)} bodies, 4 random poses: max |dpos| {worst:.2e} m")
  check("torch FK matches MuJoCo (< 1e-6 m)", worst < 1e-6, True)

  s = torch.zeros(2, ROBOT.STATE_DIM)
  s[:, 2], s[:, 3] = ROBOT.INIT_POS[2], 1.0
  s[:, ROBOT.Q] = torch.tensor([ROBOT.DEFAULT_JOINT_POS[n] for n in names])
  body = kin(s)
  check("tracked FK shape", tuple(body.pos.shape), (2, 14, 3))
  print("  default pose at INIT_POS, tracked body heights: " + ", ".join(
    f"{n} {float(z):.3f}" for n, z in zip(ROBOT.TRACKED_BODIES, body.pos[0, :, 2])))
  feet = [float(body.pos[0, i, 2]) for i in R.FEET]
  print(f"  default pose at INIT_POS: foot-body origin heights {feet[0]:.4f} / {feet[1]:.4f} m "
        f"(FOOT_CONTACT_Z {ROBOT.FOOT_CONTACT_Z})")
  check("default-pose feet below 0.15 m", max(feet) < 0.15, True)
  data = mujoco.MjData(mj)
  data.qpos[:3] = ROBOT.INIT_POS
  data.qpos[3] = 1.0
  data.qpos[7:] = [ROBOT.DEFAULT_JOINT_POS[n] for n in names]
  mujoco.mj_kinematics(mj, data)
  sole = min(data.geom_xpos[i, 2] - mj.geom_size[i, 0] for i in foot)  # capsules, axis horizontal
  print(f"  default pose: lowest sole {sole:.4f} m at INIT_POS z {ROBOT.INIT_POS[2]} -> "
        f"standing base height {ROBOT.INIT_POS[2] - sole:.4f} m "
        f"(STANDING_PELVIS_HEIGHT {ROBOT.STANDING_PELVIS_HEIGHT})")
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
  check("init pos", tuple(cfg.scene.entities["robot"].init_state.pos), exp["init_pos"])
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
  parser.add_argument("--robot", default="dollhouse_g1",
                      choices=("dollhouse_g1", *HEADLESS), help="robot to check (sets SGPC_ROBOT)")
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
    check_constants_headless(args.robot)
    if args.mjcf:
      check_mjcf_headless(args.robot)
  if args.motions is not None:
    check_motions(args.motions)
  print("OK")


if __name__ == "__main__":
  main()
