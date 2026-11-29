"""Unitree G1 29-DoF (MJLab ``unitree_g1``) robot configuration.

The MJCF is MJLab's own G1 (``g1_29dof_rev_1_0``), resolved from the installed
``mjlab`` package and pinned by hash. It has no ``<actuator>`` block and no
head joints (``HAS_HEAD`` False: the headless steering path). Actuation
reuses the Dollhouse G1 BeyondMimic motor groups for every joint the two
robots share (same names, same groups); the wrist pitch and yaw joints, which
the Dollhouse G1 lacks, use MJLab's 4010 group (effort 5 N m, 4010 armature)
with the same 10 Hz natural-frequency / damping-ratio-2 PD rule. Action
scales follow the BeyondMimic rule ``0.25 x effort / kp``.

Joint order is the MJCF tree order, which equals the BONES-SEED CSV order of
the prepared motions (qpos 7 + 29, qvel 6 + 29).
"""

from __future__ import annotations

import hashlib
import importlib.resources
from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from super_gpc.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as DH
from super_gpc.asset_zoo.robots.spec import JointActuation, RobotSpec

ROBOT_ID = "g1_29dof_rev_1_0"
# The pinned mjlab package revision (pyproject.toml) that ships the MJCF.
ROBOTS_REVISION = "dcdf6ce519abfd2ea45e9503ae6fb650b75bb869"
# sha256 of xmls/g1.xml only; the meshes in xmls/assets are not hashed.
MJCF_SHA256 = "febdcbeffbbf84051556ae41a5ac1b43fb479a5d76bdb3f54824dbc2721c20aa"

# Canonical 29-joint action order: the MJCF tree order (= BONES-SEED CSV order).
ACTION_JOINT_NAMES: tuple[str, ...] = (
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
)
NUM_ACTIONS = len(ACTION_JOINT_NAMES)

# Wrist pitch / yaw: MJLab g1_constants.py G1_ACTUATOR_4010 (effort 5 N m,
# 4010 reflected inertia 0.068e-4 x 25^2 = 0.00425, the BeyondMimic 4010
# armature the Dollhouse module also holds), with the Dollhouse PD rule.
EFFORT_4010 = 5.0
_WRIST_4010 = JointActuation(
  DH.ARMATURE_4010 * DH.NATURAL_FREQ**2,
  2.0 * DH.DAMPING_RATIO * DH.ARMATURE_4010 * DH.NATURAL_FREQ,
  EFFORT_4010,
  DH.ARMATURE_4010,
)


def _group(name: str) -> JointActuation:
  if name.endswith(("wrist_pitch_joint", "wrist_yaw_joint")):
    return _WRIST_4010
  return DH.ACTUATION[name]  # shared joint: the Dollhouse BeyondMimic group


ACTUATION: dict[str, JointActuation] = {n: _group(n) for n in ACTION_JOINT_NAMES}
ACTION_SCALE: dict[str, float] = {n: a.action_scale for n, a in ACTUATION.items()}

# The Dollhouse (BeyondMimic) knees-bent pose on shared joints; wrist pitch
# and yaw zero. MJLab's KNEES_BENT_KEYFRAME is the same pose.
DEFAULT_JOINT_POS: dict[str, float] = {
  n: DH.DEFAULT_JOINT_POS.get(n, 0.0) for n in ACTION_JOINT_NAMES
}

FREE_JOINT = "floating_base_joint"
WAIST_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
PELVIS_BODY = "pelvis"
TORSO_BODY = "torso_link"
ANCHOR_BODY = "torso_link"
# The Dollhouse list without the head; the wrist-hand bodies become the most
# distal wrist body (the rubber hand is a mesh geom on wrist_yaw_link).
TRACKED_BODIES: tuple[str, ...] = (
  "pelvis",
  "torso_link",
  "left_hip_roll_link",
  "left_knee_link",
  "left_ankle_roll_link",
  "right_hip_roll_link",
  "right_knee_link",
  "right_ankle_roll_link",
  "left_shoulder_roll_link",
  "left_elbow_link",
  "left_wrist_yaw_link",
  "right_shoulder_roll_link",
  "right_elbow_link",
  "right_wrist_yaw_link",
)
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
FOOT_GEOMS = r"^(left|right)_foot[1-7]_collision$"  # MJLab G1 foot capsules
NOMINAL_FOOT_FRICTION = DH.NOMINAL_FOOT_FRICTION
FOOT_SOLREF_TIMECONST = DH.FOOT_SOLREF_TIMECONST
FOOT_SOLREF_DAMPRATIO = DH.FOOT_SOLREF_DAMPRATIO

# Get-down floor-impact and AMP bodies. The wrist chain is roll, pitch, yaw;
# wrist_roll_link has no collision geom here (the wrist capsule is on
# wrist_pitch_link, the hand capsule on wrist_yaw_link), so all three count.
# The AMP head body is dropped (the torso is already first).
TORSO_CONTACT_BODIES = ("torso_link",)
WRIST_CONTACT_BODIES = (
  "left_wrist_roll_link",
  "left_wrist_pitch_link",
  "left_wrist_yaw_link",
  "right_wrist_roll_link",
  "right_wrist_pitch_link",
  "right_wrist_yaw_link",
)
GET_DOWN_AMP_BODIES = (
  "torso_link",
  "left_wrist_yaw_link",
  "right_wrist_yaw_link",
  "left_ankle_roll_link",
  "right_ankle_roll_link",
)

# Robot-specific heights (m): Dollhouse G1 values, to be tuned for this robot.
# MJLab's MJCF pelvis rest height is 0.793 (straight legs); the knees-bent
# pose keeps the Dollhouse / MJLab KNEES_BENT_KEYFRAME reset height 0.76.
FOOT_CONTACT_Z = DH.FOOT_CONTACT_Z
INIT_POS = DH.INIT_POS
STANDING_PELVIS_HEIGHT = DH.STANDING_PELVIS_HEIGHT
UPRIGHT_PELVIS_HEIGHT = DH.UPRIGHT_PELVIS_HEIGHT
FALLEN_PELVIS_HEIGHT = DH.FALLEN_PELVIS_HEIGHT
LYING_TORSO_HEIGHT = DH.LYING_TORSO_HEIGHT
LYING_PELVIS_HEIGHT = DH.LYING_PELVIS_HEIGHT


def mjcf_path() -> Path:
  """MJLab's G1 MJCF from the installed ``mjlab`` package (meshes in xmls/assets)."""
  root = importlib.resources.files("mjlab")
  return Path(str(root / "asset_zoo" / "robots" / "unitree_g1" / "xmls" / "g1.xml"))


def verify_asset() -> str:
  digest = hashlib.sha256(mjcf_path().read_bytes()).hexdigest()
  if digest != MJCF_SHA256:
    raise RuntimeError(f"{ROBOT_ID} MJCF hash {digest} != pinned {MJCF_SHA256}")
  return digest


def get_spec() -> mujoco.MjSpec:
  """MJLab's G1 MJCF (no actuators); MJLab adds the position actuators below.
  The MJCF has no passive joint damping or friction loss (the Dollhouse MJCF
  has 0.05 / 0.2); armature comes from the actuator configuration."""
  verify_asset()
  spec = mujoco.MjSpec.from_file(str(mjcf_path()))
  assert len(spec.actuators) == 0, "MJLab G1 MJCF unexpectedly has actuators"
  return spec


def _actuator_cfgs() -> tuple[BuiltinPositionActuatorCfg, ...]:
  # One config per joint in canonical action order: ctrl order = action order.
  return tuple(
    BuiltinPositionActuatorCfg(
      target_names_expr=(f"^{name}$",),
      stiffness=a.kp,
      damping=a.kd,
      effort_limit=a.effort_limit,
      armature=a.armature,
    )
    for name, a in ACTUATION.items()
  )


FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=1,
  conaffinity=1,
  condim={FOOT_GEOMS: 3, ".*_collision": 1},
  priority={FOOT_GEOMS: 1, ".*": 0},
  friction={FOOT_GEOMS: (NOMINAL_FOOT_FRICTION,)},
  solref={FOOT_GEOMS: (FOOT_SOLREF_TIMECONST, FOOT_SOLREF_DAMPRATIO)},
)

INIT_STATE = EntityCfg.InitialStateCfg(
  pos=INIT_POS,
  joint_pos=dict(DEFAULT_JOINT_POS),
  joint_vel={".*": 0.0},
)


def get_unitree_g1_29_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=INIT_STATE,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=EntityArticulationInfoCfg(
      actuators=_actuator_cfgs(),
      soft_joint_pos_limit_factor=0.9,
    ),
  )


UNITREE_G1_29 = RobotSpec(
  ROBOT_ID=ROBOT_ID,
  mjcf_path=mjcf_path,
  MJCF_SHA256=MJCF_SHA256,
  ROBOTS_REVISION=ROBOTS_REVISION,
  entity_cfg=get_unitree_g1_29_robot_cfg,
  ACTION_JOINT_NAMES=ACTION_JOINT_NAMES,
  ACTUATION=ACTUATION,
  ACTION_SCALE=ACTION_SCALE,
  DEFAULT_JOINT_POS=DEFAULT_JOINT_POS,
  INIT_POS=INIT_POS,
  FREE_JOINT=FREE_JOINT,
  WAIST_JOINTS=WAIST_JOINTS,
  WAIST_YAW_JOINT=WAIST_JOINTS[0],
  PELVIS_BODY=PELVIS_BODY,
  TORSO_BODY=TORSO_BODY,
  ANCHOR_BODY=ANCHOR_BODY,
  TRACKED_BODIES=TRACKED_BODIES,
  FOOT_BODIES=FOOT_BODIES,
  FOOT_GEOMS=FOOT_GEOMS,
  NOMINAL_FOOT_FRICTION=NOMINAL_FOOT_FRICTION,
  FOOT_SOLREF_TIMECONST=FOOT_SOLREF_TIMECONST,
  FOOT_SOLREF_DAMPRATIO=FOOT_SOLREF_DAMPRATIO,
  TORSO_CONTACT_BODIES=TORSO_CONTACT_BODIES,
  WRIST_CONTACT_BODIES=WRIST_CONTACT_BODIES,
  GET_DOWN_AMP_BODIES=GET_DOWN_AMP_BODIES,
  HAS_HEAD=False,
  HEAD_JOINTS=None,
  HEAD_BODY=None,
  FOOT_CONTACT_Z=FOOT_CONTACT_Z,
  STANDING_PELVIS_HEIGHT=STANDING_PELVIS_HEIGHT,
  UPRIGHT_PELVIS_HEIGHT=UPRIGHT_PELVIS_HEIGHT,
  FALLEN_PELVIS_HEIGHT=FALLEN_PELVIS_HEIGHT,
  LYING_TORSO_HEIGHT=LYING_TORSO_HEIGHT,
  LYING_PELVIS_HEIGHT=LYING_PELVIS_HEIGHT,
)

_R = UNITREE_G1_29
assert (_R.NJ, _R.STATE_DIM, _R.OBS_DIM, _R.ENCODER_FRAME_DIM) == (29, 71, 93, 73)
assert (_R.LOCAL_STATE_DIM, _R.INCREMENT_DIM, _R.STATE_ERROR_DIM) == (68, 35, 70)
assert (_R.QPOS_DIM, _R.QVEL_DIM) == (36, 35)
assert _R.WAIST_YAW == 12 and _R.WAIST_YAW_ROLL_PITCH == slice(12, 15)
assert (_R.tracked_index(_R.PELVIS_BODY), _R.tracked_index(_R.ANCHOR_BODY)) == (0, 1)
assert tuple(_R.tracked_index(b) for b in _R.FOOT_BODIES) == (4, 7)
del _R
