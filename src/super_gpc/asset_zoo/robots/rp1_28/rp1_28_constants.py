"""RoboParty RP1 28-DoF (PartyMimic ``rp1_28dof_mjlab``) robot configuration.

The MJCF is the capsule-collision ``rp1_28dof.xml`` our RP1 motion data was
converted against (PartyMimic ``data/rp1_28dof_mjlab``), pinned by the sha256
of the XML text. Its STL meshes are about 80 MB, so the asset is not vendored:
``SGPC_RP1_MJCF`` names the XML (meshes in the sibling ``meshes/``), default
``DEFAULT_MJCF`` below. The MJCF carries one torque ``<motor>`` per joint
(named by the joint); ``get_spec`` strips them and MJLab adds the position
actuators below, and ``write_embodiment`` replaces them by the generated
``<joint>_actuator`` position actuators.

Actuation, standing pose, reset height and joint frictionloss are PartyMimic's
``src/partymimic/rp1/rp1_constants.py`` (RoboParty's PD gains / effort limits /
armatures; the wrist yaw and pitch joints take the wrist group). Unlike the G1
modules, Kp / Kd are RoboParty's values, not the 10 Hz / damping-ratio-2
armature rule; the action scale is the same BeyondMimic rule
``0.25 x effort / kp`` PartyMimic uses for both robots.

Joint order is the MJCF tree order (= the ``bones_rp1_28_50h`` manifest
``jointOrder``): legs, waist roll then yaw (no waist pitch), arms with wrist
roll, yaw, pitch. Left / right pitch-type axes are mirror images
(``0 1 0`` / ``0 -1 0``; left knee bends negative), hence the signed default
pose. No pelvis or torso_link: the free-joint root is ``base_link`` and
``waist_yaw_link`` (it carries the shoulders and the torso / head capsules) is
the torso. Headless (``HAS_HEAD`` False).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from super_gpc.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as DH
from super_gpc.asset_zoo.robots.spec import JointActuation, RobotSpec

ROBOT_ID = "rp1_28dof_mjlab"
ROBOTS_REVISION = None  # not a package asset; provenance in the module docstring
MJCF_ENV = "SGPC_RP1_MJCF"
DEFAULT_MJCF = (
  "/mnt/4090-4/masteryip/PegasusMoDye/agent-runs/rebuttal-ce37-rp1/laneA/data/"
  "rp1_28dof_mjlab/rp1_28dof.xml"
)
# sha256 of rp1_28dof.xml only; the meshes are not hashed.
MJCF_SHA256 = "744311192e9a8ecfb34c6acaacf68662f333217196cc3a340464f85af5d1f8c7"

# Canonical 28-joint action order: the MJCF tree order (= the prepared motions).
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
  "waist_roll_joint",
  "waist_yaw_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_yaw_joint",
  "left_wrist_pitch_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_yaw_joint",
  "right_wrist_pitch_joint",
)
NUM_ACTIONS = len(ACTION_JOINT_NAMES)

# PartyMimic rp1_constants.ACTUATORS: (kp, kd, effort limit, armature) per group.
_WAIST_HIP_PITCH_ROLL_KNEE = JointActuation(120.0, 7.5, 140.0, 0.0290856)
_HIP_YAW_SHOULDER_PITCH = JointActuation(35.0, 2.5, 55.0, 0.00884)
_ANKLE = JointActuation(25.0, 1.5, 64.0, 0.006266268)
_ARM = JointActuation(12.5, 0.75, 32.0, 0.00313313)


def _group(name: str) -> JointActuation:
  if name in ("waist_roll_joint", "waist_yaw_joint") or name.endswith(
    ("hip_pitch_joint", "hip_roll_joint", "knee_joint")
  ):
    return _WAIST_HIP_PITCH_ROLL_KNEE
  if name.endswith(("hip_yaw_joint", "shoulder_pitch_joint")):
    return _HIP_YAW_SHOULDER_PITCH
  if name.endswith(("ankle_pitch_joint", "ankle_roll_joint")):
    return _ANKLE
  if name.endswith(
    (
      "shoulder_roll_joint",
      "shoulder_yaw_joint",
      "elbow_joint",
      "wrist_roll_joint",
      "wrist_yaw_joint",
      "wrist_pitch_joint",
    )
  ):
    return _ARM
  raise KeyError(name)


ACTUATION: dict[str, JointActuation] = {n: _group(n) for n in ACTION_JOINT_NAMES}
ACTION_SCALE: dict[str, float] = {n: a.action_scale for n, a in ACTUATION.items()}
# PartyMimic JOINT_FRICTIONLOSS on every hinge (rp1_description robot.xml);
# the MJCF's 0.01 joint damping is kept.
JOINT_FRICTIONLOSS = 0.1

# PartyMimic DEFAULT_JOINT_POS (signs follow the mirrored axes); zero elsewhere.
DEFAULT_JOINT_POS: dict[str, float] = {n: 0.0 for n in ACTION_JOINT_NAMES}
DEFAULT_JOINT_POS.update(
  {
    "left_hip_pitch_joint": -0.1,
    "right_hip_pitch_joint": 0.1,
    "left_knee_joint": -0.3,
    "right_knee_joint": 0.3,
    "left_ankle_pitch_joint": -0.2,
    "right_ankle_pitch_joint": -0.2,
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_pitch_joint": -0.2,
    "left_shoulder_roll_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "left_elbow_joint": -1.2,
    "right_elbow_joint": 1.2,
  }
)

FREE_JOINT = "base_link_freejoint"
WAIST_JOINTS = ("waist_roll_joint", "waist_yaw_joint")  # action order; no waist pitch
WAIST_YAW_JOINT = "waist_yaw_joint"
PELVIS_BODY = "base_link"
TORSO_BODY = "waist_yaw_link"  # carries the shoulders (PartyMimic com_body)
ANCHOR_BODY = "waist_yaw_link"
# The Unitree G1 29-DoF roles; the distal wrist body is wrist_pitch_link (the
# wrist chain is roll, yaw, pitch). PartyMimic tracks the same 14 bodies.
TRACKED_BODIES: tuple[str, ...] = (
  "base_link",
  "waist_yaw_link",
  "left_hip_roll_link",
  "left_knee_link",
  "left_ankle_roll_link",
  "right_hip_roll_link",
  "right_knee_link",
  "right_ankle_roll_link",
  "left_shoulder_roll_link",
  "left_elbow_link",
  "left_wrist_pitch_link",
  "right_shoulder_roll_link",
  "right_elbow_link",
  "right_wrist_pitch_link",
)
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
# The seven foot capsules per side (toe / outer / inner neg|pos, center), on the
# ankle roll links.
FOOT_GEOMS = r"^(left|right)_foot_\w+_collision$"
# Our G1 foot contact (the MJCF's own is friction 0.9, condim 4); training
# randomizes the foot friction.
NOMINAL_FOOT_FRICTION = DH.NOMINAL_FOOT_FRICTION
FOOT_SOLREF_TIMECONST = DH.FOOT_SOLREF_TIMECONST
FOOT_SOLREF_DAMPRATIO = DH.FOOT_SOLREF_DAMPRATIO

# Get-down floor-impact and AMP bodies. Of the wrist chain (roll, yaw, pitch)
# only wrist_pitch_link has a collision geom; all three count, as for the
# Unitree G1. The torso / head capsules are on waist_yaw_link.
TORSO_CONTACT_BODIES = ("waist_yaw_link",)
WRIST_CONTACT_BODIES = (
  "left_wrist_roll_link",
  "left_wrist_yaw_link",
  "left_wrist_pitch_link",
  "right_wrist_roll_link",
  "right_wrist_yaw_link",
  "right_wrist_pitch_link",
)
GET_DOWN_AMP_BODIES = (
  "waist_yaw_link",
  "left_wrist_pitch_link",
  "right_wrist_pitch_link",
  "left_ankle_roll_link",
  "right_ankle_roll_link",
)

# Robot-specific heights (m). FIRST GUESSES, to be tuned for this robot.
# Standing base height: the default pose with the soles on the ground puts
# base_link at 0.7754 (MJCF base pos z 0.78, PartyMimic reset 0.78, PDPlanner
# standing_root_z 0.775, bones_rp1_28_50h median base z 0.767). Pelvis / torso
# thresholds are the Dollhouse G1 values scaled by 0.775 / 0.78 (the G1
# standing height; the prepared-motion median ratio, 0.767 / 0.775, is 0.989).
INIT_POS = (0.0, 0.0, 0.78)  # PartyMimic init_state pos
STANDING_PELVIS_HEIGHT = 0.775
_SCALE = STANDING_PELVIS_HEIGHT / DH.STANDING_PELVIS_HEIGHT
UPRIGHT_PELVIS_HEIGHT = round(DH.UPRIGHT_PELVIS_HEIGHT * _SCALE, 3)  # 0.696
FALLEN_PELVIS_HEIGHT = round(DH.FALLEN_PELVIS_HEIGHT * _SCALE, 3)  # 0.447
# Lying heights from the RP1 get-down reference clips (spread_out_R_001 A428-A430 and
# mirrors, R2R-retargeted): lying flat (torso chest-up > 0.95) the waist_yaw_link
# origin sits at 0.149-0.169 m (median per clip, p90 <= 0.189) and base_link at
# 0.19-0.21 m; base_link is above the torso origin because its origin is offset up.
# The scaled G1 values (0.199 / 0.099) gave A428 a 0.04 s on-back stretch and a
# pelvis target the robot cannot reach. With 0.25 every reference lies on its back
# for >= 6.7 s (chest-up > 0.8 gate unchanged).
LYING_TORSO_HEIGHT = 0.25
LYING_PELVIS_HEIGHT = 0.20
# get-down AMP references: the upstream set minus A428_M. Retargeted to the RP1, A428_M
# rolls with the torso briefly back above 0.25 m (first on-back stretch 0.36 s at 0.28,
# 6.1 s only from 0.30), so the reference crop (first stretch minus 1.5 s) rejects it;
# the A429 / A430 pairs lie on their back for >= 6.7 s at 0.25.
GETDOWN_REFERENCE_CLIPS = (
  "spread_out_R_001__A429",
  "spread_out_R_001__A429_M",
  "spread_out_R_001__A430",
  "spread_out_R_001__A430_M",
)
# Ankle-roll origin height below which a foot is in contact. The G1's 0.045 is
# its 0.035 sole depth (foot capsule axis 0.025 + radius 0.01 below the origin)
# plus 1 cm; the RP1 soles sit 0.045 below the origin (axis 0.035 + 0.01), so
# the same 1 cm margin gives 0.055 (the height ratio alone would give 0.045,
# the flat-foot origin height itself).
FOOT_CONTACT_Z = 0.055


def mjcf_path() -> Path:
  """``$SGPC_RP1_MJCF`` or ``DEFAULT_MJCF`` (meshes in the sibling ``meshes/``)."""
  return Path(os.environ.get(MJCF_ENV, DEFAULT_MJCF))


def verify_asset() -> str:
  digest = hashlib.sha256(mjcf_path().read_bytes()).hexdigest()
  if digest != MJCF_SHA256:
    raise RuntimeError(f"{ROBOT_ID} MJCF hash {digest} != pinned {MJCF_SHA256}")
  return digest


def get_spec() -> mujoco.MjSpec:
  """The RP1 MJCF without its torque motors; MJLab adds the position actuators
  below. Every action joint gets PartyMimic's frictionloss; the MJCF's joint
  damping (0.01) stays and armature comes from the actuator configuration."""
  verify_asset()
  spec = mujoco.MjSpec.from_file(str(mjcf_path()))
  assert len(spec.actuators) == NUM_ACTIONS, "RP1 MJCF: expected one motor per joint"
  for actuator in list(spec.actuators):
    spec.delete(actuator)
  for joint in spec.joints:
    if joint.name in ACTUATION:
      joint.frictionloss = JOINT_FRICTIONLOSS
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


def get_rp1_28_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=INIT_STATE,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=EntityArticulationInfoCfg(
      actuators=_actuator_cfgs(),
      soft_joint_pos_limit_factor=0.9,
    ),
  )


RP1_28 = RobotSpec(
  ROBOT_ID=ROBOT_ID,
  mjcf_path=mjcf_path,
  MJCF_SHA256=MJCF_SHA256,
  ROBOTS_REVISION=ROBOTS_REVISION,
  entity_cfg=get_rp1_28_robot_cfg,
  ACTION_JOINT_NAMES=ACTION_JOINT_NAMES,
  ACTUATION=ACTUATION,
  ACTION_SCALE=ACTION_SCALE,
  DEFAULT_JOINT_POS=DEFAULT_JOINT_POS,
  INIT_POS=INIT_POS,
  FREE_JOINT=FREE_JOINT,
  WAIST_JOINTS=WAIST_JOINTS,
  WAIST_YAW_JOINT=WAIST_YAW_JOINT,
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
  GETDOWN_REFERENCE_CLIPS=GETDOWN_REFERENCE_CLIPS,
  JOINT_FRICTIONLOSS=JOINT_FRICTIONLOSS,
)

_R = RP1_28
assert (_R.NJ, _R.STATE_DIM, _R.OBS_DIM, _R.ENCODER_FRAME_DIM) == (28, 69, 90, 71)
assert (_R.LOCAL_STATE_DIM, _R.INCREMENT_DIM, _R.STATE_ERROR_DIM) == (66, 34, 68)
assert (_R.QPOS_DIM, _R.QVEL_DIM) == (35, 34)
assert _R.WAIST_YAW == 13
assert (_R.tracked_index(_R.PELVIS_BODY), _R.tracked_index(_R.ANCHOR_BODY)) == (0, 1)
assert tuple(_R.tracked_index(b) for b in _R.FOOT_BODIES) == (4, 7)
del _R
