"""Robot specification: every robot-dependent name, number and width.

One frozen ``RobotSpec`` per robot is built by that robot's constants module;
``super_gpc.asset_zoo.robots.ROBOT`` selects one. Task code reads joint and
body names, actuation, thresholds and the generalized-state layout from it
instead of hard-coding a joint count or body order.

Generalized state (``kinematics.py``): pelvis position (3), WXYZ quaternion
(4), world linear velocity (3), body angular velocity (3), then the ``NJ``
joint positions and the ``NJ`` joint velocities in canonical action order.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT_DIM = 13  # pelvis pos 3, quat 4, lin vel 3, ang vel 3


@dataclass(frozen=True)
class JointActuation:
  kp: float
  kd: float
  effort_limit: float
  armature: float

  @property
  def action_scale(self) -> float:
    """BeyondMimic rule: 0.25 x nominal effort limit / nominal Kp."""
    return 0.25 * self.effort_limit / self.kp


@dataclass(frozen=True, eq=False)
class RobotSpec:
  # --- identity and asset ------------------------------------------------------
  ROBOT_ID: str
  mjcf_path: Callable[[], Path]
  MJCF_SHA256: str | None  # pinned MJCF hash; None skips verification
  ROBOTS_REVISION: str | None
  entity_cfg: Callable[[], Any]  # MJLab EntityCfg of the training robot
  # --- joints and actuation ----------------------------------------------------
  ACTION_JOINT_NAMES: tuple[str, ...]
  ACTUATION: Mapping[str, JointActuation]
  ACTION_SCALE: Mapping[str, float]
  DEFAULT_JOINT_POS: Mapping[str, float]
  INIT_POS: tuple[float, float, float]  # training reset root position
  FREE_JOINT: str
  # The waist joints in action order (yaw, roll, pitch for the G1s; roll, yaw
  # for the RP1) and the waist yaw joint among them.
  WAIST_JOINTS: tuple[str, ...]
  WAIST_YAW_JOINT: str
  # --- bodies and geoms ----------------------------------------------------------
  PELVIS_BODY: str
  TORSO_BODY: str  # COM randomization, viewer, get-down torso
  ANCHOR_BODY: str  # tracking / encoder alignment anchor
  TRACKED_BODIES: tuple[str, ...]  # PELVIS_BODY first, then ANCHOR_BODY
  FOOT_BODIES: tuple[str, str]  # left, right (link origins scored as feet)
  FOOT_GEOMS: str  # regex
  NOMINAL_FOOT_FRICTION: float
  FOOT_SOLREF_TIMECONST: float
  FOOT_SOLREF_DAMPRATIO: float
  TORSO_CONTACT_BODIES: tuple[str, ...]
  WRIST_CONTACT_BODIES: tuple[str, ...]
  GET_DOWN_AMP_BODIES: tuple[str, ...]  # torso first: on_back reads it
  # --- head (gaze) -----------------------------------------------------------------
  HAS_HEAD: bool
  HEAD_JOINTS: tuple[str, str] | None  # pan, tilt; consecutive in action order
  HEAD_BODY: str | None
  # --- robot-specific thresholds (m) -----------------------------------------------
  FOOT_CONTACT_Z: float  # foot-body origin height below which a foot is in contact
  STANDING_PELVIS_HEIGHT: float  # frozen-prior standing pelvis height
  UPRIGHT_PELVIS_HEIGHT: float  # quiet-pose filter: pelvis above this is upright
  FALLEN_PELVIS_HEIGHT: float  # pelvis below this is fallen
  LYING_TORSO_HEIGHT: float  # torso below this can be lying
  LYING_PELVIS_HEIGHT: float  # reference lying pelvis height
  # --- passive joint friction ------------------------------------------------------
  # Frictionloss set on every action joint by ``get_spec`` (and the exported
  # embodiment); None keeps the MJCF's own values.
  JOINT_FRICTIONLOSS: float | None = None
  # get-down AMP reference clip names; None = the upstream bones-floor set (get_down_cfg.REFERENCE_CLIPS)
  GETDOWN_REFERENCE_CLIPS: tuple[str, ...] | None = None

  # --- derived widths -----------------------------------------------------------
  @property
  def NJ(self) -> int:
    return len(self.ACTION_JOINT_NAMES)

  @property
  def NUM_ACTIONS(self) -> int:
    return self.NJ

  @property
  def STATE_DIM(self) -> int:
    return ROOT_DIM + 2 * self.NJ

  @property
  def Q(self) -> slice:
    """Joint positions in the generalized state."""
    return slice(ROOT_DIM, ROOT_DIM + self.NJ)

  @property
  def QD(self) -> slice:
    """Joint velocities in the generalized state."""
    return slice(ROOT_DIM + self.NJ, ROOT_DIM + 2 * self.NJ)

  @property
  def JOINT_STATE(self) -> slice:
    """Joint positions and velocities in the generalized state."""
    return slice(ROOT_DIM, self.STATE_DIM)

  @property
  def OBS_DIM(self) -> int:
    """Actor frame: joint pos (NJ), joint vel (NJ), gyro (3), gravity (3), prev action (NJ)."""
    return 3 * self.NJ + 6

  @property
  def PREV_ACTION(self) -> slice:
    return slice(2 * self.NJ + 6, 3 * self.NJ + 6)

  @property
  def ENCODER_FRAME_DIM(self) -> int:
    """Torso pos (3), rot6 (6), lin vel (3), ang vel (3), joint pos and vel (2 NJ)."""
    return 15 + 2 * self.NJ

  @property
  def LOCAL_STATE_DIM(self) -> int:
    """Height (1), gravity (3), body lin vel (3), body ang vel (3), joint pos and vel (2 NJ)."""
    return 10 + 2 * self.NJ

  @property
  def INCREMENT_DIM(self) -> int:
    """Pelvis lin and ang velocity deltas (3 + 3), joint velocity deltas (NJ)."""
    return 6 + self.NJ

  @property
  def STATE_ERROR_DIM(self) -> int:
    """Position (3), rotation (3), lin vel (3), then state[10:] (3 + 2 NJ)."""
    return 12 + 2 * self.NJ

  @property
  def QPOS_DIM(self) -> int:
    """Prepared motion qpos: pelvis pos (3), WXYZ (4), joints (NJ)."""
    return 7 + self.NJ

  @property
  def QVEL_DIM(self) -> int:
    """Prepared motion qvel: lin vel (3), ang vel (3), joints (NJ)."""
    return 6 + self.NJ

  # --- name lookups ------------------------------------------------------------
  def joint_index(self, name: str) -> int:
    return self.ACTION_JOINT_NAMES.index(name)

  def tracked_index(self, name: str) -> int:
    return self.TRACKED_BODIES.index(name)

  @property
  def NECK(self) -> slice:
    """Head pan and tilt in canonical action order."""
    if not self.HAS_HEAD or self.HEAD_JOINTS is None:
      raise NotImplementedError(f"{self.ROBOT_ID} has no head joints")
    start = self.joint_index(self.HEAD_JOINTS[0])
    out = slice(start, start + len(self.HEAD_JOINTS))
    assert self.ACTION_JOINT_NAMES[out] == self.HEAD_JOINTS, "head joints must be consecutive"
    return out

  @property
  def WAIST_YAW(self) -> int:
    """Waist yaw joint in canonical action order."""
    assert self.WAIST_YAW_JOINT in self.WAIST_JOINTS
    return self.joint_index(self.WAIST_YAW_JOINT)

  @property
  def WAIST_YAW_ROLL_PITCH(self) -> slice:
    """Waist yaw, roll and pitch, consecutive in action order (the neck solve).

    Only robots with a head need it; a waist without that chain (the RP1's
    roll, yaw) raises."""
    start = self.joint_index(self.WAIST_JOINTS[0])
    out = slice(start, start + 3)
    names = self.ACTION_JOINT_NAMES[out]
    if (
      len(self.WAIST_JOINTS) != 3
      or names != self.WAIST_JOINTS
      or names[0] != self.WAIST_YAW_JOINT
      or not (names[1].endswith("roll_joint") and names[2].endswith("pitch_joint"))
    ):
      raise NotImplementedError(
        f"{self.ROBOT_ID} waist {self.WAIST_JOINTS} is not yaw, roll, pitch consecutive"
      )
    return out

  def verify_asset(self) -> str:
    digest = hashlib.sha256(self.mjcf_path().read_bytes()).hexdigest()
    if self.MJCF_SHA256 is not None and digest != self.MJCF_SHA256:
      raise RuntimeError(f"{self.ROBOT_ID} MJCF hash {digest} != pinned {self.MJCF_SHA256}")
    return digest
