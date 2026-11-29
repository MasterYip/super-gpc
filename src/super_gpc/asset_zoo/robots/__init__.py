"""Robot selection: ``ROBOT`` is the ``RobotSpec`` chosen by ``SGPC_ROBOT``.

Task code reads every robot-dependent name and width from ``ROBOT``. Adding a
robot means writing its constants module (building a ``RobotSpec``) and
registering it in ``ROBOTS``.
"""

from __future__ import annotations

import importlib
import os

from super_gpc.asset_zoo.robots.spec import RobotSpec

DEFAULT_ROBOT = "dollhouse_g1"
# Robot key -> "module:attribute" of its RobotSpec.
ROBOTS = {
  "dollhouse_g1": "super_gpc.asset_zoo.robots.dollhouse_g1.dollhouse_g1_constants:DOLLHOUSE_G1",
  "unitree_g1_29": "super_gpc.asset_zoo.robots.unitree_g1_29.unitree_g1_29_constants:UNITREE_G1_29",
  "rp1_28": "super_gpc.asset_zoo.robots.rp1_28.rp1_28_constants:RP1_28",
}


def load_robot(key: str) -> RobotSpec:
  if key not in ROBOTS:
    raise KeyError(f"unknown SGPC_ROBOT {key!r}; choose one of {sorted(ROBOTS)}")
  module, attr = ROBOTS[key].split(":")
  spec = getattr(importlib.import_module(module), attr)
  assert isinstance(spec, RobotSpec)
  return spec


ROBOT_KEY = os.environ.get("SGPC_ROBOT", DEFAULT_ROBOT)
ROBOT: RobotSpec = load_robot(ROBOT_KEY)
