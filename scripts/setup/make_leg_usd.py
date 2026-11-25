"""Write the virtual leg of the foot drops (sole.affordance.foot_drops) as MJCF and convert it to USD.

A load body on a free joint (the share of the robot's weight on this foot: the drops set its mass per drop) and under
it the G1 ankle: pitch then roll joints with the G1 link masses, inertias and armature, and the robot's flat sole
(seven capsules, sole.robot.soles). Joint ranges are measured from the sole lying flat in the default stance (ankle
pitch -0.363): -0.51..+0.89 rad pitch, +-0.26 rad roll. The load has no collision geometry; the drops hold it upright
with an external torque (the rest of the robot) and give the ankle the robot's PD gains.

Writes data/g1_description/g1_leg_probe_capsules7.xml and data/g1_leg_usd_capsules7/. The MJCF importer does not
overwrite: remove the output folder before rebuilding.

Usage: .venv/bin/python scripts/setup/make_leg_usd.py
"""

from __future__ import annotations

import os
import sys

import mujoco

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from sole.robot.soles import sole_mjcf  # noqa: E402

SOLE = "capsules7"  # as sole.affordance.foot_drops.SOLE (not imported here: it starts the simulator's modules)
NAME = f"g1_leg_probe_{SOLE}"
OUT = f"g1_leg_usd_{SOLE}"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")
LOAD_KG = 35.0  # nominal: the drops set the mass per drop
STANCE_PITCH = -0.363
PITCH_RANGE = (-0.87267 - STANCE_PITCH, 0.5236 - STANCE_PITCH)
ROLL_RANGE = (-0.2618, 0.2618)
ARMATURE = 2 * 0.003609725  # as the G1 ankle motors (sole.robot.g1)
geoms = sole_mjcf(SOLE)
xml = f"""<mujoco model="{NAME}">
  <compiler angle="radian" autolimits="true"/>
  <default>
    <joint armature="{ARMATURE}" damping="0"/>
  </default>
  <worldbody>
    <body name="load" pos="0 0 0.5">
      <freejoint name="root"/>
      <inertial pos="0 0 0.1" mass="{LOAD_KG}" diaginertia="10 10 2"/>  <!-- a body pivoting over the ankle -->
      <body name="ankle_pitch_link" pos="0 0 0">
        <inertial pos="-0.007269 0 0.011137" mass="0.074" diaginertia="1.89e-05 1.40805e-05 6.9195e-06"/>
        <joint name="ankle_pitch" axis="0 1 0" range="{PITCH_RANGE[0]:.5f} {PITCH_RANGE[1]:.5f}"/>
        <body name="foot" pos="0 0 -0.017558">
          <inertial pos="0.026505 0 -0.016425" mass="0.608" diaginertia="0.00167218 0.0016161 0.000217621"/>
          <joint name="ankle_roll" axis="1 0 0" range="{ROLL_RANGE[0]} {ROLL_RANGE[1]}"/>
{geoms}
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
os.makedirs(os.path.join(ROOT, "g1_description"), exist_ok=True)
dst_xml = os.path.join(ROOT, "g1_description", f"{NAME}.xml")
open(dst_xml, "w").write(xml)
m = mujoco.MjModel.from_xml_path(dst_xml)
print(f"virtual leg: {m.nbody - 1} bodies, {m.njnt} joints, {m.ngeom} geoms, mass {m.body_mass.sum():.2f} kg, "
      f"pitch range {m.jnt_range[1]}, roll range {m.jnt_range[2]}")  # fmt: skip

# the USD plugins of Isaac Sim's standalone MJCF importer, registered before the importer loads
from pxr import Plug  # noqa: E402  # isort: skip
import isaacsim.asset.importer.utils.impl as _iu  # noqa: E402  # isort: skip

Plug.Registry().RegisterPlugins(os.path.join(os.path.dirname(_iu.__file__), "schemas"))
from isaacsim.asset.importer.mjcf import MJCFImporter, MJCFImporterConfig  # noqa: E402

cfg = MJCFImporterConfig(mjcf_path=os.path.normpath(dst_xml), usd_path=os.path.normpath(os.path.join(ROOT, OUT)))
print(MJCFImporter(cfg).import_mjcf())
