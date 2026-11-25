"""Build the G1's training collision model from data/g1_description/g1_29dof.xml (scripts/setup/urdf_to_mjcf.py).

Each foot's four corner spheres become a flat sole of seven capsules (sole.robot.soles), the pelvis, torso, hips, thighs,
shins and ankles collide through capsules MuJoCo fits to their meshes, and the arms, hands and head do not collide. Writes
data/g1_description/g1_29dof_capsules_sole7.xml (MuJoCo, used by the sim-to-sim test) and data/g1_usd_capsules_sole7
(USD, used by Isaac Lab in training and evaluation).

Usage: .venv/bin/python scripts/setup/make_collision_variant.py
"""

import os
import re
import sys

import mujoco

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from sole.robot.soles import VARIANT_SOLES, sole_mjcf  # noqa: E402

VARIANT = "capsules_sole7"
DATA = os.path.join(REPO, "data")
SRC = os.path.join(DATA, "g1_description", "g1_29dof.xml")
CAPSULE_BODIES = ("pelvis_contour_link", "hip_pitch_link", "hip_roll_link", "hip_yaw_link", "knee_link",
                  "ankle_pitch_link", "torso_link")  # fmt: skip


def collision_mjcf(src: str) -> str:
    """The MJCF text of ``src`` with the training collision geometry."""
    sole_done, body_stack, out = set(), [], []
    for line in open(src).read().split("\n"):
        m = re.search(r'<body name="([^"]+)"', line)
        if m:
            body_stack.append(m.group(1))
        body = body_stack[-1] if body_stack else ""
        indent = line[: len(line) - len(line.lstrip())]
        if "<geom" in line and "contype=" not in line:  # a collision geom
            if ('type="sphere"' in line or "type=" not in line) and body.endswith("ankle_roll_link"):
                # the first corner sphere becomes the sole, the others go
                line = "" if body in sole_done else sole_mjcf(VARIANT_SOLES[VARIANT], indent=indent)
                sole_done.add(body)
            elif 'type="mesh"' in line and body.endswith(CAPSULE_BODIES):
                line = line.replace('type="mesh"', 'type="capsule"')
            else:
                line = line.replace("<geom", '<geom contype="0" conaffinity="0" group="3"', 1)
        if "</body>" in line:
            body_stack.pop()
        out.append(line)
    return "\n".join(out)


def main():
    tmp = os.path.join(DATA, "g1_description", f"_g1_{VARIANT}_tmp.xml")
    with open(tmp, "w") as f:
        f.write(collision_mjcf(SRC))
    fitted = mujoco.MjModel.from_xml_path(tmp)  # MuJoCo fits the capsules to their meshes here
    dst_xml = os.path.join(DATA, "g1_description", f"g1_29dof_{VARIANT}.xml")
    mujoco.mj_saveLastXML(dst_xml, fitted)
    os.remove(tmp)
    m = mujoco.MjModel.from_xml_path(dst_xml)
    names = {int(v): k for k, v in mujoco.mjtGeom.__members__.items()}
    col = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    print(f"{VARIANT}: {len(col)} colliding geoms, mass {m.body_mass.sum():.3f}")
    for g in col:
        print(f"  {m.body(m.geom_bodyid[g]).name:26s} {names[m.geom_type[g]]:14s} size={m.geom_size[g].round(4)}")

    # the USD plugins of Isaac Sim's standalone MJCF importer, registered before the importer loads
    from pxr import Plug  # isort: skip
    import isaacsim.asset.importer.utils.impl as importer_utils  # isort: skip

    Plug.Registry().RegisterPlugins(os.path.join(os.path.dirname(importer_utils.__file__), "schemas"))
    from isaacsim.asset.importer.mjcf import MJCFImporter, MJCFImporterConfig

    usd = os.path.normpath(os.path.join(DATA, f"g1_usd_{VARIANT}"))
    print(MJCFImporter(MJCFImporterConfig(mjcf_path=os.path.normpath(dst_xml), usd_path=usd)).import_mjcf())


if __name__ == "__main__":
    main()
