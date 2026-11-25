"""Foot-sole collision models of the G1 (scripts/setup/make_collision_variant.py) and of the virtual leg of the foot
drops (scripts/setup/make_leg_usd.py, sole.affordance.foot_drops).

  spheres4   the G1's stock collision (Unitree URDF / MJCF): four 5 mm spheres at the sole corners
  capsules7  mjlab's G1 sole: seven lengthwise 1 cm capsules side by side, a plate ~7 x 21 cm. Needs the elliptic
             friction cone (sole.policy.sim.make_sim): under the pyramidal cone they slid at half the friction limit

All in the ankle_roll_link frame, with the sole's lowest point at z = -0.035. ``sole_points`` gives the centres of
points along the geometry and its radius, for contact checks (clearance = z - radius - terrain height); ``check_points``
a few of them for the policy's foot clearance and contact (sole.policy.mdp). The robot wears capsules7 (collision
variant ``capsules_sole7``)."""

from __future__ import annotations

import torch

ROBOT_VARIANT = "capsules_sole7"
VARIANT_SOLES = {"capsules_sole7": "capsules7"}
ROBOT_SOLE = VARIANT_SOLES[ROBOT_VARIANT]

SPHERES4 = ((-0.05, 0.025, -0.03), (-0.05, -0.025, -0.03), (0.12, 0.03, -0.03), (0.12, -0.03, -0.03))
CAPSULES7 = (  # mjlab asset_zoo/robots/unitree_g1/xmls/g1.xml, left_foot{1..7}_collision
    ((0.1, -0.026, -0.025), (0.05, -0.027, -0.025)),
    ((-0.044, -0.018, -0.025), (0.123, -0.018, -0.025)),
    ((-0.052, -0.01, -0.025), (0.13, -0.01, -0.025)),
    ((-0.054, 0.0, -0.025), (0.132, 0.0, -0.025)),
    ((-0.052, 0.01, -0.025), (0.13, 0.01, -0.025)),
    ((-0.044, 0.018, -0.025), (0.123, 0.018, -0.025)),
    ((0.1, 0.026, -0.025), (0.05, 0.026, -0.025)),
)
SOLES = ("spheres4", "capsules7")


def sole_mjcf(sole: str, indent: str = "          ") -> str:
    """The sole's MJCF collision geoms."""
    if sole == "capsules7":
        return "\n".join(
            f'{indent}<geom type="capsule" size="0.01" fromto="{a[0]} {a[1]} {a[2]} {b[0]} {b[1]} {b[2]}" '
            'rgba="0.2 0.2 0.2 1"/>'
            for a, b in CAPSULES7
        )
    assert sole == "spheres4", sole
    return "\n".join(f'{indent}<geom size="0.005" pos="{x} {y} {z}" rgba="0.2 0.2 0.2 1"/>' for x, y, z in SPHERES4)


def sole_points(sole: str) -> tuple[torch.Tensor, float]:
    """Centres of contact check points (K, 3) and their radius: sphere centres, or 5 points along every capsule."""
    if sole == "capsules7":
        t = torch.linspace(0, 1, 5)[:, None]
        pts = [torch.tensor(a) * (1 - t) + torch.tensor(b) * t for a, b in CAPSULES7]
        return torch.cat(pts).float(), 0.01
    assert sole == "spheres4", sole
    return torch.tensor(SPHERES4).float(), 0.005


def check_points(sole: str) -> tuple[torch.Tensor, float]:
    """Heel, mid-sole and toe points on both sides of the sole (K, 3) and their radius (all four stock spheres)."""
    if sole == "capsules7":  # on the two outer full-length capsules' centre lines (y +-0.018, x -0.044..0.123)
        return torch.tensor([(x, y, -0.025) for x in (-0.044, 0.04, 0.123) for y in (0.018, -0.018)]).float(), 0.01
    assert sole == "spheres4", sole
    return torch.tensor(SPHERES4).float(), 0.005
