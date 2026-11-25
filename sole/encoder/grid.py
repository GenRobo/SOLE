"""The robot-centric map grid the SOLE encoder predicts on.

Heading frame (x forward, origin at the pelvis, gravity-aligned), heights relative to the stance ground
``z_ref = pelvis z - NOMINAL_PELVIS``. 80 x 80 cells of 4 cm: 1.0 m behind to 2.2 m ahead, 1.6 m to either side. The
policy's lookups read up to ~1.3 m ahead, and a 0.64 s imagined rollout acts on the map of its start, so the map must
still cover that after up to 0.64 m of walking; the MID-360 sees 360 deg, and turns, side steps and steps back need the
map beside and behind the robot.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

CELL = 0.04  # [m]
GRID_X0, GRID_Y0 = -1.0, -1.6  # [m] the grid's back right corner
NX, NY = 80, 80
H_CLAMP = (-1.0, 1.0)  # [m] heights relative to z_ref
_gx = GRID_X0 + CELL * (torch.arange(NX) + 0.5)
_gy = GRID_Y0 + CELL * (torch.arange(NY) + 0.5)
GRID = torch.stack(torch.meshgrid(_gx, _gy, indexing="ij"), -1)  # (NX, NY, 2) cell centres


def sample_grid(m: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    """Bilinear lookup of grid maps ``m`` (B, C, NX, NY) at heading-frame points ``xy`` (B, K, 2) -> (B, K, C)."""
    gx = (xy[..., 0] - GRID_X0) / (NX * CELL) * 2 - 1  # along NX (dim -2)
    gy = (xy[..., 1] - GRID_Y0) / (NY * CELL) * 2 - 1
    # grid_sample: the last grid coordinate indexes dim -2 (rows), the first dim -1 (columns)
    g = torch.stack((gy, gx), -1).unsqueeze(1)  # (B, 1, K, 2)
    return F.grid_sample(m, g, align_corners=False, padding_mode="border").squeeze(2).transpose(1, 2)
