"""What the policy viewer (scripts/play.py) derives from a recorded take, in numpy: footprints, the encoder map's cells
and the policy's lookups in the world, and the dynamics model's prediction error over its horizon.

A take holds, per control step t (0.02 s) and robot i, the state the policy acted on at t: ``qpos`` (T, N, 36),
``fcen`` (T, N, 2, 3) foot centres, ``con`` (T, N, 2) soft foot contacts, the lookups ``look`` (T, N, K, 3), and the
index ``map_idx`` (T, N) of the encoder map the policy read, among ``map_z`` (M, CX, CY) world heights on the crop
``crop`` (x0, x1, y0, y1) of the heading frame of each map's scan pose ``map_pose`` (M, 4: x, y, heading, ground).
From every ``d_t`` step the dynamics model predicts ``d_pel`` (D, N, H + 1, 3) pelvis positions, the first at the
start.
"""

from __future__ import annotations

import math

import numpy as np


def touchdowns(con: np.ndarray, k: int, n: int) -> np.ndarray:
    """The last ``n`` touchdowns up to step ``k`` as rows (step, foot), oldest first: the steps at which a foot's
    contact ``con`` (T, 2) rises above 0.5."""
    c = con[: k + 1] > 0.5
    rise = np.argwhere(c[1:] & ~c[:-1])
    rise[:, 0] += 1
    return rise[max(len(rise) - n, 0) :]


def crop_cells(shape: tuple, crop) -> np.ndarray:
    """Cell centres (CX, CY, 2) of a map of ``shape`` (CX, CY) on ``crop`` (x0, x1, y0, y1), in its heading frame."""
    cx, cy = shape
    gx = crop[0] + (np.arange(cx) + 0.5) * (crop[1] - crop[0]) / cx
    gy = crop[2] + (np.arange(cy) + 0.5) * (crop[3] - crop[2]) / cy
    return np.stack(np.meshgrid(gx, gy, indexing="ij"), -1)


def map_points(z: np.ndarray, pose: np.ndarray, crop) -> np.ndarray:
    """World points (CX * CY, 3) of a map's cells: heights ``z`` (CX, CY) placed at its scan pose ``pose``."""
    g = crop_cells(z.shape, crop)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    x, y = pose[0] + c * g[..., 0] - s * g[..., 1], pose[1] + s * g[..., 0] + c * g[..., 1]
    return np.stack((x, y, z), -1).reshape(-1, 3)


def crop_coords(xy: np.ndarray, pose: np.ndarray, crop) -> np.ndarray:
    """World points ``xy`` (..., 2) in the crop coordinates (..., 2) of maps at scan poses ``pose`` (..., 4), -1 to 1
    across the crop (as sole.encoder.online.PerceivedMap reads them). ``pose`` broadcasts against ``xy``."""
    d = xy - pose[..., :2]
    c, s = np.cos(pose[..., 2]), np.sin(pose[..., 2])
    gx, gy = c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]
    return np.stack(((gx - crop[0]) / (crop[1] - crop[0]) * 2 - 1, (gy - crop[2]) / (crop[3] - crop[2]) * 2 - 1), -1)


def heading(wxyz: np.ndarray) -> np.ndarray:
    """Yaw [rad] of quaternions ``wxyz`` (..., 4)."""
    w, x, y, z = np.moveaxis(wxyz, -1, 0)
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def prediction_error(pel: np.ndarray, d_t: np.ndarray, d_pel: np.ndarray):
    """The dynamics model's pelvis error [m] per horizon step 1..H over the predictions that end inside the take:
    (median (H,), 90th percentile (H,)), or None if none does. ``pel`` (T, 3) the take's pelvis, ``d_pel`` (D, H + 1,
    3) the predictions from the steps ``d_t`` (D,)."""
    H = d_pel.shape[1] - 1
    errs = [
        np.linalg.norm(d_pel[j, 1:] - pel[t0 + 1 : t0 + H + 1], axis=-1)
        for j, t0 in enumerate(d_t)
        if t0 + H < len(pel)
    ]
    if not errs:
        return None
    e = np.stack(errs)
    return np.median(e, 0), np.percentile(e, 90, 0)
