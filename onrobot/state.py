"""What the robot knows about itself, from the pelvis IMU and the joint encoders only: forward kinematics (MuJoCo on the
training MJCF) for the torso's attitude and the body's extent (its self-filter), and the head sensors' poses for
de-skewing a LiDAR sweep. Torch-free (numpy, mujoco)."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from .runtime import F32, Mount, heading, quat_to_mat, rot_z

# The robot's own body in its sensors: training never saw it (the simulated depth camera drops the pixels the body
# hides, the LiDAR the arms' shadows, the MuJoCo sim2sim the rays that hit the robot), so returns on the arms, torso and
# legs are removed before the encoder: each link's meshes as boxes grown by a margin.
SELF_MARGIN = 0.03  # [m] the legs: LiDAR range noise (2 cm), the mount model against the kinematics (< 1 cm), a link's
# motion between a point's control step and its time (< 1 cm); ground within it of a foot is dropped too. Wider boxes on
# the shins took the floor between the feet
SELF_MARGIN_UPPER = 0.06  # [m] the links from the pelvis up (torso, head, arms): at 0.03 a few returns a sweep off the
# shoulders and head got through, and the encoder painted obstacles up to 36 cm high at the feet from them
LEG_LINKS = ("hip", "knee", "ankle")


def link_boxes(m: mujoco.MjModel, margin: float = SELF_MARGIN, upper: float = SELF_MARGIN_UPPER):
    """The body as boxes, one per mesh of each link (MuJoCo's bounding box of the mesh in its own frame, grown by
    ``margin`` on the legs, ``upper`` elsewhere): body ids (K,), centres (K, 3) and axes (K, 3, 3, columns) in the
    body's frame, half sizes (K, 3)."""
    seen, out = set(), []
    for g in range(m.ngeom):
        key = (int(m.geom_bodyid[g]), int(m.geom_dataid[g]))
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or key in seen:
            continue  # a link's visual and collision copies of a mesh: once; primitives sit inside the meshes
        seen.add(key)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        R = R.reshape(3, 3)
        grow = margin if any(k in m.body(key[0]).name for k in LEG_LINKS) else upper
        out.append((key[0], m.geom_pos[g] + R @ m.geom_aabb[g, :3], R, m.geom_aabb[g, 3:] + grow))
    body, c, R, half = zip(*out)
    return np.array(body), np.array(c), np.array(R), np.array(half)


def inside_boxes(pts: np.ndarray, c: np.ndarray, R: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Which points (n, 3) lie in any box (centres (K, 3), axes (K, 3, 3), half sizes (K, 3)), all in one frame whose
    origin is near the boxes (only points within reach of the farthest box are tested)."""
    hit = np.zeros(len(pts), bool)
    reach = float((np.linalg.norm(c, axis=-1) + np.linalg.norm(half, axis=-1)).max())
    near = np.nonzero((pts * pts).sum(-1) <= reach * reach)[0]
    if len(near):
        loc = np.einsum("kji,nkj->nki", R, pts[near, None, :] - c[None])  # R^T (p - c): each point in each box's frame
        hit[near] = (np.abs(loc) <= half).all(-1).any(-1)
    return hit


class Kinematics:
    """Forward kinematics with the pelvis at the origin: the IMU's attitude (w, x, y, z) and the joint angles (Unitree
    motor order) -> pelvis attitude and torso attitude. After a call, ``body_boxes`` places the body's self-filter boxes
    (link_boxes of the same MJCF)."""

    def __init__(
        self, mjcf: str, joint_names: list[str], margin: float = SELF_MARGIN, upper: float = SELF_MARGIN_UPPER
    ):
        self.m = mujoco.MjModel.from_xml_path(mjcf)
        self.d = mujoco.MjData(self.m)
        jid = [self.m.joint(j).id for j in joint_names]
        self.qadr = np.array([self.m.jnt_qposadr[i] for i in jid])
        self.pelvis = self.m.body("pelvis").id
        self.torso = self.m.body("torso_link").id
        self.box_body, self.box_c, self.box_R, self.box_half = link_boxes(self.m, margin, upper)

    def __call__(self, quat, q) -> tuple[np.ndarray, np.ndarray]:
        d = self.d
        d.qpos[:] = 0.0
        d.qpos[3:7] = quat
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, d)
        return quat_to_mat(quat), d.xmat[self.torso].reshape(3, 3).copy()

    def body_boxes(self) -> tuple[np.ndarray, np.ndarray]:
        """The pose of the last call's body boxes in the pelvis's heading frame (where Perception.points puts sensor
        points): centres (K, 3) and axes (K, 3, 3); their half sizes are ``box_half``."""
        d = self.d
        Rz = rot_z(-heading(d.xmat[self.pelvis].reshape(3, 3))).astype(np.float64)
        Rb = d.xmat[self.box_body].reshape(-1, 3, 3)
        c = d.xpos[self.box_body] + np.einsum("kij,kj->ki", Rb, self.box_c)
        return c @ Rz.T, Rz @ Rb @ self.box_R


def relative_attitude(R_pelvis: np.ndarray, R_torso: np.ndarray) -> np.ndarray:
    """The torso's attitude in the pelvis's heading frame (the perception's R_rel)."""
    return (rot_z(-heading(R_pelvis)) @ R_torso).astype(F32)


def sensor_pose(pose, R_rel: np.ndarray, mount: Mount) -> np.ndarray:
    """A head sensor's pose (4, 4) in the odometry frame from the pelvis pose (x, y, heading, z) and R_rel."""
    o, Rs = mount.pose(R_rel)
    Rz = rot_z(float(pose[2])).astype(np.float64)
    T = np.eye(4)
    T[:3, :3] = Rz @ Rs
    T[:3, 3] = np.array(pose[[0, 1, 3]], np.float64) + Rz @ o
    return T


def deskew(pts: np.ndarray, batch: np.ndarray, T: np.ndarray) -> np.ndarray:
    """LiDAR points (n, 3) measured in the sensor frame at poses T[batch] (K, 4, 4) (odometry frame) -> the sensor frame
    at the sweep's end (T[-1]), as the encoder was trained on (a simulated sweep is registered at its end)."""
    rel = np.linalg.inv(T[-1]) @ T  # (K, 4, 4)
    out = np.einsum("nij,nj->ni", rel[batch, :3, :3], pts) + rel[batch, :3, 3]
    return out.astype(F32)


def yaw_change(psi_now: float, psi_then: float) -> float:
    return (psi_now - psi_then + math.pi) % (2 * math.pi) - math.pi


def so3_log(R: np.ndarray) -> np.ndarray:
    """Rotations (..., 3, 3) -> rotation vectors (..., 3); for the turns between nearby poses (well below pi)."""
    th = np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1.0, 1.0))
    v = np.stack((R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]), -1)
    s = np.sin(th)
    k = np.where(s > 1e-9, th / (2 * np.where(s > 1e-9, s, 1.0)), 0.5)
    return v * k[..., None]


def so3_exp(w: np.ndarray) -> np.ndarray:
    """Rotation vectors (..., 3) -> rotations (..., 3, 3) (Rodrigues)."""
    th = np.linalg.norm(w, axis=-1)[..., None, None]
    W = np.zeros(w.shape[:-1] + (3, 3))
    W[..., 0, 1], W[..., 0, 2], W[..., 1, 2] = -w[..., 2], w[..., 1], -w[..., 0]
    W = W - np.swapaxes(W, -1, -2)
    small = th < 1e-6
    a = np.where(small, 1.0, np.sin(th) / np.where(small, 1.0, th))
    b = np.where(small, 0.5, (1 - np.cos(th)) / np.where(small, 1.0, th * th))
    return np.eye(3) + a * W + b * W @ W


def interp_poses(tt: np.ndarray, T: np.ndarray, ts) -> np.ndarray:
    """Poses T (K, 4, 4) at increasing times tt (K,) -> at times ts (n,) (n, 4, 4): between the two poses around each
    time, the position along the line and the attitude along the shortest turn; the end poses outside them."""
    ts = np.asarray(ts, np.float64)
    if len(tt) == 1:
        return np.repeat(T, len(ts), 0)
    i = np.clip(np.searchsorted(tt, ts, side="right") - 1, 0, len(tt) - 2)
    f = np.clip((ts - tt[i]) / (tt[i + 1] - tt[i]), 0.0, 1.0)
    w = so3_log(np.swapaxes(T[:-1, :3, :3], -1, -2) @ T[1:, :3, :3])  # each interval's turn
    out = np.repeat(np.eye(4)[None], len(ts), 0)
    out[:, :3, :3] = T[i, :3, :3] @ so3_exp(f[:, None] * w[i])
    out[:, :3, 3] = T[i, :3, 3] + f[:, None] * (T[i + 1, :3, 3] - T[i, :3, 3])
    return out
