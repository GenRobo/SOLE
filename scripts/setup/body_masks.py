"""Which D435 pixels does the G1's own body hide? Ray-casts the robot's visual meshes (MuJoCo) from the head depth
camera, mounted as sole/encoder/sensors.py mounts it, over a grid of arm and leg poses around the policy's default: arm
swing (shoulder pitch), elbow bend and stride phase. Writes data/sensors/d435_body_masks.npz: ``masks`` (K, W*H) bool in
depth_scan's pixel order (column * H + row, row 0 at the bottom) and the poses; sensors.sensor_frames draws one per
depth frame. Hanging hands hide ~12 % of the camera's ground pixels, bent elbows 1-3 %.

Usage: .venv/bin/python scripts/setup/body_masks.py [--mjcf data/g1_description/g1_29dof.xml] [--out ...]
"""

import argparse
import itertools
import math
import os

import mujoco
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# sole/encoder/sensors.py's mount (relative to the pelvis at zero waist angles) and rays, kept here so the script needs
# only MuJoCo
DEPTH_POS = (0.05366, 0.01753, 0.47387)
WAIST = (-0.0039635, 0.0, 0.044)
DEPTH_PITCH, DEPTH_FOV, DEPTH_RES = 0.83078, (87.0, 58.0), (64, 40)

ap = argparse.ArgumentParser()
ap.add_argument("--mjcf", default=os.path.join(REPO, "data", "g1_description", "g1_29dof.xml"))
ap.add_argument("--out", default=os.path.join(REPO, "data", "sensors", "d435_body_masks.npz"))
a = ap.parse_args()

m = mujoco.MjModel.from_xml_path(a.mjcf)
d = mujoco.MjData(m)
torso = m.body("torso_link").id
W, H = DEPTH_RES
t0, t1 = math.tan(math.radians(DEPTH_FOV[0] / 2)), math.tan(math.radians(DEPTH_FOV[1] / 2))
U, V = np.meshgrid(np.linspace(-t0, t0, W), np.linspace(-t1, t1, H), indexing="ij")  # pixel index = column * H + row
dirs_c = np.stack((np.ones_like(U), U, V), -1).reshape(-1, 3)
dirs_c /= np.linalg.norm(dirs_c, axis=1, keepdims=True)
c, s = math.cos(DEPTH_PITCH), math.sin(DEPTH_PITCH)
Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def mask(q: dict) -> np.ndarray:
    mujoco.mj_resetData(m, d)
    for k, v in q.items():
        d.qpos[m.jnt_qposadr[m.joint(k).id]] = v
    mujoco.mj_forward(m, d)
    Rt, pt = d.xmat[torso].reshape(3, 3), d.xpos[torso]
    o = pt + Rt @ (np.array(DEPTH_POS) - np.array(WAIST))  # torso_link sits at the waist joint
    dw = dirs_c @ (Rt @ Ry).T
    n = len(dw)
    gid, dist = np.full(n, -1, dtype=np.int32), np.zeros(n)
    mujoco.mj_multiRay(m, d, o, dw.reshape(-1).copy(), None, 1, m.body("head_link").id, gid, dist, None, n, 4.0)
    return gid >= 0  # the camera sees the robot there (within 4 m): no ground return


poses, masks = [], []
for sh, el, (hip_l, knee_l, hip_r, knee_r) in itertools.product(
    (-0.3, 0.0, 0.2, 0.5),
    (0.2, 0.6, 1.0, 1.4),
    ((0.0, 0.0, 0.0, 0.0), (-0.6, 0.5, 0.3, 0.3), (0.3, 0.3, -0.6, 0.5), (-0.3, 0.9, 0.2, 0.2), (0.2, 0.2, -0.3, 0.9)),
):
    q = {
        "left_shoulder_pitch_joint": sh,
        "right_shoulder_pitch_joint": 0.4 - sh,
        "left_elbow_joint": el,
        "right_elbow_joint": el,
        "left_hip_pitch_joint": hip_l,
        "left_knee_joint": knee_l,
        "right_hip_pitch_joint": hip_r,
        "right_knee_joint": knee_r,
    }
    masks.append(mask(q))
    poses.append((sh, el, hip_l, knee_l, hip_r, knee_r))
masks = np.stack(masks)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
np.savez_compressed(
    a.out,
    masks=masks,
    poses=np.array(poses, np.float32),
    pose_names=np.array(["shoulder_pitch_l", "elbow", "hip_l", "knee_l", "hip_r", "knee_r"]),
)
frac = masks.mean(1)
print(
    f"wrote {a.out}: {len(masks)} poses, hidden pixels min {frac.min():.3f} median {np.median(frac):.3f} "
    f"max {frac.max():.3f}"
)
for el in (0.2, 0.6, 1.0, 1.4):
    sel = np.array([p[1] == el for p in poses])
    print(f"  elbow {el}: hidden {frac[sel].mean():.3f}")
