"""The SOLE controller as it runs on the G1, without torch: numpy, MuJoCo (forward kinematics) and onnxruntime or
TensorRT on a deployment bundle (scripts/export_bundle.py: policy.onnx, perception.onnx, meta.json). The same code
drives the MuJoCo sim2sim (scripts/sim2sim.py) and the robot (onrobot/robot_loop.py), so the simulator tests what the
robot runs.

Frames: ``pose`` = (x, y, heading, z) of the pelvis. The robot has no position estimate: its pose is (0, 0, IMU heading,
0) and the policy reads the map from where it was scanned, turned to the heading now. Sensor points are in each sensor's
own frame (meta.json "lidar" / "depth"); R_rel = the torso's attitude in the pelvis's heading frame (the IMU's roll and
pitch, the waist joints).

A bundle with meta.json "sigma" true also reads the encoder's height sigma: perception.onnx gives it as a fifth output,
Perception.scan returns it with the map, Controller.publish takes it (``sig``) and policy.onnx reads it as its "sig"
input. Bundles without it: sig is None throughout.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

F32 = np.float32


def rot_rpy(r: float, p: float, y: float) -> np.ndarray:
    """Rz(y) Ry(p) Rx(r) (sole.encoder.sensors.rot_rpy)."""
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=F32,
    )


def rot_z(y: float) -> np.ndarray:
    return rot_rpy(0.0, 0.0, y)


def quat_to_mat(q) -> np.ndarray:
    """(w, x, y, z) -> rotation matrix."""
    w, x, y, z = (float(v) for v in q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def heading(R: np.ndarray) -> float:
    return math.atan2(R[1, 0], R[0, 0])


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class Mount:
    """A head sensor on the torso (the training's mount model with the pelvis at the origin): its origin and attitude in
    the pelvis's heading frame for the torso attitude R_rel."""

    def __init__(self, waist, pos, rpy):
        self.w, self.pos, self.Rm = np.array(waist, F32), np.array(pos, F32), rot_rpy(*rpy)

    def pose(self, R_rel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        R = R_rel.astype(F32)
        Rz = rot_z(math.atan2(R[1, 0], R[0, 0]))
        return Rz @ self.w + R @ (self.pos - self.w), R @ self.Rm

    def to_pelvis(self, pts: np.ndarray, R_rel: np.ndarray) -> np.ndarray:
        """Sensor-frame points (n, 3) -> the pelvis's heading frame (sole.deploy.runtime.sensor_to_pelvis)."""
        o, Rs = self.pose(R_rel)
        return (o + pts.astype(F32) @ Rs.T).astype(F32)


class Bundle:
    """The exported networks behind one interface: ``backend`` onnxruntime (CPU), onnxruntime-cuda, or
    tensorrt[-fp32|-tf32|-bf16|-fp16] (engines built from the ONNX files, onrobot.trt; the suffix sets the encoder's
    precision, default tf32; the policy always runs in fp32)."""

    def __init__(self, path: str, backend: str = "onnxruntime", threads: int = 1):
        self.path = path
        self.meta = json.load(open(os.path.join(path, "meta.json")))
        if not self.meta.get("no_reg"):
            raise ValueError(f"{path}: a policy that reads a position estimate; this runtime has none (meta no_reg)")
        self.backend = backend
        self.sigma = bool(
            self.meta.get("sigma")
        )  # the heights' sigma: perception.onnx's 5th output, policy.onnx's "sig"
        if backend.startswith("tensorrt"):
            from .trt import TrtGraph

            prec = backend.split("-")[1] if "-" in backend else "tf32"
            self.pol = TrtGraph(os.path.join(path, "policy.onnx"), "fp32")
            self.per = TrtGraph(os.path.join(path, "perception.onnx"), prec)
            return
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        prov = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if backend == "onnxruntime-cuda"
            else ["CPUExecutionProvider"]
        )
        self.pol = ort.InferenceSession(os.path.join(path, "policy.onnx"), so, providers=prov)
        self.per = ort.InferenceSession(os.path.join(path, "perception.onnx"), so, providers=prov)

    def policy(self, obs_hist, cmd_obs, mu, S, map_pose, pose, age, sig=None):
        """-> action (1, 29), lookup points (1, K, 2). ``age`` (1,): control steps since the map's scan; ``sig`` (1, CX,
        CY): the map's height sigma (a "sigma" bundle)."""
        f = {"obs_hist": obs_hist, "cmd_obs": cmd_obs, "mu": mu, "S": S, "map_pose": map_pose, "pose": pose, "age": age}
        if self.sigma:
            if sig is None:
                raise ValueError("this bundle's policy reads the map's height sigma (meta sigma): pass sig")
            f["sig"] = sig
        return self.pol.run(None, {k: np.ascontiguousarray(v, F32) for k, v in f.items()})

    def perception(self, h, d_prev, e, turn, started):
        """-> h_new, d_new, mu (1, CX, CY), S (1, 4, CX, CY)[, sig (1, CX, CY) for a "sigma" bundle]."""
        f = {"h": h, "d_prev": d_prev, "e": e, "turn": turn, "started": started}
        return self.per.run(None, {k: np.ascontiguousarray(v, F32) for k, v in f.items()})


def voxelize(pts: np.ndarray, ok: np.ndarray, meta: dict) -> np.ndarray:
    """Points (n, 3) in the pelvis's heading frame and validity (n,) -> log point counts (1, nz, NX, NY) in height bins
    above the stance ground (sole.deploy.runtime.voxel_counts)."""
    g = meta["grid"]
    nx, ny, nz, cell, x0, y0 = g["nx"], g["ny"], g["nz"], F32(g["cell"]), F32(g["x0"]), F32(g["y0"])
    lo, hi = g["h_clamp"]
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2] + F32(meta["nominal_pelvis"])
    inside = (
        ok
        & (x >= x0)
        & (x < x0 + F32(nx * g["cell"]))
        & (y >= y0)
        & (y < y0 + F32(ny * g["cell"]))
        & (z > F32(lo - 0.5))
        & (z < F32(hi + 0.5))
    )
    ix = np.clip(((x[inside] - x0) / cell).astype(np.int64), 0, nx - 1)
    iy = np.clip(((y[inside] - y0) / cell).astype(np.int64), 0, ny - 1)
    iz = np.clip(((z[inside] - F32(lo)) / F32(g["dz"])).astype(np.int64), 0, nz - 1)
    v = np.bincount((ix * ny + iy) * nz + iz, minlength=nx * ny * nz).astype(F32)
    return np.log1p(v).reshape(1, nx, ny, nz).transpose(0, 3, 1, 2).copy()


def depth_rays(meta: dict) -> np.ndarray:
    """The D435 rays the encoder was trained on: (W * H, 3) unit vectors in camera_link."""
    d = meta["depth"]
    W, H = d["res"]
    a0, a1 = (math.tan(math.radians(f / 2)) for f in d["fov_deg"])
    U, V = np.meshgrid(np.linspace(-a0, a0, W, dtype=F32), np.linspace(-a1, a1, H, dtype=F32), indexing="ij")
    r = np.stack((np.ones_like(U), U, V), -1).reshape(-1, 3)
    return (r / np.linalg.norm(r, axis=-1, keepdims=True)).astype(F32)


def depth_image_points(depth_m: np.ndarray, fx: float, fy: float, cx: float, cy: float, meta: dict, rays=None):
    """A depth image (rows, cols) [m along the optical axis; 0 = no data] with its intrinsics -> the trained rays'
    points (W * H, 3) in camera_link and validity: each ray reads the pixel it passes through."""
    rays = depth_rays(meta) if rays is None else rays
    # camera_link (x fwd, y left, z up) -> optical (x right, y down, z fwd)
    u = np.round(cx + fx * (-rays[:, 1] / rays[:, 0])).astype(np.int64)
    v = np.round(cy + fy * (-rays[:, 2] / rays[:, 0])).astype(np.int64)
    inimg = (u >= 0) & (u < depth_m.shape[1]) & (v >= 0) & (v < depth_m.shape[0])
    z = np.where(inimg, depth_m[np.clip(v, 0, depth_m.shape[0] - 1), np.clip(u, 0, depth_m.shape[1] - 1)], 0.0).astype(
        F32
    )
    t = z / rays[:, 0]  # range along the ray
    lo, hi = meta["depth"]["range"]
    ok = inimg & (z > 0) & (t > lo) & (t < hi)
    return (rays * t[:, None]).astype(F32), ok


class Perception:
    """The SOLE encoder, one call per scan: its memory, the motion it last predicted and whether it has seen a scan."""

    def __init__(self, bundle: Bundle):
        self.b, m = bundle, bundle.meta
        self.lidar = Mount(m["waist"], m["lidar"]["pos"], m["lidar"]["rpy"])
        self.depth = Mount(m["waist"], m["depth"]["pos"], m["depth"]["rpy"])
        self.reset()

    def reset(self):
        m = self.b.meta
        self.h = np.zeros((1, m["memory"]["ch"], m["grid"]["nx"], m["grid"]["ny"]), F32)
        self.d_prev = np.zeros((1, 4), F32)
        self.started = np.zeros(1, F32)

    def points(self, lidar, lidar_ok, depth, depth_ok, R_rel):
        pts = [self.lidar.to_pelvis(lidar, R_rel)]
        ok = [lidar_ok]
        if depth is not None:
            pts.append(self.depth.to_pelvis(depth, R_rel))
            ok.append(depth_ok)
        return np.concatenate(pts), np.concatenate(ok)

    def scan(self, lidar, lidar_ok, depth, depth_ok, R_rel, turn: float):
        """Sensor-frame points (de-skewed to the scan's end) and validity, R_rel at the scan, the gyro's yaw change
        since the last scan -> the map (mu (CX, CY), S (4, CX, CY), sig (CX, CY) or None without meta sigma) in the
        heading frame of the pelvis at the scan."""
        pts, ok = self.points(lidar, lidar_ok, depth, depth_ok, R_rel)
        e = voxelize(pts, ok, self.b.meta)
        out = self.b.perception(self.h, self.d_prev, e, np.array([turn], F32), self.started)
        self.h, self.d_prev, mu, S = out[:4]
        self.started[:] = 1.0
        return mu[0], S[0], (out[4][0] if self.b.sigma else None)


class Controller:
    """The 50 Hz policy: proprioception history, the latest published map with its scan pose, the heading now -> joint
    position targets (Unitree motor order) for the motors' PD (meta kp / kd)."""

    def __init__(self, bundle: Bundle):
        self.b, m = bundle, bundle.meta
        self.default_q = np.array(m["default_q"], F32)
        self.alpha = np.array(m["action_scale"], F32)
        self.kp, self.kd = np.array(m["kp"], F32), np.array(m["kd"], F32)
        self.H = m["hist"]
        self.reset()

    def reset(self):
        self.hist = None
        self.a_prev = np.zeros(29, F32)
        self.map = None
        self.map_sig = None

    def publish(
        self, mu: np.ndarray, S: np.ndarray, scan_pose, t_scan: float = 0.0, sig: np.ndarray | None = None
    ) -> None:
        """A finished scan's map; ``scan_pose`` = (x, y, heading, z) of the pelvis when it was scanned, ``t_scan`` its
        time [s] (the map's age input); ``sig`` its height sigma (CX, CY) (Perception.scan's third value; a bundle with
        meta sigma needs it)."""
        if self.b.meta.get("sigma") and sig is None:
            raise ValueError(
                "this bundle's policy reads the map's height sigma (meta sigma): publish the map with its sig"
            )
        x, y, psi, z = scan_pose
        # with the map: one assignment each, in this order
        self.map_sig = None if sig is None else sig[None].astype(F32)
        self.map = (
            mu[None].astype(F32),
            S[None].astype(F32),
            np.array([[x, y, psi, z - self.b.meta["nominal_pelvis"]]], F32),
        )
        self.t_scan = t_scan

    def proprio(self, q, qd, gyro, gravity) -> np.ndarray:
        return np.concatenate((q - self.default_q, qd, gyro, gravity, self.a_prev)).astype(F32)

    def step(self, q, qd, gyro, gravity, cmd_obs, psi: float, t_now: float = 0.0, age_max: float | None = None):
        """Joint positions and velocities (29,), the pelvis IMU's gyro and gravity unit vector in its frame, the command
        input (vx, vy, yaw command), the IMU's heading now and the time [s] -> joint targets (29,), the action, the
        lookup points (K, 2). ``age_max``: the map's age input held at most this [control steps] (on the robot the
        oldest the policy trained on: onrobot.robot_loop.Freshness)."""
        assert self.map is not None, "no map published yet"
        o = self.proprio(q, qd, gyro, gravity)
        self.hist = np.repeat(o[None], self.H, 0) if self.hist is None else np.concatenate((self.hist[1:], o[None]))
        mu, S, map_pose = self.map
        # no position estimate: the map is read from where the scan was, turned to the heading now
        pose = np.array([map_pose[0, 0], map_pose[0, 1], psi, map_pose[0, 3] + self.b.meta["nominal_pelvis"]], F32)
        age = np.array([round((t_now - self.t_scan) / self.b.meta["control_dt"])], F32)
        if age_max is not None:
            age = np.minimum(age, F32(age_max))
        a, qloc = self.b.policy(
            self.hist[None], np.asarray(cmd_obs, F32)[None], mu, S, map_pose, pose[None], age, self.map_sig
        )
        self.a_prev = a[0].astype(F32)
        return self.default_q + self.alpha * self.a_prev, self.a_prev, qloc[0]


def cmd_obs(vx: float, vy: float, heading_target: float, psi: float, gain: float = 1.0) -> np.ndarray:
    """The command input: (vx, vy) and a yaw command that steers toward a heading target, clip(gain * heading error)."""
    return np.array([vx, vy, max(-1.0, min(1.0, gain * wrap(heading_target - psi)))], F32)
