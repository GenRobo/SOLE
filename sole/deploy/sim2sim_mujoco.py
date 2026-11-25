"""MuJoCo sim2sim of a deployment bundle: the bundle run by the robot-side code (onrobot/: numpy, onnxruntime, LiDAR
de-skew, the body's self-filter) in plain MuJoCo on the G1 MJCF, with the head sensors simulated by ray casts. Nothing
of the training stack is in the loop except the terrain generator and the fall rule; the true pose and terrain only
score the episode (the commanded crossing of sim2sim_score).

What differs from training, on purpose:
  * MuJoCo's own contact model, self-collisions on (training: Newton contacts, no self-collisions)
  * PD on motor torques at 1 kHz clipped at the effort limits, as a motor driver does (training: implicit PD in 5 ms
    substeps); joint armature from sole.robot.g1
  * the MID-360 casts its recorded scan pattern, 20000 rays per 0.1 s sweep spread over the sweep's five control
    steps, each from the sensor's true pose at that step (the robot de-skews the sweep); rays that hit the robot's own
    body are dropped (its self-filter). The D435 casts the encoder's 64 x 40 rays at the end of the sweep. ``sensors``
    "real": range noise (LiDAR 2 cm, depth 2 mm + 4 mm / m^2) and dropout (2 % / 3 %)
  * the sensors sit where the MJCF's torso puts them; the runtime believes the training's mount model
  * the map reaches the policy ``map_latency`` control steps after its sweep ends; actuation ``delay_ms``
Terrain: one tile per episode from sole.terrain.terrain.loco_heights (difficulty drawn in the level's band), a MuJoCo
heightfield; rays hit it as MuJoCo collides with it (two triangles per cell).
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time

import mujoco
import numpy as np
import torch

from onrobot.runtime import Bundle, Controller, Mount, Perception, cmd_obs, depth_rays, heading, quat_to_mat
from onrobot.state import Kinematics, deskew, relative_attitude, sensor_pose, yaw_change
from sole.deploy.export import DEFAULT_PRIOR, run_task
from sole.deploy.sim2sim_score import FALL, GOAL, CrossingScore
from sole.encoder.sensors import MID360_PATTERN
from sole.paths import REPO
from sole.policy.mdp import CONTROL_DT, LocoMDP, LocoRewardCfg
from sole.robot.g1 import G1_JOINT_NAMES, MJCF_PATH, _kd, _kp, action_scale, default_joint_pos_list, motor_of
from sole.robot.kinematics import G1Kinematics
from sole.terrain.terrain import (
    EDGE,
    TILE,
    HeightMap,
    LocoTerrainCfg,
    loco_heights,
    set_interp,
    terrain_generator_cfg,
    tri_raycast_np,
)

PHYS_DT = 0.001  # [s] the motor driver's PD period
HSCALE, VSCALE = 0.025, 0.005
# fixed heightfield elevation range: MuJoCo sizes the terrain's collision bounding box at compile time, so a tile
# taller than the compiled range would be missed by the broad phase
ELEV = 5.0


def bundle_task(bundle: str, meta: dict) -> dict:
    """The benchmark task the bundle's policy trained on (meta.json "task"; an export without one takes it from its
    source checkpoint), with a packaged label model's path made absolute."""
    if "task" in meta:
        task = dict(meta["task"])
        if task.get("stability") and os.path.exists(os.path.join(bundle, task["stability"])):
            task["stability"] = os.path.join(bundle, task["stability"])
    else:
        src = meta["source"]["policy"]
        if not os.path.exists(src):
            raise SystemExit(
                f"{bundle}: meta.json has no task and its source checkpoint {src} is not here: export it again"
            )
        task = run_task(torch.load(src, map_location="cpu", weights_only=False)["args"], src)
    if task.get("term_pit_mask"):
        raise SystemExit(
            f"{bundle}: the run's falls allow pits (--term_pit_mask); this sim2sim scores the standard falls"
        )
    return task


def robot_xml(n: int, collision: str) -> str:
    """The training MJCF with ``collision``'s geometry (sole.robot.g1's variants), a heightfield tile of n x n cells,
    torque motors on every joint, self-collisions and a studio look."""
    path = MJCF_PATH.replace(".xml", f"_{collision}.xml")
    xml = open(path).read()
    # the robot's friction is the simulator's: training randomises it and evaluates at 1.0 (MuJoCo's default)
    xml = re.sub(r'\sfriction="[^"]*"', "", xml)
    md = re.search(r'meshdir="([^"]*)"', xml)
    xml = re.sub(
        r'meshdir="[^"]*"', f'meshdir="{os.path.join(os.path.dirname(path), md.group(1) if md else "")}/"', xml
    )
    motors = "".join(
        f'<motor name="{j}" joint="{j}" gear="1" ctrllimited="true" ctrlrange="{-motor_of(j)[0]} {motor_of(j)[0]}"/>'
        for j in G1_JOINT_NAMES
    )
    world = """
    <light pos="2 -3 7" dir="-0.25 0.35 -1" directional="true" diffuse="0.46 0.46 0.46" specular="0.05 0.05 0.05"
      castshadow="true"/>
    <light pos="-3 2 6" dir="0.3 -0.2 -1" directional="true" diffuse="0.12 0.12 0.13" castshadow="false"/>
    <geom name="terrain" type="hfield" hfield="terrain" rgba="0.86 0.875 0.895 1" contype="1" conaffinity="1"
      friction="1.0 0.005 0.0001"/>
    """
    xml = xml.replace("</worldbody>", world + "</worldbody>")
    half = (n - 1) * HSCALE / 2
    assets = f"""<hfield name="terrain" nrow="{n}" ncol="{n}" size="{half} {half} {ELEV} 0.1"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.985 0.988 0.992" rgb2="0.9 0.915 0.93" width="512"
      height="512"/>"""
    xml = xml.replace("<asset>", "<asset>" + assets, 1)
    head = (
        f'<option timestep="{PHYS_DT}" integrator="implicitfast" cone="elliptic"/>\n  '
        '<visual><global offwidth="1920" offheight="1080"/><quality shadowsize="8192" offsamples="8"/>'
        '<headlight ambient="0.3 0.3 0.31" diffuse="0.14 0.14 0.14" specular="0 0 0"/></visual>\n  '
    )
    xml = re.sub(r"<visual>.*?</visual>", "", xml, flags=re.S)
    xml = xml.replace("<asset>", head + "<asset>", 1)
    return xml.replace("</mujoco>", f"<actuator>{motors}</actuator>\n</mujoco>")


class DeployRunner:
    """One worker: the bundle on the robot-side runtime (onnxruntime, one thread) and the MuJoCo world (fixed tile size,
    heightfield refilled per episode). ``opt``: seconds, vx, sensors ("ideal" / "real"), map_latency [control steps],
    delay_ms, and optionally the resolved ``task``."""

    def __init__(self, bundle: str, opt: dict):
        torch.set_num_threads(1)
        set_interp("tri")  # the fall rule and the map error on MuJoCo's own surface
        self.opt = opt
        self.b = Bundle(bundle, "onnxruntime", threads=1)
        meta = self.b.meta
        self.ctrl, self.perc = Controller(self.b), Perception(self.b)
        self.kin = Kinematics(os.path.join(REPO, meta["mjcf"]), meta["joint_names"])
        self.lidar_m = Mount(meta["waist"], meta["lidar"]["pos"], meta["lidar"]["rpy"])
        self.depth_m = Mount(meta["waist"], meta["depth"]["pos"], meta["depth"]["rpy"])
        self.pattern = np.load(MID360_PATTERN, allow_pickle=False).astype(np.float64)  # (n, 2) azimuth, elevation
        self.drays = depth_rays(meta).astype(np.float64)
        self.period = meta["perception_period_steps"]
        self.n_lidar = meta["lidar"]["points_per_scan"]
        self.task = task = opt.get("task") or bundle_task(bundle, meta)
        prior = (task["stability"] or DEFAULT_PRIOR) if task["crossable"] else ""
        tk = terrain_generator_cfg(crossable_prior=prior, stairs_max=task["stairs_max"]).sub_terrains["flat"].to_dict()
        self.tk = {
            k: tk[k] for k in ("crossable_prior", "step_height_range", "irr_step_height_range", "stairs_rand_cap")
        }
        self.rows = task["terrain_rows"]  # a level's difficulty band, as the run's curriculum
        self.rcfg = LocoRewardCfg()  # the fall rule
        # the MuJoCo world
        self.n = int(TILE / HSCALE)
        self.m = mujoco.MjModel.from_xml_string(robot_xml(self.n, task["collision"]))
        self.d = mujoco.MjData(self.m)
        jid = [self.m.joint(j).id for j in G1_JOINT_NAMES]
        self.qadr = np.array([self.m.jnt_qposadr[i] for i in jid])
        self.vadr = np.array([self.m.jnt_dofadr[i] for i in jid])
        self.act = np.array(
            [int(np.nonzero((self.m.actuator_trnid[:, 0] == i) & (self.m.actuator_trntype == 0))[0][0]) for i in jid]
        )
        for j, v in zip(G1_JOINT_NAMES, self.vadr):
            self.m.dof_armature[v] = motor_of(j)[2]
        self.eff = np.array([motor_of(j)[0] for j in G1_JOINT_NAMES])
        self.m.actuator_ctrlrange[self.act] = np.stack((-self.eff, self.eff), -1)
        self.m.jnt_actfrcrange[jid] = np.stack((-self.eff, self.eff), -1)
        self.kp = np.array([_kp(motor_of(j)[2]) for j in G1_JOINT_NAMES])
        self.kd = np.array([_kd(motor_of(j)[2]) for j in G1_JOINT_NAMES])
        self.gid = self.m.geom("terrain").id
        self.torso = self.m.body("torso_link").id
        self.pelvis = self.m.body("pelvis").id
        # rays: the terrain through tri_raycast_np, the robot's collision meshes (group 0) through MuJoCo's; the terrain
        # geom moves to group 3 so MuJoCo skips it
        self.m.geom_group[self.gid] = 3
        for g in range(self.m.ngeom):  # the head's shell holds the MID-360 (every ray starts inside it)
            if (
                self.m.body(int(self.m.geom_bodyid[g])).name in ("head_link", "logo_link")
                or self.m.geom(g).name == "head_collision"
            ):
                self.m.geom_group[g] = 3
        self.ray_groups = np.array([1, 0, 0, 0, 0, 0], np.uint8)
        self.render_option = mujoco.MjvOption()  # videos draw group 3 too: the terrain, the head
        self.render_option.geomgroup[3] = 1
        # each sensor in the torso link's frame, from where the training's mount model puts it at zero joint angles
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[3] = 1.0
        mujoco.mj_kinematics(self.m, self.d)
        xt, Rt = self.d.xpos[self.torso].copy() - self.d.xpos[self.pelvis], self.d.xmat[self.torso].reshape(3, 3).copy()
        self.sens_t = {}
        for k, mnt in (("lidar", self.lidar_m), ("depth", self.depth_m)):
            o, Rs = mnt.pose(np.eye(3))
            self.sens_t[k] = (Rt.T @ (o - xt), Rt.T @ Rs.astype(np.float64))
        # the fall rule uses the training stack's geometry
        self.kin_t = G1Kinematics("cpu")
        self.default_q = torch.tensor(default_joint_pos_list())
        self.alpha = torch.tensor([action_scale(j) for j in G1_JOINT_NAMES])

    # ------------------------------------------------------------------ world
    def _tile(self, kind: str, level: int, rng: np.random.Generator) -> HeightMap:
        np.random.seed(int(rng.integers(1 << 30)))
        cfg = LocoTerrainCfg(
            kind=kind, size=(TILE, TILE), horizontal_scale=HSCALE, vertical_scale=VSCALE, proportion=1.0, **self.tk
        )
        h, _ = loco_heights((level + np.random.uniform()) / self.rows, cfg)
        z = h.astype(np.float32) * VSCALE  # (x, y)
        lo = float(z.min())
        assert float(z.max()) - lo < ELEV, (kind, level)
        # rows = y; the world is shifted so the lowest terrain sits at z = 0 (MuJoCo does not move a static geom after
        # compile, and the policy only reads heights relative to the pelvis)
        self.m.hfield_data[:] = ((z.T - lo) / ELEV).reshape(-1)
        half = (self.n - 1) * HSCALE / 2
        return HeightMap(torch.tensor(z.T.copy() - lo), -half, -half, HSCALE, HSCALE)

    def _true_sensor(self, k: str) -> tuple[np.ndarray, np.ndarray]:
        Rt = self.d.xmat[self.torso].reshape(3, 3)
        p, R = self.sens_t[k]
        return self.d.xpos[self.torso] + Rt @ p, Rt @ R

    def _cast(self, o: np.ndarray, dirs: np.ndarray, rmax: float):
        n = len(dirs)
        t = tri_raycast_np(self.hf, self.hm.x0, self.hm.y0, self.hm.dx, self.hm.dx, o, dirs, 0.05, rmax)
        gid, dist = np.zeros(n, np.int32), np.zeros(n, np.float64)
        mujoco.mj_multiRay(
            self.m, self.d, o, np.ascontiguousarray(dirs).reshape(-1), self.ray_groups, 1, -1, gid, dist, None, n, rmax
        )
        # the robot's own body first: its self-filter drops the return
        body = (gid >= 0) & (dist < np.where(t > 0, t, np.inf))
        return t, (t > 0) & ~body

    def _lidar(self, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
        """The next ``n`` rays of the pattern from the sensor's true pose: points in its frame and validity."""
        idx = (self.li + np.arange(n)) % len(self.pattern)
        self.li = (self.li + n) % len(self.pattern)
        az, el = self.pattern[idx, 0], self.pattern[idx, 1]
        d_s = np.stack((np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)), -1)
        o, Rs = self._true_sensor("lidar")
        t, ok = self._cast(o, d_s @ Rs.T, self.b.meta["lidar"]["range_max"])
        ok &= t > self.b.meta["lidar"]["range_min"]
        if self.opt["sensors"] == "real":
            t = t + rng.normal(0, 0.02, n)
            ok &= rng.uniform(size=n) > 0.02
        return (d_s * t[:, None]).astype(np.float32), ok

    def _depth(self, rng) -> tuple[np.ndarray, np.ndarray]:
        o, Rs = self._true_sensor("depth")
        t, ok = self._cast(o, self.drays @ Rs.T, self.b.meta["depth"]["range"][1])
        ok &= t > self.b.meta["depth"]["range"][0]
        if self.opt["sensors"] == "real":
            t = t + rng.normal(0, 1, len(t)) * (0.002 + 0.004 * t.clip(0) ** 2)
            ok &= rng.uniform(size=len(t)) > 0.03
        return (self.drays * t[:, None]).astype(np.float32), ok

    def _robot(self):
        """What the robot reads: joints, the pelvis IMU (attitude, gyro in its frame)."""
        d = self.d
        return d.qpos[self.qadr].copy(), d.qvel[self.vadr].copy(), d.qpos[3:7].copy(), d.qvel[3:6].copy()

    def _state_t(self):
        d = self.d
        R = torch.tensor(quat_to_mat(d.qpos[3:7]), dtype=torch.float32)
        f = lambda x: torch.tensor(x, dtype=torch.float32)[None]  # noqa: E731
        return (
            f(d.qpos[0:3]),
            R[None],
            f(d.qvel[0:3]),
            (R @ f(d.qvel[3:6])[0])[None],
            f(d.qpos[self.qadr]),
            f(d.qvel[self.vadr]),
        )

    # ------------------------------------------------------------------ episode
    def _perceive(self, lid: list, quat, q, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """The sweep's end: de-skew its LiDAR batches with the sensor poses, add the depth frame, run the encoder -> mu,
        S, sig (the heights' sigma of a meta "sigma" bundle, else None)."""
        R_p, R_t = self.kin(quat, q)
        R_rel = relative_attitude(R_p, R_t)
        pts = np.concatenate([x[0] for x in lid])
        ok = np.concatenate([x[1] for x in lid])
        batch = np.concatenate([np.full(len(x[0]), i) for i, x in enumerate(lid)])
        T = np.stack([x[2] for x in lid])
        pts = deskew(pts, batch, T)
        dp, dok = self._depth(rng)
        psi = heading(R_p)
        turn = 0.0 if self.psi_scan is None else yaw_change(psi, self.psi_scan)
        self.psi_scan = psi
        t0 = time.perf_counter()
        mu, S, sig = self.perc.scan(pts, ok, dp, dok, R_rel, turn)
        self.t_perc.append(time.perf_counter() - t0)
        # the map against the truth where the next footholds are (0..1 m ahead, 0.4 m to either side): signed error
        m = self.b.meta["map"]
        cx = m["crop_x"][0] + (np.arange(m["cx"]) + 0.5) * self.b.meta["grid"]["cell"]
        cy = m["crop_y"][0] + (np.arange(m["cy"]) + 0.5) * self.b.meta["grid"]["cell"]
        X, Y = np.meshgrid(cx, cy, indexing="ij")
        near = (X > 0.0) & (X < 1.0) & (np.abs(Y) < 0.4)
        p, psi_t = self.d.qpos[0:3], heading(quat_to_mat(self.d.qpos[3:7]))
        wx, wy = p[0] + np.cos(psi_t) * X - np.sin(psi_t) * Y, p[1] + np.sin(psi_t) * X + np.cos(psi_t) * Y
        h = self.hm(torch.tensor(np.stack((wx, wy), -1), dtype=torch.float32)).numpy() - (
            p[2] - self.b.meta["nominal_pelvis"]
        )
        h = np.clip(h, *self.b.meta["grid"]["h_clamp"])  # as the encoder's targets (a pit floor reads as the clamp)
        self.map_err.append((mu - h)[near])
        return mu, S, sig

    @torch.no_grad()
    def episode(self, kind: str, level: int, seed: int, frames=None) -> dict:
        """One episode on a ``kind`` tile at curriculum ``level``. ``frames``: a list that gets (qpos, step) per control
        step; the recording runs on after the score is decided, until a fall or the trial's end."""
        o = self.opt
        rng = np.random.default_rng(seed)
        hm = self.hm = self._tile(kind, level, rng)
        self.hf = hm.h.double().numpy()
        mdp = LocoMDP(
            self.kin_t,
            hm,
            self.default_q,
            torch.zeros(29),
            torch.zeros(29),
            self.alpha,
            torch.tensor(self.eff, dtype=torch.float32),
            self.rcfg,
        )
        mujoco.mj_resetData(self.m, self.d)
        xy = rng.uniform(-0.3, 0.3, 2)
        yaw0 = rng.uniform(-math.pi, math.pi)
        self.d.qpos[0:3] = [xy[0], xy[1], float(hm(torch.tensor(xy, dtype=torch.float32)[None])[0]) + 0.79]
        self.d.qpos[3:7] = [math.cos(yaw0 / 2), 0, 0, math.sin(yaw0 / 2)]
        self.d.qpos[self.qadr] = self.b.meta["default_q"]
        mujoco.mj_forward(self.m, self.d)
        self.ctrl.reset(), self.perc.reset()
        self.li = int(rng.integers(len(self.pattern)))
        self.psi_scan, self.t_perc, t_pol, self.map_err = None, [], [], []
        spawn = self.d.qpos[0:2].copy()
        sub = int(round(self.b.meta["control_dt"] / PHYS_DT))
        delay = int(round(o["delay_ms"] / 1000 / PHYS_DT))
        pending, target, k = [], np.array(self.b.meta["default_q"]), 0
        # this sweep's LiDAR batches; maps in flight (publish step, mu, S, scan pose, scan time, sig)
        lid, maps = [], []
        dt = self.b.meta["control_dt"]
        T = int(o["seconds"] / dt)
        gain = self.b.meta["cmd"]["heading_gain"]
        # the commanded crossing: decided once, then frozen; the diagnostics stop at the decision too (cut)
        sc, cut = CrossingScore(spawn, yaw0, T, dt, TILE / 2 - EDGE), None  # the tile's centre is (0, 0)
        for t in range(T):
            mujoco.mj_kinematics(self.m, self.d)
            q, qd, quat, gyro = self._robot()
            R_p, R_t = self.kin(quat, q)
            # no position estimate: the IMU's heading only; the map is read as if the robot had not moved since the
            # scan, and the sweep is de-skewed for rotation only
            pose = np.array([0.0, 0.0, heading(R_p), 0.0])
            R_rel = relative_attitude(R_p, R_t)
            if t == 0:  # the first sweep, all at once from the spawn pose, shown at once (as training's resets)
                pts, ok = self._lidar(self.n_lidar, rng)
                lid = [(pts, ok, sensor_pose(pose, R_rel, self.lidar_m))]
                mu, S, sig = self._perceive(lid, quat, q, rng)
                self.ctrl.publish(mu, S, pose, 0.0, sig)
                lid = []
            else:
                pts, ok = self._lidar(self.n_lidar // self.period, rng)
                lid.append((pts, ok, sensor_pose(pose, R_rel, self.lidar_m)))
                if len(lid) == self.period:
                    mu, S, sig = self._perceive(lid, quat, q, rng)
                    maps.append((t + o["map_latency"], mu, S, pose.copy(), t * dt, sig))
                    lid = []
            while maps and maps[0][0] <= t:
                _, mu, S, sp, ts, sig = maps.pop(0)
                self.ctrl.publish(mu, S, sp, ts, sig)
            t0 = time.perf_counter()
            tgt, _, _ = self.ctrl.step(
                q,
                qd,
                gyro.astype(np.float32),
                (-R_p[2, :]).astype(np.float32),
                cmd_obs(o["vx"], 0.0, yaw0, heading(R_p), gain),
                pose[2],
                t * dt,
            )
            t_pol.append(time.perf_counter() - t0)
            pending.append((k + delay, tgt))
            for _ in range(sub):
                while pending and pending[0][0] <= k:
                    target = pending.pop(0)[1]
                qj, qdj = self.d.qpos[self.qadr], self.d.qvel[self.vadr]
                self.d.ctrl[self.act] = np.clip(self.kp * (target - qj) - self.kd * qdj, -self.eff, self.eff)
                mujoco.mj_step(self.m, self.d)
                k += 1
            S1 = self._state_t()
            if not all(torch.isfinite(x).all() for x in S1):
                sc.step(t, None, True)
                break
            if frames is not None:
                frames.append((self.d.qpos.copy(), t))
            term = bool(mdp.termination(S1, mdp.geometry(S1))[0])
            if not sc.decided and sc.step(t, self.d.qpos[0:2], term):
                cut = (len(self.map_err), len(self.t_perc), len(t_pol))
            if (term and sc.decided) or (sc.decided and frames is None):  # a counted fall ends the episode (and its
                break  # recording), else the decision; a fall the rim excuses does not (the crossing may still come)
        if cut is not None:  # the steps after the decision (a recording) are not scored
            self.map_err, self.t_perc, t_pol = (x[:n] for x, n in zip((self.map_err, self.t_perc, t_pol), cut))
        fell = sc.state == FALL
        err = np.concatenate(self.map_err)
        return {
            **sc.result(),
            "along": min(sc.along, GOAL),
            "t_fall": sc.t if fell else -1,
            "map_mae": float(np.abs(err).mean()),
            "map_bias": float(err.mean()),
            "perc_ms": 1000 * float(np.mean(self.t_perc)),
            "pol_ms": 1000 * float(np.mean(t_pol)),
            "steps": sc.t + 1,
        }


def render_video(runner: DeployRunner, kind: str, level: int, seed: int, out: str, label: str):
    """One episode rendered to an mp4 (1920 x 1080, 50 fps; MUJOCO_GL=egl without a display) and a poster frame."""
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

    frames = []
    res = runner.episode(kind, level, seed, frames=frames)
    W, H = 1920, 1080
    ren = mujoco.Renderer(runner.m, H, W)
    if ren._mjr_context is not None:
        mujoco.mjr_uploadHField(runner.m, ren._mjr_context, 0)
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation = 4.4, -24.0
    q0 = frames[0][0]
    yaw = math.degrees(2 * math.atan2(q0[6], q0[3]))
    cam.azimuth = yaw + 65.0
    look = q0[0:3].copy()
    ff = subprocess.Popen(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            "50",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "22",
            "-preset",
            "slow",
            "-movflags",
            "+faststart",
            out,
        ],
        stdin=subprocess.PIPE,
    )
    p = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
    font = ImageFont.truetype(p, 34) if os.path.exists(p) else ImageFont.load_default(size=34)
    poster = img = None
    for i, (qpos, t) in enumerate(frames):
        runner.d.qpos[:] = qpos
        mujoco.mj_kinematics(runner.m, runner.d)
        mujoco.mj_camlight(runner.m, runner.d)
        look = 0.92 * look + 0.08 * qpos[0:3]
        cam.lookat[:] = [look[0], look[1], look[2] - 0.35]
        ren.update_scene(runner.d, camera=cam, scene_option=runner.render_option)
        img = Image.fromarray(ren.render())
        dr = ImageDraw.Draw(img)
        dr.rounded_rectangle((48, 44, 48 + dr.textlength(label, font=font) + 48, 108), radius=14, fill=(255, 255, 255))
        dr.text((72, 56), label, fill=(32, 33, 36), font=font)
        dr.text((W - 150, 56), f"{t * CONTROL_DT:4.1f} s", fill=(95, 99, 104), font=font)
        if i == int(len(frames) * 0.45):
            poster = img.copy()
        ff.stdin.write(np.asarray(img).tobytes())
    ff.stdin.close()
    ff.wait()
    (poster or img).save(os.path.splitext(out)[0] + "_poster.png")
    print("wrote", out, json.dumps(res))
