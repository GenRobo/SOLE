"""Foot drops: a G1 foot on a compliant ankle under a body load, dropped on the training terrain, gives the labels the
label model is fitted to.

Each drop simulates a virtual leg (scripts/setup/make_leg_usd.py) with the training physics (Newton contacts,
MuJoCo-Warp, 4 substeps per 20 ms step): a load body on a free joint and under it the G1 ankle, pitch and roll joints
with the robot's PD gains, torque limit and range, ending in the robot's flat sole (seven capsules, ``SOLE``). A drop
picks a foot centre and yaw on a terrain tile, a stance point 0.25-0.4 m behind it whose ground is ``z_ref`` (the
level the robot walks on), a touchdown velocity, sole tilt and friction, and a load of 0.5-1.5 x the robot's weight.
The foot is released 1.5 cm above max(z_ref, terrain under the sole); the rest of the robot holds the load upright
with an external torque (``HOLD_*``) and pushes it sideways after touchdown by up to ``SHEAR`` x its weight. The
compliant ankle lets the sole settle onto the surface. After ``LEG_SETTLE_STEPS`` the drop is labelled
(sole.affordance.label_model.LABELS):

  unsupported  the foot centre went more than ``DROP_MAX`` below z_ref at any time, or never touched down
  tip          the sole could not settle under the load: an ankle joint at its limit, its contacts on a line rather
               than an area (``SUPPORT_WIDTH``), or the load tilted more than ``HOLD_TILT_DEG``
  slip         the foot centre slid more than ``SLIP_M`` horizontally after its first contact
  stable       none of the above (the positive label of the released label model)
"""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
import numpy as np
import torch
import warp as wp
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass, instantiate
from newton import ModelFlags

from sole.affordance.label_model import PATCH_BLUR, patch_features
from sole.policy.mdp import CONTROL_DT, FOOT_CENTER
from sole.robot.g1 import DATA_DIR, _kd, _kp, motor_of
from sole.robot.soles import sole_points
from sole.terrain.terrain import PLATFORM, TILE, HeightMap, terrain_generator_cfg, terrain_importer_cfg
from sole.utils.rotations import mat_to_quat, quat_to_mat, so3_exp, so3_log

SOLE = "capsules7"  # the robot's flat sole (sole.robot.soles)
LEG_USD = f"{DATA_DIR}/g1_leg_usd_{SOLE}/g1_leg_probe_{SOLE}/g1_leg_probe_{SOLE}.usda"
DROP_MAX = 0.25  # [m] below z_ref: deeper than any stair step
SLIP_M = 0.04
CONTACT_M = 0.01  # sole clearance counted as contact (as the policy's foot contact)
ROBOT_KG = 35.0
LOAD_SCALE = (0.5, 1.5)  # x the robot's weight: double support .. landing
SHEAR = 0.3  # horizontal push on the load after touchdown, up to this x its weight, any direction
HOLD_KP, HOLD_KD, HOLD_MAX = (
    400.0,
    110.0,
    200.0,
)  # the rest of the robot keeping the load upright [Nm/rad, Nm s/rad, Nm]
HOLD_TILT_DEG = 10.0  # the load tilted more than this: the foothold knocked the robot over
LEG_SETTLE_STEPS = 30  # 0.6 s
PITCH_JOINT_Z = 0.017558  # ankle pitch axis above the ankle_roll_link frame
LIMIT_MARGIN = 0.02  # [rad] an ankle joint this close to its limit is saturated
SUPPORT_WIDTH = 0.008  # [m] contacts spread less than this across their main axis (std) stand on a line, not an area
OUT_KEYS = ("patch", "cond", "label", "kind", "level", "xy", "yaw", "z_ref", "st", "probe")  # saved per drop


def _support_width(xy: torch.Tensor, on: torch.Tensor) -> torch.Tensor:
    """Spread [m] (std along the minor axis) of the contacting sole points ``xy`` (K, 2) (sole frame), ``on`` (n, K);
    0 with fewer than 3 in contact."""
    w = on.float()
    n = w.sum(-1, keepdim=True).clamp(min=1)
    mu = w @ xy / n
    d = xy[None] - mu[:, None]
    cov = torch.einsum("nk,nki,nkj->nij", w, d, d) / n[..., None]
    minor = torch.linalg.eigvalsh(cov)[:, 0].clamp(min=0).sqrt()
    return torch.where(on.sum(-1) >= 3, minor, torch.zeros_like(minor))


def column_kinds(gen) -> list[int]:
    """Terrain kind of every column (Isaac Lab's curriculum layout)."""
    props = np.array([c.proportion for c in gen.sub_terrains.values()], dtype=float)
    cum = np.cumsum(props / props.sum())
    return [int(np.min(np.where(col / gen.num_cols + 0.001 < cum)[0])) for col in range(gen.num_cols)]


class FootDropSim:
    """``num_drops`` virtual legs dropped in parallel on a ``num_rows`` x ``num_cols`` grid of terrain tiles (columns
    split between the kinds of ``proportions``, rows of rising difficulty), built from terrain seed ``seed``."""

    def __init__(self, sim_cfg, num_drops: int, hscale: float = 0.025, proportions: dict | None = None, seed: int = 0,
                 num_rows: int = 10, num_cols: int = 12):  # fmt: skip
        self.device = dev = sim_cfg.device
        self.sole = SOLE
        _, _, arm = motor_of("left_ankle_pitch_joint")
        ankle = ImplicitActuatorCfg(
            joint_names_expr=["ankle_.*"],
            effort_limit_sim=50.0,
            velocity_limit_sim=37.0,
            stiffness=_kp(arm),
            damping=_kd(arm),
            armature=arm,
        )
        self.sim = SimulationContext(sim_cfg)
        gen = terrain_generator_cfg(
            num_rows=num_rows, num_cols=num_cols, horizontal_scale=hscale, seed=seed, proportions=proportions
        )

        @configclass
        class FootDropSceneCfg(InteractiveSceneCfg):
            terrain = terrain_importer_cfg(gen)
            # the converter makes the leg an articulation, as it does the G1
            foot = ArticulationCfg(
                prim_path="{ENV_REGEX_NS}/Foot",
                spawn=sim_utils.UsdFileCfg(
                    usd_path=LEG_USD,
                    variants={"Physics": "mujoco"},
                    activate_contact_sensors=False,
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(
                        disable_gravity=False, linear_damping=0.0, angular_damping=0.0
                    ),
                ),
                init_state=ArticulationCfg.InitialStateCfg(
                    pos=(0.0, 0.0, 2.0), joint_pos={".*": 0.0}, joint_vel={".*": 0.0}
                ),
                actuators={"ankle": ankle},
            )

        self.scene = instantiate(FootDropSceneCfg(num_envs=num_drops, env_spacing=0.0, replicate_physics=True))
        self.sim.reset()
        self.foot = self.scene["foot"]
        self.terrain = self.scene.terrain
        model = self.sim.backend_manager.get_model()
        self.hm = HeightMap.from_newton(model, dev)
        self.hm_stab = self.hm.blurred(PATCH_BLUR)
        self.N = num_drops
        self.kind_names = list(gen.sub_terrains.keys())
        self.col_kind = torch.tensor(column_kinds(gen), device=dev)
        self.num_rows, self.num_cols = num_rows, num_cols
        # friction as in the policy's simulator: ground 0.3 and pair friction = max, so the foot's value acts
        self._mu_view = wp.to_torch(self.foot._root_view.get_attribute("shape_material_mu", model)[:, 0])
        shape_body = wp.to_torch(model.shape_body)
        wp.to_torch(model.shape_material_mu)[shape_body < 0] = 0.3
        pts, self.r = sole_points(SOLE)
        self.fp = pts.to(dev)  # contact check points on the sole
        self.fc = FOOT_CENTER.to(dev)
        self.load_id, self.foot_id = self.foot.find_bodies("load")[0][0], self.foot.find_bodies("foot")[0][0]
        self.jp, self.jr = self.foot.find_joints("ankle_pitch")[0][0], self.foot.find_joints("ankle_roll")[0][0]
        lim = self.foot.data.joint_pos_limits.torch[0]
        self.q_lo, self.q_hi = lim[:, 0].clone(), lim[:, 1].clone()

    # ------------------------------------------------------------------ sampling
    def _sample_sites(self, n: int):
        """Foot centres, yaws, stance points and their grounds on random tiles, avoiding stance points inside holes."""
        dev = self.device
        xs, yaws, zr, rows, cols, sts = [], [], [], [], [], []
        got = 0
        while got < n:
            m = 2 * (n - got) + 64
            row = torch.randint(0, self.num_rows, (m,), device=dev)
            col = torch.randint(0, self.num_cols, (m,), device=dev)
            org = self.terrain.terrain_origins[row, col]
            # uniform over the tile outside the spawn platform (flat tiles included: they are the easy negatives)
            u = (torch.rand(m, 2, device=dev) * 2 - 1) * (TILE / 2 - 0.3)
            keep = u.abs().max(-1).values > PLATFORM / 2 - 0.3
            xy = org[:, :2] + u
            yaw = (torch.rand(m, device=dev) * 2 - 1) * math.pi
            back = 0.25 + 0.15 * torch.rand(m, device=dev)
            st = xy - back[:, None] * torch.stack((torch.cos(yaw), torch.sin(yaw)), -1)
            z_st = self.hm(st)
            a = torch.arange(8, device=dev) * math.pi / 4
            ring = st[:, None, :] + 0.3 * torch.stack((torch.cos(a), torch.sin(a)), -1)
            keep &= z_st > self.hm(ring).max(-1).values - 0.5  # the robot stands on a surface, not in a pit
            for acc, v in ((xs, xy), (yaws, yaw), (zr, z_st), (rows, row), (cols, col), (sts, st)):
                acc.append(v[keep])
            got += int(keep.sum())
        cat = lambda v: torch.cat(v)[:n]  # noqa: E731
        return cat(xs), cat(yaws), cat(zr), cat(rows), cat(cols), cat(sts)

    def _conditions(self, n: int) -> torch.Tensor:
        """(vx, vy, vz) of the foot centre in its yaw frame, sole roll, pitch, friction (COND_LO..COND_HI)."""
        dev = self.device
        u = lambda lo, hi: torch.empty(n, device=dev).uniform_(lo, hi)  # noqa: E731
        return torch.stack(
            (u(-0.2, 0.5), u(-0.2, 0.2), u(-0.6, -0.05), u(-0.15, 0.15), u(-0.15, 0.15), u(0.3, 1.2)), -1
        )

    # ------------------------------------------------------------------ one batch of drops
    @torch.no_grad()
    def drop(self) -> dict:
        """One batch of N drops -> per-drop tensors: the label model's inputs ("patch", "cond") and "label"; the
        terrain "kind" and "level"; the site ("xy", "yaw", "z_ref", stance point "st") where the encoder renders scans;
        "probe" (N, 8): load / robot weight, push / load weight, final ankle pitch and roll, sole points in contact,
        load tilt [deg], support width [m], final foot speed [m/s]; "finite" (N,): the simulation stayed finite."""
        n, dev = self.N, self.device
        xy, yaw, z_ref, row, col, st = self._sample_sites(n)
        cond = self._conditions(n)
        roll, pitch = cond[:, 3], cond[:, 4]
        zero = torch.zeros_like(yaw)
        R = so3_exp(torch.stack((zero, zero, yaw), -1)) @ so3_exp(torch.stack((zero, pitch, zero), -1)) @ \
            so3_exp(torch.stack((roll, zero, zero), -1))  # fmt: skip
        R_yp = so3_exp(torch.stack((zero, zero, yaw), -1)) @ so3_exp(torch.stack((zero, pitch, zero), -1))
        c_off = torch.einsum("nij,j->ni", R, self.fc)
        s_off = torch.einsum("nij,kj->nki", R, self.fp)  # sole points relative to the ankle (n, K, 3)
        ankle_xy = xy - c_off[:, :2]
        sph_xy = ankle_xy[:, None, :] + s_off[..., :2]
        base = torch.maximum(z_ref, self.hm(sph_xy).max(-1).values)
        ankle_z = base + 0.015 + self.r - s_off[..., 2].min(-1).values
        pos = torch.cat((ankle_xy, ankle_z[:, None]), -1)
        # the load stands upright on the pitch axis; the ankle joints carry the sole's tilt
        R_up = so3_exp(torch.stack((zero, zero, yaw), -1))
        pos = pos + R_yp[:, :, 2] * PITCH_JOINT_Z
        q = mat_to_quat(R_up)
        q0 = torch.zeros(n, len(self.q_lo), device=dev)
        q0[:, self.jp], q0[:, self.jr] = pitch, roll
        q0 = torch.maximum(torch.minimum(q0, self.q_hi), self.q_lo)
        load = ROBOT_KG * torch.empty(n, device=dev).uniform_(*LOAD_SCALE)
        self.foot.set_masses_index(masses=load[:, None], body_ids=[self.load_id])
        push_dir = torch.rand(n, device=dev) * 2 * math.pi
        push = SHEAR * torch.rand(n, device=dev)
        shear = (push * load * 9.81)[:, None] * torch.stack(
            (torch.cos(push_dir), torch.sin(push_dir), torch.zeros_like(yaw)), -1
        )
        pose = torch.cat((pos, q[:, 1:4], q[:, 0:1]), -1)  # xyzw for Isaac Lab
        c, s = torch.cos(yaw), torch.sin(yaw)
        v = torch.stack((c * cond[:, 0] - s * cond[:, 1], s * cond[:, 0] + c * cond[:, 1], cond[:, 2]), -1)
        vel = torch.cat((v, torch.zeros_like(v)), -1)
        ids = torch.arange(n, device=dev)
        self._mu_view[:] = cond[:, 5:6]
        self.sim.backend_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
        self.foot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
        self.foot.write_root_link_velocity_to_sim_index(root_velocity=vel, env_ids=ids)
        self.foot.write_joint_position_to_sim_index(position=q0, env_ids=ids)
        self.foot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q0), env_ids=ids)
        self.scene.reset(ids)
        self.foot.set_joint_position_target_index(target=q0, env_ids=ids)
        feat = patch_features(self.hm_stab, xy, yaw, z_ref)

        min_rel = torch.full((n,), 1e9, device=dev)
        touched = torch.zeros(n, dtype=torch.bool, device=dev)
        xy_first = torch.zeros(n, 2, device=dev)
        for _ in range(LEG_SETTLE_STEPS):
            tilt, tau = self._hold(R_up)
            self.foot.permanent_wrench_composer.set_forces_and_torques_index(
                forces=(shear * touched[:, None])[:, None],
                torques=tau[:, None],
                body_ids=[self.load_id],
                is_global=True,
            )
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(CONTROL_DT)
            d = self.foot.data
            P = d.body_link_pose_w.torch[:, self.foot_id]
            Rt = quat_to_mat(torch.cat((P[:, 6:7], P[:, 3:6]), -1))
            cen = P[:, :3] + torch.einsum("nij,j->ni", Rt, self.fc)
            sph = P[:, None, :3] + torch.einsum("nij,kj->nki", Rt, self.fp)
            clear = sph[..., 2] - self.r - self.hm(sph[..., :2])
            con = (clear < CONTACT_M).any(-1)
            new = con & ~touched
            xy_first = torch.where(new[:, None], cen[:, :2], xy_first)
            touched |= con
            min_rel = torch.minimum(min_rel, cen[:, 2] - z_ref)
        finite = torch.isfinite(cen).all(-1)
        unsupported = (min_rel < -DROP_MAX) | ~touched | ~finite
        qj = d.joint_pos.torch
        saturated = ((qj - self.q_lo < LIMIT_MARGIN) | (self.q_hi - qj < LIMIT_MARGIN)).any(-1)
        on = clear < CONTACT_M
        n_contact = on.sum(-1)
        width = _support_width(self.fp[:, :2], on)
        tilt, _ = self._hold(R_up)
        tip = ~unsupported & (saturated | (width < SUPPORT_WIDTH) | (tilt > HOLD_TILT_DEG))
        slip = ~unsupported & ~tip & ((cen[:, :2] - xy_first).norm(dim=-1) > SLIP_M)
        label = torch.zeros(n, dtype=torch.long, device=dev)
        label[slip], label[tip], label[unsupported] = 1, 2, 3
        speed = d.body_link_vel_w.torch[:, self.foot_id, :3].norm(dim=-1)
        probe = torch.stack(
            (load / ROBOT_KG, push, qj[:, self.jp], qj[:, self.jr], n_contact.float(), tilt, width, speed), -1
        )
        return {"patch": feat, "cond": cond, "label": label, "kind": self.col_kind[col], "level": row, "finite": finite,
                "xy": xy, "yaw": yaw, "z_ref": z_ref, "st": st, "probe": probe}  # fmt: skip

    def _hold(self, R_up: torch.Tensor):
        """Tilt of the load from upright [deg] and the torque (world) with which the rest of the robot holds it."""
        d = self.foot.data
        P, w = d.root_link_pose_w.torch, d.root_link_vel_w.torch[:, 3:6]
        Rl = quat_to_mat(torch.cat((P[:, 6:7], P[:, 3:6]), -1))
        err = torch.einsum("nij,nj->ni", R_up, so3_log(R_up.transpose(-1, -2) @ Rl))
        tau = -HOLD_KP * err - HOLD_KD * w
        tau = tau * (HOLD_MAX / tau.norm(dim=-1, keepdim=True).clamp(min=HOLD_MAX))
        return torch.rad2deg(err.norm(dim=-1)), tau
