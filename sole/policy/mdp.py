"""The locomotion MDP: rewards, falls, the training-only touchdown rule, and the features the networks read.

Everything here is an analytic, differentiable function of the state ``S = (p, R, v, w, q, qd)`` (world pelvis position,
rotation, linear and angular velocity, joint positions and velocities), the command and the terrain, so the simulator's
transitions and the dynamics model's imagined ones are scored by the same code. The terrain is static context: it is
never predicted, only looked up through :class:`~sole.terrain.terrain.HeightMap` at the simulated or imagined body
positions, so imagination sees the true terrain wherever it goes.

Command ``c = (vx, vy, psi*)``: planar velocity in the frame of the target heading psi*; the yaw-rate command
``wz* = clip(k (psi* - psi), +-1)`` is recomputed from the current heading.

With the label model set (:meth:`LocoMDP.set_stability`), each foot gets the label model's logit on the true terrain
under it (:meth:`LocoMDP.foot_logit`). The stance hazard pays for standing where the foothold affordance is low, and the
training-only touchdown rule ends an episode at a touchdown below a threshold (:meth:`LocoMDP.unsafe_touchdown` in the
simulator, :meth:`LocoMDP.soft_unsafe_touchdown` in imagination).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from sole.affordance.label_model import (
    COND_HI,
    COND_LO,
    HAZARD_RANGE,
    HAZARD_SAFE,
    NOMINAL_PELVIS,
    PATCH_BLUR,
    PATCH_SHAPE,
    patch_features,
)
from sole.robot.g1 import G1_JOINT_NAMES
from sole.robot.kinematics import G1Kinematics
from sole.robot.soles import ROBOT_SOLE, check_points
from sole.terrain.terrain import HeightMap
from sole.utils.rotations import mat_to_6d, mat_to_quat, mm, mv, quat_to_mat, yaw_mat

CONTROL_DT = 0.02
NUM_J = 29
STATE_DIM = 71
# simulation context xi = [friction, joint offsets (29), torso centre-of-mass offset (3)]
XI_DIM = 33
# sim2real context xi2 = [kp scale (29), kd scale, torso added mass [kg], actuator delay [control steps]]
XI2_DIM = 29 + 1 + 1 + 1
# extra dynamics-model inputs under domain randomization: previous two executed actions, xi2, push force (heading frame)
S2R_WM_EXTRA = 29 + 29 + XI2_DIM + 3
CMD_DIM = 3
PROPRIO_DIM = 29 + 29 + 3 + 3 + 29

# sensor noise (uniform half-widths) of the proprioception [q - q0, qd, gyro, gravity, a_prev]
PROPRIO_NOISE = torch.cat(
    (torch.full((29,), 0.01), torch.full((29,), 0.5), torch.full((3,), 0.2), torch.full((3,), 0.05), torch.zeros(29))
)

# sole check points of the robot's collision model (ankle_roll_link frame) and their radius: heel, mid-sole, toe, L/R
FOOT_POINTS, SPHERE_R = check_points(ROBOT_SOLE)
FOOT_CENTER = torch.tensor([0.035, 0.0, -0.03])
# terrain stencil around each foot point, in the foot's yaw frame
STENCIL = torch.tensor([[0.0, 0.0], [0.03, 0.0], [-0.03, 0.0], [0.0, 0.03], [0.0, -0.03]])
# pelvis-centred grid in the heading frame (dynamics model and falls): 5 x 5 at 0.2 m
_g = torch.linspace(-0.4, 0.4, 5)
PELVIS_GRID = torch.stack(torch.meshgrid(_g, _g, indexing="ij"), -1).reshape(-1, 2)
PELVIS_CORE = [i for i, xy in enumerate(PELVIS_GRID.tolist()) if abs(xy[0]) < 0.25 and abs(xy[1]) < 0.25]
# height map of the critic and the query head: 17 x 11 points from 0.6 m behind the pelvis to 1.0 m ahead, +-0.5 m
# sideways (0.1 m apart), heading frame
_mx, _my = torch.linspace(-0.6, 1.0, 17), torch.linspace(-0.5, 0.5, 11)
MAP_GRID = torch.stack(torch.meshgrid(_mx, _my, indexing="ij"), -1).reshape(-1, 2)
MAP_DIM = MAP_GRID.shape[0]
WM_TERRAIN_DIM = 2 * len(FOOT_POINTS) * len(STENCIL) + 4 + 25
INV_DIM = 1 + 6 + 3 + 3 + 29 + 29
# [logit] width of soft_unsafe_touchdown's step: 1 logit above the threshold a touchdown still ends 12 %, 2 above 2 %
UNSAFE_TEMP = 0.5


def head_grid(a: dict | None = None) -> torch.Tensor:
    """The query head's map points (MAP_GRID) for a run with args ``a``; refuses args that ask for another map."""
    if a is not None and (a.get("map_back", 0.6) != 0.6 or a.get("q_map_cell", 0.0)):
        raise ValueError(
            f"only the 17 x 11 head map is supported (map_back {a.get('map_back')}, q_map_cell {a.get('q_map_cell')})"
        )
    return MAP_GRID.clone()


@dataclass
class LocoRewardCfg:
    """Rewards (per second; ``reward`` multiplies by CONTROL_DT) and falls. The trainer sets the recipe's values
    (sole.policy.task.reward_cfg); evaluations build the falls from these defaults."""

    lin_vel_std: float = 0.5
    yaw_rate_std: float = 0.5
    w_lin_vel: float = 1.0
    w_yaw_rate: float = 0.5
    w_alive: float = 0.25
    w_upright: float = -1.0
    w_ang_vel_xy: float = -0.05
    w_lin_vel_z: float = -0.2
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    w_posture_upper: float = -0.2
    w_posture_hip: float = -0.5
    w_torque: float = -2e-5
    w_slip: float = -0.2
    w_swing_clearance: float = -2.0
    swing_height: float = 0.06
    # the feet closer than feet_min_dist: sideways in the heading frame, or with feet_close_2d their planar distance
    # (sideways alone also charges a foot placed ahead of the other on stones in a line)
    w_feet_close: float = -5.0
    feet_min_dist: float = 0.14
    feet_close_2d: bool = False
    w_low_body: float = -10.0
    body_height: float = 0.70
    w_stand_still: float = -0.5
    # natural gait (AME-2's G1 smoothness terms), each from (S0, S1) so imagination pays them too:
    #   w_joint_reg: ||qd1||^2 + 0.01 ||tau||^2 + 0.001 ||qdd||^2 over all joints, tau the applied PD torque at
    #     S0, qdd = (qd1 - qd0) / CONTROL_DT;
    #   w_body_acc: sum over the links of >= 0.1 kg of |a| [m/s^2], each link's centre-of-mass acceleration over
    #     the step;
    #   w_contact_force: relu(min(F, 2 W) - W)^2 with W = contact_weight and F the total contact force of the
    #     step, exact from the centre of mass's momentum: F = |m (dv_com / dt + g) - F_push| (m: the robot's mass
    #     plus the randomized torso mass). The dynamics model predicts no per-link contact forces: in double
    #     support F is the two feet's sum.
    w_joint_reg: float = 0.0
    w_body_acc: float = 0.0
    w_contact_force: float = 0.0
    contact_weight: float = 400.0  # [N]
    smooth_log: bool = False  # log the three terms (and the force) also at weight 0
    # upper body, per second, from S1:
    #   w_torso_sway: the torso_link's roll and pitch rates in its own frame plus its yaw rate relative to the pelvis,
    #     squared and summed [rad^2/s^2];
    #   w_waist_l1: sum of |q - default| over the 3 waist joints [rad];
    #   w_arm_l1: sum of |q - default| over the 14 shoulder, elbow and wrist joints [rad]
    w_torso_sway: float = 0.0
    w_waist_l1: float = 0.0
    w_arm_l1: float = 0.0
    upper_log: bool = False  # log the three terms also at weight 0
    soft_limit_factor: float = 0.9
    term_height: float = 0.30
    term_gravity_z: float = -0.35  # projected gravity z above this (tilt > ~70 deg) is a fall
    # the pelvis this far below the highest terrain within +-0.4 m is a fall: an upright robot that dropped into a gap
    # or between stones (the +-0.2 m core can lie entirely over the pit floor). Inside the grid the terrain rises at
    # most ~0.6 m, below a standing pelvis (~0.75 m)
    term_pit_depth: float = 0.10
    # falls on the held-out kinds' pit maps (LocoMDP.pit, sole.terrain.terrain.pit_floor_map), which let a robot climb
    # and drop ledges and pass walls and posts: the pit rule fires with the pelvis over a pit floor and term_pit_depth
    # below the level of the ground that pit was cut from, and term_height counts from the lowest ground within +-0.2 m
    # that is not a pit floor. On tiles of the other kinds the map is NaN and both rules are as above
    term_pit_mask: bool = False
    # terrain kinds whose touchdowns the training-only touchdown rule spares (LocoMDP.unsafe_skip)
    term_unsafe_skip: str = ""
    # with the label model: stance on ground the label model expects to fail, per foot and second
    w_hazard: float = -1.0
    heading_gain: float = 1.0
    # the heading reward times the speed-tracking reward: holding the heading pays only while also moving as commanded
    # (ungated, a robot standing at an edge under a walking command kept most of the walking reward)
    yaw_gate: bool = False
    # the speed tracked in the frame of the commanded heading, not the robot's own: walking along a pit edge after
    # turning away from the command earns nothing (in the robot's frame it kept the whole speed term)
    track_cmd_heading: bool = False


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S
    return torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)


def unflatten_state(x: torch.Tensor):
    return x[..., 0:3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13:42], x[..., 42:71]


def wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def heading(R: torch.Tensor) -> torch.Tensor:
    return torch.atan2(R[..., 1, 0], R[..., 0, 0])


def _yaw2(psi: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(psi), torch.sin(psi)
    return torch.stack((torch.stack((c, -s), -1), torch.stack((s, c), -1)), -2)


_ARM = ("left_sh", "right_sh", "left_el", "right_el", "left_wr", "right_wr")


def _joints(prefixes: tuple[str, ...] = (), suffixes: tuple[str, ...] = ()) -> list[int]:
    return [
        i
        for i, j in enumerate(G1_JOINT_NAMES)
        if (prefixes and j.startswith(prefixes)) or (suffixes and j.endswith(suffixes))
    ]


class LocoMDP:
    """Rewards, falls and features on the height map ``hm`` (the simulator's terrain)."""

    def __init__(
        self,
        kin: G1Kinematics,
        hm: HeightMap,
        default_q: torch.Tensor,
        kp: torch.Tensor,
        kd: torch.Tensor,
        alpha: torch.Tensor,
        effort: torch.Tensor,
        cfg: LocoRewardCfg | None = None,
    ):
        cfg = LocoRewardCfg() if cfg is None else cfg
        self.kin, self.hm, self.cfg = kin, hm, cfg
        dev = default_q.device
        self.default_q, self.kp, self.kd, self.alpha, self.effort = default_q, kp, kd, alpha, effort
        self.stab = None  # the label model (set_stability)
        self.hm_stab = None  # the terrain blurred as the label model reads it
        self.pit = None  # pit-floor map for cfg.term_pit_mask (pit_floor_map), set by LocoSim
        self.unsafe_skip = None  # 1 on the tiles of cfg.term_unsafe_skip (kind_tile_map), set by LocoSim in training
        self.lead_tiles = None  # tiles the trainer's step-lead term applies on (kind_tile_map), set by the trainer
        # the upper-body terms' share of their weights now (train_policy --upper_ramp; a tensor: CUDA graphs read it)
        self.upper_scale = torch.ones((), device=dev)
        # (B,) +-1 per imagined robot while its world is reflected across y = 0 (sole.policy.mirror), else None
        self.ysign = None
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        n = kin.body_names
        # index tensors on the device: a list index is a host-to-device copy on every call (none can sit in a CUDA
        # graph)
        self.foot_idx = torch.tensor([n.index("left_ankle_roll_link"), n.index("right_ankle_roll_link")], device=dev)
        self.knee_idx = torch.tensor([n.index("left_knee_link"), n.index("right_knee_link")], device=dev)
        self.torso_id = n.index("torso_link")
        self.cond_lo, self.cond_hi = torch.tensor(COND_LO, device=dev), torch.tensor(COND_HI, device=dev)
        self.cond_mirror = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, 1.0], device=dev)  # (vx, vy, vz, roll, pitch, mu)
        self.core_idx = torch.tensor(PELVIS_CORE, device=dev)
        self.fp = FOOT_POINTS.to(dev)
        self.fc = FOOT_CENTER.to(dev)
        self.stencil = STENCIL.to(dev)
        self.pelvis_grid = PELVIS_GRID.to(dev)
        self.map_grid = MAP_GRID.to(dev)
        self.head_grid = self.map_grid  # the query head's map points (sole.policy.inputs.query_map)
        self.noise = PROPRIO_NOISE.to(dev)
        self.upper_idx = torch.tensor(_joints(("waist", *_ARM)), device=dev)
        self.hip_idx = torch.tensor(_joints(suffixes=("hip_roll_joint", "hip_yaw_joint")), device=dev)
        waist, arm = _joints(("waist",)), _joints(_ARM)
        assert len(waist) == 3 and len(arm) == 14, (waist, arm)
        self.waist_idx, self.arm_idx = torch.tensor(waist, device=dev), torch.tensor(arm, device=dev)
        self.gravity_up = torch.tensor([0.0, 0.0, 9.81], device=dev)  # m (a + this) is the contact force (smooth_terms)

    # ------------------------------------------------------------------ geometry
    def geometry(self, S) -> dict:
        """Body points of interest and the terrain under them (computed once per state)."""
        p, R, v, w, q, qd = S
        P, Rs, V, W = self.kin.forward(p, R, v, w, q, qd)
        fR = Rs.index_select(-3, self.foot_idx)  # (..., 2, 3, 3)
        fP, fV, fW = (
            P.index_select(-2, self.foot_idx),
            V.index_select(-2, self.foot_idx),
            W.index_select(-2, self.foot_idx),
        )
        off = mv(fR.unsqueeze(-3), self.fp)  # (..., 2, K, 3)
        pts = fP.unsqueeze(-2) + off
        c_off = mv(fR, self.fc)
        fcen = fP + c_off  # foot centres (..., 2, 3)
        fvel = fV + torch.cross(fW, c_off, dim=-1)
        # foot-point clearance with a small stencil in each foot's yaw frame
        fyaw = heading(fR)  # (..., 2)
        st = mv(_yaw2(fyaw).unsqueeze(-3), self.stencil)  # (..., 2, 5, 2)
        sxy = pts[..., :2].unsqueeze(-2) + st.unsqueeze(-3)  # (..., 2, K, 5, 2)
        h_st = self.hm(sxy)
        clear_st = pts[..., 2].unsqueeze(-1) - SPHERE_R - h_st  # (..., 2, K, 5)
        clear = clear_st[..., 0]  # (..., 2, K)
        knee = P.index_select(-2, self.knee_idx)
        shin = 0.5 * (knee + fP)
        kneeshin = torch.cat((knee, shin), -2)  # (..., 4, 3)
        ks_clear = kneeshin[..., 2] - self.hm(kneeshin[..., :2])
        # pelvis grid in the heading frame
        Hm = _yaw2(heading(R))
        gxy = p[..., None, :2] + mv(Hm.unsqueeze(-3), self.pelvis_grid)
        h_grid = self.hm(gxy)
        h_feet = self.hm(fcen[..., :2])  # terrain under the foot centres (..., 2)
        # sole roll / pitch and foot-centre velocity in each foot's yaw frame (the label model's touchdown conditions).
        # Gradient-safe forms: asin(clamp(.)) and atan2(0, 0) give NaN gradients once an imagined fall turns a foot
        # vertical
        r21, r22 = fR[..., 2, 1], fR[..., 2, 2]
        cp = torch.sqrt(r21**2 + r22**2 + 1e-8)
        roll = torch.atan2(r21, torch.where(cp > 1e-3, r22, torch.ones_like(r22)))
        frp = torch.stack((roll, torch.atan2(-fR[..., 2, 0], cp)), -1)
        cy, sy = torch.cos(fyaw), torch.sin(fyaw)
        fvel_y = torch.stack(
            (cy * fvel[..., 0] + sy * fvel[..., 1], -sy * fvel[..., 0] + cy * fvel[..., 1], fvel[..., 2]), -1
        )
        out = {
            "pts": pts,
            "clear": clear,
            "clear_st": clear_st,
            "fcen": fcen,
            "fvel": fvel,
            "ks_clear": ks_clear,
            "h_grid": h_grid,
            "gxy": gxy,
            "h_feet": h_feet,
            "fyaw": fyaw,
            "frp": frp,
            "fvel_y": fvel_y,
        }
        if self.cfg.w_torso_sway or self.cfg.upper_log:  # the torso_link's angular velocity: its own frame, and world z
            Wt, Rt_ = W[..., self.torso_id, :], Rs[..., self.torso_id, :, :]
            out["torso_wb"] = (Rt_.transpose(-1, -2) @ Wt.unsqueeze(-1)).squeeze(-1)
            out["torso_wz"] = Wt[..., 2]
        if self.cfg.w_body_acc or self.cfg.w_contact_force:  # the smoothness terms' finite differences (reward)
            out["vcb"], out["vcom"] = self._com_vel(Rs, V, W)
        return out

    def _com_vel(self, Rs, V, W) -> tuple[torch.Tensor, torch.Tensor]:
        """Centre-of-mass velocities of the links of >= 0.1 kg (..., nh, 3) and of the whole robot (..., 3)."""
        vc, vcom = self.kin.com_velocities(Rs, V, W)
        return vc.index_select(-2, self.kin.heavy_idx), vcom

    def com_vel_of(self, S, g: dict | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """_com_vel of state ``S``: from its geometry ``g`` when that has them, else by forward kinematics (the
        simulator's reward has no geometry of the step's first state)."""
        if g is not None and "vcb" in g:
            return g["vcb"], g["vcom"]
        p, R, v, w, q, qd = S
        _, Rs, V, W = self.kin.forward(p, R, v, w, q, qd)
        return self._com_vel(Rs, V, W)

    def smooth_terms(self, S0, S1, g0, g1, tau: torch.Tensor, xi2=None, push=None) -> dict:
        """The joint regularization, body acceleration and contact-force terms of the step S0 -> S1 before their
        weights, and the total contact force [N] behind the last: {"jreg", "bacc", "cforce", "fcom"} (...). ``tau``: the
        squared PD torques' sum (reward's tau); ``xi2``: the sim2real context (its torso added mass counts in the
        robot's mass); ``push`` (..., 3) [N]: the world-frame push acting over the step (an external force, not a
        contact force)."""
        c = self.cfg
        qd0, qd1 = S0[5], S1[5]
        qdd = (qd1 - qd0) / CONTROL_DT
        jreg = (qd1**2).sum(-1) + 0.01 * tau + 0.001 * (qdd**2).sum(-1)
        vb0, vc0 = self.com_vel_of(S0, g0)
        vb1, vc1 = self.com_vel_of(S1, g1)
        acc = (vb1 - vb0) / CONTROL_DT
        bacc = torch.sqrt((acc**2).sum(-1) + 1e-8).sum(-1)  # (+1e-8: an exact 0 has a NaN gradient)
        m = torch.full_like(vc1[..., 0], self.kin.total_mass)
        if xi2 is not None:
            m = m + xi2[..., 30]
        f = m.unsqueeze(-1) * ((vc1 - vc0) / CONTROL_DT + self.gravity_up)
        if push is not None:
            f = f - push
        fn = torch.sqrt((f**2).sum(-1) + 1e-8)
        W = c.contact_weight
        cforce = torch.relu(torch.clamp(fn, max=2 * W) - W) ** 2
        return {"jreg": jreg, "bacc": bacc, "cforce": cforce, "fcom": fn}

    def foot_contact(self, g: dict, soft: bool = True) -> torch.Tensor:
        m = g["clear"].min(-1).values  # (..., 2)
        return torch.sigmoid((0.015 - m) / 0.004) if soft else m < 0.01

    def set_stability(self, model):
        """Set the label model; it reads the terrain blurred by PATCH_BLUR (``hm_stab``)."""
        self.stab, self.hm_stab = model, self.hm.blurred(PATCH_BLUR)

    def foot_logit(self, S, g: dict, xi) -> torch.Tensor:
        """The label model's logit that each foot holds where it is, given its velocity, tilt and friction (..., 2)."""
        # z_ref stands in for the stance ground: no gradient, or the hazard would pay for raising or lowering the
        # pelvis to make a patch look like a shallower step
        z_ref = (S[0][..., 2].detach() - NOMINAL_PELVIS).unsqueeze(-1).expand(g["fyaw"].shape)
        xy, yaw = g["fcen"][..., :2], g["fyaw"]
        f = patch_features(self.hm_stab, xy, yaw, z_ref)
        mu = xi[..., None, 0:1].expand(*g["fyaw"].shape, 1)
        cond = torch.cat((g["fvel_y"], g["frp"], mu), -1)
        # stance feet sit outside the drops' touchdown range (vz ~ 0, toe-off pitch): clamp instead of extrapolating
        cond = torch.maximum(torch.minimum(cond, self.cond_hi.to(cond.dtype)), self.cond_lo.to(cond.dtype))
        if self.ysign is not None:  # a mirrored robot's label model reads its patch and touchdown mirrored back, so the
            # label of a mirrored step is the original's exactly (the label model itself is not mirror-symmetric)
            fl = (self.ysign < 0).view(-1, *([1] * (f.dim() - 1)))
            f = torch.where(fl, f.unflatten(-1, PATCH_SHAPE).flip(-1).flatten(-2), f)
            cond = torch.where(fl, cond * self.cond_mirror.to(cond.dtype), cond)
        return self.stab(f, cond)

    def foot_hazard(self, S, g: dict, xi, logit: torch.Tensor | None = None) -> torch.Tensor:
        """Stance hazard of each foot (..., 2): clamp((HAZARD_SAFE - logit) / HAZARD_RANGE, 0, 1). ``logit``: S's
        foot_logit, if at hand."""
        logit = self.foot_logit(S, g, xi) if logit is None else logit
        return ((HAZARD_SAFE - logit) / HAZARD_RANGE).clamp(0, 1)

    # ------------------------------------------------------------------ features
    def height_over_core(self, S, g) -> torch.Tensor:
        """Pelvis height above the highest terrain within +-0.2 m (a pit beside the robot does not count); with
        cfg.term_pit_mask above the lowest there that is not a pit floor (nor does a ledge or a post beside it).
        """
        h = g["h_grid"].index_select(-1, self.core_idx)
        if not self.cfg.term_pit_mask:
            return S[0][..., 2] - h.max(-1).values
        ground = torch.isneginf(self.pit.nearest(g["gxy"].index_select(-2, self.core_idx)))  # ground, not a pit floor
        low = torch.where(ground, h, torch.full_like(h, torch.inf)).min(-1).values
        return S[0][..., 2] - torch.where(ground.any(-1), low, h.max(-1).values)

    def height_over_rim(self, S, g) -> torch.Tensor:
        """Pelvis height above the highest terrain within +-0.4 m (negative inside a pit)."""
        return S[0][..., 2] - g["h_grid"].max(-1).values

    def pelvis_under_rim(self, S, g) -> torch.Tensor:
        """Pelvis height over the rim of the pit it may have dropped into (negative inside): with cfg.term_pit_mask,
        over a pit floor of a held-out tile, over the level of the ground that pit was cut from (+inf over their
        ground); elsewhere, over the highest terrain within +-0.4 m (height_over_rim)."""
        if not self.cfg.term_pit_mask:
            return self.height_over_rim(S, g)
        rim = self.pit.nearest(S[0][..., :2]).float()
        z = S[0][..., 2]
        return torch.where(
            torch.isnan(rim), self.height_over_rim(S, g), z - torch.nan_to_num(rim, nan=0.0, neginf=-1e4)
        )

    def pit_fall(self, S, g) -> torch.Tensor:
        """An upright robot that dropped into a pit: the pelvis more than term_pit_depth below its rim."""
        return self.pelvis_under_rim(S, g) < -self.cfg.term_pit_depth

    def invariant(self, S, g) -> torch.Tensor:
        """The state in the robot's own frame: height over the terrain, tilt, body velocities, joints (INV_DIM)."""
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        H = yaw_mat(R)
        hrel = (p[..., 2] - self.hm(p[..., :2])).clamp(-0.5, 1.5).unsqueeze(-1)
        return torch.cat((hrel, mat_to_6d(mm(H.transpose(-1, -2), R)), mv(Rt, v), mv(Rt, w), q, qd), -1)

    def wm_terrain(self, S, g) -> torch.Tensor:
        """The dynamics model's terrain features: foot-point, knee and shin clearances, the pelvis grid
        (WM_TERRAIN_DIM)."""
        p = S[0]
        return torch.cat(
            (
                g["clear_st"].flatten(-3).clamp(-0.5, 0.5),
                g["ks_clear"].clamp(-0.5, 1.0),
                (p[..., 2:3] - g["h_grid"]).clamp(-0.5, 2.0),
            ),
            -1,
        )

    def map_world_xy(self, S, grid: torch.Tensor | None = None) -> torch.Tensor:
        """World xy of the heading-frame map points ``grid`` (default MAP_GRID) around the pelvis of ``S``."""
        p, R = S[0], S[1]
        Hm = _yaw2(heading(R))
        g = self.map_grid if grid is None else grid
        return p[..., None, :2] + mv(Hm.unsqueeze(-3), g)

    def height_map(self, S, heights: torch.Tensor | None = None, grid: torch.Tensor | None = None) -> torch.Tensor:
        """17 x 11 heights (pelvis z minus terrain, centred at 0.75 m) in the heading frame (or on ``grid``)."""
        h = self.hm(self.map_world_xy(S, grid)) if heights is None else heights
        return (S[0][..., 2:3] - h).clamp(-0.5, 2.0) - 0.75

    def proprio(self, S, a_prev, xi) -> torch.Tensor:
        """Proprioception (PROPRIO_DIM): q - default - joint offset, qd, gyro, gravity in the pelvis frame, last
        action."""
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        g_b = -R[..., 2, :]
        return torch.cat((q - self.default_q - xi[..., 1:30], qd, mv(Rt, w), g_b, a_prev), -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.noise

    def yaw_rate_cmd(self, S, cmd) -> torch.Tensor:
        return (self.cfg.heading_gain * wrap(cmd[..., 2] - heading(S[1]))).clamp(-1.0, 1.0)

    def cmd_obs(self, S, cmd) -> torch.Tensor:
        """Policy command input (vx, vy, wz*); wz* carries no gradient."""
        return torch.cat((cmd[..., :2], self.yaw_rate_cmd(S, cmd).detach().unsqueeze(-1)), -1)

    # ------------------------------------------------------------------ reward / falls
    def torque(self, S, a, xi, xi2=None) -> torch.Tensor:
        q, qd = S[4], S[5]
        tgt = self.default_q + xi[..., 1:30] + self.alpha * a
        kp, kd = (self.kp, self.kd) if xi2 is None else (self.kp * xi2[..., :29], self.kd * xi2[..., 29:30])
        tau = kp * (tgt - q) - kd * qd
        return torch.maximum(torch.minimum(tau, self.effort), -self.effort)

    def reward(self, S0, S1, g1, a, a_prev, cmd, xi, terms: bool = False, xi2=None, g0=None, a_prev2=None, push=None,
               logit=None):  # fmt: skip
        """Reward of the transition S0 -> S1 (already multiplied by dt). ``cmd`` is the command at S0.

        ``xi2``: the sim2real context (None: the nominal robot). ``a_prev2``: the action two steps back, given under the
        full domain randomization, whose actuator delays are whole control steps. ``push`` (..., 3) [N]: the world push
        over the step. ``g0``: S0's geometry and ``logit``: S1's foot_logit, if at hand. With ``terms``, returns (reward,
        {term: value})."""
        c = self.cfg
        p, R, v, w, q, qd = S1
        Rt = R.transpose(-1, -2)
        H = yaw_mat(R)
        v_h = mv(H.transpose(-1, -2), v)
        wz_cmd = self.yaw_rate_cmd(S0, cmd).detach()
        if c.track_cmd_heading:
            psi_c = cmd_heading(S1, cmd)
            cp, sp = torch.cos(psi_c), torch.sin(psi_c)
            v_xy = torch.stack((cp * v[..., 0] + sp * v[..., 1], -sp * v[..., 0] + cp * v[..., 1]), -1)
        else:
            v_xy = v_h[..., :2]
        e_lin = ((v_xy - cmd[..., :2]) ** 2).sum(-1)
        e_yaw = (w[..., 2] - wz_cmd) ** 2
        r_lin = torch.exp(-e_lin / c.lin_vel_std**2)
        r_yaw = torch.exp(-e_yaw / c.yaw_rate_std**2)
        if c.yaw_gate:
            r_yaw = r_yaw * r_lin
        g_b = -R[..., 2, :]
        w_b = mv(Rt, w)
        upright = (g_b[..., :2] ** 2).sum(-1)
        angxy = (w_b[..., :2] ** 2).sum(-1)
        vz = v_h[..., 2] ** 2
        rate = ((a - a_prev) ** 2).sum(-1)
        lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        dq = q - self.default_q
        post_u = (dq[..., self.upper_idx] ** 2).sum(-1)
        post_h = (dq[..., self.hip_idx] ** 2).sum(-1)
        # the torque of the target the actuators were given: with the actuator delay d (xi2[31], in control steps) the
        # step's old and new targets mix, a + min(d, 1) (a_prev - a); under the full randomization d in {0, 1, 2}
        # applies a, a_prev or a_prev2 for the whole step
        a_app = a if xi2 is None else a + xi2[..., 31:32].clamp(0.0, 1.0) * (a_prev - a)
        if xi2 is not None and a_prev2 is not None:
            a_app = torch.where(xi2[..., 31:32] >= 1.5, a_prev2, a_app)
        tau = (self.torque(S0, a_app, xi, xi2) ** 2).sum(-1)
        con = self.foot_contact(g1)  # (..., 2)
        fv_xy = (g1["fvel"][..., :2] ** 2).sum(-1)  # (..., 2)
        slip = (con * fv_xy).sum(-1)
        fclear = g1["clear"].min(-1).values
        fv = torch.sqrt(fv_xy + 1e-8)  # an exact 0 (a reset's still feet) gives a NaN gradient without the 1e-8
        swing = ((1 - con) * torch.relu(c.swing_height - fclear) * fv).sum(-1)
        # distance between the feet in the heading frame
        dfe = mv(H.transpose(-1, -2), g1["fcen"][..., 0, :] - g1["fcen"][..., 1, :])
        close = torch.relu(c.feet_min_dist - (dfe[..., :2].norm(dim=-1) if c.feet_close_2d else dfe[..., 1].abs()))
        hbody = p[..., 2] - g1["h_feet"].mean(-1)
        low = torch.relu(c.body_height - hbody) ** 2
        still = (cmd[..., :2].norm(dim=-1) < 0.1) & (wz_cmd.abs() < 0.1)
        stand = still.float() * fv.sum(-1)
        r = (
            c.w_lin_vel * r_lin
            + c.w_yaw_rate * r_yaw
            + c.w_alive
            + c.w_upright * upright
            + c.w_ang_vel_xy * angxy
            + c.w_lin_vel_z * vz
            + c.w_action_rate * rate
            + c.w_joint_limit * lim
            + c.w_posture_upper * post_u
            + c.w_posture_hip * post_h
            + c.w_torque * tau
            + c.w_slip * slip
            + c.w_swing_clearance * swing
            + c.w_feet_close * close
            + c.w_low_body * low
            + c.w_stand_still * stand
        ) * CONTROL_DT
        sm = None
        if c.w_joint_reg or c.w_body_acc or c.w_contact_force or (terms and c.smooth_log):
            sm = self.smooth_terms(S0, S1, g0, g1, tau, xi2, push)
            r = (
                r
                + (c.w_joint_reg * sm["jreg"] + c.w_body_acc * sm["bacc"] + c.w_contact_force * sm["cforce"])
                * CONTROL_DT
            )
        up = None
        if c.w_torso_sway or c.w_waist_l1 or c.w_arm_l1 or (terms and c.upper_log):
            up = {"waist": dq[..., self.waist_idx].abs().sum(-1), "arm": dq[..., self.arm_idx].abs().sum(-1)}
            if "torso_wb" in g1:
                tw = g1["torso_wb"]
                up["sway"] = tw[..., 0] ** 2 + tw[..., 1] ** 2 + (g1["torso_wz"] - w[..., 2]) ** 2
                r = r + self.upper_scale * c.w_torso_sway * up["sway"] * CONTROL_DT
            r = r + self.upper_scale * (c.w_waist_l1 * up["waist"] + c.w_arm_l1 * up["arm"]) * CONTROL_DT
        hazard = hazard_feet = None
        if self.stab is not None:
            hazard_feet = self.foot_hazard(S1, g1, xi, logit)  # where each foot is, in contact or not
            hazard = (con * hazard_feet).sum(-1)
            r = r + c.w_hazard * hazard * CONTROL_DT
        if terms:
            t = {
                "lin": r_lin,
                "yaw": r_yaw,
                "upright": upright,
                "rate": rate,
                "slip": slip,
                "swing": swing,
                "low": low,
                "tau": tau,
                "e_lin": e_lin,
                "angxy": angxy,
                "vz": vz,
                "lim": lim,
                "post_u": post_u,
                "post_h": post_h,
                "close": close,
                "stand": stand,
                "contact": con.mean(-1),
            }
            if sm is not None:
                t.update(sm)
            if up is not None:
                t.update(up)
            if hazard is not None:
                t["hazard"], t["hazard_feet"] = hazard, hazard_feet
            return r, t
        return r

    def termination(self, S, g) -> torch.Tensor:
        return torch.stack(tuple(self.termination_parts(S, g).values()), -1).any(-1)

    def termination_parts(self, S, g) -> dict:
        """Each fall rule on its own: the body too low over the ground, tilted over, dropped into a pit."""
        R = S[1]
        return {
            "height": self.height_over_core(S, g) < self.cfg.term_height,
            "tilt": -R[..., 2, 2] > self.cfg.term_gravity_z,
            "pit": self.pit_fall(S, g),
        }

    def soft_termination(self, S, g, th: float = 0.02, tg: float = 0.04) -> torch.Tensor:
        R = S[1]
        a1 = 1 - torch.sigmoid((self.cfg.term_height - self.height_over_core(S, g)) / th)
        a2 = 1 - torch.sigmoid((-R[..., 2, 2] - self.cfg.term_gravity_z) / tg)
        a3 = 1 - torch.sigmoid((-self.cfg.term_pit_depth - self.pelvis_under_rim(S, g)) / th)
        return 1 - a1 * a2 * a3

    # The training-only touchdown rule (privileged): a foot touching down where the label model on the true terrain
    # expects the step to fail ends the episode. It is no fall rule: termination / termination_parts, which every
    # evaluation and deployment check reads, never include it; LocoSim.falls adds it in training only.
    def unsafe_touchdown(self, S1, g1, xi, td: torch.Tensor, thr: float, logit=None) -> torch.Tensor:
        """(...) a foot touched down (``td`` (..., 2): its contact began this step) where the affordance is below
        ``thr``, as the foot landed (its own yaw, velocity and tilt: foot_logit, or ``logit``). Feet landing on
        spared tiles never count."""
        hit = td & (torch.sigmoid(self.foot_logit(S1, g1, xi) if logit is None else logit) < thr)
        spared = self.unsafe_spared(g1)
        return (hit if spared is None else hit & ~spared).any(-1)

    def unsafe_spared(self, g: dict) -> torch.Tensor | None:
        """(..., 2) bool: each foot (its centre) on a tile of cfg.term_unsafe_skip; None without such tiles. Off the
        terrain (NaN): not spared."""
        if self.unsafe_skip is None:
            return None
        return self.unsafe_skip.nearest(g["fcen"][..., :2]) > 0.5

    def soft_unsafe_touchdown(self, S1, g0, g1, xi, thr_logit: torch.Tensor, temp: float = UNSAFE_TEMP,
                              logit=None) -> torch.Tensor:  # fmt: skip
        """unsafe_touchdown for imagination (..., in [0, 1]): per foot the soft touchdown relu(contact(g1) -
        contact(g0)) x sigmoid((logit(thr) - logit) / temp), combined over the feet as independent ends. A full
        touchdown spread over two imagined steps keeps 1/4 of the rollout alive, as a soft fall does; the gradient
        reaches the foot's position (the label model's patch) and its landing velocity and tilt. ``thr_logit`` -inf: 0.
        ``logit``: S1's foot_logit, if at hand."""
        td = torch.relu(self.foot_contact(g1) - self.foot_contact(g0))
        spared = self.unsafe_spared(g1)
        if spared is not None:
            td = td * (~spared).to(td.dtype)
        z = (thr_logit - (self.foot_logit(S1, g1, xi) if logit is None else logit)) / temp
        keep = 1 - td * torch.sigmoid(
            z
        )  # (..., 2): the product written out (torch.prod's backward syncs with the host)
        return 1 - keep[..., 0] * keep[..., 1]

    @staticmethod
    def max_step_reward(cfg: LocoRewardCfg | None = None) -> float:
        cfg = LocoRewardCfg() if cfg is None else cfg
        return (cfg.w_lin_vel + cfg.w_yaw_rate + cfg.w_alive) * CONTROL_DT


def normalize_xi2(xi2: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        ((xi2[..., :29] - 1) / 0.15, (xi2[..., 29:30] - 1) / 0.2, xi2[..., 30:31] / 2.0, xi2[..., 31:32] - 1.0), -1
    )


def push_heading(S, push_w: torch.Tensor) -> torch.Tensor:
    """World-frame push force -> heading frame, in units of 100 N."""
    psi = heading(S[1])
    c, s = torch.cos(psi), torch.sin(psi)
    fx, fy = push_w[..., 0], push_w[..., 1]
    return torch.stack((c * fx + s * fy, -s * fx + c * fy, push_w[..., 2]), -1) / 100.0


def default_xi2(n: int, device) -> torch.Tensor:
    x = torch.zeros(n, XI2_DIM, device=device)
    x[:, :30] = 1.0
    return x


def normalize_xi(xi: torch.Tensor) -> torch.Tensor:
    return torch.cat([(xi[..., :1] - 0.75) / 0.45, xi[..., 1:30] / 0.01, xi[..., 30:33] / 0.05], -1)


def cmd_heading(S, cmd: torch.Tensor) -> torch.Tensor:
    """The heading a command's velocity is meant in: its target heading (``S`` is unused)."""
    return cmd[..., 2]


def critic_features(mdp: LocoMDP, S, g, cmd, xi_n) -> torch.Tensor:
    return torch.cat((mdp.invariant(S, g), mdp.wm_terrain(S, g), mdp.height_map(S), mdp.cmd_obs(S, cmd), xi_n), -1)


CRITIC_DIM = INV_DIM + WM_TERRAIN_DIM + MAP_DIM + CMD_DIM + XI_DIM


def sample_commands(n: int, device: str, yaw0: torch.Tensor, vx=(-0.3, 1.0), vy=(-0.3, 0.3), p_stand: float = 0.1):
    """``n`` commands: vx and vy uniform, a uniform target heading; ``p_stand`` of them stand still facing ``yaw0``."""
    cmd = torch.empty(n, 3, device=device)
    cmd[:, 0].uniform_(*vx)
    cmd[:, 1].uniform_(*vy)
    cmd[:, 2] = (torch.rand(n, device=device) * 2 - 1) * math.pi
    stand = torch.rand(n, device=device) < p_stand
    cmd[stand, :2] = 0.0
    cmd[stand, 2] = yaw0[stand]
    return cmd
