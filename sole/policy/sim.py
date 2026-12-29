"""Batched G1 locomotion simulator on the generated terrain (Isaac Lab 3 kit-less, Newton + MuJoCo-Warp).

Newton's collision pipeline generates the contacts against the terrain's heightfield. The robot wears the capsule soles
(sole.robot.soles). Transitions are labelled with the analytic rewards and falls of :mod:`sole.policy.mdp`.

Episodes reset at the centre platform of a terrain tile drawn by success-guided sampling (:mod:`sole.terrain.sampler`).
An episode succeeds if the robot leaves its tile before any fall, or ends without a fall having made at least half the
commanded progress (world velocity along the command's direction at its target heading, capped at its speed and
signed: commands turn every 4-8 s, so the distance from the spawn point understates a perfect tracker's). Episodes also
end, as a timeout rather than a fall, once the pelvis leaves the tile grid (the heightfield stops 2 m further out).

Domain randomization: per robot, friction, joint offsets and the torso's centre of mass (``xi``); with ``sim2real`` also
the joint gains, the torso mass, an actuator delay of 0-2 control steps per episode and pushes (``xi2``, ``push_w``).
Evaluations run nominal robots or, with ``dr_group``, each robot under its own set (nominal, lite or full).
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
from isaaclab.utils import configclass, instantiate, replace
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from newton import ModelFlags

from sole.policy.forces import FootForces
from sole.policy.mdp import (
    CONTROL_DT,
    XI_DIM,
    LocoMDP,
    cmd_heading,
    default_xi2,
    flatten_state,
    heading,
    sample_commands,
)
from sole.robot.g1 import DEFAULT_JOINT_POS, G1_JOINT_NAMES, USD_PATH, _kd, _kp, action_scale, motor_of
from sole.terrain.sampler import TerrainSGS, episode_success
from sole.terrain.terrain import (
    TILE,
    HeightMap,
    kind_tile_map,
    pit_floor_map,
    terrain_generator_cfg,
    terrain_importer_cfg,
)
from sole.utils.rotations import mat_to_quat, quat_to_mat, so3_exp

OOB_MARGIN = 0.75  # [m] past the outermost tiles (into the 2 m border) at which an episode is truncated
# MuJoCo-Warp constraint rows per world (3 an elliptic-cone contact, 1 a joint limit; the excess is dropped with a "nefc
# overflow" warning): the capsule-sole robot uses at most ~510 under random actions on the complex set
NJMAX = 600
SUBSTEPS = 4  # physics substeps per control step (5 ms)
DR_NONE, DR_LITE, DR_FULL = 0, 1, 2  # LocoSim(dr_group=...): a robot's randomization set in a batched evaluation


def _actuators() -> dict[str, ImplicitActuatorCfg]:
    acts = {}
    for name in G1_JOINT_NAMES:
        effort, vel, arm = motor_of(name)
        acts[name.replace("_joint", "")] = ImplicitActuatorCfg(
            joint_names_expr=[name],
            effort_limit_sim=effort,
            velocity_limit_sim=vel,
            stiffness=_kp(arm),
            damping=_kd(arm),
            armature=arm,
        )
    return acts


# the G1 articulation: USD from scripts/setup/urdf_to_mjcf.py + mjcf_to_usd.py (the kit-less importers cannot register
# PhysxSchema inside a running Isaac Lab process, so conversion is a separate step); no self-collisions
G1_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH,
        variants={"Physics": "mujoco"},
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, linear_damping=0.0, angular_damping=0.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.76), joint_pos=DEFAULT_JOINT_POS, joint_vel={".*": 0.0}
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators=_actuators(),
)


def make_sim(device: str, hscale: float | None = None, nconmax: int = 192, njmax: int = NJMAX):
    """Newton + MuJoCo-Warp at CONTROL_DT, SUBSTEPS physics substeps, elliptic friction cone (under the pyramidal cone
    capsule soles slid at half the friction limit on heightfields). ``nconmax``: contacts per world (the excess is
    dropped; 192 overflows while many robots lie fallen early in training). ``hscale`` is unused (the terrain's scale is
    LocoSim's)."""
    physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=njmax,
            nconmax=nconmax,
            cone="elliptic",
            impratio=1.0,
            integrator="implicitfast",
            use_mujoco_contacts=False,
            enable_multiccd=False,
        ),
        num_substeps=SUBSTEPS,
    )
    return sim_utils.SimulationCfg(dt=CONTROL_DT, device=device, physics=physics)


def scene_cfg(
    num_envs: int,
    hscale: float,
    proportions: dict | None,
    seed: int,
    num_rows: int = 10,
    num_cols: int = 12,
    terrain_kw: dict | None = None,
):
    gen = terrain_generator_cfg(
        num_rows=num_rows,
        num_cols=num_cols,
        horizontal_scale=hscale,
        seed=seed,
        proportions=proportions,
        **(terrain_kw or {}),
    )

    @configclass
    class LocoSceneCfg(InteractiveSceneCfg):
        terrain = terrain_importer_cfg(gen, max_init_level=0)
        robot = replace(G1_CFG, prim_path="{ENV_REGEX_NS}/Robot")

    return LocoSceneCfg(num_envs=num_envs, env_spacing=0.0, replicate_physics=True)


def actuator_tensors(device: str):
    """Per joint (G1_JOINT_NAMES order): kp, kd, effort limit, action scale."""
    kp, kd, effort, alpha = [], [], [], []
    for n in G1_JOINT_NAMES:
        e, _, arm = motor_of(n)
        kp.append(_kp(arm)), kd.append(_kd(arm)), effort.append(e), alpha.append(action_scale(n))
    t = lambda x: torch.tensor(x, device=device)  # noqa: E731
    return t(kp), t(kd), t(effort), t(alpha)


class LocoSim:
    def __init__(
        self,
        sim_cfg,
        num_envs: int,
        make_mdp,
        gamma: float = 0.99,
        hscale: float = 0.025,
        proportions: dict | None = None,
        seed: int = 0,
        max_episode_steps: int = 1000,
        cmd_resample_steps: int = 400,
        eval_mode: bool = False,
        num_rows: int = 10,
        num_cols: int = 12,
        sim2real: bool = False,
        terrain_kw: dict | None = None,
        cmd_vx: tuple[float, float] = (-0.3, 1.0),
        cmd_vy: float = 0.3,
        eval_dr: bool = False,
        dr_group: torch.Tensor | None = None,
        foot_forces: bool = False,
    ):
        """``make_mdp(hm, default_q, kp, kd, alpha, effort)``: the LocoMDP on the simulator's height map
        (sole.policy.task.mdp_factory). ``eval_mode``: nominal friction and joints, no resets or tile sampler (the
        caller places the robots), no training-only touchdown rule; ``eval_dr``: the ``sim2real`` randomization in
        eval_mode; ``dr_group`` (N,) (eval_mode): each robot's own set, DR_NONE, DR_LITE or DR_FULL. ``foot_forces``: each step also
        returns "ff", every foot's peak contact force over it (sole.policy.forces)."""
        self.device = dev = sim_cfg.device
        self.cmd_vx, self.cmd_vy = cmd_vx, (-cmd_vy, cmd_vy)  # command speed ranges (vx < 0: backward)
        self.sim = SimulationContext(sim_cfg)
        self.scene = instantiate(scene_cfg(num_envs, hscale, proportions, seed, num_rows, num_cols, terrain_kw))
        self.sim.reset()
        self.forces = FootForces(self.sim.backend_manager, num_envs, dev) if foot_forces else None
        self.robot = self.scene["robot"]
        assert list(self.robot.joint_names) == G1_JOINT_NAMES, self.robot.joint_names
        self.terrain = self.scene.terrain
        self.hm = HeightMap.from_newton(self.sim.backend_manager.get_model(), dev)
        self.N = num_envs
        self.gamma = gamma
        self.eval_mode = eval_mode
        self.max_episode_steps = max_episode_steps
        self.cmd_resample_steps = cmd_resample_steps
        self.default_q = self.robot.data.default_joint_pos.torch[0].clone()
        self.kp, self.kd, self.effort, self.alpha = actuator_tensors(dev)
        self.mdp: LocoMDP = make_mdp(self.hm, self.default_q, self.kp, self.kd, self.alpha, self.effort)
        if self.mdp.cfg.term_pit_mask:  # the pit rule reads the pit floors of this terrain
            self.mdp.pit = pit_floor_map(self.hm)
        self.torso_id = self.robot.find_bodies("torso_link")[0][0]
        self.kind_names = list(self.terrain.cfg.terrain_generator.sub_terrains.keys())
        if self.mdp.cfg.term_unsafe_skip:  # tiles whose touchdowns the touchdown rule spares
            skip = [k for k in self.mdp.cfg.term_unsafe_skip.split(",") if k]
            self.mdp.unsafe_skip = kind_tile_map(
                self.hm, self.terrain.terrain_origins, self._col_kind(), self.kind_names, skip
            )
        self._unsafe_hits = torch.zeros((), device=dev)  # touchdowns below the rule's threshold, and the spared ones
        self._unsafe_spared = torch.zeros((), device=dev)
        org = self.terrain.terrain_origins.reshape(-1, 3)[:, :2]
        self.grid_lo = org.min(0).values - (TILE / 2 + OOB_MARGIN)
        self.grid_hi = org.max(0).values + (TILE / 2 + OOB_MARGIN)
        # success-guided sampling: cells (kind, level) = kind * rows + level, tiles level * cols + col
        self.sgs = None
        self.crossed = torch.zeros(num_envs, dtype=torch.bool, device=dev)  # left the episode's tile before any fall
        self.progress = torch.zeros(num_envs, device=dev)  # [m] along the commanded velocity, at most its speed
        if not eval_mode:
            rows, cols = self.terrain.terrain_origins.shape[:2]
            lv, col = (
                torch.arange(rows * cols, device=dev).div(cols, rounding_mode="floor"),
                torch.arange(rows * cols, device=dev) % cols,
            )
            self.sgs = TerrainSGS(
                self._col_kind()[col] * rows + lv,
                len(self.kind_names) * rows,
                torch.arange(len(self.kind_names) * rows, device=dev) % rows == 0,
            )

        # ---- sim context xi = [friction, joint offsets (29), torso com offset (3)] ----
        self.xi = torch.zeros(self.N, XI_DIM, device=dev)
        self._setup_friction()
        if eval_mode:
            self.xi[:, 0] = 1.0
        else:
            self.xi[:, 0] = torch.empty(self.N, device=dev).uniform_(0.3, 1.2)
            com = torch.stack(
                (
                    torch.empty(self.N, device=dev).uniform_(-0.025, 0.025),
                    torch.empty(self.N, device=dev).uniform_(-0.05, 0.05),
                    torch.empty(self.N, device=dev).uniform_(-0.05, 0.05),
                ),
                -1,
            )
            self.xi[:, 30:33] = com
            default_com = self.robot.data.body_com_pose_b.torch[:, self.torso_id, :3].clone()
            self.robot.set_coms_index(coms=(default_com + com).unsqueeze(1), body_ids=[self.torso_id])
        self._apply_friction()

        # ---- sim2real context xi2 = [kp scale (29), kd scale, torso added mass, actuator delay [steps]] ----
        # gains and mass are drawn once per robot (a per-reset change makes Newton recompute constants for all worlds);
        # the delay is redrawn every episode; pushes are applied to the torso and logged as a known per-step input
        self.sim2real = sim2real and (not eval_mode or eval_dr)
        self.xi2 = default_xi2(self.N, dev)
        self.dr_group = dr_group
        if dr_group is not None:
            assert eval_mode and dr_group.shape == (self.N,)
            self.sim2real = True
            self.dr_lite, self.dr_full = dr_group == DR_LITE, dr_group == DR_FULL
            self._draw_group_gains()
        elif self.sim2real:  # per joint kp x0.85-1.15, kd x0.8-1.2, torso -1..+3 kg
            self.xi2[:, :29].uniform_(0.85, 1.15)
            self.xi2[:, 29].uniform_(0.8, 1.2)
            self.xi2[:, 30].uniform_(-1.0, 3.0)
            self.robot.write_joint_stiffness_to_sim_index(stiffness=self.kp * self.xi2[:, :29])
            self.robot.write_joint_damping_to_sim_index(damping=self.kd * self.xi2[:, 29:30])
            m0 = self.robot.data.body_mass.torch[:, self.torso_id].clone()
            self.robot.set_masses_index(masses=(m0 + self.xi2[:, 30]).unsqueeze(1), body_ids=[self.torso_id])
        self.a_prev2 = torch.zeros(self.N, 29, device=dev)
        self.push_w = torch.zeros(self.N, 3, device=dev)
        self.push_left = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.push_t = torch.randint(150, 400, (self.N,), device=dev)

        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.a_prev = torch.zeros(self.N, 29, device=dev)
        self.cmd = torch.zeros(self.N, 3, device=dev)
        self.cmd_t = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.spawn_xy = torch.zeros(self.N, 2, device=dev)
        self.cmd_dist = torch.zeros(self.N, device=dev)
        self.ep_ret = torch.zeros(self.N, device=dev)
        # the training-only touchdown rule's current threshold (falls), set by the trainer every iteration; None: no
        # rule
        self.term_unsafe: float | None = None
        # train_policy --unsafe_imag_only: the rule's threshold, for counting its touchdowns (terrain_stats' unsafe_td);
        # nothing ends on it in the simulator
        self.unsafe_watch: float | None = None
        self._watch_hits = torch.zeros((), device=self.device)
        self._watch_td = torch.zeros((), device=self.device)
        # each foot's contact after the last step (a touchdown is a contact that begins): both down after a reset, so a
        # robot's first touchdown follows a lift-off (as the trainer's touchdown stats and
        # ReplayBuffer.hindsight_footholds)
        self.con_prev = torch.ones(self.N, 2, dtype=torch.bool, device=dev)
        self.first = True
        self.reset(torch.arange(self.N, device=dev))
        self.first = False

    # ------------------------------------------------------------------ friction
    def _setup_friction(self):
        model = self.sim.backend_manager.get_model()
        self._mu_view = wp.to_torch(self.robot._root_view.get_attribute("shape_material_mu", model)[:, 0])
        shape_body = wp.to_torch(model.shape_body)
        mu_all = wp.to_torch(model.shape_material_mu)
        mu_all[shape_body < 0] = 0.3 if not self.eval_mode else 1.0

    def _apply_friction(self):
        self._mu_view[:] = self.xi[:, :1]
        self.sim.backend_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)

    # ------------------------------------------------------------------ state
    def state(self):
        """(p, R, v, w, q, qd) of every robot: pelvis world pose and velocities, joints."""
        d = self.robot.data
        pose = d.root_link_pose_w.torch.clone()
        vel = d.root_link_vel_w.torch.clone()
        quat = pose[:, 3:7]  # xyzw
        R = quat_to_mat(torch.cat((quat[:, 3:4], quat[:, :3]), -1))
        return (pose[:, :3], R, vel[:, :3], vel[:, 3:6], d.joint_pos.torch.clone(), d.joint_vel.torch.clone())

    # ------------------------------------------------------------------ reset
    def reset(self, env_ids: torch.Tensor, fell: torch.Tensor | None = None, nonfinite: torch.Tensor | None = None):
        """Start new episodes for ``env_ids``. ``fell``, ``nonfinite``: how the episodes ended, for the tile sampler
        (None: a fresh start). An episode whose state went non-finite failed."""
        if len(env_ids) == 0:
            return
        n, dev = len(env_ids), self.device
        nf = torch.zeros(n, dtype=torch.bool, device=dev) if nonfinite is None else nonfinite
        if self.sgs is not None:
            if not self.first and fell is not None:
                ok = episode_success(
                    self.crossed[env_ids], fell, self.progress[env_ids], 0.5 * self.cmd_dist[env_ids], nf
                )
                rows = self.terrain.terrain_origins.shape[0]
                self.sgs.record(
                    self._col_kind()[self.terrain.terrain_types[env_ids]] * rows + self.terrain.terrain_levels[env_ids],
                    ok,
                )
            _, tile = self.sgs.draw(n)
            cols = self.terrain.terrain_origins.shape[1]
            lv, col = tile.div(cols, rounding_mode="floor"), tile % cols
            self.terrain.terrain_levels[env_ids], self.terrain.terrain_types[env_ids] = lv, col
            self.terrain.env_origins[env_ids] = self.terrain.terrain_origins[lv, col]
        origin = self.terrain.env_origins[env_ids]
        xy = origin[:, :2] + (torch.rand(n, 2, device=dev) * 2 - 1) * 0.3
        yaw = (torch.rand(n, device=dev) * 2 - 1) * math.pi
        z = self.hm(xy) + 0.79
        R = so3_exp(torch.stack((torch.zeros_like(yaw), torch.zeros_like(yaw), yaw), -1))
        if not self.eval_mode:
            rv = torch.stack(
                (
                    torch.empty(n, device=dev).uniform_(-0.05, 0.05),
                    torch.empty(n, device=dev).uniform_(-0.05, 0.05),
                    torch.zeros(n, device=dev),
                ),
                -1,
            )
            R = so3_exp(rv) @ R
        quat = mat_to_quat(R)
        pose = torch.cat((xy, z.unsqueeze(-1), quat[:, 1:4], quat[:, 0:1]), -1)
        vel = torch.zeros(n, 6, device=dev)
        q = self.default_q.expand(n, -1).clone()
        if not self.eval_mode:
            vel[:, :2].uniform_(-0.2, 0.2)
            q = q + torch.empty_like(q).uniform_(-0.05, 0.05)
        q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        self.robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=vel, env_ids=env_ids)
        self.robot.write_joint_position_to_sim_index(position=q, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=env_ids)
        self.robot.set_joint_position_target_index(target=q, env_ids=env_ids)
        self.ep_step[env_ids] = 0
        self.con_prev[env_ids] = True
        self.crossed[env_ids] = False
        self.progress[env_ids] = 0.0
        self.a_prev[env_ids] = 0.0
        self.a_prev2[env_ids] = 0.0
        self.push_w[env_ids] = 0.0
        self.push_left[env_ids] = 0
        if self.dr_group is not None:  # each robot its own set's delay: lite a share of a step, full 0-2 steps
            lite, full = self.dr_lite[env_ids], self.dr_full[env_ids]
            d = torch.where(
                lite, torch.rand(n, device=dev), torch.where(full, torch.randint(0, 3, (n,), device=dev).float(), 0.0)
            )
            self.xi2[env_ids, 31] = d
        elif self.sim2real:
            self.xi2[env_ids, 31] = torch.randint(0, 3, (n,), device=dev).float()
        self.ep_ret[env_ids] = 0.0
        self.spawn_xy[env_ids] = xy
        self.cmd_dist[env_ids] = 0.0
        self.cmd[env_ids] = sample_commands(n, dev, yaw, vx=self.cmd_vx, vy=self.cmd_vy)
        self.cmd_t[env_ids] = torch.randint(self.cmd_resample_steps // 2, self.cmd_resample_steps + 1, (n,), device=dev)
        if not self.eval_mode:
            self.xi[env_ids, 1:30] = torch.empty(n, 29, device=dev).uniform_(-0.01, 0.01)
        self.scene.reset(env_ids)

    # ------------------------------------------------------------------ step
    def step(self, a: torch.Tensor) -> dict:
        """One control step with actions ``a`` (N, 29): the transition, its reward and terms, falls and episode ends;
        finished episodes are reset (not in eval_mode)."""
        S = self.state()
        xi = self.xi.clone()
        a_prev = self.a_prev.clone()
        cmd = self.cmd.clone()
        ep_step = self.ep_step.clone()
        xi2 = self.xi2.clone()
        a_prev2 = self.a_prev2.clone()
        if self.dr_group is not None:  # each robot its own set: nominal, lite (blended), full (whole steps)
            d = xi2[:, 31:32]
            a_full = torch.where(d < 0.5, a, torch.where(d < 1.5, a_prev, a_prev2))
            a_app = torch.where(
                self.dr_lite[:, None], a + d * (a_prev - a), torch.where(self.dr_full[:, None], a_full, a)
            )
            self._pushes(self.dr_full)
        elif self.sim2real:
            d = xi2[:, 31:32]
            a_app = torch.where(d < 0.5, a, torch.where(d < 1.5, a_prev, a_prev2))  # actuator delay of d control steps
            self._pushes()
        else:
            a_app = a
        push = self.push_w.clone()
        target = self.default_q + xi[:, 1:30] + self.alpha * a_app
        self.robot.set_joint_position_target_index(target=target)
        self.scene.write_data_to_sim()
        if self.forces is not None:
            self.forces.clear()
        self.sim.step(render=False)
        self.scene.update(CONTROL_DT)
        S1 = self.state()
        g1 = self.mdp.geometry(S1)
        a2 = a_prev2 if self.sim2real else None
        fl = None if self.mdp.stab is None else self.mdp.foot_logit(S1, g1, xi)  # once, for the hazard and the ends
        r, terms = self.mdp.reward(S, S1, g1, a, a_prev, cmd, xi, terms=True, xi2=xi2, a_prev2=a2, push=push, logit=fl)
        contact = self.mdp.foot_contact(g1, soft=False)
        why = self.falls(S1, g1, xi, contact, fl)
        term = torch.stack(tuple(why.values()), -1).any(-1)
        bad = ~torch.isfinite(flatten_state(S1)).all(-1)
        term = term | bad
        timeout = ep_step + 1 >= self.max_episode_steps
        oob = ((S1[0][:, :2] < self.grid_lo) | (S1[0][:, :2] > self.grid_hi)).any(-1) & ~term
        done = term | timeout | oob
        if self.sgs is not None:
            off_tile = (S1[0][:, :2] - self.terrain.env_origins[:, :2]).abs().max(-1).values >= TILE / 2
            self.crossed |= off_tile & ~term
            # world velocity along the command's direction in the frame of its target heading, signed (in the robot's
            # own heading frame, walking in circles at the commanded speed would count as full progress)
            psi, v = cmd_heading(S1, cmd), S1[2]
            ux, uy = (
                torch.cos(psi) * cmd[:, 0] - torch.sin(psi) * cmd[:, 1],
                torch.sin(psi) * cmd[:, 0] + torch.cos(psi) * cmd[:, 1],
            )
            speed = cmd[:, :2].norm(dim=-1)
            along = (v[:, 0] * ux + v[:, 1] * uy) / speed.clamp(min=1e-6)
            self.progress += torch.nan_to_num(torch.minimum(along, speed)) * CONTROL_DT
        # debugging curves: the share of joints whose PD torque hit its limit this step (the applied target, the
        # randomized gains), the action's size, the base's height over the terrain, which fall rules fired
        kp = self.kp * xi2[:, :29] if self.sim2real else self.kp
        kd = self.kd * xi2[:, 29:30] if self.sim2real else self.kd
        tau = kp * (target - S[4]) - kd * S[5]
        dbg = {
            "torque_sat": (tau.abs() > self.effort).float().mean(-1),
            "act_abs": a.abs().mean(-1),
            "base_h": S1[0][:, 2] - self.hm(S1[0][:, :2]),
            **{f"term_{k}": v & term for k, v in why.items()},
        }
        out = {
            "dbg": dbg,
            "s": flatten_state(S),
            "a": a.clone(),
            "a_prev": a_prev,
            "s1": flatten_state(S1),
            "r": r,
            "term": term,
            "done": done,
            "ep_step": ep_step,
            "xi": xi,
            "cmd": cmd,
            "xi2": xi2,
            "a_prev2": a_prev2,
            "push": push,
            "contact1": contact,
            "foot1": g1["fcen"][..., :2].clone(),
            "terms": terms,
            "nonfinite": bad,
            "oob": oob,
        }
        if self.forces is not None:
            out["ff"] = torch.nan_to_num(self.forces.read())
        self.ep_ret += r
        self.ep_step = ep_step + 1
        self.con_prev = contact.clone()  # a copy: reset writes into it, out["contact1"] keeps the step's contacts
        self.a_prev2 = a_prev.clone()  # a copy: reset zeroes a_prev2 in place, out["a_prev"] keeps the step's
        self.a_prev = a.clone()
        self.cmd_dist += cmd[:, :2].norm(dim=-1) * CONTROL_DT
        # command resampling
        self.cmd_t -= 1
        rs = (self.cmd_t <= 0).nonzero(as_tuple=False).squeeze(-1)
        if len(rs) > 0:
            self.cmd[rs] = sample_commands(len(rs), self.device, heading(S1[1][rs]), vx=self.cmd_vx, vy=self.cmd_vy)
            self.cmd_t[rs] = self.cmd_resample_steps
        if self.eval_mode:
            return out
        ids = done.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            out["ep_len"] = self.ep_step[ids].float()
            out["ep_ret"] = self.ep_ret[ids] / (self.ep_step[ids].float() * self.mdp.max_step_reward(self.mdp.cfg))
            self.reset(ids, term[ids], bad[ids])
        return out

    def falls(self, S1, g1, xi, contact: torch.Tensor, logit: torch.Tensor | None = None) -> dict:
        """What ends an episode at ``S1``: the fall rules (LocoMDP.termination_parts) and, in training with
        ``term_unsafe`` set, "unsafe": a foot whose contact (``contact`` (N, 2), at S1) began this step on ground the
        label model on the true terrain expects to fail (LocoMDP.unsafe_touchdown). Never in eval_mode, so evaluations
        count only falls. ``logit``: the label model's at ``S1`` (LocoMDP.foot_logit), if at hand."""
        why = self.mdp.termination_parts(S1, g1)
        if self.term_unsafe is not None and not self.eval_mode:
            why["unsafe"] = self.mdp.unsafe_touchdown(S1, g1, xi, contact & ~self.con_prev, self.term_unsafe, logit)
            if (
                self.mdp.unsafe_skip is not None
            ):  # the spared share (terrain_stats' unsafe_spared): the rule without the skip
                td = contact & ~self.con_prev
                logit = self.mdp.foot_logit(S1, g1, xi) if logit is None else logit
                hit = td & (torch.sigmoid(logit) < self.term_unsafe)
                self._unsafe_hits += hit.any(-1).sum()
                self._unsafe_spared += (hit.any(-1) & ~why["unsafe"]).sum()
        elif self.unsafe_watch is not None and not self.eval_mode:  # --unsafe_imag_only: counted, nothing ends
            td = contact & ~self.con_prev
            self._watch_hits += self.mdp.unsafe_touchdown(S1, g1, xi, td, self.unsafe_watch, logit).sum()
            self._watch_td += td.any(-1).sum()
        return why

    def _pushes(self, who: torch.Tensor | None = None):
        """Every 3-8 s a 0.16 s horizontal push of up to 200 N on the torso (world frame, logged for the dynamics
        model); ``who`` (N,): only those robots are pushed (dr_group: the full set's)."""
        self.push_t -= 1
        start = self.push_t <= 0 if who is None else (self.push_t <= 0) & who
        if start.any():
            n = int(start.sum())
            ang = torch.rand(n, device=self.device) * 2 * math.pi
            mag = torch.rand(n, device=self.device) * 200.0
            self.push_w[start] = torch.stack((mag * torch.cos(ang), mag * torch.sin(ang), torch.zeros_like(mag)), -1)
            self.push_left[start] = 8
            self.push_t[start] = torch.randint(150, 400, (n,), device=self.device)
        self.push_left = (self.push_left - 1).clamp(min=-1)
        self.push_w[self.push_left < 0] = 0.0
        self.robot.permanent_wrench_composer.set_forces_and_torques_index(
            forces=self.push_w.unsqueeze(1),
            torques=torch.zeros_like(self.push_w).unsqueeze(1),
            body_ids=[self.torso_id],
            is_global=True,
        )

    def _draw_group_gains(self):
        """dr_group: the lite and full robots' gains and torso mass, each drawn as its set draws them (kp x0.85-1.15 per
        joint for both; full: kd x0.8-1.2, -1..+3 kg; lite: kd nominal, +0-2.5 kg), written for those robots only."""
        N, dev, x = self.N, self.device, self.xi2
        lite, full = self.dr_lite, self.dr_full
        u = lambda shape, lo, hi: torch.empty(shape, device=dev).uniform_(lo, hi)  # noqa: E731
        x[:, :29] = torch.where((lite | full)[:, None], u((N, 29), 0.85, 1.15), 1.0)
        x[:, 29] = torch.where(full, u(N, 0.8, 1.2), 1.0)
        x[:, 30] = torch.where(lite, u(N, 0.0, 2.5), torch.where(full, u(N, -1.0, 3.0), 0.0))
        ids = (lite | full).nonzero()[:, 0]
        if len(ids):
            self.robot.write_joint_stiffness_to_sim_index(stiffness=(self.kp * x[:, :29])[ids], env_ids=ids)
            self.robot.write_joint_damping_to_sim_index(damping=(self.kd * x[:, 29:30])[ids], env_ids=ids)
            m0 = self.robot.data.body_mass.torch[:, self.torso_id].clone()
            self.robot.set_masses_index(masses=(m0 + x[:, 30])[ids].unsqueeze(1), body_ids=[self.torso_id], env_ids=ids)

    def terrain_stats(self) -> dict:
        """Training curves since the last call: mean level overall and per kind, the touchdown rule's spared share, and
        per kind the sampler's share of the draws and the levels solved (sum of the levels' success rates)."""
        lv = self.terrain.terrain_levels.float()
        ty = self.terrain.terrain_types
        cols_per_kind = self._col_kind()
        out = {"level_mean": float(lv.mean())}
        if self.mdp.unsafe_skip is not None:
            out["unsafe_spared"] = float(self._unsafe_spared / self._unsafe_hits.clamp(min=1))
            self._unsafe_spared.zero_(), self._unsafe_hits.zero_()
        if self.unsafe_watch is not None:  # robot-steps with a touchdown on the rule's unsafe ground, of those with one
            out["unsafe_td"] = float(self._watch_hits / self._watch_td.clamp(min=1))
            self._watch_hits.zero_(), self._watch_td.zero_()
        for k, name in enumerate(self.kind_names):
            m = cols_per_kind[ty] == k
            if m.any():
                out[f"level_{name}"] = float(lv[m].mean())
        if self.sgs is not None:
            rows = self.terrain.terrain_origins.shape[0]
            probs = self.sgs.probabilities().view(-1, rows)
            p = torch.where(self.sgs.present, self.sgs.success_rate(), torch.nan).view(
                -1, rows
            )  # nan: kind without tiles
            for k, name in enumerate(self.kind_names):
                out[f"share_{name}"], out[f"solved_{name}"] = float(probs[k].sum()), float(p[k].sum())
            out["sgs_warmup"] = float(self.sgs.warming)
        return out

    def _col_kind(self) -> torch.Tensor:
        """The terrain kind (index into kind_names) of each tile column, as Isaac Lab's generator assigns them."""
        if not hasattr(self, "_ck"):
            gen = self.terrain.cfg.terrain_generator
            props = np.array([c.proportion for c in gen.sub_terrains.values()], dtype=float)
            cum = np.cumsum(props / props.sum())
            kinds = [int(np.min(np.where(col / gen.num_cols + 0.001 < cum)[0])) for col in range(gen.num_cols)]
            self._ck = torch.tensor(kinds, device=self.device)
        return self._ck
