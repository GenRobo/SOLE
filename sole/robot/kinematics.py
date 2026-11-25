"""Differentiable forward kinematics of the G1 in torch, built from the MJCF.

The same kinematics gives body poses and velocities for simulated states and for the dynamics model's imagined ones, so
the analytic rewards match the reward the simulator's transitions are labelled with.
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from sole.robot.g1 import G1_JOINT_NAMES, MJCF_PATH
from sole.utils.rotations import axis_angle_to_mat, mm, mv, quat_to_mat


class G1Kinematics:
    """The G1's moving bodies in tree order, their joint axes, offsets, joint limits and link masses."""

    def __init__(self, device: str):
        m = mujoco.MjModel.from_xml_path(MJCF_PATH)
        self.device = device
        jname_to_idx = {n: i for i, n in enumerate(G1_JOINT_NAMES)}
        # moving bodies in tree order (mujoco orders parents before children)
        bodies, parent, joint_idx, axes, offs_p, offs_R = [], [], [], [], [], []
        mj_to_local = {}
        for b in range(1, m.nbody):
            name = m.body(b).name
            if m.body_jntnum[b] == 0:
                continue  # fixed links (head, hands, sensors): their mass is merged into the moving parent below
            jid = m.body_jntadr[b]
            mj_to_local[b] = len(bodies)
            bodies.append(name)
            if m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                parent.append(-1)
                joint_idx.append(-1)
            else:
                pb = m.body_parentid[b]
                if pb not in mj_to_local:
                    raise RuntimeError(f"fixed parent for {name}")
                parent.append(mj_to_local[pb])
                joint_idx.append(jname_to_idx[m.joint(jid).name])
            axes.append(m.jnt_axis[jid].copy())
            offs_p.append(m.body_pos[b].copy())
            offs_R.append(m.body_quat[b].copy())
        self.body_names = bodies
        self.parent = parent
        self.joint_idx = joint_idx
        self.axes = torch.tensor(np.array(axes), dtype=torch.float32, device=device)
        self.off_p = torch.tensor(np.array(offs_p), dtype=torch.float32, device=device)
        self.off_R = quat_to_mat(torch.tensor(np.array(offs_R), dtype=torch.float32, device=device))
        self.num_bodies = len(bodies)
        # joint limits (in G1_JOINT_NAMES order)
        lo, hi = np.zeros(29), np.zeros(29)
        for j in range(m.njnt):
            n = m.joint(j).name
            if n in jname_to_idx:
                lo[jname_to_idx[n]], hi[jname_to_idx[n]] = m.jnt_range[j]
        self.q_lo = torch.tensor(lo, dtype=torch.float32, device=device)
        self.q_hi = torch.tensor(hi, dtype=torch.float32, device=device)
        # mass and centre of mass (body frame) per moving body, the fixed bodies merged into their moving ancestor (at
        # qpos0 the fixed attachments' relative poses are the model's)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        mass, mc = np.zeros(len(bodies)), np.zeros((len(bodies), 3))
        parts: list[list] = [[] for _ in bodies]
        for b in range(1, m.nbody):
            a = b
            while a not in mj_to_local:
                a = m.body_parentid[a]
            Ra, pa = d.xmat[a].reshape(3, 3), d.xpos[a]
            parts[mj_to_local[a]].append((m.body_mass[b], Ra.T @ (d.xipos[b] - pa)))
        for i, ps in enumerate(parts):
            M = sum(p[0] for p in ps)
            mass[i], mc[i] = M, sum(p[0] * p[1] for p in ps) / M
        self.mass = torch.tensor(mass, dtype=torch.float32, device=device)
        self.com_local = torch.tensor(mc, dtype=torch.float32, device=device)
        # the body-acceleration reward counts the links of at least 0.1 kg; indices on the device (a boolean mask index
        # syncs with the host)
        self.heavy_idx = torch.tensor(np.nonzero(mass >= 0.1)[0], dtype=torch.long, device=device)
        self.total_mass = float(mass.sum())

    def com_velocities(self, Rs, V, W) -> tuple[torch.Tensor, torch.Tensor]:
        """Each link's centre-of-mass velocity (..., nb, 3) and the whole body's (..., 3), world frame [m/s], from
        forward's rotations and link-origin velocities."""
        vc = V + torch.cross(W, mv(Rs, self.com_local), dim=-1)
        return vc, (self.mass.unsqueeze(-1) * vc).sum(-2) / self.total_mass

    def forward(self, p, R, v, w, q, qd):
        """Every moving body's world position (..., nb, 3), rotation (..., nb, 3, 3), link-origin linear velocity and
        angular velocity (..., nb, 3), from the pelvis position p (..., 3), rotation R (..., 3, 3), world linear and
        angular velocity v, w (..., 3) and the joints q, qd (..., 29) in G1_JOINT_NAMES order."""
        P, Rs, V, W = (
            [None] * self.num_bodies,
            [None] * self.num_bodies,
            [None] * self.num_bodies,
            [None] * self.num_bodies,
        )
        for i in range(self.num_bodies):
            par = self.parent[i]
            if par < 0:
                P[i], Rs[i], V[i], W[i] = p, R, v, w
                continue
            j = self.joint_idx[i]
            Rp = Rs[par]
            pi = P[par] + mv(Rp, self.off_p[i])
            R_off = mm(Rp, self.off_R[i])
            Ri = mm(R_off, axis_angle_to_mat(self.axes[i], q[..., j]))
            axis_w = mv(R_off, self.axes[i])
            wi = W[par] + axis_w * qd[..., j : j + 1]
            vi = V[par] + torch.cross(W[par], pi - P[par], dim=-1)
            P[i], Rs[i], V[i], W[i] = pi, Ri, vi, wi
        return torch.stack(P, -2), torch.stack(Rs, -3), torch.stack(V, -2), torch.stack(W, -2)
