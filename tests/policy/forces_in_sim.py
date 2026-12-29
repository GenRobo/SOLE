"""The feet's contact forces read from the simulator (needs a GPU):

    python tests/policy/forces_in_sim.py

A robot that stands carries its own weight; one that is dropped lands with more; one in the air has none."""

# ruff: noqa: E402  (the simulator starts before torch is imported)

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from isaaclab.app import add_launcher_args, launch_simulation

p = argparse.ArgumentParser()
add_launcher_args(p)
args = p.parse_args()

import torch

from sole.policy.forces import WEIGHT
from sole.policy.mdp import LocoMDP, LocoRewardCfg
from sole.policy.sim import LocoSim, make_sim
from sole.robot.kinematics import G1Kinematics

dev, N = "cuda:0", 64
kin = G1Kinematics(dev)
cfg = make_sim(dev)


def make_mdp(hm, q, kp, kd, alpha, effort):
    return LocoMDP(kin, hm, q, kp, kd, alpha, effort, LocoRewardCfg())


with launch_simulation(cfg, args), torch.no_grad():
    torch.manual_seed(0)
    env = LocoSim(cfg, N, make_mdp, eval_mode=True, proportions={"flat": 1.0}, num_rows=2, num_cols=2,
                  max_episode_steps=10**9, cmd_resample_steps=10**9, foot_forces=True)  # fmt: skip
    env.reset(torch.arange(N, device=dev))
    zero, F = torch.zeros(N, 29, device=dev), []
    for _ in range(30):
        o = env.step(zero)
        F.append(o["ff"].sum(-1))
    F = torch.stack(F)
    print(f"weight {kin.total_mass * 9.81:.0f} N in the kinematics, {WEIGHT:.0f} N for the forces")
    print("  sum over the feet, median robot, steps 1..30:", " ".join(f"{x:.2f}" for x in F.median(1).values.tolist()))
    stand = F[12:25].median().item()
    pose = env.robot.data.root_link_pose_w.torch.clone()
    pose[:, 2] += 0.15
    ids = torch.arange(N, device=dev)
    env.reset(ids)
    pose[:, :2] = env.robot.data.root_link_pose_w.torch[:, :2]
    pose[:, 2] = env.robot.data.root_link_pose_w.torch[:, 2] + 0.15
    pose[:, 3:] = env.robot.data.root_link_pose_w.torch[:, 3:]
    env.robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
    D, M = [], []
    com = lambda S: kin.com_velocities(*kin.forward(*S)[1:])[1]  # noqa: E731
    for _ in range(20):
        v0 = com(env.state())
        D.append(env.step(zero)["ff"].sum(-1))
        a = (com(env.state()) - v0) / 0.02
        a[:, 2] += 9.81
        M.append(a.norm(dim=-1) / 9.81)  # the mean net force over the step, from the body's momentum
    D, M = torch.stack(D), torch.stack(M)
    print("  dropped, steps 1..20:", " ".join(f"{x:.2f}" for x in D.median(1).values.tolist()))
    print("  from the momentum:   ", " ".join(f"{x:.2f}" for x in M.median(1).values.tolist()))
    hit = (M > 1.5) & (M < 6)
    ratio = (D / M)[hit].median().item()
    print(f"  a landing's peak over a step is {ratio:.2f} times its mean")
    D = D.median(1).values
    assert 0.9 < stand < 1.25, f"a standing robot carries {stand:.2f} of its weight"
    assert D[:3].max() < 0.05 and 1.8 < D.max() < 30, "a dropped robot: nothing in the air, then a hard landing"
    assert 0.95 < ratio < 2.5, "the peak force must be somewhat over the mean that the momentum shows"
    print("  ok", flush=True)
    os._exit(0)
