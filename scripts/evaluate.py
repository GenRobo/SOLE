"""Terrain benchmark of a trained policy, with the encoder in the loop on simulated sensors.

Every (terrain kind, level) cell gets --per_cell robots at the centre of its tile, commanded to walk straight ahead at
0.7 m/s for 10 s. A robot succeeds (the commanded crossing) when it gets 3.5 m along the commanded line, within 1 m of
it, without falling before it reaches the tile's rim or within 1 s after the crossing. Each policy reads its own
encoder's map, as on the robot: no position estimate, 20 to 80 ms of map latency.

By default the benchmark of the paper: all 34 terrain kinds at levels 1, 3, 5, 7, 9 and 10, on two terrain seeds the
policy never trained on, without domain randomization and under the light and full randomization sets (each set's robots
in the same batched rollout). Each (seed, set) writes OUT[_drlite|_drfull]_s<seed>.json with every cell's results;
scripts/benchmark_table.py summarizes them.

    python scripts/evaluate.py data/models/policy_sole.pt --out runs/benchmark/sole
    python scripts/evaluate.py data/models/policy_sole.pt --quick

The deploy check (--parity, --perc_parity, --dump_deploy) runs the exported runtime beside training's networks on the
same inputs and records cases that scripts/export_bundle.py --dump replays against the ONNX graphs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from isaaclab.app import add_launcher_args, launch_simulation

# the kinds that separate policies most, at the hardest levels (--quick)
QUICK_KINDS = (
    "ame_pallets",
    "hurdles",
    "stairs_rand",
    "slats",
    "gaps_rand",
    "patchwork",
    "consecutive",
    "ame_stones",
    "rocks",
    "pallets_wys",
    "climb_up",
    "stones",
    "gaps_wide",
    "beams",
    "beam_balance",
    "stones_rand",
    "stairs_irregular",
    "climb_down",
    "concentric_gaps",
    "stairs_up",
)
QUICK_LEVELS = (4, 6, 8, 9)
TERRAIN_COLS = {"all": 47, "complex": 32}  # columns per terrain set (each kind gets its share of them)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("ckpt", help="a policy checkpoint (scripts/train_policy.py)")
parser.add_argument("--out", default="", help="results prefix: OUT[_drlite|_drfull]_s<seed>.json and .log")
parser.add_argument("--quick", action="store_true", help="20 kinds at levels 5, 7, 9, 10, nominal dynamics, seed 1")
parser.add_argument(
    "--only_cells", default="", help="comma-separated kind/L<level> cells instead of every kind and level"
)
parser.add_argument("--terrain_set", choices=list(TERRAIN_COLS), default="all")
parser.add_argument("--terrain_seed", default="1,2", help="comma-separated terrain seeds")
parser.add_argument("--levels", default="0,2,4,6,8,9", help="levels counted from 0 (of 10)")
parser.add_argument("--per_cell", type=int, default=8, help="robots per (kind, level)")
parser.add_argument("--eval_dr", default="none,lite,full", help="domain randomization sets, each its own results")
parser.add_argument("--seconds", type=float, default=10.0)
parser.add_argument("--vx", type=float, default=0.7, help="forward command [m/s]")
parser.add_argument("--cross_lateral", type=float, default=1.0, help="farthest from the commanded line [m]")
parser.add_argument("--cross_hold", type=float, default=1.0, help="seconds without a fall after crossing")
parser.add_argument(
    "--crossable",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="redraw tiles that cannot be crossed (the label model's verdict), as in training",
)
parser.add_argument("--stairs_max", type=float, default=0.26, help="tallest stair riser [m]")
parser.add_argument(
    "--term_pit_mask",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="falls that allow the held-out kinds' climbs, drops and posts (their pit maps)",
)
parser.add_argument("--perc_latency", default="1,4", help="map latency lo,hi [control steps]")
parser.add_argument("--encoder", default="", help="the encoder the policy reads (default: the checkpoint's)")
parser.add_argument(
    "--fh_lag", type=int, default=3, help="touchdowns are scored against lookups made this many steps before"
)
parser.add_argument(
    "--terrain_cache",
    default=os.path.join(REPO, "runs", "terrain_cache"),
    help="store generated terrains here and load them again (bit-identical); '' to always generate",
)
parser.add_argument(
    "--early_stop",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="end a rollout once no robot's result can change",
)
parser.add_argument(
    "--gait_stats",
    action="store_true",
    help="also how the robots walk: how hard the feet land, the joints' accelerations, how much the upper body sways",
)
dep = parser.add_argument_group("deploy check (one seed, one randomization set)")
dep.add_argument("--perc_ideal", action="store_true", help="noise-free simulated sensors")
dep.add_argument("--parity", action="store_true", help="also run the deployed policy runtime and report its gap")
dep.add_argument(
    "--perc_parity", action="store_true", help="also run the deployed encoder runtime (needs --perc_ideal, latency 0,0)"
)
dep.add_argument(
    "--dump_deploy", default="", help="save the runtime's inputs and outputs here (scripts/export_bundle.py --dump)"
)
dep.add_argument("--dump_robots", type=int, default=4, help="robots 0..N-1 are dumped")
dep.add_argument("--dump_steps", type=int, default=150, help="control steps dumped")
add_launcher_args(parser)
args = parser.parse_args()
if args.quick:
    assert not args.only_cells, "--quick picks its own cells"
    args.only_cells = ",".join(f"{k}/L{lv}" for k in QUICK_KINDS for lv in QUICK_LEVELS)
    args.eval_dr, args.terrain_seed = "none", "1"
GROUPS = [g or "none" for g in args.eval_dr.split(",")]
assert all(g in ("none", "lite", "full") for g in GROUPS) and len(set(GROUPS)) == len(GROUPS), (
    f"--eval_dr {args.eval_dr}"
)
SEEDS = [int(s) for s in args.terrain_seed.split(",")]
ONE_RUN = len(GROUPS) == 1 and len(SEEDS) == 1
assert ONE_RUN or args.out, "several seeds or randomization sets write their results to --out"
assert ONE_RUN or not (args.parity or args.perc_parity or args.dump_deploy), (
    "the deploy check runs one seed and one set"
)
EARLY = args.early_stop and not (args.parity or args.perc_parity)
HOLD = int(args.cross_hold / 0.02)  # [steps]

import numpy as np
import torch
from isaaclab.sim import SimulationContext

import sole.policy.inputs as inputs
from sole.affordance.label_model import NOMINAL_PELVIS, load_label_model
from sole.deploy.runtime import DEPTH_MOUNT, LIDAR_MOUNT, PerceptionRuntime, PolicyRuntime
from sole.deploy.sim2sim_score import cmd_success, cmd_update
from sole.encoder.online import OnlinePerception
from sole.encoder.sensors import mount
from sole.policy.forces import LandingStats, SwayStats
from sole.policy.mdp import PROPRIO_DIM, LocoMDP, LocoRewardCfg, head_grid, heading
from sole.policy.networks import Policy, QueryHead
from sole.policy.sim import DR_FULL, DR_LITE, DR_NONE, LocoSim, make_sim
from sole.robot.kinematics import G1Kinematics
from sole.terrain.terrain import (
    EDGE,
    TERRAIN_SETS,
    TILE,
    TILE_LOG,
    log_tiles,
    set_interp,
    set_terrain_cache,
)
from sole.utils.rotations import quat_to_mat

dev = args.device or "cuda:0"
ck = torch.load(args.ckpt, map_location=dev)
targs = ck["args"]
assert targs["variant"] == "query_ab" and targs.get("no_reg") and targs.get("q_coverage"), (
    "a policy trained by scripts/train_policy.py (lookups on the encoder map, no position estimate)"
)
set_interp(targs.get("terrain_interp", "bilinear"))
K, Hh = targs.get("k_queries", 8), targs["hist"]
SIGMA, PATCH = targs.get("q_sigma", False), targs.get("q_patch", False)
GRAD_SIGMAS = [float(w) for w in targs["q_grad_blur"].split(",")]
pi = Policy(
    PROPRIO_DIM,
    inputs.goal_dim(K, sigma=SIGMA, patch=PATCH),
    hist=Hh,
    dec_hidden=[int(x) for x in targs["dec_hidden"].split(",")],
).to(dev)
pi.load_state_dict(ck["pi"])
pi.eval()
qhead = QueryHead(
    PROPRIO_DIM, Hh, K, map_dim=head_grid(targs).shape[0], x_range=(-targs.get("q_back", 0.4), 1.2), extra=1
).to(dev)
qhead.load_state_dict(ck["qhead"])
kin = G1Kinematics(dev)
proportions = dict(TERRAIN_SETS[args.terrain_set])
T_ROWS, T_COLS = targs.get("terrain_rows", 10), TERRAIN_COLS[args.terrain_set]
levels = sorted({min(int(x), T_ROWS - 1) for x in args.levels.split(",")})
ENCODER = args.encoder or targs["perception_model"]
print(f"{args.ckpt}: encoder {ENCODER}, robot collision model {targs.get('collision', 'capsules_sole7')}", flush=True)


def make_mdp(hm, default_q, kp, kd, alpha, effort):
    # falls only: the rewards play no part in the benchmark
    mdp = LocoMDP(kin, hm, default_q, kp, kd, alpha, effort, LocoRewardCfg(term_pit_mask=args.term_pit_mask))
    mdp.head_grid = head_grid(targs).to(mdp.map_grid.device)
    return mdp


sim_cfg = make_sim(dev, nconmax=max(targs.get("nconmax", 192), 384))


def evaluate(seed: int, present: list, only: list | None):
    """Terrain seed ``seed``: every randomization set's robots in one batched rollout (the sets one after the other, NC
    robots each), then each set's results."""
    G = len(GROUPS)
    NC = (len(only) if only else len(present) * len(levels)) * args.per_cell  # robots per set
    N = NC * G
    terrain_kw = {"crossable_prior": targs["stability"] if args.crossable else "", "stairs_max": args.stairs_max}
    if G > 1 or GROUPS == ["lite"]:  # each robot its own randomization set
        code = {"none": DR_NONE, "lite": DR_LITE, "full": DR_FULL}
        dr_kw = {"dr_group": torch.tensor([code[g] for g in GROUPS], device=dev).repeat_interleave(NC), "eval_dr": True}
    else:  # nominal dynamics, or the full set alone
        dr_kw = {"sim2real": GROUPS[0] == "full", "eval_dr": GROUPS[0] == "full"}
    n_log, t_build = len(TILE_LOG), time.time()
    env = LocoSim(
        sim_cfg,
        N,
        make_mdp,
        hscale=targs["hscale"],
        proportions=proportions,
        eval_mode=True,
        seed=seed,
        cmd_resample_steps=10**9,
        max_episode_steps=10**9,
        num_rows=T_ROWS,
        num_cols=T_COLS,
        terrain_kw=terrain_kw,
        foot_forces=args.gait_stats,
        **dr_kw,
    )
    if args.crossable:
        log_tiles(TILE_LOG[n_log:])
    print(f"simulation of {N} robots on terrain seed {seed} built in {time.time() - t_build:.0f} s", flush=True)
    mdp = env.mdp
    mdp.set_stability(load_label_model(ck["stab"], dev))
    terr = env.terrain
    col_kind = env._col_kind().tolist()
    cells = []
    for ki, kname in enumerate(env.kind_names):
        cols = [c for c, k in enumerate(col_kind) if k == ki]
        if not cols:
            continue
        for lv in [lv for k, lv in only if k == kname] if only else levels:
            for j in range(args.per_cell):
                cells.append((kname, lv, cols[j % len(cols)]))
    assert len(cells) == NC, (len(cells), NC)
    cells_one, cells = cells, cells * G  # every set the same cells, set after set
    ids = torch.arange(N, device=dev)
    terr.terrain_levels[:] = torch.tensor([c[1] for c in cells], device=dev)
    terr.terrain_types[:] = torch.tensor([c[2] for c in cells], device=dev)
    terr.env_origins[:] = terr.terrain_origins[terr.terrain_levels, terr.terrain_types]
    online = OnlinePerception(
        ENCODER,
        N,
        10,
        dev,
        targs.get("perception_period", 5),
        sigma=SIGMA,
        latency=tuple(int(v) for v in args.perc_latency.split(",")),
        ideal=args.perc_ideal,
        reg="none",
    )
    if G > 1:  # every set's robots scan at the phases of a single set's run
        online.phase = (torch.arange(N, device=dev) % NC) % online.period
    torch.manual_seed(seed)  # every policy starts from the same poses and draws of the dynamics
    env.reset(ids)
    env.sim.forward() if hasattr(env.sim, "forward") else None
    env.scene.update(0.0)
    S = env.state()
    yaw0 = heading(S[1])
    env.cmd[:, 0], env.cmd[:, 1], env.cmd[:, 2] = args.vx, 0.0, yaw0
    spawn = S[0][:, :2].clone()
    T = int(args.seconds / 0.02)
    obs_hist = torch.zeros(N, Hh, PROPRIO_DIM, device=dev)
    fell = torch.zeros(N, dtype=torch.bool, device=dev)  # a fall before covering 3.5 m
    reached = torch.zeros(N, dtype=torch.bool, device=dev)  # covered 3.5 m; later events do not count
    centre = env.terrain.env_origins[:, :2].clone()
    on_rim = torch.zeros(N, dtype=torch.bool, device=dev)
    fell_tile = torch.zeros(N, dtype=torch.bool, device=dev)
    t_rim = torch.full((N,), -1, dtype=torch.long, device=dev)
    # the commanded crossing: 3.5 m along the commanded heading within --cross_lateral of its line, and no fall before
    # the rim or for --cross_hold s after
    u_cmd = torch.stack((yaw0.cos(), yaw0.sin()), -1)
    crossed = torch.zeros(N, dtype=torch.bool, device=dev)
    fell_cmd = torch.zeros(N, dtype=torch.bool, device=dev)
    t_cross = torch.full((N,), -1, dtype=torch.long, device=dev)
    dist = torch.zeros(N, device=dev)
    fh_sum, fh_n = torch.zeros(N, device=dev), torch.zeros(N, device=dev)  # touchdowns vs the predicted footholds
    prev_con = torch.ones(N, 2, dtype=torch.bool, device=dev)
    landings = LandingStats(N, NC, dev) if args.gait_stats else None
    sway = SwayStats(N, NC, dev, mdp.waist_idx, mdp.arm_idx, mdp.default_q) if args.gait_stats else None
    plan_hist = []  # (lookups as footholds, foot in the air) of the last --fh_lag steps
    parity_gap, perc_gap, patch_gap = [], [], []
    dump = {"pol": [], "perc": []}

    def snap(**kw):  # copies now: the encoder's maps and poses are views of buffers it updates in place
        return {
            k: v.detach().float().cpu().numpy().copy() if torch.is_tensor(v) else np.float32(v) for k, v in kw.items()
        }

    if args.perc_parity:
        assert args.perc_ideal and args.perc_latency == "0,0", "--perc_parity: --perc_ideal --perc_latency 0,0"
        prt = PerceptionRuntime.from_checkpoint(ENCODER, N, dev, bf16=online.bf16, sigma=online.sig is not None)
        prev_scan_psi = torch.zeros(N, device=dev)
    runtime = PolicyRuntime.from_checkpoint(args.ckpt, dev) if args.parity else None
    t_roll = time.time()
    for t in range(T):
        S = env.state()
        o = mdp.proprio(S, env.a_prev, env.xi)
        obs_hist = (
            o.unsqueeze(1).expand_as(obs_hist).clone() if t == 0 else torch.cat((obs_hist[:, 1:], o.unsqueeze(1)), 1)
        )
        tp = env.robot.data.body_link_pose_w.torch[:, env.torso_id]
        online.keep = [] if args.perc_parity else None
        R_torso = quat_to_mat(torch.cat((tp[:, 6:7], tp[:, 3:6]), -1))
        if args.gait_stats:
            sway.add(S[1], R_torso, S[4], ~(fell | reached), 0.02)
        online.step(env.hm, S[0], R_torso, heading(S[1]), torch.full((N,), t == 0, device=dev))
        pmap = online.current()
        if args.perc_parity:  # each scan's points back in their sensor frames, through the deployed encoder
            fr_all = torch.full((N,), t == 0, device=dev)
            for due, parts in online.keep:
                pd, Rt, psd = S[0][due], R_torso[due], heading(S[1])[due]
                sens = {}  # sensor id (0 LiDAR, 1 depth) -> points in that sensor's frame, validity
                for pw, ok, sid in parts:
                    o_, Rs = mount(Rt, pd, *(LIDAR_MOUNT, DEPTH_MOUNT)[sid])
                    sens[sid] = ((Rs.transpose(-1, -2)[:, None] @ (pw - o_[:, None])[..., None]).squeeze(-1), ok)
                li, de = sens.get(0, (None, None)), sens.get(1, (None, None))
                c, sn = psd.cos(), psd.sin()
                Rz = torch.zeros(len(due), 3, 3, device=dev)
                Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, sn, -sn, c, 1.0
                fresh_d = fr_all[due]
                if bool(fresh_d.any()):
                    prt.reset(due[fresh_d])
                turn = torch.remainder(psd - prev_scan_psi[due] + math.pi, 2 * math.pi) - math.pi
                prev_scan_psi[due] = psd
                mu_r, S_r, *sig_r = prt(due, li[0], li[1], de[0], de[1], Rz @ Rt, turn)
                perc_gap.append(
                    torch.stack(
                        ((mu_r - online.mu[due]).abs().max(), (S_r - online.S[due]).abs().max())
                        + (((sig_r[0] - online.sig[due]).abs().max(),) if sig_r else ())
                    )
                )
                if args.dump_deploy and t < args.dump_steps:
                    for j in (due < args.dump_robots).nonzero()[:, 0].tolist():
                        pts = {
                            k: v[j]
                            for k, v in (("lidar", li[0]), ("lidar_ok", li[1]), ("depth", de[0]), ("depth_ok", de[1]))
                            if v is not None
                        }
                        sg = {"sig_rt": sig_r[0][j], "sig_sim": online.sig[due[j]]} if sig_r else {}
                        dump["perc"].append(
                            snap(
                                t=t,
                                r=int(due[j]),
                                **pts,
                                R_rel=(Rz @ Rt)[j],
                                turn=turn[j],
                                fresh=fresh_d[j],
                                mu_rt=mu_r[j],
                                S_rt=S_r[j],
                                mu_sim=online.mu[due[j]],
                                S_sim=online.S[due[j]],
                                **sg,
                            )
                        )
            online.keep = None
        goal, qloc = inputs.policy_goal(
            mdp, S, env.cmd, obs_hist, qhead, pmap, online.age(), grad_sigmas=GRAD_SIGMAS, patch=PATCH
        )
        a = pi(obs_hist, goal)
        if args.parity:  # the robot's view: the map with its scan pose, and the robot standing where the scan was
            map_pose = online.pose
            pose_now = torch.cat((online.pose[:, :2], heading(S[1])[:, None], online.pose[:, 3:4] + NOMINAL_PELVIS), -1)
            a_rt, q_rt = runtime(
                obs_hist, mdp.cmd_obs(S, env.cmd), online.mu, online.S, map_pose, pose_now, online.sig, online.age()
            )
            live = ~(fell | reached)
            ga, gq = (a_rt - a).abs().max(-1).values, (q_rt - qloc).abs().flatten(1).max(-1).values
            parity_gap.append(torch.stack((torch.where(live, ga, 0.0).max(), torch.where(live, gq, 0.0).max())))
            if PATCH:  # the runtime's touchdown patches against training's on the same map
                q2 = qloc[..., :2, :].detach()
                p_tr = inputs.touchdown_patches(pmap, S, q2)
                p_rt = runtime.touchdown_patches(online.mu, online.S, online.sig, map_pose, pose_now, q_rt[:, :2])
                # the runtime's code in training's frames: only its tie rule differs from p_tr, so p_tr vs p_tf is
                # training's own float noise at tied candidates
                p_tf = runtime.touchdown_patches(
                    pmap.mu,
                    pmap.S,
                    pmap.sig,
                    torch.stack((pmap.xy[:, 0], pmap.xy[:, 1], pmap.psi, pmap.zr), -1),
                    torch.cat((S[0][:, :2], heading(S[1])[:, None], S[0][:, 2:3]), -1),
                    q2,
                )
                dp = (p_rt - p_tr).abs()
                per = dp.shape[1] // 2  # one foot's block: 25 heights, 25 affordances[, 25 sigmas], PATCH_K x 3

                def flipped(a_, b_, per=per):  # robots with a candidate picked 5 cm (0.33) away
                    d = (a_ - b_).abs().view(N, 2, per)[..., per - 3 * inputs.PATCH_K :].view(N, 2, -1, 3)[..., :2]
                    return (d > 0.1).flatten(1).any(-1)

                lv = live.float()
                patch_gap.append(
                    torch.stack(
                        (
                            torch.where(live, dp.max(-1).values, 0.0).max(),
                            (dp.mean(-1) * lv).sum(),
                            lv.sum(),
                            (flipped(p_rt, p_tr) & live).float().sum(),
                            (flipped(p_tf, p_tr) & live).float().sum(),
                            (flipped(p_rt, p_tf) & live).float().sum(),
                            torch.where(live, (p_rt - p_tf).abs().max(-1).values, 0.0).max(),
                        )
                    )
                )
            if args.dump_deploy and t < args.dump_steps and t % 5 == 0:
                for j in range(args.dump_robots):
                    dump["pol"].append(
                        snap(
                            t=t,
                            r=j,
                            obs_hist=obs_hist[j],
                            cmd_obs=mdp.cmd_obs(S, env.cmd)[j],
                            mu=online.mu[j],
                            S=online.S[j],
                            map_pose=map_pose[j],
                            pose=pose_now[j],
                            a_rt=a_rt[j],
                            q_rt=q_rt[j],
                            a_train=a[j],
                            age=online.age()[j],
                            goal_train=goal[j],
                            q_train=qloc[j],
                            **({"sig": online.sig[j]} if online.sig is not None else {}),
                        )
                    )
        # the lookups as footholds, placed from where the robot believes it is (the scan's position, the IMU's heading)
        S_q = (torch.cat((online.pose[:, :2], online.pose[:, 3:4] + NOMINAL_PELVIS), -1), S[1])
        plan_hist = (plan_hist + [(inputs.query_world(S_q, qloc[:, :2]), ~prev_con)])[-args.fh_lag :]
        out = env.step(a)
        S1 = env.state()
        targets, air = plan_hist[0]
        td = out["contact1"] & ~prev_con & ~(fell | reached)[:, None] & air
        fh_sum += torch.where(td, (out["foot1"] - targets).norm(dim=-1), 0.0).sum(-1)
        fh_n += td.sum(-1)
        if args.gait_stats:
            live = ~(fell | reached | out["term"])
            landings.add(out["ff"], out["contact1"] & ~prev_con, (S1[5] - S[5]) / 0.02, live)
        prev_con = out["contact1"]
        fell |= out["term"] & ~reached
        fell_tile, fell_cmd, crossed, t_cross, on_rim, t_rim = cmd_update(
            torch,
            t,
            S1[0][:, :2],
            out["term"],
            spawn,
            u_cmd,
            centre,
            TILE / 2 - EDGE,
            HOLD,
            fell_tile,
            fell_cmd,
            crossed,
            t_cross,
            on_rim,
            t_rim,
            lateral=args.cross_lateral,
        )
        d = (S1[0][:, :2] - spawn).norm(dim=-1)
        dist = torch.where(fell | reached, dist, torch.maximum(dist, d))
        reached |= (dist >= 3.5) & ~fell
        # every result is settled once each robot's commanded crossing is (a counted fall, or crossed and on the rim or
        # held), its fall or 3.5 m, and its fall before the rim
        if EARLY and t % 5 == 4 and t < T - 1:
            cmd_done = fell_cmd | (crossed & (on_rim | (t - t_cross >= HOLD)))
            if bool((cmd_done & (fell | reached) & (fell_tile | on_rim)).all()):
                print(f"early stop: every robot's result settled after {t + 1} of {T} steps", flush=True)
                break
    print(f"rollout: {t + 1} steps of {N} robots in {time.time() - t_roll:.0f} s", flush=True)
    cmd_ok = cmd_success(crossed, fell_cmd, on_rim, t_cross, T, HOLD)
    reach = min(TILE / 2 - 0.3, 3.7)
    for gi, grp in enumerate(GROUPS):
        sl = slice(gi * NC, (gi + 1) * NC)  # this set's robots
        lines = []

        def say(line: str, lines=lines):
            print(line, flush=True)
            lines.append(line)

        g_fell, g_dist, g_reached, g_fell_tile, g_crossed, g_ok = (
            fell[sl],
            dist[sl],
            reached[sl],
            fell_tile[sl],
            crossed[sl],
            cmd_ok[sl],
        )
        g_fh_sum, g_fh_n = fh_sum[sl], fh_n[sl]
        res = {}
        print(f"--- terrain seed {seed}, randomization {grp}: {NC} robots", flush=True)
        say(f"{args.ckpt}: vx {args.vx}, {args.seconds:.0f} s" + (", pit-map falls" if args.term_pit_mask else ""))
        say(f"{'kind':16s} " + " ".join(f"L{lv}:fall/dist/succ".rjust(20) for lv in levels))
        for kname in [k for k in env.kind_names if k in present]:
            row = []
            for lv in levels if not only else sorted({lv for k, lv in only if k == kname}):
                m = torch.tensor([(c[0] == kname and c[1] == lv) for c in cells_one], device=dev)
                if not bool(m.any()):
                    continue
                f = float(g_fell[m].float().mean())
                dd = float(g_dist[m].clamp(max=reach).mean())
                sc = float(g_reached[m].float().mean())
                res[f"{kname}/L{lv}"] = {
                    "fall": f,
                    "dist": dd,
                    "success": sc,
                    "success_strict": float((g_reached & ~g_fell_tile)[m].float().mean()),
                    "fall_tile": float(g_fell_tile[m].float().mean()),
                    "success_cmd": float(g_ok[m].float().mean()),
                    "radial_escape": float((g_reached & ~g_crossed)[m].float().mean()),
                    "fh_err": float(g_fh_sum[m].sum() / g_fh_n[m].sum().clamp(min=1)),
                }
                row.append(f"{f:.2f}/{dd:.2f}/{sc:.2f}".rjust(20))
            if row:
                say(f"{kname:16s} " + " ".join(row))
        if ONE_RUN:
            deploy_report(dump, perc_gap, parity_gap, patch_gap)
        say(
            f"commanded crossing {np.mean([v['success_cmd'] for v in res.values()]):.3f} (3.5 m along the command within "
            f"{args.cross_lateral:g} m, no fall before the rim or {args.cross_hold:g} s after; radial escape "
            f"{np.mean([v['radial_escape'] for v in res.values()]):.3f})"
        )
        say(
            f"mean success {np.mean([v['success'] for v in res.values()]):.3f}, mean fall {np.mean([v['fall'] for v in res.values()]):.3f}, "
            f"strict success {np.mean([v['success_strict'] for v in res.values()]):.3f} (no fall before the tile's rim, fall there "
            f"{np.mean([v['fall_tile'] for v in res.values()]):.3f}), touchdown error {float(g_fh_sum.sum() / g_fh_n.sum().clamp(min=1)):.3f} m"
        )
        if args.gait_stats:
            x, y = landings.summary(gi), sway.summary(gi)
            say(
                f"gait: {x['landings']:.0f} landings, peak force median {x['force_p50']:.2f}, 95th percentile "
                f"{x['force_p95']:.2f} robot weights; joint acceleration RMS {x['qdd_rms']:.0f} rad/s^2"
            )
            say(
                f"sway: torso on the pelvis roll std {y['torso_roll_std']:.2f}, pitch std {y['torso_pitch_std']:.2f} deg; torso "
                f"roll and pitch rate RMS {y['torso_rate_rms']:.3f} rad/s; waist {y['waist_dev']:.2f}, arms {y['arm_dev']:.2f} "
                "deg from the default pose (mean per joint)"
            )
        if args.out:
            base = f"{args.out}{'_quick' if args.quick else '' if grp == 'none' else '_dr' + grp}_s{seed}"
            os.makedirs(os.path.dirname(os.path.abspath(base)), exist_ok=True)
            result = {"ckpt": args.ckpt, "vx": args.vx, "term_pit_mask": args.term_pit_mask, "cells": res}
            if args.gait_stats:
                result["gait"] = {**x, **y}
            with open(base + ".json", "w") as f_:
                json.dump(result, f_, indent=1)
            with open(base + ".log", "w") as f_:
                f_.write(
                    "\n".join(
                        [
                            f"terrain seed {seed}, randomization {grp} ({NC} robots; {N} in the batch, {t + 1} of {T} steps)",
                            *lines,
                        ]
                    )
                    + "\n"
                )
            print(f"results {base}.json", flush=True)


def deploy_report(dump, perc_gap, parity_gap, patch_gap):
    """The deploy dump and the gaps between the deployed runtimes and training's networks."""
    if args.dump_deploy:
        out = {}
        for part, cases in dump.items():
            for k in cases[0] if cases else {}:
                out[f"{part}_{k}"] = np.stack([c[k] for c in cases])
        np.savez_compressed(args.dump_deploy, **out)
        print(f"deploy dump: {len(dump['pol'])} policy steps, {len(dump['perc'])} scans -> {args.dump_deploy}")
    if args.perc_parity:
        g = torch.stack(perc_gap).max(0).values
        print(
            f"encoder runtime vs training over {len(perc_gap)} scan batches: largest |height gap| {float(g[0]):.2e} m, "
            f"|affordance gap| {float(g[1]):.2e}" + (f", |sigma gap| {float(g[2]):.2e} m" if len(g) > 2 else "")
        )
    if args.parity and patch_gap:
        g = torch.stack(patch_gap)
        print(
            f"touchdown patches, runtime vs training over {len(g)} steps: largest |gap| {float(g[:, 0].max()):.2e}, mean "
            f"{float(g[:, 1].sum() / g[:, 2].sum().clamp(min=1)):.2e}; robot-steps with a candidate picked elsewhere "
            f"{int(g[:, 3].sum())} of {int(g[:, 2].sum())}: ties in training's own float noise {int(g[:, 4].sum())}, the "
            f"robot's frames {int(g[:, 5].sum())} (largest |gap| in the runtime's two frames {float(g[:, 6].max()):.2e})"
        )
    if args.parity:
        pg = torch.stack(parity_gap)
        g = pg.max(0).values
        print(
            f"policy runtime vs training: largest |action gap| {float(g[0]):.2e}, lookups {float(g[1]):.2e} m (over {len(pg)} "
            f"steps; per-step largest action gap: mean {float(pg[:, 0].mean()):.2e}, steps over 1e-3: "
            f"{int((pg[:, 0] > 1e-3).sum())}, over 1e-2: {int((pg[:, 0] > 1e-2).sum())})"
        )


set_terrain_cache(args.terrain_cache)
with launch_simulation(sim_cfg, args), torch.no_grad():
    cum = np.cumsum(np.array(list(proportions.values())) / sum(proportions.values()))
    col_of = [int(np.min(np.where(c / T_COLS + 0.001 < cum)[0])) for c in range(T_COLS)]  # Isaac Lab's column layout
    present = [k for i, k in enumerate(proportions) if i in col_of]
    only = (
        [(c.split("/L")[0], min(int(c.split("/L")[1]), T_ROWS - 1)) for c in args.only_cells.split(",")]
        if args.only_cells
        else None
    )
    assert only is None or all(k in present for k, _ in only), f"--only_cells: kinds not in this terrain set: {only}"
    for i, seed in enumerate(SEEDS):
        if i:  # the next terrain: a new simulation in this process
            SimulationContext.clear_instance()
            torch.cuda.empty_cache()
        t0 = time.time()
        evaluate(seed, present, only)
        print(f"terrain seed {seed}: {time.time() - t0:.0f} s", flush=True)
