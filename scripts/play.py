"""Watch a trained policy walk every terrain kind, in the browser (viser).

The viewer first records a take: one G1 per terrain kind walks for --seconds in the Newton simulator with the SOLE
encoder in the loop as in the benchmark (simulated LiDAR and depth, 20 to 80 ms of map latency, no position estimate).
From every 0.1 s of the take it then rolls the dynamics model over the training horizon (0.64 s), the policy acting on
the map it had at that instant as in training's imagination. The take replays at any speed and shows:

  * the G1 on the chosen kind's tile, its footprints (left foot amber, right foot indigo) and foot contacts
  * the policy's eight lookups on the encoder's map (discs: the four placed at each foot's next two touchdowns, dots:
    the four free ones), coloured by the affordance the map predicts there from red (low) to teal (high), and the map
    itself. A policy without the touchdown patch (heights-only) never reads the affordance: its map shows heights
  * the dynamics model's predicted poses from the current instant (ghosts, cyan soon to violet at 0.64 s), its
    predicted pelvis and foot paths, and the path the robot then took
  * commanded and actual velocity, the latest LiDAR (gold) and depth (blue) returns, and plots of speed tracking, foot
    contacts and the dynamics model's error over its horizon
  * a terrain picker, a time slider, and new takes at another level, speed or command

    python scripts/play.py data/models/policy_sole.pt                 # then open http://localhost:8080
    python scripts/play.py data/models/policy_sole.pt --kinds stones,beams --level 8
    python scripts/play.py data/models/policy_sole.pt --record_only runs/take.npz   # save the take and exit

On a remote GPU machine, forward the port first: ssh -L 8080:localhost:8080 <machine>.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("ckpt", help="a policy checkpoint (data/models/policy_*.pt or scripts/train_policy.py's)")
parser.add_argument("--encoder", default="", help="the encoder the policy reads (default: the checkpoint's)")
parser.add_argument(
    "--terrain_set",
    choices=("all", "complex"),
    default="all",
    help="all: the benchmark's 34 kinds, complex: the 21 training kinds",
)
parser.add_argument("--kinds", default="", help="comma-separated terrain kinds instead of the whole set")
parser.add_argument("--level", type=int, default=5, help="terrain level of the first take, 0 (easiest) to 9")
parser.add_argument("--terrain_seed", type=int, default=1, help="terrain seed (the benchmark's: 1 and 2)")
parser.add_argument("--seconds", type=float, default=16.0, help="length of a take [s]")
parser.add_argument("--vx", type=float, default=0.6, help="forward command of the first take [m/s]")
parser.add_argument("--port", type=int, default=8080)
parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to serve other machines on the network")
parser.add_argument("--record_only", default="", metavar="TAKE_NPZ", help="record the first take, save it here, exit")
add_launcher_args(parser)
args = parser.parse_args()

import numpy as np
import torch
import trimesh
import viser
from viser import uplot

import sole.policy.inputs as inputs
import sole.viz.studio_look as L
from sole.affordance.label_model import NOMINAL_PELVIS
from sole.encoder.online import CROP_X, CROP_Y, OnlinePerception, PerceivedMap
from sole.paths import DATA_DIR
from sole.policy.mdp import (
    CONTROL_DT,
    INV_DIM,
    PROPRIO_DIM,
    S2R_WM_EXTRA,
    WM_TERRAIN_DIM,
    XI_DIM,
    LocoMDP,
    LocoRewardCfg,
    head_grid,
    heading,
    normalize_xi,
    normalize_xi2,
)
from sole.policy.networks import Policy, QueryHead, WorldModel
from sole.policy.sim import LocoSim, make_sim
from sole.robot.kinematics import G1Kinematics
from sole.terrain.terrain import TERRAIN_SETS, set_interp, set_terrain_cache
from sole.utils.rotations import mat_to_quat, quat_to_mat
from sole.viz.take import crop_cells, map_points, prediction_error, touchdowns
from sole.viz.take import heading as quat_heading

CROP = (*CROP_X, *CROP_Y)  # the encoder map's extent in the heading frame of its scan pose
PREDICT_EVERY = 5  # control steps between the dynamics model's predictions (0.1 s)
MAP_LATENCY = (1, 4)  # [control steps] as in the benchmark (scripts/evaluate.py)
LIDAR_EVERY = 7  # LiDAR returns kept for display: every 7th ray (~2,900 of 20,000 per scan)
CHUNK = 2048  # predictions rolled out at once
N_TD = 4  # the first lookups regress each foot's next two touchdowns, the others are free
SCRIPTS = ("steady", "weave", "stop and go")
GHOSTS, FOOTPRINTS = 8, 24

dev = args.device or "cuda:0"
ck = torch.load(args.ckpt, map_location=dev)
targs = ck["args"]
assert targs["variant"] == "query_ab" and targs.get("no_reg") and targs.get("q_coverage"), (
    "a policy trained by scripts/train_policy.py (lookups on the encoder map, no position estimate)"
)
set_interp(targs.get("terrain_interp", "bilinear"))
K, Hh, HZ = targs.get("k_queries", 8), targs["hist"], int(targs["horizon"])
SIGMA, PATCH = bool(targs.get("q_sigma")), bool(targs.get("q_patch"))
PERIOD = targs.get("perception_period", 5)
GRAD_SIGMAS = [float(w) for w in targs["q_grad_blur"].split(",")]
pi = Policy(
    PROPRIO_DIM,
    inputs.goal_dim(K, sigma=SIGMA, patch=PATCH),
    hist=Hh,
    dec_hidden=[int(x) for x in targs["dec_hidden"].split(",")],
).to(dev)
pi.load_state_dict(ck["pi"])
qhead = QueryHead(
    PROPRIO_DIM, Hh, K, map_dim=head_grid(targs).shape[0], x_range=(-targs.get("q_back", 0.4), 1.2), extra=1
).to(dev)
qhead.load_state_dict(ck["qhead"])
wm = WorldModel(INV_DIM + 29 + XI_DIM + S2R_WM_EXTRA + WM_TERRAIN_DIM).to(dev)
wm.load_state_dict(ck["wm"])
for net in (pi, qhead, wm):
    net.eval()
kin = G1Kinematics(dev)


def model_file(stored: str, released: str) -> str:
    """A model file a checkpoint names: ``stored`` if it exists (as given or under the repository), else the released
    data/models/``released``."""
    for p in (stored, os.path.join(REPO, stored)) if stored else ():
        if os.path.exists(p):
            return p
    return os.path.join(DATA_DIR, "models", released)


# the policy reads the affordance only through the touchdown patch: the heights-only policy reads its own encoder
ENCODER = args.encoder or model_file(
    targs.get("perception_model", ""), "encoder_sole.pt" if PATCH else "encoder_heights_only.pt"
)
LABEL_MODEL = model_file(targs.get("stability", ""), "label_model.pt")  # the terrain's crossability check
ALL_KINDS = list(TERRAIN_SETS["all"])
kinds = [k for k in args.kinds.split(",") if k] or list(TERRAIN_SETS[args.terrain_set])
assert all(k in ALL_KINDS for k in kinds), f"--kinds: terrain kinds are {ALL_KINDS}"
N = len(kinds)
ROWS = targs.get("terrain_rows", 10)
assert 0 <= args.level < ROWS, f"--level: 0 to {ROWS - 1}"
print(f"{args.ckpt}: encoder {ENCODER}, {N} terrain kinds", flush=True)


def make_mdp(hm, default_q, kp, kd, alpha, effort):
    # the benchmark's falls (climbs, drops and posts of the held-out kinds are not falls); no rewards are shown
    mdp = LocoMDP(kin, hm, default_q, kp, kd, alpha, effort, LocoRewardCfg(term_pit_mask=True))
    mdp.head_grid = head_grid(targs).to(mdp.map_grid.device)
    return mdp


def command_at(script: str, t: float, vx: float, vy: float):
    """(vx, vy, yaw rate) of a command script at time t [s]."""
    if script == "weave":
        return vx, vy, 0.6 * math.sin(2 * math.pi * t / 6.0)
    if script == "stop and go":
        return (vx if (t % 6.0) < 4.0 else 0.0), vy, 0.0
    return vx, vy, 0.0


def qpos_of(S) -> torch.Tensor:
    """MuJoCo qpos (B, 36) of states ``S``: pelvis position, orientation (wxyz) and the 29 joints."""
    return torch.cat((S[0], mat_to_quat(S[1]), S[4]), -1)


def seen_map(perc: OnlinePerception) -> PerceivedMap:
    """The map each robot reads, at its scan pose: lookups there land where the policy's lookups read it (the policy
    places the map where the robot is now, not knowing how far it walked since the scan)."""
    pose = perc.pose
    return PerceivedMap(perc.mu, perc.S, pose[:, :2], pose[:, 2], pose[:, 3], perc.sig)


def map_cells(pose: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
    """World xy (B, n, 2) of map cells ``cells`` (n, 2; heading frame) for scan poses ``pose`` (B, 4)."""
    c, s = pose[:, 2:3].cos(), pose[:, 2:3].sin()
    gx, gy = cells[:, 0], cells[:, 1]
    return torch.stack((pose[:, :1] + c * gx - s * gy, pose[:, 1:2] + s * gx + c * gy), -1)


# ---------------------------------------------------------------------------------------------------- recording
@torch.no_grad()
def record(env: LocoSim, perc: OnlinePerception, level: int, script: str, vx: float, vy: float, progress=None):
    """A take of every robot walking args.seconds on terrain ``level`` under a command ``script``, and the dynamics
    model's predictions from every PREDICT_EVERY steps of it: a dict of arrays (sole.viz.take)."""
    mdp, terr = env.mdp, env.terrain
    ids = torch.arange(N, device=dev)
    terr.terrain_levels[:] = level
    terr.terrain_types[:] = KIND_COL
    terr.env_origins[:] = terr.terrain_origins[terr.terrain_levels, terr.terrain_types]
    env.reset(ids)
    if hasattr(env.sim, "forward"):
        env.sim.forward()
    env.scene.update(0.0)
    env.cmd[:, 2] = heading(env.state()[1])  # on along the heading the robot spawned with
    T = int(round(args.seconds / CONTROL_DT))
    cells = None
    o_hist = torch.zeros(N, Hh, PROPRIO_DIM, device=dev)
    rec = {k: [] for k in ("qpos", "fcen", "con", "vel", "cmd", "fell", "look", "look_a", "map_idx")}
    maps = {k: [] for k in ("z", "a", "pose", "robot", "t")}
    scans = {k: [] for k in ("t", "robot", "xy", "lidar", "depth")}
    starts = []
    fell = torch.zeros(N, dtype=torch.bool, device=dev)
    off = torch.zeros(N, dtype=torch.bool, device=dev)  # walked off the terrain (into the void past its edge)
    map_idx, n_maps, age_prev = torch.zeros(N, dtype=torch.long, device=dev), 0, None
    for t in range(T):
        S = env.state()
        cvx, cvy, cwz = command_at(script, t * CONTROL_DT, vx, vy)
        env.cmd[:, 0], env.cmd[:, 1] = cvx, cvy
        if script == "weave":  # the yaw rate through the target heading
            env.cmd[:, 2] = heading(S[1]) + cwz / mdp.cfg.heading_gain
        o = mdp.proprio(S, env.a_prev, env.xi)
        o_hist = o.unsqueeze(1).expand_as(o_hist).clone() if t == 0 else torch.cat((o_hist[:, 1:], o.unsqueeze(1)), 1)
        # the encoder scans on its schedule and the policy reads its newest published map, as in the benchmark
        tp = env.robot.data.body_link_pose_w.torch[:, env.torso_id]
        R_torso = quat_to_mat(torch.cat((tp[:, 6:7], tp[:, 3:6]), -1))
        perc.keep = []
        perc.step(env.hm, S[0], R_torso, heading(S[1]), torch.full((N,), t == 0, device=dev))
        for due, parts in perc.keep:
            keep_scan(scans, t, due, parts, S[0][due])
        perc.keep = None
        age = perc.age()
        goal, qloc = inputs.policy_goal(
            mdp, S, env.cmd, o_hist, qhead, perc.current(), age, grad_sigmas=GRAD_SIGMAS, patch=PATCH
        )
        seen = seen_map(perc)
        # a map not seen before (a new scan published): its world heights and the affordance for a sole along its
        # scan heading at its cells
        new = torch.ones(N, dtype=torch.bool, device=dev) if age_prev is None else age != age_prev + 1
        age_prev = age.clone()
        new_ids = new.nonzero()[:, 0]
        if len(new_ids):
            sub = seen.index(new_ids)
            if cells is None:
                cells = torch.tensor(crop_cells(sub.mu.shape[1:], CROP), dtype=torch.float32, device=dev).view(-1, 2)
            xy = map_cells(perc.pose[new_ids], cells)
            maps["z"].append(sub(xy).view(sub.mu.shape).half().cpu())
            if PATCH:
                a = sub.safety(xy, sub.psi[:, None].expand(xy.shape[:-1]))
                maps["a"].append((a.view(sub.mu.shape) * 255).round().byte().cpu())
            maps["pose"].append(perc.pose[new_ids].cpu())
            maps["robot"].append(new_ids.cpu())
            maps["t"].append(torch.full((len(new_ids),), t))
            map_idx[new_ids] = n_maps + torch.arange(len(new_ids), device=dev)
            n_maps += len(new_ids)
        psi = heading(S[1])
        look = inputs.query_world((perc.pose[:, :2], S[1]), qloc)  # (N, K, 2)
        rec["look"].append(torch.cat((look, seen(look).unsqueeze(-1)), -1))
        if PATCH:  # the affordance the map predicts at each lookup for a sole along the heading
            rec["look_a"].append(seen.safety(look, psi[:, None].expand(N, K)))
        rec["map_idx"].append(map_idx.clone())
        if t % PREDICT_EVERY == 0:
            starts.append(
                {
                    "t": t,
                    "S": tuple(x.clone() for x in S),
                    "o_hist": o_hist.clone(),
                    "a_prev": env.a_prev.clone(),
                    "a_prev2": env.a_prev2.clone(),
                    "cmd": env.cmd.clone(),
                    "maps": (perc.mu.clone(), perc.S.clone(), None if perc.sig is None else perc.sig.clone()),
                    "pose": perc.pose.clone(),
                    "age": age.clone(),
                    "lat": perc.lat.clone(),
                }
            )
        g = mdp.geometry(S)
        rec["qpos"].append(qpos_of(S))
        rec["fcen"].append(g["fcen"])
        rec["con"].append(mdp.foot_contact(g, soft=True))
        rec["vel"].append(
            torch.stack((S[2][:, 0], S[2][:, 1], psi.cos() * S[2][:, 0] + psi.sin() * S[2][:, 1], S[3][:, 2]), -1)
        )
        rec["cmd"].append(torch.cat((env.cmd[:, :2], mdp.yaw_rate_cmd(S, env.cmd).unsqueeze(-1)), -1))
        rec["fell"].append(fell.clone())
        out = env.step(pi(o_hist, goal))
        off |= out["oob"]
        fell |= out["term"] & ~off
        if progress is not None and t % 25 == 0:
            progress(0.7 * t / T)
    take = {k: torch.stack(v).cpu().numpy() for k, v in rec.items() if v}  # (T, N, ...)
    take |= {"map_" + k: torch.cat(v).numpy() for k, v in maps.items() if v}
    take |= {"scan_" + k: torch.cat(v).numpy() for k, v in scans.items()}
    take |= predict(env, starts, None if progress is None else lambda x: progress(0.7 + 0.3 * x))
    take |= {
        "kinds": np.array(kinds),
        "level": np.int64(level),
        "script": np.array(script),
        "command": np.array([vx, vy]),
        "origins": terr.env_origins.cpu().numpy(),
        "hm_meta": np.array((env.hm.x0, env.hm.y0, env.hm.dx, env.hm.dy)),
        "crop": np.array(CROP),
        "reads_affordance": np.bool_(PATCH),
    }
    if progress is not None:
        progress(1.0)
    return take


def keep_scan(scans: dict, t: int, due: torch.Tensor, parts: list, p: torch.Tensor):
    """The returns of this step's scans by the robots ``due`` at pelvis positions ``p`` (n, 3), for display: every
    LIDAR_EVERY-th LiDAR ray and every depth pixel, relative to the pelvis xy, NaN where a ray returned nothing."""
    by = {sid: (q, m) for q, m, sid in parts}  # sensor id: 0 LiDAR, 1 depth
    n = len(due)
    o = torch.cat((p[:, :2], torch.zeros_like(p[:, :1])), -1)[:, None]
    for sid, key, every in ((0, "lidar", LIDAR_EVERY), (1, "depth", 1)):
        q, m = by.get(sid, (p.new_zeros(n, 0, 3), torch.zeros(n, 0, dtype=torch.bool, device=p.device)))
        q, m = q[:, ::every], m[:, ::every]
        scans[key].append(torch.where(m[..., None], q - o, float("nan")).half().cpu())
    scans["t"].append(torch.full((n,), t))
    scans["robot"].append(due.cpu())
    scans["xy"].append(p[:, :2].cpu())


@torch.no_grad()
def predict(env: LocoSim, starts: list, progress=None) -> dict:
    """The dynamics model's predictions from every start of the take, HZ steps each, with the policy acting as in
    training's imagination (scripts/train_policy.py): on the map the robot had at the start, read from where the robot
    believes it is, which moves to the predicted position at each scan the robot would make on the way."""
    mdp, nd = env.mdp, len(starts)
    cat = lambda xs: torch.cat(xs, 0)  # noqa: E731
    S0 = tuple(cat([s["S"][i] for s in starts]) for i in range(6))
    st = {k: cat([s[k] for s in starts]) for k in ("o_hist", "a_prev", "a_prev2", "cmd", "pose", "age", "lat")}
    mu, A4 = cat([s["maps"][0] for s in starts]), cat([s["maps"][1] for s in starts])
    sig = None if starts[0]["maps"][2] is None else cat([s["maps"][2] for s in starts])
    xi, xi2 = env.xi.repeat(nd, 1), env.xi2.repeat(nd, 1)
    B = nd * N
    out = {"pel": [], "feet": [], "qpos": [], "alive": []}
    for c0 in range(0, B, CHUNK):
        c = slice(c0, min(c0 + CHUNK, B))
        res = imagine(
            mdp,
            tuple(x[c] for x in S0),
            *(st[k][c] for k in ("o_hist", "a_prev", "a_prev2", "cmd")),
            xi[c],
            xi2[c],
            PerceivedMap(
                mu[c], A4[c], st["pose"][c, :2], st["pose"][c, 2], st["pose"][c, 3], None if sig is None else sig[c]
            ),
            st["age"][c],
            st["lat"][c],
        )
        for k, v in zip(out, res):
            out[k].append(v.cpu())
        if progress is not None:
            progress(c.stop / B)
    sh = (nd, N)
    return {
        "d_t": np.array([s["t"] for s in starts]),
        "d_pel": cat(out["pel"]).view(*sh, HZ + 1, 3).numpy(),
        "d_feet": cat(out["feet"]).view(*sh, HZ + 1, 2, 3).numpy(),
        "d_qpos": cat(out["qpos"]).view(*sh, HZ + 1, 36).numpy(),
        "d_alive": cat(out["alive"]).view(sh).numpy(),
    }


def imagine(mdp: LocoMDP, S, o_h, a_prev, a_prev2, cmd, xi, xi2, pm: PerceivedMap, age, lat):
    """HZ steps of the dynamics model from states ``S`` with the policy acting on the maps ``pm`` (at their scan
    poses), ``age`` steps old, the next scan ``lat`` steps late. Returns the pelvis positions (B, HZ + 1, 3), foot
    centres (B, HZ + 1, 2, 3), qpos (B, HZ + 1, 36) and the chance (B,) that no fall was predicted."""
    B = len(age)
    xi_n, xi2_n = normalize_xi(xi), normalize_xi2(xi2)
    push = torch.zeros(B, 3, device=dev)
    blur = pm.blurred(0.05).mu
    b = torch.cat((pm.xy, (pm.zr + NOMINAL_PELVIS)[:, None]), -1)  # the believed position: the scan's
    p0, v0, hist_p, rows = S[0], S[2], [S[0]], torch.arange(B, device=dev)
    g = mdp.geometry(S)
    alive = torch.ones(B, device=dev)
    pel, feet, qpos = [S[0]], [g["fcen"]], [qpos_of(S)]
    for t in range(HZ):
        d = S[0] - b  # the map moves with the robot from where it believes it is
        at = lambda m, d=d: PerceivedMap(m, pm.S, pm.xy + d[:, :2], pm.psi, pm.zr + d[:, 2], pm.sig)  # noqa: E731
        goal, _ = inputs.policy_goal(mdp, S, cmd, o_h, qhead, at(pm.mu), age, pmap_blurs=[at(blur)], patch=PATCH)
        a = pi(o_h, goal)
        ex = inputs.s2r_extra(S, a_prev, a_prev2, xi2_n, push)
        S1 = wm.step(S, inputs.wm_inputs(mdp, S, g, a, xi_n, ex))
        g1 = mdp.geometry(S1)
        alive = alive * (1 - mdp.soft_termination(S1, g1))
        o_h = torch.cat((o_h[:, 1:], mdp.proprio(S1, a, xi).unsqueeze(1)), 1)
        S, g, a_prev2, a_prev = S1, g1, a_prev, a
        pel.append(S[0]), feet.append(g["fcen"]), qpos.append(qpos_of(S))
        # a new scan arrives every PERIOD steps, its latency late: the robot then believes itself where it scanned
        hist_p.append(S[0])
        age = age + 1
        ref = age >= lat + PERIOD
        age = torch.where(ref, age - PERIOD, age)
        j = (t + 1) - age  # the scan's step from the start; before the start: back along the start's velocity
        b_new = torch.where(
            (j >= 0)[:, None], torch.stack(hist_p)[j.clamp(min=0), rows], p0 + v0 * (j.float() * CONTROL_DT)[:, None]
        )
        b = torch.where(ref[:, None], b_new, b)
    return torch.stack(pel, 1), torch.stack(feet, 1), torch.stack(qpos, 1), alive


# ---------------------------------------------------------------------------------------------------- viewer
def serve(env: LocoSim, perc: OnlinePerception, take: dict):
    """The viser viewer of ``take``; records new takes from the GUI. Never returns."""
    hm_np = env.hm.h.cpu().numpy()
    server = viser.ViserServer(host=args.host, port=args.port, verbose=False)
    L.setup_scene(server)
    robot = L.RobotModel()
    hero_v = L.RobotView(server, robot, "/robot/body")
    ghosts = L.GhostView(server, robot, "/prediction/ghosts", GHOSTS)
    far = lambda n: np.full((n, 3), -100.0)  # noqa: E731

    def batch(name, mesh, n, color, opacities=None):
        return server.scene.add_batched_meshes_simple(
            name,
            mesh.vertices,
            mesh.faces,
            batched_wxyzs=np.tile([1.0, 0, 0, 0], (n, 1)),
            batched_positions=far(n),
            batched_colors=np.tile(np.asarray(color, dtype=np.uint8), (n, 1)),
            batched_opacities=opacities,
            cast_shadow=False,
            lod="off",
        )

    disc = trimesh.creation.cylinder(radius=0.07, height=0.006, sections=48)
    footprints_h = batch("/feet/footprints", disc, FOOTPRINTS, L.LEFT, np.zeros(FOOTPRINTS))
    ring = trimesh.creation.annulus(r_min=0.075, r_max=0.095, height=0.004, sections=48)
    contacts_h = batch("/feet/contacts", ring, 2, L.LEFT, np.full(2, 0.9))
    contacts_h.batched_colors = np.array([L.LEFT, L.RIGHT], dtype=np.uint8)
    td_disc = trimesh.creation.cylinder(radius=0.045, height=0.012, sections=32)
    look_td_h = batch("/encoder/lookups/touchdown", td_disc, N_TD, L.LOOKUP)
    ball = trimesh.creation.icosphere(subdivisions=2, radius=0.028)
    look_free_h = batch("/encoder/lookups/free", ball, K - N_TD, L.LOOKUP)
    one = (np.zeros((1, 3)), np.zeros((1, 3), dtype=np.uint8))
    map_h = server.scene.add_point_cloud(
        "/encoder/map", *one, point_size=0.036, point_shape="square", precision="float32", visible=False
    )
    scan_h = [
        server.scene.add_point_cloud(
            f"/encoder/{name}", *one, point_size=0.014, point_shape="circle", precision="float32", visible=False
        )
        for name in ("lidar", "depth")
    ]
    arrows_h = server.scene.add_arrows(
        "/robot/velocity",
        np.zeros((2, 2, 3)),
        np.array([L.CMD, L.GRAPHITE], dtype=np.uint8),
        shaft_radius=0.012,
        head_radius=0.035,
        head_length=0.08,
    )
    empty = (np.zeros((1, 2, 3)), np.zeros((1, 2, 3), dtype=np.uint8))
    pred_line = server.scene.add_line_segments("/prediction/pelvis", *empty, line_width=4)
    pred_feet = server.scene.add_line_segments("/prediction/feet", *empty, line_width=2)
    real_line = server.scene.add_line_segments("/prediction/actual", *empty, line_width=3)
    trail_line = server.scene.add_line_segments("/robot/trail", *empty, line_width=2)
    hero_label = server.scene.add_label("/robot/label", "", font_screen_scale=0.75, anchor="bottom-center")

    # ------------------------------------------------------------------------------------------------ GUI
    server.gui.add_markdown(
        f"### SOLE policy viewer\n**{os.path.basename(args.ckpt)}** · iteration {ck.get('iteration', '?')}"
        + ("" if PATCH else " · heights only")
    )
    no_time = {"x": {"time": False}}
    tabs = server.gui.add_tab_group()
    with tabs.add_tab("Replay"):
        play_btn = server.gui.add_button_group("Playback", ("Pause", "Play"))
        speed = server.gui.add_slider("Speed", 0.1, 2.0, 0.05, 1.0)
        time_sl = server.gui.add_slider("Time [s]", 0.0, args.seconds - CONTROL_DT, CONTROL_DT, 0.0)
        hero_dd = server.gui.add_dropdown(
            "Terrain", tuple(kinds), initial_value="stones" if "stones" in kinds else kinds[0]
        )
        follow = server.gui.add_checkbox("Follow camera", True)
        take_md = server.gui.add_markdown("")
    with tabs.add_tab("New take"):
        level_sl = server.gui.add_slider("Level", 0, ROWS - 1, 1, args.level)
        script_dd = server.gui.add_dropdown("Command", SCRIPTS, initial_value="steady")
        vx_sl = server.gui.add_slider("Forward speed [m/s]", -0.5, 1.2, 0.05, args.vx)
        vy_sl = server.gui.add_slider("Side speed [m/s]", -0.4, 0.4, 0.05, 0.0)
        rec_btn = server.gui.add_button("Record take", color="orange")
        rec_bar = server.gui.add_progress_bar(0.0, visible=False, animated=True)
    with tabs.add_tab("Layers"):
        show_look = server.gui.add_checkbox("Lookups", True)
        show_map = server.gui.add_checkbox("Encoder map", True)
        show_scan = server.gui.add_checkbox("LiDAR and depth returns", False)
        n_ghosts = server.gui.add_slider("Predicted poses", 0, GHOSTS, 1, 5)
        show_pred = server.gui.add_checkbox("Predicted paths", True)
        show_real = server.gui.add_checkbox("Path taken", True)
        show_fp = server.gui.add_checkbox("Footprints", True)
        show_con = server.gui.add_checkbox("Foot contacts", True)
        show_vel = server.gui.add_checkbox("Command and velocity", True)
        show_trail = server.gui.add_checkbox("Pelvis trail", True)
        pred_md = server.gui.add_markdown("")
        bar = "<span style='display:inline-block;width:90px;height:9px;vertical-align:middle;background:{}'></span>"
        scale = (
            f"lookups and map: affordance 0 {bar.format(L.gradient_css(L.AFFORDANCE))} 1"
            if PATCH
            else f"map: height -0.5 m {bar.format(L.gradient_css(L.HEIGHT))} 0.5 m"
        )
        dot = "<span style='color:{}'>{}</span>"
        server.gui.add_html(
            "<div style='font-size:12px;line-height:1.7'>"
            f"{dot.format(L.hexrgb(L.LEFT), '&#9679;')} left foot &nbsp; "
            f"{dot.format(L.hexrgb(L.RIGHT), '&#9679;')} right foot &nbsp; "
            f"{dot.format(L.hexrgb(L.CMD), '&#10140;')} command &nbsp; "
            f"{dot.format(L.hexrgb(L.GRAPHITE), '&#10140;')} velocity<br>"
            f"{dot.format(L.hexrgb(L.HORIZON_NEAR), '&#9632;')}&#8594;{dot.format(L.hexrgb(L.HORIZON_FAR), '&#9632;')} "
            f"predicted, now to {HZ * CONTROL_DT:.2f} s &nbsp; "
            f"{dot.format(L.hexrgb(L.LIDAR), '&#9679;')} LiDAR {dot.format(L.hexrgb(L.DEPTH), '&#9679;')} depth<br>"
            f"{scale}<br>discs: lookups at each foot's next two touchdowns, dots: free lookups</div>"
        )
    with tabs.add_tab("Plots"):
        speed_plot = server.gui.add_uplot(
            data=(np.arange(2.0),) + (np.zeros(2),) * 4,
            series=(
                uplot.Series(label="t [s]"),
                uplot.Series(label="vx cmd", stroke=L.hexrgb(L.CMD), width=2),
                uplot.Series(label="vx", stroke=L.hexrgb(L.GRAPHITE), width=1.5),
                uplot.Series(label="wz cmd", stroke=L.hexrgb(L.RIGHT), width=2),
                uplot.Series(label="wz", stroke=L.hexrgb(L.tint(L.RIGHT, 0.5)), width=1.2),
            ),
            scales=no_time,
            title="speed tracking [m/s, rad/s]",
            aspect=1.6,
        )
        contact_plot = server.gui.add_uplot(
            data=(np.arange(2.0), np.zeros(2), np.zeros(2)),
            series=(
                uplot.Series(label="t [s]"),
                uplot.Series(label="left", stroke=L.hexrgb(L.LEFT), width=2),
                uplot.Series(label="right", stroke=L.hexrgb(L.RIGHT), width=2),
            ),
            scales=no_time,
            title="foot contacts",
            aspect=2.4,
        )
        err_plot = server.gui.add_uplot(
            data=(np.arange(2.0), np.zeros(2), np.zeros(2)),
            series=(
                uplot.Series(label="horizon [s]"),
                uplot.Series(label="median [cm]", stroke=L.hexrgb(L.HORIZON_FAR), width=2),
                uplot.Series(label="p90 [cm]", stroke=L.hexrgb(L.tint(tuple(L.HORIZON_FAR), 0.5)), width=1.2),
            ),
            scales=no_time,
            title="predicted pelvis vs actual (whole take)",
            aspect=1.6,
        )

    # ------------------------------------------------------------------------------------------------ layers
    # each draws robot h at step k of take tk; ``cache`` (reset with the take and the terrain) keeps what was sent
    def show_prediction(tk: dict, h: int, k: int, cache: dict):
        """The dynamics model's prediction from the latest start at or before step k, and the path then taken."""
        j = int(np.searchsorted(tk["d_t"], k, side="right") - 1)
        ng = int(n_ghosts.value)
        if cache.get("ghosts") != (j, ng):
            cache["ghosts"] = (j, ng)
            sel = np.linspace(HZ / max(ng, 1), HZ, ng).round().astype(int) if ng else []
            ghosts.update([robot.poses(tk["d_qpos"][j, h, s].astype(np.float64)) for s in sel])
        if cache.get("paths") == (j, show_pred.value, show_real.value):
            return
        cache["paths"] = (j, show_pred.value, show_real.value)
        if show_pred.value:
            pred_line.points, pred_line.colors = L.segs(tk["d_pel"][j, h], L.horizon_rgb(np.linspace(0, 1, HZ + 1)))
            fl = [
                L.segs(tk["d_feet"][j, h, :, f], np.tile(L.tint(c, 0.25), (HZ + 1, 1)))
                for f, c in enumerate((L.LEFT, L.RIGHT))
            ]
            pred_feet.points, pred_feet.colors = np.concatenate([x[0] for x in fl]), np.concatenate([x[1] for x in fl])
        pred_line.visible = pred_feet.visible = show_pred.value
        t0 = int(tk["d_t"][j])
        real = tk["qpos"][t0 : t0 + HZ + 1, h, :3]
        if show_real.value and len(real) >= 2:
            real_line.points, real_line.colors = L.segs(real, np.tile(L.GRAPHITE, (len(real), 1)))
        real_line.visible = show_real.value and len(real) >= 2
        pred_md.content = (
            f"prediction from t = {t0 * CONTROL_DT:.2f} s · chance of no fall **{tk['d_alive'][j, h]:.2f}**"
        )

    def show_feet(tk: dict, h: int, k: int):
        """Footprints of the touchdowns so far (fading with age) and the feet's contacts now."""
        pos, col, opa = far(FOOTPRINTS), np.tile(L.LEFT, (FOOTPRINTS, 1)).astype(np.uint8), np.zeros(FOOTPRINTS)
        if show_fp.value:
            for n, (s, f) in enumerate(touchdowns(tk["con"][:, h], k, FOOTPRINTS)):
                pos[n] = tk["fcen"][s, h, f] + [0, 0, -0.024]
                col[n] = L.LEFT if f == 0 else L.RIGHT
                opa[n] = 0.65 * max(0.12, 1 - (k - s) / 300)
        footprints_h.batched_positions, footprints_h.batched_colors, footprints_h.batched_opacities = pos, col, opa
        contacts_h.batched_positions = tk["fcen"][k, h] + [0, 0, -0.026] if show_con.value else far(2)
        contacts_h.batched_opacities = 0.12 + 0.85 * tk["con"][k, h]

    def show_encoder(tk: dict, h: int, k: int, cache: dict):
        """The policy's lookups and the map it reads (both at the map's scan pose), and the latest scan's returns."""
        if show_look.value:
            lk = tk["look"][k, h] + [0, 0, 0.012]
            cols = L.affordance_rgb(tk["look_a"][k, h]) if PATCH else np.tile(L.LOOKUP, (K, 1)).astype(np.uint8)
            look_td_h.batched_positions, look_td_h.batched_colors = lk[:N_TD], cols[:N_TD]
            look_free_h.batched_positions, look_free_h.batched_colors = lk[N_TD:] + [0, 0, 0.02], cols[N_TD:]
        look_td_h.visible = look_free_h.visible = show_look.value
        m = int(tk["map_idx"][k, h])
        if show_map.value and cache.get("map") != m:
            cache["map"] = m
            pose = tk["map_pose"][m].astype(np.float64)
            pts = map_points(tk["map_z"][m].astype(np.float64), pose, tk["crop"])
            if PATCH:  # the affordance for a sole along the scan heading
                cols = L.affordance_rgb(tk["map_a"][m].reshape(-1) / 255.0)
            else:
                cols = L.height_rgb(pts[:, 2] - pose[3])
            map_h.points, map_h.colors = pts + [0, 0, 0.005], cols
        map_h.visible = show_map.value
        if show_scan.value:
            if "scans" not in cache:
                cache["scans"] = np.nonzero(tk["scan_robot"] == h)[0]
            idx = cache["scans"]
            js = int(np.searchsorted(tk["scan_t"][idx], k, side="right") - 1)
            if js >= 0 and cache.get("scan") != js:
                cache["scan"] = js
                s = idx[js]
                o = np.array([*tk["scan_xy"][s], 0.0])
                for handle, pts, rgb in zip(scan_h, (tk["scan_lidar"][s], tk["scan_depth"][s]), (L.LIDAR, L.DEPTH)):
                    q = pts[np.isfinite(pts).all(-1)].astype(np.float64) + o
                    if len(q):
                        handle.points, handle.colors = q, np.tile(rgb, (len(q), 1)).astype(np.uint8)
        for handle in scan_h:
            handle.visible = show_scan.value

    # ------------------------------------------------------------------------------------------------ state
    st = {"playing": True, "t": 0.0, "take": take, "hero": kinds.index(hero_dd.value), "patch": None, "cache": {}}
    lock = threading.Lock()
    cams = L.FollowCamera(server)

    @play_btn.on_click
    def _(e):
        st["playing"] = e.target.value == "Play"

    @time_sl.on_update
    def _(_):
        if abs(time_sl.value - st["t"]) > 0.05:  # a scrub by the user, not the playback's own update
            st["t"] = float(time_sl.value)

    def refresh():
        """The plots and the take's summary for the chosen terrain."""
        tk, h = st["take"], st["hero"]
        T = tk["qpos"].shape[0]
        tt = np.arange(T) * CONTROL_DT
        speed_plot.data = (tt, tk["cmd"][:, h, 0], tk["vel"][:, h, 2], tk["cmd"][:, h, 2], tk["vel"][:, h, 3])
        contact_plot.data = (tt, tk["con"][:, h, 0] + 1.2, tk["con"][:, h, 1])
        err = prediction_error(tk["qpos"][:, h, :3], tk["d_t"], tk["d_pel"][:, h])
        if err is not None:
            err_plot.data = (np.arange(1, HZ + 1) * CONTROL_DT, 100 * err[0], 100 * err[1])
        fell = tk["fell"][:, h]
        how = f"fell at {np.argmax(fell) * CONTROL_DT:.1f} s" if fell.any() else "no fall"
        walked = np.linalg.norm(tk["qpos"][-1, h, :2] - tk["qpos"][0, h, :2])
        take_md.content = (
            f"level **{int(tk['level'])}** · {tk['script']} at {tk['command'][0]:.2f} m/s · "
            f"{kinds[h].replace('_', ' ')}: {how}, {walked:.1f} m from the start"
        )

    @hero_dd.on_update
    def _(_):
        with lock:
            st["hero"], st["patch"], st["cache"] = kinds.index(hero_dd.value), None, {}
        cams.recenter = True
        refresh()

    def new_take():
        rec_btn.disabled, rec_bar.visible, rec_bar.value = True, True, 0.0
        try:

            def progress(x: float):
                rec_bar.value = float(100 * x)

            tk = record(
                env, perc, int(level_sl.value), script_dd.value, float(vx_sl.value), float(vy_sl.value), progress
            )
            with lock:
                st["take"], st["t"], st["patch"], st["cache"] = tk, 0.0, None, {}
            cams.recenter = True
            refresh()
        finally:
            rec_bar.visible, rec_btn.disabled = False, False

    rec_btn.on_click(lambda _: threading.Thread(target=new_take, daemon=True).start())
    refresh()
    print(f"viewer ready: http://{args.host}:{args.port}", flush=True)

    # ------------------------------------------------------------------------------------------------ playback
    fps, last = 30.0, time.time()
    while True:
        now = time.time()
        dt, last = now - last, now
        with lock:
            tk, h, cache = st["take"], st["hero"], st["cache"]
            T = tk["qpos"].shape[0]
            if st["playing"]:
                st["t"] = (st["t"] + dt * speed.value) % (T * CONTROL_DT)
            t, new_patch, st["patch"] = st["t"], st["patch"] is None, True
        k = min(int(t / CONTROL_DT), T - 1)
        p = tk["qpos"][k, h, :3]
        with server.atomic():
            if new_patch:  # the terrain under the robot's whole path
                path = tk["qpos"][:, h, :2]
                lo, hi = path.min(0), path.max(0)
                c = 0.5 * (lo + hi)
                half = max(6.0, 0.5 * float((hi - lo).max()) + 3.0)
                patch = L.terrain_patch(hm_np, tuple(tk["hm_meta"]), c[0], c[1], float(tk["origins"][h, 2]), half)
                server.scene.add_mesh_trimesh("/terrain", patch, cast_shadow=False, receive_shadow=True)
            hero_v.update(robot.poses(tk["qpos"][k, h].astype(np.float64)))
            hero_label.position = (p[0], p[1], p[2] + 0.7)
            hero_label.text = f"{kinds[h].replace('_', ' ')} · level {int(tk['level'])} · {tk['vel'][k, h, 2]:+.2f} m/s"
            hero_label.text += " · fell" if tk["fell"][k, h] else ""
            show_prediction(tk, h, k, cache)
            show_feet(tk, h, k)
            show_encoder(tk, h, k, cache)
            if show_trail.value and k >= 2:
                tr = tk["qpos"][max(0, k - 250) : k + 1, h, :3] - [0, 0, 0.72]
                trail_line.points, trail_line.colors = L.segs(
                    tr, np.tile(L.tint(L.GRAPHITE, 0.55, L.SKY_BOTTOM), (len(tr), 1))
                )
            trail_line.visible = show_trail.value and k >= 2
            if show_vel.value:  # the command turned into the world by the heading, and the velocity
                base = np.array([p[0], p[1], float(tk["fcen"][k, h, :, 2].min()) + 0.02])
                yaw = float(quat_heading(tk["qpos"][k, h, 3:7]))
                cv = tk["cmd"][k, h]
                c_, s_ = math.cos(yaw), math.sin(yaw)
                vc = np.array([c_ * cv[0] - s_ * cv[1], s_ * cv[0] + c_ * cv[1], 0.0])
                va = np.array([tk["vel"][k, h, 0], tk["vel"][k, h, 1], 0.0])
                up = np.array([0.0, 0.0, 0.012])
                arrows_h.points = np.stack((np.stack((base, base + vc)), np.stack((base + up, base + up + va))))
            arrows_h.visible = show_vel.value
        if st["playing"] and int(t * 10) % 3 == 0:
            time_sl.value = round(t, 2)
        cams.update(np.array([p[0], p[1], p[2] - 0.2]), follow.value)
        time.sleep(max(0.0, 1.0 / fps - (time.time() - now)))


# ---------------------------------------------------------------------------------------------------- main
sim_cfg = make_sim(dev, nconmax=max(targs.get("nconmax", 192), 384))
set_terrain_cache(os.path.join(REPO, "runs", "terrain_cache"))  # shared with scripts/evaluate.py
with launch_simulation(sim_cfg, args):
    # one tile column per kind, every level, the benchmark's crossable tiles and stairs
    env = LocoSim(
        sim_cfg,
        N,
        make_mdp,
        hscale=targs["hscale"],
        proportions={k: 1.0 for k in kinds},
        seed=args.terrain_seed,
        max_episode_steps=10**9,
        cmd_resample_steps=10**9,
        eval_mode=True,
        num_rows=ROWS,
        num_cols=N,
        terrain_kw={"crossable_prior": LABEL_MODEL, "stairs_max": 0.26},
    )
    col_kind = env._col_kind().tolist()
    KIND_COL = torch.tensor(
        [next(c for c, i in enumerate(col_kind) if env.kind_names[i] == k) for k in kinds], device=dev
    )
    perc = OnlinePerception(ENCODER, N, 10, dev, PERIOD, sigma=SIGMA, latency=MAP_LATENCY, reg="none")
    t0 = time.time()
    first = record(env, perc, args.level, "steady", args.vx, 0.0)
    print(f"take of {args.seconds:g} s on {N} kinds recorded in {time.time() - t0:.0f} s", flush=True)
    if args.record_only:
        os.makedirs(os.path.dirname(os.path.abspath(args.record_only)), exist_ok=True)
        np.savez_compressed(args.record_only, **first)
        print(f"take saved: {args.record_only}", flush=True)
    else:
        serve(env, perc, first)
