"""Train the SOLE encoder (sole/encoder/model.py) on head-sensor scans rendered along random rig paths on foot-drop
terrains (scripts/drop_feet.py files: drop sites, labels and the heightmap).

Every step renders a fresh batch on one of the ``--data`` terrains: ``--batch`` robots, a third at drop stance points,
a third next to terrain edges and a third at random standable points, each with ``--frames`` scans 0.1 s apart back
along a walk (MID-360 and D435, sole/encoder/rigs.py). The encoder runs over the scans oldest first and is supervised at
every scan: heights (smooth L1), their log-variance (Gaussian NLL, mean detached), the affordance A for a touchdown and
sole yaw drawn per robot (BCE against the label model's A* on the true terrain; 25 % at the nominal touchdown), and the
ego-motion its memory was carried by (smooth L1 in 1 cm / 0.3 deg units).

Two stages: the first from scratch with the LiDAR sweep taken at one pose, the second fine-tuned with each sweep smeared
by the robot's motion during it (the robot has no position estimate to remove it):

    .venv/bin/python scripts/train_encoder.py --name sole_s1 --stage 1
    .venv/bin/python scripts/train_encoder.py --name sole --stage 2 --init runs/encoder/sole_s1/model.pt

The heights-only encoder is the same two commands with ``--w_s 0`` (no affordance loss).

Validation renders fixed walks ending at drop stance points on the ``--val`` terrains (other seeds); at the last scan:
  auroc_drop(_td)   predicted A at each drop's foot centre vs its label, at the nominal touchdown (_td: the drop's
                    own); ``auroc_oracle(_td)``: the label model on the true terrain, the ceiling
  h_mae_*           height error [m]: near (within 1 m) / far / behind (x < -0.3 m) / blind (near cells the newest
                    scan did not hit: what memory has to supply)
  s_mae_*, unsafe_recall(_blind), false_unsafe(_blind)   A against A* at the nominal touchdown, unsafe = A < 0.5
  cal_2sigma        share of height errors within 2 predicted sigmas; sigma_blind / sigma_seen; err_sigma_corr
  motion_*, drift_* the ego-motion error per scan and summed over the window
``--eval_only MODEL`` runs the validation once on a checkpoint.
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

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from sole.affordance.label_model import (  # noqa: E402
    COND_HI,
    COND_LO,
    NOMINAL_COND,
    PATCH,
    PATCH_BLUR,
    PATCH_CLAMP,
    load_label_model,
)
from sole.encoder.grid import GRID, GRID_X0, NX, NY, sample_grid  # noqa: E402
from sole.encoder.model import (  # noqa: E402
    TD_DIM,
    SoleEncoder,
    check_encoder_layout,
    check_encoder_sensors,
    recurrent_sequence,
)
from sole.encoder.rigs import (  # noqa: E402
    PIT_DEPTH,
    encoder_rig,
    flat_rig,
    frame_points,
    frame_rig,
    grid_targets,
    sample_rigs,
    support_height,
    to_grid_coords,
)
from sole.encoder.sensors import DEPTH_RES, LIDAR_RAYS, lift_points, render_scans  # noqa: E402
from sole.terrain.terrain import HeightMap  # noqa: E402

DATA = ",".join(f"data/drops/{k}_s{1000 + i}.npz" for i in range(8) for k in ("realistic", "complex"))
STAGES = {1: {"steps": 16000, "lr": 1e-3, "sweep_motion": False}, 2: {"steps": 6000, "lr": 3e-4, "sweep_motion": True}}
GRAZE = 0.5  # grazing-angle dropout scale of both sensors: half of the tangent rays lost
TD_NOMINAL = 0.25  # share of robots queried at the nominal touchdown
# the recipe's fixed settings, recorded in every checkpoint's args (OnlinePerception and the deployment read them)
RECIPE = {
    "trunk": "rnn",
    "encoder": "voxel",
    "width": 32,
    "unet_levels": 3,
    "voxel_dz": 0.05,
    "voxel_split": False,
    "motion": True,
    "yaw_cond": True,
    "imu": True,
    "depth": True,
    "depth_art": True,
    "depth_res": list(DEPTH_RES),
    "pattern": "mid360",
    "lidar_rays": LIDAR_RAYS,
    "graze": GRAZE,
    "broad": True,
    "mount_err": True,
    "deskew": True,
    "odo_jumps": False,
    "gait": False,
    "latency": [0.0, 0.0],
    "centers": "broad",
    "positive": "stable",
    "sensor_cal": "",
    "terrain_interp": "bilinear",
    "td_nominal": TD_NOMINAL,
    "grid_x0": GRID_X0,
}

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True)
parser.add_argument(
    "--stage", type=int, default=1, choices=sorted(STAGES), help="1: from scratch; 2: sweep motion, needs --init"
)
parser.add_argument("--data", default=DATA, help="comma list of training terrains")
parser.add_argument("--val", default="data/drops/complex_s2000.npz,data/drops/realistic_s2000.npz")
parser.add_argument(
    "--label_model", dest="stab", default="data/models/label_model.pt", help="the affordance label model"
)
parser.add_argument("--frames", type=int, default=20, help="scans per robot, 0.1 s apart")
parser.add_argument("--steps", type=int, default=None, help="default: the stage's (16000, 6000)")
parser.add_argument("--lr", type=float, default=None, help="default: the stage's (1e-3, 3e-4)")
parser.add_argument("--batch", type=int, default=32)
parser.add_argument("--w_s", type=float, default=1.0, help="affordance BCE weight (0: the heights-only encoder)")
parser.add_argument("--w_var", type=float, default=0.1, help="Gaussian NLL of the height log-variance (mean detached)")
parser.add_argument("--w_motion", type=float, default=0.1, help="smooth L1 of the ego-motion in 1 cm / 0.3 deg units")
parser.add_argument("--val_n", type=int, default=2048)
parser.add_argument("--val_every", type=int, default=2000)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out_dir", default="runs/encoder")
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--init", default="", help="a model.pt to fine-tune from (stage 2)")
parser.add_argument(
    "--eval_only", default="", help="a model.pt: run the validation once and exit (only args.json is written)"
)
args = parser.parse_args()
st = STAGES[args.stage]
args.steps = st["steps"] if args.steps is None else args.steps
args.lr = st["lr"] if args.lr is None else args.lr
args.sweep_motion = st["sweep_motion"]
assert args.stage == 1 or args.init or args.eval_only, "--stage 2 fine-tunes a stage-1 encoder: give --init"
if args.eval_only:  # validate with the checkpoint's sweep motion
    _a = torch.load(args.eval_only, map_location="cpu", weights_only=False)["args"]
    check_encoder_layout(_a, args.eval_only)
    check_encoder_sensors(_a, args.eval_only)
    args.sweep_motion = bool(_a.get("sweep_motion"))
A = {**vars(args), **RECIPE, "sup_last": args.frames}  # the checkpoint's args: this run's and the recipe's
dev = args.device
torch.manual_seed(args.seed)
out = os.path.join(args.out_dir, args.name)
os.makedirs(out, exist_ok=True)
json.dump(A, open(os.path.join(out, "args.json"), "w"), indent=2)


def load(path):
    d = np.load(path)
    t = lambda k, dt=torch.float32: torch.tensor(d[k], dtype=dt, device=dev)  # noqa: E731
    data = {k: t(k) for k in ("xy", "yaw", "z_ref", "st", "patch", "cond")}
    data.update(label=t("label", torch.long), kind=t("kind", torch.long))
    m = torch.load(path.replace(".npz", ".hm.pt"), weights_only=False)  # numpy scalars in some files
    hm = HeightMap(m["h"].to(dev), float(m["x0"]), float(m["y0"]), float(m["dx"]), float(m["dy"]))
    return {"d": data, "hm": hm, "hms": hm.blurred(PATCH_BLUR), "kinds": list(d["kind_names"])}


terrains = [] if args.eval_only else [load(p) for p in args.data.split(",")]
vals = [load(p) for p in args.val.split(",")]  # metrics of the 2nd, 3rd... set are prefixed v1_, v2_...
stab = load_label_model(args.stab, dev)
model = SoleEncoder.from_args(A).to(dev)
if args.init:
    model.load_state_dict(torch.load(args.init, map_location=dev)["model"])
M_UNIT = torch.tensor((0.01, 0.01, 0.005, 0.01), device=dev)  # [m, m, rad, m]: the motion loss's 1 cm / 0.3 deg units
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
NOM = torch.tensor(NOMINAL_COND, device=dev)
TD_LO, TD_HI = torch.tensor(COND_LO[:TD_DIM], device=dev), torch.tensor(COND_HI[:TD_DIM], device=dev)
print(
    f"{args.name}: {sum(p.numel() for p in model.parameters()):,} params, {len(terrains)} train terrains "
    f"({sum(len(T['d']['label']) for T in terrains)} drop sites), val {[len(V['d']['label']) for V in vals]}",
    flush=True,
)


def full_cond(td: torch.Tensor) -> torch.Tensor:
    """Touchdown (B, TD_DIM) -> the label model's conditions (B, COND_DIM), friction at the nominal value."""
    return torch.cat((td, NOM[TD_DIM:].expand(td.shape[0], -1)), -1)


PATCH_D = PATCH.to(dev)


def random_sites(hm, n: int, gen=None):
    """Standable points anywhere on the tiles, facing anywhere: not in a pit (within 0.5 m of the highest ground 0.3 m
    around, and not more than a stair step, PIT_DEPTH, below the ground under the feet's reach: rigs.support_height,
    the rule a training walk strides over pits by)."""
    xs, ys = [], []
    lo = torch.tensor([hm.x0 + 2.5, hm.y0 + 2.5], device=dev)
    hi = torch.tensor([hm.x0 + (hm.ncol - 1) * hm.dx - 2.5, hm.y0 + (hm.nrow - 1) * hm.dy - 2.5], device=dev)
    ang = torch.arange(8, device=dev) * math.pi / 4
    ring = 0.3 * torch.stack((ang.cos(), ang.sin()), -1)
    while sum(len(x) for x in xs) < n:
        xy = lo + (hi - lo) * torch.rand(4 * n, 2, device=dev, generator=gen)
        yaw = (torch.rand(4 * n, device=dev, generator=gen) * 2 - 1) * math.pi
        z = hm(xy)
        keep = (z > hm(xy[:, None] + ring).max(-1).values - 0.5) & (z >= support_height(hm, xy, yaw) - PIT_DEPTH)
        xs.append(xy[keep]), ys.append(yaw[keep])
    xy = torch.cat(xs)[:n]
    return xy, torch.cat(ys)[:n], hm(xy)


def edge_sites(hm, n: int, gen=None):
    """Standable points within 0.3 m of a terrain edge (more than 8 cm of relief within 0.3 m): where a robot stops
    to step."""
    xs, ys, zs = [], [], []
    ang = torch.arange(12, device=dev) * math.pi / 6
    ring = 0.3 * torch.stack((ang.cos(), ang.sin()), -1)
    while sum(len(x) for x in xs) < n:
        xy, yaw, z = random_sites(hm, 4 * n, gen)
        rel = hm(xy[:, None] + ring) - z[:, None]
        keep = rel.abs().max(-1).values > 0.08
        xs.append(xy[keep]), ys.append(yaw[keep]), zs.append(z[keep])
    return torch.cat(xs)[:n], torch.cat(ys)[:n], torch.cat(zs)[:n]


def sites(T, n: int, gen=None):
    """(stance xy, yaw, ground, drop index or -1) for n robots on terrain T: a third at drop sites, a third next to
    terrain edges, the rest at random standable points."""
    d = T["d"]
    n_drop, n_edge = n // 3, n // 3
    idx = torch.randint(0, len(d["label"]), (n_drop,), device=dev, generator=gen)
    st, yaw, zr = d["st"][idx], d["yaw"][idx], d["z_ref"][idx]
    if n_edge:
        exy, eyaw, ez = edge_sites(T["hm"], n_edge, gen)
        st, yaw, zr = torch.cat((st, exy)), torch.cat((yaw, eyaw)), torch.cat((zr, ez))
    if n_drop + n_edge < n:
        rxy, ryaw, rz = random_sites(T["hm"], n - n_drop - n_edge, gen)
        st, yaw, zr = torch.cat((st, rxy)), torch.cat((yaw, ryaw)), torch.cat((zr, rz))
    idx = torch.cat((idx, torch.full((n - n_drop,), -1, device=dev)))
    return st, yaw, zr, idx


def features(T, site, gen=None, train: bool = True):
    """Render a batch on terrain T and run the encoder over it: [(features (B, C, NX, NY), one-scan rig of that scan,
    its points lifted into that frame)] for every scan when training, else the newest, and the error (B, F - 1, 4) of
    the ego-motion the memory was carried by."""
    st, yaw, zr, _ = site
    hm = T["hm"]
    rig = sample_rigs(hm, st, yaw, zr, args.frames, gen, mount_err=True, deskew=True, imu=True)
    rig = encoder_rig(rig, gen, depth_art=True, sweep_motion=args.sweep_motion)
    B, Fr = rig["p"].shape[:2]
    flat = lambda a: a.reshape(B * Fr, 1, *a.shape[2:])  # noqa: E731
    parts = [
        (flat(pts), flat(ok), sid)
        for pts, ok, sid in render_scans(hm, rig["R"], rig["p"], rig, gen, LIDAR_RAYS, GRAZE, True)
    ]
    P = lift_points(parts, flat_rig(rig))  # every scan into its own frame, all at once
    feats, err = recurrent_sequence(model.trunk, P, rig, range(Fr if train else 1))
    return [(f, frame_rig(rig, t), frame_points(P, Fr, t)) for t, f in feats], err


def sample_td(n: int, gen=None) -> torch.Tensor:
    td = TD_LO + (TD_HI - TD_LO) * torch.rand(n, TD_DIM, device=dev, generator=gen)
    nominal = torch.rand(n, device=dev, generator=gen) < TD_NOMINAL
    return torch.where(nominal[:, None], NOM[:TD_DIM], td)


def auroc(score: torch.Tensor, pos: torch.Tensor) -> float:
    order = torch.argsort(score)
    r = torch.empty_like(score)
    r[order] = torch.arange(1, len(score) + 1, device=score.device, dtype=score.dtype)
    n1 = pos.sum()
    n0 = len(pos) - n1
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0).clamp(min=1))


@torch.no_grad()
def validate(va: dict) -> dict:
    model.eval()
    gen = torch.Generator(device=dev).manual_seed(1234)
    d = va["d"]
    idx_all = torch.randperm(len(d["label"]), generator=gen, device=dev)[: args.val_n]
    acc = {
        k: []
        for k in (
            "s_pred",
            "s_pred_td",
            "s_oracle",
            "s_oracle_td",
            "s_pmu",
            "s_pmu_td",
            "pos",
            "kind",
            "herr",
            "sig",
            "serr",
            "St",
            "Sp",
            "blind",
            "seen",
            "merr",
        )
    }
    G = GRID.to(dev)
    r, behind = G.norm(dim=-1), G[..., 0] < -0.3
    for i in range(0, len(idx_all), args.batch):
        idx = idx_all[i : i + args.batch]
        n = len(idx)
        res, merr = features(va, (d["st"][idx], d["yaw"][idx], d["z_ref"][idx], idx), gen, train=False)
        f, rt, P = res[-1]
        acc["merr"].append(merr)
        h_t, S_t = grid_targets(va["hm"], va["hms"], stab, rt)
        rel = (
            torch.remainder(d["yaw"][idx] - rt["psi0"] + math.pi / 2, math.pi) - math.pi / 2
        )  # the drop's sole vs the heading
        mu, lv, s = model.head(f, NOM[:TD_DIM].expand(n, -1))
        s_d = model.head(f, NOM[:TD_DIM].expand(n, -1), rel)[2]  # A for the drop's own sole yaw
        q = to_grid_coords(rt, d["xy"][idx])[:, None]
        fq = sample_grid(f, q)[:, 0, :, None, None]  # features at the drop's foot centre (n, C, 1, 1)
        td = d["cond"][idx][:, :TD_DIM]
        acc["s_pred"].append(torch.sigmoid(sample_grid(s_d[:, None], q))[:, 0, 0])
        acc["s_pred_td"].append(torch.sigmoid(model.head(fq, td, rel)[2][:, 0, 0]))
        acc["s_oracle"].append(stab.prob(d["patch"][idx], NOM.expand(n, -1)))
        acc["s_oracle_td"].append(stab.prob(d["patch"][idx], full_cond(td)))
        # the label model on the PREDICTED heights at the drop's sole yaw and stance ground: A computed at query time
        c, sn = rel.cos()[:, None], rel.sin()[:, None]
        pts = q + torch.stack((c * PATCH_D[:, 0] - sn * PATCH_D[:, 1], sn * PATCH_D[:, 0] + c * PATCH_D[:, 1]), -1)
        pm = sample_grid(mu[:, None], pts)[..., 0].clamp(-PATCH_CLAMP, PATCH_CLAMP)
        acc["s_pmu"].append(stab.prob(pm, NOM.expand(n, -1)))
        acc["s_pmu_td"].append(stab.prob(pm, full_cond(td)))
        acc["pos"].append(d["label"][idx] == 0)  # stable
        acc["kind"].append(d["kind"][idx])
        now = P["frame"] == 0
        seen_now = (
            torch.zeros(n * NX * NY, device=dev).index_add_(0, P["cell"][now], torch.ones_like(P["age"][now])) > 0
        )
        acc["blind"].append((r < 1.0) & ~seen_now.view(n, NX, NY))
        acc["seen"].append((r < 1.0) & seen_now.view(n, NX, NY))
        acc["herr"].append((mu - h_t).abs())
        acc["sig"].append((0.5 * lv).exp())
        Sp = torch.sigmoid(s)
        acc["serr"].append((Sp - S_t).abs())
        acc["St"].append(S_t)
        acc["Sp"].append(Sp)
    a = {k: torch.cat(v) for k, v in acc.items() if v}
    n = a["herr"].shape[0]
    near, beh, blind, seen = (r < 1.0).expand(n, -1, -1), behind.expand(n, -1, -1), a["blind"], a["seen"]
    herr, serr, sig = a["herr"], a["serr"], a["sig"]
    unsafe_t, unsafe_p = a["St"] < 0.5, a["Sp"] < 0.5
    le, ls = herr.clamp(min=1e-4).log().flatten(), sig.log().flatten()
    me, drift = a["merr"], a["merr"].sum(1)  # the ego-motion the memory was carried by, per scan and over the window
    m = {
        "auroc_drop": auroc(a["s_pred"], a["pos"]),
        "auroc_drop_td": auroc(a["s_pred_td"], a["pos"]),
        "auroc_oracle": auroc(a["s_oracle"], a["pos"]),
        "auroc_oracle_td": auroc(a["s_oracle_td"], a["pos"]),
        "auroc_prior_mu": auroc(a["s_pmu"], a["pos"]),
        "auroc_prior_mu_td": auroc(a["s_pmu_td"], a["pos"]),
        "h_mae_near": float(herr[near].mean()),
        "h_mae_far": float(herr[~near].mean()),
        "h_mae_behind": float(herr[beh].mean()),
        "h_mae_blind": float(herr[blind].mean()),
        "blind_frac": float(blind[near].float().mean()),
        "s_mae_near": float(serr[near].mean()),
        "s_mae_far": float(serr[~near].mean()),
        "unsafe_recall": float((unsafe_p & unsafe_t).sum() / unsafe_t.sum().clamp(min=1)),
        "unsafe_recall_blind": float((unsafe_p & unsafe_t & blind).sum() / (unsafe_t & blind).sum().clamp(min=1)),
        "false_unsafe": float((unsafe_p & ~unsafe_t).sum() / (~unsafe_t).sum().clamp(min=1)),
        "false_unsafe_blind": float((unsafe_p & ~unsafe_t & blind).sum() / (~unsafe_t & blind).sum().clamp(min=1)),
        "cal_2sigma": float((herr < 2 * sig).float().mean()),
        "sigma_blind": float(sig[blind].mean()),
        "sigma_seen": float(sig[seen].mean()),
        "err_sigma_corr": float(torch.corrcoef(torch.stack((le, ls)))[0, 1]),
        "motion_xy_cm": float(me[..., :2].norm(dim=-1).mean() * 100),
        "motion_yaw_deg": float(me[..., 2].abs().mean().rad2deg()),
        "motion_z_cm": float(me[..., 3].abs().mean() * 100),
        "drift_xy_cm": float(drift[:, :2].norm(dim=-1).mean() * 100),
        "drift_z_cm": float(drift[:, 3].abs().mean() * 100),
    }
    for k, name in enumerate(va["kinds"]):
        sel = a["kind"] == k
        if sel.sum() > 50 and 0 < a["pos"][sel].sum() < sel.sum():
            m[f"auroc_{name}"] = auroc(a["s_pred"][sel], a["pos"][sel])
            m[f"oracle_{name}"] = auroc(a["s_oracle"][sel], a["pos"][sel])
            m[f"pmu_{name}"] = auroc(a["s_pmu"][sel], a["pos"][sel])
    model.train()
    return m


if args.eval_only:
    model.load_state_dict(torch.load(args.eval_only, map_location=dev)["model"])
    for j, V in enumerate(vals):
        mv = validate(V)
        print(
            f"val{j or ''} "
            + " ".join(
                f"{k} {mv[k]:.3f}"
                for k in (
                    "auroc_drop",
                    "auroc_drop_td",
                    "auroc_prior_mu",
                    "auroc_prior_mu_td",
                    "auroc_oracle",
                    "h_mae_near",
                    "h_mae_blind",
                    "motion_xy_cm",
                    "motion_yaw_deg",
                    "motion_z_cm",
                    "drift_xy_cm",
                    "drift_z_cm",
                )
            ),
            flush=True,
        )
        print(
            "    per kind (head / label model on heights / oracle): "
            + " ".join(
                f"{n} {mv[f'auroc_{n}']:.3f}/{mv[f'pmu_{n}']:.3f}/{mv[f'oracle_{n}']:.3f}"
                for n in V["kinds"]
                if f"auroc_{n}" in mv
            ),
            flush=True,
        )
    sys.exit(0)

t0, hist, gns, best, n_skip = time.time(), [], [], -1.0, 0
for it in range(1, args.steps + 1):
    T = terrains[int(torch.randint(0, len(terrains), (1,)))]
    site = sites(T, args.batch)
    outs, merr = features(T, site)
    td = sample_td(args.batch)
    # the sole turned by U(-pi/2, pi/2) from the heading (A repeats every pi), along it in 30 %
    yaw_rel = (torch.rand(args.batch, device=dev) - 0.5) * math.pi * (torch.rand(args.batch, device=dev) > 0.3)
    l_h = l_v = l_s = torch.zeros((), device=dev)
    for f, rt, _ in outs:
        h_t, S_t = grid_targets(T["hm"], T["hms"], stab, rt, full_cond(td), yaw_rel)
        mu, lv, s = model.head(f, td, yaw_rel)
        l_h = l_h + F.smooth_l1_loss(mu * 5, h_t * 5, beta=0.1, reduction="none").mean() / len(outs)
        l_v = l_v + (0.5 * (lv + (mu.detach() - h_t) ** 2 / lv.exp())).mean() / len(outs)
        l_s = l_s + F.binary_cross_entropy_with_logits(s, S_t, reduction="none").mean() / len(outs)
    l_m = F.smooth_l1_loss(merr / M_UNIT, torch.zeros_like(merr))
    loss = l_h + args.w_var * l_v + args.w_s * l_s + args.w_motion * l_m
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    # one non-finite batch would turn AdamW's moments and every weight NaN for good: skip that update (one host sync per
    # step; the encoder step is ~0.2 s)
    if torch.isfinite(gn):
        opt.step()
    else:
        n_skip += 1
        print(f"it {it}: non-finite gradient norm {float(gn)}, update skipped ({n_skip} so far)", flush=True)
    sched.step()
    gns.append(gn)
    if it % 100 == 0:  # gn: the gradient norm before clipping, mean and max over the last 100 steps
        g = torch.stack(gns)
        print(
            f"it {it} | loss {loss.item():.4f} h {l_h.item():.4f} var {l_v.item():.3f} s {l_s.item():.4f} "
            f"m {l_m.item():.3f} gn {g.mean().item():.3f} gn_max {g.max().item():.3f} lr {sched.get_last_lr()[0]:.2e} "
            f"| {(time.time() - t0) / it:.3f} s/it",
            flush=True,
        )
        gns.clear()
    if it % args.val_every == 0 or it == args.steps:
        m = {}
        for j, V in enumerate(vals):
            mv = validate(V)
            print(
                f"val{j or ''} "
                + " ".join(
                    f"{k} {v:.3f}"
                    for k, v in mv.items()
                    if not k.startswith(("auroc_", "oracle_", "pmu_"))
                    or k in ("auroc_drop", "auroc_drop_td", "auroc_oracle", "auroc_oracle_td")
                ),
                flush=True,
            )
            print(
                "    per kind (pred/oracle): "
                + " ".join(
                    f"{n} {mv[f'auroc_{n}']:.3f}/{mv[f'oracle_{n}']:.3f}" for n in V["kinds"] if f"auroc_{n}" in mv
                ),
                flush=True,
            )
            m.update({(f"v{j}_" if j else "") + k: v for k, v in mv.items()})
        m.update(it=it, minutes=(time.time() - t0) / 60)
        hist.append(m)
        json.dump(hist, open(os.path.join(out, "metrics.json"), "w"), indent=1)
        # model.pt: the latest; model_it<N>.pt every validation; model_best.pt the best mean auroc_drop over the val
        # sets
        ck = {"model": model.state_dict(), "args": A, "it": it}
        torch.save(ck, os.path.join(out, "model.pt"))
        torch.save(ck, os.path.join(out, f"model_it{it}.pt"))
        score = sum(m[(f"v{j}_" if j else "") + "auroc_drop"] for j in range(len(vals))) / len(vals)
        if score > best:
            best = score
            torch.save(ck, os.path.join(out, "model_best.pt"))
        print(f"checkpoint it {it}: mean auroc_drop {score:.4f}, best {best:.4f}", flush=True)
