"""Export a trained policy and its SOLE encoder as a deployment bundle: ONNX graphs of the policy (PolicyRuntime:
query head, lookups, touchdown patch, policy network) and of the encoder's step (PerceptionStep), and meta.json with
everything the torch-free robot runtime (onrobot/) needs. With an evaluation dump (scripts/evaluate.py --dump_deploy)
also parity_cases.npz: the dumped inputs with the exported modules' own torch outputs, which onrobot/check_bundle.py
compares onnxruntime or TensorRT against.

Graph interface. policy.onnx: obs_hist, cmd_obs, mu, S, map_pose, pose, [sig,] age -> action, qloc; ``sig`` (the
heights' sigma) only for a policy that reads it (meta "sigma"). perception.onnx: h, d_prev, e, turn, started -> h_new,
d_new, mu, S[, sig]. patch_check.onnx (policies with the touchdown patch): the patch alone, for check_bundle.py.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import subprocess

import numpy as np
import torch

import sole.encoder.grid as grid
import sole.encoder.model as encoder_model
import sole.encoder.raycast as raycast
import sole.encoder.sensors as sensors
from sole.deploy.runtime import (
    DEPTH_MOUNT,
    LIDAR_MOUNT,
    PerceptionStep,
    PolicyRuntime,
    load_encoder,
    runtime_unsupported,
    sensor_to_pelvis,
    voxel_counts,
)
from sole.encoder.online import CROP_X, CROP_Y, CX, CY, H_Q
from sole.paths import REPO
from sole.policy.inputs import PATCH_K
from sole.policy.mdp import CONTROL_DT, NOMINAL_PELVIS, PROPRIO_DIM, LocoRewardCfg
from sole.robot.g1 import G1_JOINT_NAMES, MJCF_PATH, _kd, _kp, action_scale, default_joint_pos_list, motor_of
from sole.robot.soles import ROBOT_VARIANT
from sole.terrain.terrain import TERRAIN_SETS

OPSET = 17
DEFAULT_PRIOR = "data/models/label_model.pt"  # the crossable redraws' label model if a run named none


def run_task(targs: dict, ckpt: str) -> dict:
    """The run's benchmark task for meta.json's "task" (scripts/sim2sim.py rebuilds the terrain from it): the terrain
    kinds, the curriculum rows (a level's difficulty band), crossable redraws and their label model, the tallest stair
    riser (0: 0.20 m) and the robot's collision variant (args.json next to the checkpoint, else this process's)."""
    kinds = targs.get("kinds") or ""
    run_args = os.path.join(os.path.dirname(os.path.abspath(ckpt)), "args.json")
    collision = json.load(open(run_args)).get("collision", "capsules") if os.path.exists(run_args) else ROBOT_VARIANT
    return {
        "terrain_set": targs.get("terrain_set", "base"),
        "kinds": kinds.split(",") if kinds else list(TERRAIN_SETS[targs.get("terrain_set", "base")]),
        "terrain_rows": int(targs.get("terrain_rows", 10)),
        "crossable": bool(targs.get("crossable", False)),
        "stability": targs.get("stability") or "",
        "stairs_max": float(targs.get("stairs_max") or 0.0),
        "term_pit_mask": bool(targs.get("term_pit_mask", False)),
        "collision": collision,
        "hscale": float(targs.get("hscale", 0.025)),
        "tile_mix": float(targs.get("tile_mix") or 0.0),
        "terrain_interp": targs.get("terrain_interp", "bilinear"),
    }


def package_prior(task: dict, out: str) -> dict:
    """The crossable redraws' label model copied into the bundle (stability.pt) and named relative to it, so the
    benchmark task rebuilds on any machine; the training machine's path stays in "stability_source"."""
    if not task["crossable"]:
        return task
    src = task["stability"] or DEFAULT_PRIOR
    if not os.path.exists(src):
        raise SystemExit(f"crossable task: its label model {src} is not here to package")
    shutil.copyfile(src, os.path.join(out, "stability.pt"))
    return {**task, "stability": "stability.pt", "stability_source": src}


class PolicyGraph(torch.nn.Module):
    """PolicyRuntime with its inputs positional (an ONNX graph has no keyword inputs): after ``pose`` the heights' sigma
    (a policy that reads it: ``sigma``), then the map's age."""

    def __init__(self, pr: PolicyRuntime, sigma: bool):
        super().__init__()
        self.pr, self.sigma = pr, sigma

    def forward(self, obs_hist, cmd_obs, mu, S, map_pose, pose, *extra):
        assert len(extra) == int(self.sigma) + 1
        return self.pr(obs_hist, cmd_obs, mu, S, map_pose, pose, extra[0] if self.sigma else None, extra[-1])


class PatchGraph(torch.nn.Module):
    """PolicyRuntime.touchdown_patches alone (the part of policy.onnx between the query head and the policy network),
    for onrobot/check_bundle.py: mu, S, map_pose, pose, q2 (1, 2, 2) [, sig] -> the patch inputs. The robot does not run
    it."""

    def __init__(self, pr: PolicyRuntime):
        super().__init__()
        self.pr = pr

    def forward(self, mu, S, map_pose, pose, q2, *sig):
        return self.pr.touchdown_patches(mu, S, sig[0] if sig else None, map_pose, pose, q2)


def sha256(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


@contextlib.contextmanager
def explicit_group_norm():
    """GroupNorm as mean / variance ops while exporting: the exporter's InstanceNormalization-on-reshape form made
    TensorRT 10.16's fused compiler fail on the U-Net (NVRTC compilation failure); equal to 1.4e-6."""

    def fwd(self, x):
        g = x.reshape(x.shape[0], self.num_groups, -1)
        mu = g.mean(-1, keepdim=True)
        var = (g - mu).pow(2).mean(-1, keepdim=True)
        y = ((g - mu) / torch.sqrt(var + self.eps)).reshape(x.shape)
        return y * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)

    orig = torch.nn.GroupNorm.forward
    torch.nn.GroupNorm.forward = fwd
    try:
        yield
    finally:
        torch.nn.GroupNorm.forward = orig


def export_onnx(mod: torch.nn.Module, args: tuple, names: list[str], outs: list[str], path: str):
    with torch.no_grad(), explicit_group_norm():
        torch.onnx.export(
            mod,
            args,
            path,
            input_names=names,
            output_names=outs,
            opset_version=OPSET,
            dynamo=False,
            do_constant_folding=True,
        )
    print(f"wrote {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


def build_bundle(ckpt: str, out: str, perception: str = "", dump: str = "") -> dict:
    """Write the bundle of policy checkpoint ``ckpt`` into ``out``: policy.onnx, perception.onnx, patch_check.onnx (with
    the touchdown patch), meta.json and, from an evaluation dump, parity_cases.npz. ``perception``: the encoder
    checkpoint (default: the run's --perception_model). Returns meta.json's contents."""
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    targs = ck["args"]
    why = runtime_unsupported(ck)  # before anything is written
    if why:
        raise SystemExit(f"{ckpt}: not exportable, the deployed runtime cannot run it: " + "; ".join(why))
    ppath = perception or os.path.join(REPO, targs["perception_model"])
    model, pa = load_encoder(ppath)
    os.makedirs(out, exist_ok=True)
    pr = PolicyRuntime.from_checkpoint(ckpt, "cpu")
    sigma = pr.sigma
    step = PerceptionStep(model, sigma=sigma).eval()
    enc = model.trunk.enc
    H, ch = targs["hist"], model.trunk.ch
    nS = len(encoder_model.S_YAWS)

    # the graphs, batch 1 (one robot)
    ex_pol = (
        torch.zeros(1, H, PROPRIO_DIM),
        torch.zeros(1, 3),
        torch.zeros(1, CX, CY),
        torch.full((1, nS, CX, CY), 0.5),
        torch.zeros(1, 4),
        torch.zeros(1, 4),
    )
    names = ["obs_hist", "cmd_obs", "mu", "S", "map_pose", "pose"] + (["sig"] if sigma else []) + ["age"]
    ex_sig = (torch.full((1, CX, CY), 0.02),) if sigma else ()
    export_onnx(
        PolicyGraph(pr, sigma),
        ex_pol + ex_sig + (torch.zeros(1),),
        names,
        ["action", "qloc"],
        os.path.join(out, "policy.onnx"),
    )
    ex_per = (
        torch.zeros(1, ch, grid.NX, grid.NY),
        torch.zeros(1, 4),
        torch.zeros(1, enc.nz, grid.NX, grid.NY),
        torch.zeros(1),
        torch.zeros(1),
    )
    export_onnx(
        step,
        ex_per,
        ["h", "d_prev", "e", "turn", "started"],
        ["h_new", "d_new", "mu", "S"] + (["sig"] if sigma else []),
        os.path.join(out, "perception.onnx"),
    )
    if pr.patch:  # the touchdown patch alone, for check_bundle (inside policy.onnx for the robot)
        export_onnx(
            PatchGraph(pr),
            (ex_pol[2], ex_pol[3], ex_pol[4], ex_pol[5], torch.full((1, 2, 2), 0.3)) + ex_sig,
            ["mu", "S", "map_pose", "pose", "q2"] + (["sig"] if sigma else []),
            ["patch"],
            os.path.join(out, "patch_check.onnx"),
        )

    rc = LocoRewardCfg()
    commit = subprocess.run(
        ["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "-C", REPO, "status", "--porcelain", "sole"], capture_output=True, text=True
        ).stdout.strip()
    )
    n_patch = (
        int(
            pr.touchdown_patches(
                ex_pol[2], ex_pol[3], ex_sig[0] if sigma else None, ex_pol[4], ex_pol[5], torch.zeros(1, 2, 2)
            ).shape[1]
        )
        if pr.patch
        else 0
    )
    meta = {
        "source": {
            "policy": os.path.abspath(ckpt),
            "policy_sha256": sha256(ckpt),
            "perception": os.path.abspath(ppath),
            "perception_sha256": sha256(ppath),
            "commit": commit,
            "dirty": dirty,
        },
        "control_dt": CONTROL_DT,
        "joint_names": G1_JOINT_NAMES,  # Unitree SDK motor order
        "default_q": default_joint_pos_list(),
        "action_scale": [action_scale(j) for j in G1_JOINT_NAMES],  # target = default_q + action_scale * action
        "kp": [_kp(motor_of(j)[2]) for j in G1_JOINT_NAMES],
        "kd": [_kd(motor_of(j)[2]) for j in G1_JOINT_NAMES],
        "effort": [motor_of(j)[0] for j in G1_JOINT_NAMES],
        "armature": [motor_of(j)[2] for j in G1_JOINT_NAMES],
        "mjcf": os.path.relpath(MJCF_PATH, REPO),
        "hist": H,
        "proprio": "q - default_q (29), qd (29), pelvis gyro in the pelvis frame (3), gravity unit vector in the "
        "pelvis frame (3), previous action (29); history oldest first",
        "cmd": {
            "vx": [targs.get("vx_min", -0.3), 1.0],
            "vy_max": targs.get("vy_max", 0.3),
            "heading_gain": rc.heading_gain,
            "obs": "(vx, vy, clip(heading_gain * wrap(heading target - heading), -1, 1))",
        },
        "nominal_pelvis": NOMINAL_PELVIS,
        # no position estimate: the robot passes pose = (scan x, scan y, IMU heading now, scan z) and the map's age
        # [control steps]
        "no_reg": True,
        # the heights' sigma: perception.onnx's fifth output "sig" (metres, (1, CX, CY)) goes with the map into
        # policy.onnx's "sig" input
        "sigma": sigma,
        # the touchdown patch is computed inside policy.onnx from mu / S / sig and the query head's points
        "touchdown_patch": {"check_graph": "patch_check.onnx", "inputs": n_patch} if pr.patch else None,
        "map": {
            "crop_x": CROP_X,
            "crop_y": CROP_Y,
            "cx": CX,
            "cy": CY,
            "h_q": H_Q,
            "s_yaws": list(encoder_model.S_YAWS),
        },
        "grid": {
            "nx": grid.NX,
            "ny": grid.NY,
            "cell": grid.CELL,
            "x0": grid.GRID_X0,
            "y0": grid.GRID_Y0,
            "h_clamp": grid.H_CLAMP,
            "nz": enc.nz,
            "dz": enc.dz,
        },
        "memory": {"ch": ch},
        "waist": sensors.WAIST,
        "lidar": {
            "pos": LIDAR_MOUNT[0],
            "rpy": LIDAR_MOUNT[1],
            "points_per_scan": pa.get("lidar_rays", sensors.LIDAR_RAYS),
            "scan_dt": sensors.SCAN_DT,
            "range_min": 0.1,
            "range_max": raycast.RANGE_MAX,
            "frame": "the MID-360's own frame (x forward, z out of its top); mounted upside down",
        },
        "depth": {
            "pos": DEPTH_MOUNT[0],
            "rpy": DEPTH_MOUNT[1],
            "fov_deg": sensors.DEPTH_FOV,
            "res": encoder_model.depth_res_of(pa),
            "range": sensors.DEPTH_RANGE,
            "frame": "camera_link (x forward, y left, z up); rays (1, u, v) / |.| on a linspace over +-tan(fov / 2), "
            "u-major (index = iu * res[1] + iv), u = +tan at image left, v = +tan at image top",
        },
        "perception_latency_trained_steps": [int(x) for x in str(targs.get("perc_latency", "0,0")).split(",")],
        "perception_period_steps": int(round(sensors.SCAN_DT / CONTROL_DT)),
        "opset": OPSET,
        # the benchmark task (scripts/sim2sim.py; the robot does not read it); "source" is for reference only
        "task": package_prior(run_task(targs, ckpt), out),
    }
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print("wrote", os.path.join(out, "meta.json"))
    if dump:
        parity_cases(dump, pr, step, enc, out)
    return meta


@torch.no_grad()
def parity_cases(dump_path: str, pr: PolicyRuntime, step: PerceptionStep, enc, out: str):
    """The dumped rollout (scripts/evaluate.py --dump_deploy) through the exported torch modules (CPU, fp32): their
    outputs and how far they are from the runtimes in the evaluation loop (GPU; the encoder in bf16), saved with the
    inputs for onrobot/check_bundle.py."""
    d = dict(np.load(dump_path))
    t = {k: torch.tensor(v) for k, v in d.items()}
    cases = {}
    ks = ("obs_hist", "cmd_obs", "mu", "S", "map_pose", "pose")
    if pr.sigma:
        assert "pol_sig" in d, f"{dump_path}: the policy reads the map's sigma, the dump has none"
    one = [
        pr(
            *(t[f"pol_{k}"][i : i + 1] for k in ks),
            t["pol_sig"][i : i + 1] if pr.sigma else None,
            t["pol_age"][i : i + 1],
        )
        for i in range(len(t["pol_t"]))  # batch 1, as the robot runs it
    ]
    a_pt, q_pt = torch.cat([o[0] for o in one]), torch.cat([o[1] for o in one])
    ga_rt, ga_tr = (a_pt - t["pol_a_rt"]).abs(), (a_pt - t["pol_a_train"]).abs()
    print(
        f"policy: {len(a_pt)} steps; |torch CPU - runtime in the loop| action {float(ga_rt.max()):.2e} (mean "
        f"{float(ga_rt.mean()):.1e}), "
        f"lookup points {float((q_pt - t['pol_q_rt']).abs().max()):.2e} m; vs the training stack "
        f"{float(ga_tr.max()):.2e} (mean "
        f"{float(ga_tr.mean()):.1e}; steps over 1e-3: {int((ga_tr.max(-1).values > 1e-3).sum())})"
    )
    if pr.patch:  # the touchdown patch of the batch-1 graph, for check_bundle's patch_check.onnx
        pts = torch.cat(
            [
                pr.touchdown_patches(
                    t["pol_mu"][i : i + 1],
                    t["pol_S"][i : i + 1],
                    t["pol_sig"][i : i + 1] if pr.sigma else None,
                    t["pol_map_pose"][i : i + 1],
                    t["pol_pose"][i : i + 1],
                    q_pt[i : i + 1, :2],
                )
                for i in range(len(a_pt))
            ]
        )
        cases["pol_patch"] = pts.numpy()
        print(
            f"  touchdown patch ({pts.shape[1]} inputs per step: heights, affordance, top-{PATCH_K} candidates"
            f"{', sigma' if pr.sigma else ''}): in the graph, saved for check_bundle"
        )
    for k in ks + (("sig",) if pr.sigma else ()) + ("age",):
        cases[f"pol_{k}"] = d[f"pol_{k}"]
    cases["pol_action"], cases["pol_qloc"] = a_pt.numpy(), q_pt.numpy()
    if "perc_t" not in d:  # a dump without the encoder's scans: the policy's cases only
        np.savez_compressed(os.path.join(out, "parity_cases.npz"), **cases)
        print("wrote", os.path.join(out, "parity_cases.npz"), "(policy only)")
        return
    # the encoder: each robot's scans in order, from a fresh memory
    order = np.lexsort((d["perc_t"], d["perc_r"]))
    sig_keys = ("sig_sim", "sig_rt") if step.sig is not None else ()
    if sig_keys:
        assert "perc_sig_rt" in d, f"{dump_path}: the policy reads the map's sigma, the dump's scans have none"
    for k in (
        "t",
        "r",
        "lidar",
        "lidar_ok",
        "depth",
        "depth_ok",
        "R_rel",
        "turn",
        "fresh",
        "mu_sim",
        "S_sim",
        "mu_rt",
        "S_rt",
    ) + sig_keys:
        cases[f"perc_{k}"] = d[f"perc_{k}"][order]
    n = len(order)
    mus, Ss, es, sigs = [], [], [], []
    h = d_prev = None
    for i in range(n):
        if cases["perc_fresh"][i] > 0.5 or h is None or (i and cases["perc_r"][i] != cases["perc_r"][i - 1]):
            h, d_prev, started = (
                torch.zeros(1, step.model.trunk.ch, grid.NX, grid.NY),
                torch.zeros(1, 4),
                torch.zeros(1),
            )
        g = lambda k: torch.tensor(cases[f"perc_{k}"][i])[None]  # noqa: E731, B023  (used in this iteration)
        R = g("R_rel")
        pts = torch.cat((sensor_to_pelvis(g("lidar"), R, LIDAR_MOUNT), sensor_to_pelvis(g("depth"), R, DEPTH_MOUNT)), 1)
        e = voxel_counts(pts, torch.cat((g("lidar_ok"), g("depth_ok")), 1) > 0.5, enc.nz, enc.dz)
        if i < 4:
            es.append(e.numpy())
        h, d_prev, mu, S, *sg = step(h, d_prev, e, g("turn"), started)
        started = torch.ones(1)
        mus.append(mu.numpy()[0]), Ss.append(S.numpy()[0])
        if sg:
            sigs.append(sg[0].numpy()[0])
    cases["perc_mu"], cases["perc_S"], cases["perc_e_first"] = np.stack(mus), np.stack(Ss), np.concatenate(es)
    gm = np.abs(cases["perc_mu"] - cases["perc_mu_rt"])
    gsig = ""
    if sigs:
        cases["perc_sig"] = np.stack(sigs)
        dg = np.abs(cases["perc_sig"] - cases["perc_sig_rt"])
        gsig = (
            f"; sigma differs in {float((dg > 1e-6).mean()):.2%} of cells, by {float(dg.max()) * 1000:.2f} mm at most "
            "(mean "
            f"{float(dg.mean()) * 1000:.3f} mm)"
        )
    print(
        f"perception: {n} scans of {len(set(cases['perc_r'].tolist()))} robots; exported step (fp32) vs the runtime in "
        "the loop "
        f"(bf16): heights differ in {float((gm > 1e-6).mean()):.2%} of cells, by {float(gm.max()):.3f} m at most (mean "
        f"{float(gm.mean()) * 1000:.2f} mm); S by {float(np.abs(cases['perc_S'] - cases['perc_S_rt']).max()):.3f}{gsig}"
    )
    np.savez_compressed(os.path.join(out, "parity_cases.npz"), **cases)
    print("wrote", os.path.join(out, "parity_cases.npz"))
