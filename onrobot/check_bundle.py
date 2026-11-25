"""Check a deployment bundle as the robot runs it (onrobot.runtime: numpy voxels, onnxruntime / TensorRT graphs) against
the exported torch modules on the parity cases scripts/export_bundle.py saved from an evaluation rollout, and time each
graph. A meta "sigma" bundle: the encoder's height sigma (perception.onnx's fifth output) against torch's, and fed to
the policy. A meta "touchdown_patch" bundle: the patch policy.onnx builds, through patch_check.onnx (the same part
alone), against torch's.

Usage (a torch-free environment with numpy, onnxruntime, mujoco):
  python onrobot/check_bundle.py deploy/sole_g1 [--backend onnxruntime|onnxruntime-cuda|tensorrt] [--threads 4]
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from onrobot.runtime import Bundle, Perception, voxelize

# policy: action units and metres of lookup point. Not tighter: a lookup on a height step turns float32 rounding of the
# sample coordinates (~1e-6) into ~1e-5 m of height, which the input normalizers (std ~1 cm) magnify (measured: 6e-5
# action, 0.17 mm). The encoder's map is compared cell by cell (it is quantized).
TOL = 1e-3


def open_graph(path: str, backend: str, threads: int):
    """One ONNX file on ``backend`` as runtime.Bundle opens its graphs (``run(None, feeds)``)."""
    if backend.startswith("tensorrt"):
        from onrobot.trt import TrtGraph

        return TrtGraph(path, backend.split("-")[1] if "-" in backend else "tf32")
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    prov = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"] if backend == "onnxruntime-cuda" else ["CPUExecutionProvider"]
    )
    return ort.InferenceSession(path, so, providers=prov)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument(
        "--backend",
        default="onnxruntime",
        choices=["onnxruntime", "onnxruntime-cuda", "tensorrt", "tensorrt-fp32", "tensorrt-bf16", "tensorrt-fp16"],
    )
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    b = Bundle(a.bundle, a.backend, a.threads)
    c = dict(np.load(os.path.join(a.bundle, "parity_cases.npz")))
    ok = True

    n = len(c["pol_action"])
    act, ql = [], []
    for i in range(n):
        x, q = b.policy(
            *(c[f"pol_{k}"][i : i + 1] for k in ("obs_hist", "cmd_obs", "mu", "S", "map_pose", "pose", "age")),
            c["pol_sig"][i : i + 1] if b.sigma else None,
        )
        act.append(x[0]), ql.append(q[0])
    da = np.abs(np.stack(act) - c["pol_action"])
    ga, gq = float(da.max()), float(np.abs(np.stack(ql) - c["pol_qloc"]).max())
    ok &= ga < TOL and gq < TOL
    print(
        f"policy ({a.backend}): {n} steps, largest |action - torch| {ga:.2e} (mean {float(da.mean()):.1e}), lookup "
        f"points {gq:.2e} m  "
        f"[{'ok' if ga < TOL and gq < TOL else 'FAIL'}]"
    )
    tp = b.meta.get("touchdown_patch")
    if tp:  # the touchdown patch (inside policy.onnx) alone, at torch's lookup points
        g_patch = open_graph(os.path.join(a.bundle, tp["check_graph"]), a.backend, a.threads)
        pts = []
        for i in range(n):
            f = {
                "mu": c["pol_mu"][i : i + 1],
                "S": c["pol_S"][i : i + 1],
                "map_pose": c["pol_map_pose"][i : i + 1],
                "pose": c["pol_pose"][i : i + 1],
                "q2": c["pol_qloc"][i : i + 1, :2],
            }
            if b.sigma:
                f["sig"] = c["pol_sig"][i : i + 1]
            pts.append(g_patch.run(None, {k: np.ascontiguousarray(v, np.float32) for k, v in f.items()})[0][0])
        dp = np.abs(np.stack(pts) - c["pol_patch"])
        good = float(dp.max()) < TOL
        ok &= good
        print(
            f"touchdown patch ({a.backend}, {tp['check_graph']}): {n} steps x {dp.shape[1]} inputs (heights, "
            "affordance, "
            f"candidates{', sigma' if b.sigma else ''}), largest |patch - torch| {float(dp.max()):.2e} (mean "
            f"{float(dp.mean()):.1e}), "
            f"steps with a gap over {TOL:.0e}: {int((dp.max(-1) > TOL).sum())}  [{'ok' if good else 'FAIL'}]"
        )

    p = Perception(b)
    m = len(c["perc_t"])
    mus, Ss, sigs = [], [], []
    for i in range(m):
        if c["perc_fresh"][i] > 0.5 or i == 0 or c["perc_r"][i] != c["perc_r"][i - 1]:
            p.reset()
        sa = (
            c["perc_lidar"][i],
            c["perc_lidar_ok"][i] > 0.5,
            c["perc_depth"][i],
            c["perc_depth_ok"][i] > 0.5,
            c["perc_R_rel"][i],
        )
        if i < len(c["perc_e_first"]):
            e = voxelize(*p.points(*sa), b.meta)
            ge = np.abs(e - c["perc_e_first"][i])
            print(
                f"  scan {i}: numpy voxels vs torch: {int((ge > 1e-3).sum())} of {e.size} bins differ (log1p rounding: "
                f"largest {float(ge.max()):.1e})"
            )
        mu, S, sig = p.scan(*sa, float(c["perc_turn"][i]))
        mus.append(mu), Ss.append(S), sigs.append(sig)
    mus, Ss = np.stack(mus), np.stack(Ss)
    gm, gs = np.abs(mus - c["perc_mu"]), np.abs(Ss - c["perc_S"])
    hq = b.meta["map"]["h_q"]
    # the bar: no cell off by more than one height step, and no more cells off than the bf16 encoder the policy was
    # trained with differs from fp32 by (the evaluation's runtime in the loop vs the exported fp32 step)
    train = float((np.abs(c["perc_mu_rt"] - c["perc_mu"]) > 1e-6).mean())
    good = gm.max() <= hq + 1e-6 and (gm > 1e-6).mean() <= train
    ok &= bool(good)
    print(
        f"perception ({a.backend}): {m} scans; heights vs torch differ in {float((gm > 1e-6).mean()):.4%} of cells "
        "(largest "
        f"{float(gm.max()) * 1000:.1f} mm, one step = {hq * 1000:.1f} mm), S in {float((gs > 1e-6).mean()):.4%} "
        "(largest "
        f"{float(gs.max()):.3f}); training's bf16 encoder: {train:.2%} of cells  [{'ok' if good else 'FAIL'}]"
    )
    if b.sigma:  # the heights' sigma: int8 steps of 0.5 / 254 m at half resolution, up-sampled
        # the bar: in metres the heights' (one height step: sigma's steps are 4x finer, and the recurrent encoder's fp32
        # drift between backends moves a few cells' sigma by two of them, as it moves a few heights by two steps), and
        # no more cells off than training's bf16 encoder
        sq = 0.5 / 254.0
        gg = np.abs(np.stack(sigs) - c["perc_sig"])
        train_s = float((np.abs(c["perc_sig_rt"] - c["perc_sig"]) > 1e-6).mean())
        good_s = gg.max() <= max(sq, hq) + 1e-6 and (gg > 1e-6).mean() <= max(train_s, 1e-3)
        ok &= bool(good_s)
        print(
            f"  height sigma ({a.backend}): differs from torch in {float((gg > 1e-6).mean()):.4%} of cells (largest "
            f"{float(gg.max()) * 1000:.2f} mm, one sigma step = {sq * 1000:.2f} mm, cells over one step "
            f"{int((gg > sq + 1e-6).sum())}); training's bf16 encoder: {train_s:.2%}  [{'ok' if good_s else 'FAIL'}]"
        )
    gsim = np.abs(mus - c["perc_mu_sim"])
    print(
        "  for scale, vs the simulator's map in the loop (bf16, batched): mean |height gap| "
        f"{float(gsim.mean()) * 1000:.2f} mm, "
        f"largest {float(gsim.max()) * 1000:.1f} mm"
    )

    pol_args = [c[f"pol_{k}"][:1] for k in ("obs_hist", "cmd_obs", "mu", "S", "map_pose", "pose", "age")] + [
        c["pol_sig"][:1] if b.sigma else None
    ]
    for name, fn, args in (
        ("policy", b.policy, pol_args),
        (
            "perception",
            b.perception,
            [p.h, p.d_prev, voxelize(*p.points(*sa), b.meta), np.zeros(1, np.float32), np.ones(1, np.float32)],
        ),
    ):
        for _ in range(5):
            fn(*args)
        t0 = time.perf_counter()
        k = 50 if name == "policy" else 10
        for _ in range(k):
            fn(*args)
        print(
            f"{name}: {(time.perf_counter() - t0) / k * 1000:.2f} ms per call ({a.backend}, {a.threads} threads)"
            + (" (the touchdown patch included)" if name == "policy" and tp else "")
        )
    t0 = time.perf_counter()
    for _ in range(10):
        voxelize(*p.points(*sa), b.meta)
    print(
        f"voxels (numpy, {len(sa[0])} LiDAR + {len(sa[2])} depth points): {(time.perf_counter() - t0) / 10 * 1000:.2f} "
        "ms"
    )
    print("BUNDLE OK" if ok else "BUNDLE FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
