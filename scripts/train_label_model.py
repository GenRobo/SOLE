"""Fit the label model (sole.affordance.label_model) to foot drops (scripts/drop_feet.py).

The positive label is "stable": the foot neither slipped, tipped nor lost support. Friction is marginal: it cannot be
observed on the robot, so its input is held at the nominal value and the model learns P(stable) averaged over the
drops' random friction. With --zref_jitter j every training patch is seen through a stance-ground error U(-j, j): at
run time z_ref is the pelvis height minus a nominal 0.75 m, and without the jitter a 3 cm pelvis error flipped a 22 cm
step-down from a foothold to none; the labels keep the true z_ref.

The defaults reproduce the released data/models/label_model.pt from the drops listed in sole/affordance/README.md:
    .venv/bin/python scripts/train_label_model.py --out runs/label_model.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from sole.affordance.label_model import LABELS, NOMINAL_COND, LabelModel  # noqa: E402

DROP_DIR = "data/drops"
TRAIN_SEEDS = range(1000, 1008)
VAL_SEED = 2000
TRAIN_DATA = ",".join(f"{DROP_DIR}/{s}_s{seed}.npz" for seed in TRAIN_SEEDS for s in ("realistic", "complex"))
VAL_DATA = f"{DROP_DIR}/realistic_s{VAL_SEED}.npz,{DROP_DIR}/complex_s{VAL_SEED}.npz"
PATCH_CLAMP = 0.5  # [m] patch heights the model sees (LabelModel.patch_clamp)
EVAL_CHUNK = 65536


def load_drops(paths: str, names: list[str], dev: str) -> dict:
    """Drop files (comma-separated) concatenated, terrain kinds remapped into ``names`` (extended in place: the
    realistic and complex sets have different kinds)."""
    out = {"patch": [], "cond": [], "label": [], "kind": []}
    for path in paths.split(","):
        d = np.load(path)
        for k in d["kind_names"]:
            if str(k) not in names:
                names.append(str(k))
        remap = torch.tensor([names.index(str(k)) for k in d["kind_names"]], device=dev)
        for k in ("patch", "cond"):
            out[k].append(torch.tensor(d[k], dtype=torch.float32, device=dev))
        out["label"].append(torch.tensor(d["label"], dtype=torch.long, device=dev))
        out["kind"].append(remap[torch.tensor(d["kind"], dtype=torch.long, device=dev)])
    return {k: torch.cat(v) for k, v in out.items()}


def auroc(score: torch.Tensor, pos: torch.Tensor) -> float:
    """Area under the ROC curve of ``score`` for the boolean labels ``pos`` (rank statistic; nan for one class)."""
    if pos.all() or (~pos).all():
        return float("nan")
    r = torch.empty_like(score)
    r[score.argsort()] = torch.arange(1, len(score) + 1, device=score.device, dtype=score.dtype)
    n1, n0 = pos.sum().double(), (~pos).sum().double()
    return float((r[pos].double().sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def positive(label: torch.Tensor) -> torch.Tensor:
    return label == LABELS.index("stable")


@torch.no_grad()
def evaluate(model: LabelModel, d: dict, kind_names: list[str]) -> dict:
    """AUROC and accuracy of A on the drops ``d``, mean A per failure label, AUROC per terrain kind."""
    model.eval()
    n = len(d["label"])
    p = torch.cat(
        [model.prob(d["patch"][i : i + EVAL_CHUNK], d["cond"][i : i + EVAL_CHUNK]) for i in range(0, n, EVAL_CHUNK)]
    )
    stable = positive(d["label"])
    res = {"auroc": auroc(p, stable), "acc": float(((p > 0.5) == stable).float().mean()),
           "stable_rate": float(stable.float().mean()), "mean_p": float(p.mean())}  # fmt: skip
    for c, name in enumerate(LABELS[1:], 1):
        m = d["label"] == c
        res[f"p_stable|{name}"] = float(p[m].mean()) if m.any() else float("nan")
    for k, name in enumerate(kind_names):
        m = d["kind"] == k
        if m.any():
            res[f"auroc_{name}"] = auroc(p[m], stable[m])
    model.train()
    return res


def jitter(patch: torch.Tensor, dz: torch.Tensor) -> torch.Tensor:
    """Patches seen from a stance ground off by ``dz`` (n, 1): every height relative to it shifts by -dz."""
    return (patch - dz).clamp(-PATCH_CLAMP, PATCH_CLAMP)


def fit(tr: dict, va: dict, kind_names: list[str], epochs: int, batch: int, lr: float, zref_jitter: float, dev: str):
    """Adam with a cosine learning rate on the cross-entropy of "stable" -> the model and its validation results."""
    model = LabelModel(patch_clamp=PATCH_CLAMP).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    n = tr["label"].shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n, device=dev)
        tot = 0.0
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            patch = tr["patch"][idx]
            if zref_jitter:
                patch = jitter(patch, (torch.rand(len(idx), 1, device=dev) * 2 - 1) * zref_jitter)
            logit = model(patch, tr["cond"][idx])
            loss = F.binary_cross_entropy_with_logits(logit, positive(tr["label"][idx]).float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
        sched.step()
        if ep % 5 == 4 or ep == epochs - 1:
            v = evaluate(model, va, kind_names)
            print(
                f"epoch {ep + 1}: train bce {tot / n:.4f} | val auroc {v['auroc']:.4f} acc {v['acc']:.4f}", flush=True
            )
    res = evaluate(model, va, kind_names)
    if zref_jitter:  # the same validation drops seen through the run-time z_ref error
        g = torch.Generator(device=dev).manual_seed(1)
        dz = (torch.rand(len(va["label"]), 1, device=dev, generator=g) * 2 - 1) * zref_jitter
        res["auroc_jittered"] = evaluate(model, {**va, "patch": jitter(va["patch"], dz)}, kind_names)["auroc"]
    return model, res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "data", nargs="?", default=TRAIN_DATA, help="drop files (scripts/drop_feet.py), comma-separated"
    )
    parser.add_argument("--val", default=VAL_DATA, help="validation drop files (other terrain seeds), comma-separated")
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--zref_jitter", type=float, default=0.05, help="[m] stance-ground error the patches are seen through"
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    dev = args.device
    torch.manual_seed(0)

    kind_names: list[str] = []
    tr = load_drops(args.data, kind_names, dev)
    va = load_drops(args.val, kind_names, dev)
    for d in (tr, va):  # marginal friction
        d["cond"][:, 5] = NOMINAL_COND[5]
    model, res = fit(tr, va, kind_names, args.epochs, args.batch, args.lr, args.zref_jitter, dev)
    print(json.dumps(res, indent=1))
    model.marginal.fill_(True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    ck = {"model": model.state_dict(), "val": res, "data": args.data, "val_data": args.val, "positive": "stable"}
    ck |= {"marginal_mu": True, "zref_jitter": args.zref_jitter, "patch_clamp": PATCH_CLAMP}
    torch.save(ck, args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
