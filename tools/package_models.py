"""Build the model release tarball (maintainers only).

Copies the trained models under their release names, rewrites the model paths saved inside each policy checkpoint to
those names (so evaluation and export find them under data/models/), removes the machine names from the checkpoints'
records, writes SHA256SUMS and packs everything into sole_models_<tag>.tar.gz for the GitHub release.

    python tools/package_models.py --tag v1.0 --policy_sole RUN/ckpt_026000.pt --policy_sole_g1 RUN/ckpt_003000.pt \
        --policy_heights_only RUN/ckpt_026000.pt --encoder_sole ENC/model.pt --encoder_heights_only ENC/model.pt \
        --label_model LABEL.pt --bundle_sole_g1 deploy/sole_g1 --out dist/
"""

import argparse
import hashlib
import json
import os
import shutil
import tarfile

import torch

ENCODER_OF = {
    "policy_sole": "encoder_sole",
    "policy_sole_g1": "encoder_sole",
    "policy_heights_only": "encoder_heights_only",
}


def drop_paths(paths: str) -> str:
    """The drop files' names in this release (data/drops/{realistic,complex}_s<seed>.npz)."""
    out = []
    for p in paths.split(","):
        base = os.path.basename(p).replace("drops_real_", "realistic_").replace("drops_cx_", "complex_")
        out.append(f"data/drops/{base}")
    return ",".join(out)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    for name in (
        "policy_sole",
        "policy_sole_g1",
        "policy_heights_only",
        "encoder_sole",
        "encoder_heights_only",
        "label_model",
    ):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--bundle_sole_g1", required=True, help="the exported robot bundle of policy_sole_g1")
    ap.add_argument("--out", default="dist")
    a = ap.parse_args()
    stage = os.path.join(a.out, "stage")
    models = os.path.join(stage, "models")
    os.makedirs(models, exist_ok=True)
    label = torch.load(a.label_model, map_location="cpu", weights_only=False)
    label["data"], label["val_data"] = drop_paths(label["data"]), drop_paths(label["val_data"])
    torch.save(label, os.path.join(models, "label_model.pt"))
    for name in ("encoder_sole", "encoder_heights_only"):
        enc = torch.load(getattr(a, name), map_location="cpu", weights_only=False)
        ea = enc["args"]
        ea.update(
            data=drop_paths(ea["data"]),
            val=drop_paths(ea["val"]),
            stab="data/models/label_model.pt",
            out_dir="runs/encoder",
            name=name.removeprefix("encoder_"),
        )
        if ea.get("init"):
            ea["init"] = f"runs/encoder/{ea['name']}_s1/model.pt"
        torch.save(enc, os.path.join(models, f"{name}.pt"))
    for name, enc in ENCODER_OF.items():
        ck = torch.load(getattr(a, name), map_location="cpu", weights_only=False)
        ck["args"]["perception_model"] = f"data/models/{enc}.pt"
        ck["args"]["stability"] = "data/models/label_model.pt"
        ck["args"].pop("log_dir", None)
        ck["args"].pop("resume", None)
        ck["args"]["init"] = "data/models/policy_sole.pt" if ck["args"].get("init") else None
        prov = ck.get("provenance", {})
        prov.pop("host", None)
        prov.update(perception_model=ck["args"]["perception_model"], stability=ck["args"]["stability"])
        torch.save(ck, os.path.join(models, f"{name}.pt"))
    bundle = os.path.join(models, "bundle_sole_g1")
    shutil.copytree(a.bundle_sole_g1, bundle, dirs_exist_ok=True)
    # the bundle's meta.json names its sources by the export machine's paths: name the released files instead
    meta = json.load(open(os.path.join(bundle, "meta.json")))
    meta["source"].update(
        policy="data/models/policy_sole_g1.pt",
        policy_sha256=sha256(os.path.join(models, "policy_sole_g1.pt")),
        perception="data/models/encoder_sole.pt",
        perception_sha256=sha256(os.path.join(models, "encoder_sole.pt")),
    )
    if "task" in meta:
        meta["task"]["stability_source"] = "data/models/label_model.pt"
    json.dump(meta, open(os.path.join(bundle, "meta.json"), "w"), indent=1)
    with open(os.path.join(models, "SHA256SUMS"), "w") as f:
        for root, _, files in sorted(os.walk(models)):
            for fn in sorted(files):
                if fn != "SHA256SUMS":
                    p = os.path.join(root, fn)
                    f.write(f"{sha256(p)}  models/{os.path.relpath(p, models)}\n")
    tar = os.path.join(a.out, f"sole_models_{a.tag}.tar.gz")
    with tarfile.open(tar, "w:gz") as t:
        t.add(models, arcname="models")
    print(f"{tar}: {os.path.getsize(tar) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
