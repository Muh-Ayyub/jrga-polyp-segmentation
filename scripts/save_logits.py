"""Save raw logits of all four PraNet stage outputs: one float16 .npy per image.

Run from the repo root:  python scripts/save_logits.py
Array layout per image: (4, 352, 352) in the official return order
(res5 = coarse PPD map, res4 = after RA4, res3 = after RA3, res2 = final).
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import torch
import yaml
from PIL import Image

sys.path.insert(0, os.getcwd())
from jrga.pranet_io import build_pranet, list_pairs, load_image  # noqa: E402

DATASETS = ["Kvasir", "CVC-ClinicDB", "CVC-300", "CVC-ColonDB", "ETIS-LaribPolypDB"]
STAGES = ["res5_coarse", "res4_after_RA4", "res3_after_RA3", "res2_final"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(*cmd):
    return subprocess.check_output(["git", *cmd]).decode().strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--tag", default="PraNet-19")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    out_root = os.path.join(cfg["out_root"], "logits", args.tag)
    os.makedirs(out_root, exist_ok=True)

    torch.backends.cudnn.deterministic = True
    model = build_pranet(cfg["weights"])

    counts = {}
    for ds in args.datasets:
        pairs = list_pairs(os.path.join(cfg["data_root"], "TestDataset", ds))
        ds_out = os.path.join(out_root, ds)
        os.makedirs(ds_out, exist_ok=True)
        rows = []
        for name, img_path, _ in pairs:
            x = load_image(img_path).cuda()
            with torch.no_grad():
                logits = torch.cat(model(x), dim=1)[0]  # (4, 352, 352)
            arr = logits.cpu().numpy().astype(np.float16)
            assert np.isfinite(arr).all(), f"non-finite logits in {name}"
            np.save(os.path.join(ds_out, os.path.splitext(name)[0] + ".npy"), arr)
            w, h = Image.open(img_path).size
            rows.append((name, h, w))
        with open(os.path.join(ds_out, "manifest.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["name", "orig_h", "orig_w"])
            writer.writerows(rows)
        counts[ds] = len(rows)
        print(ds, len(rows), "images saved")

    meta = {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "weights": cfg["weights"],
        "weights_sha256": sha256(cfg["weights"]),
        "torch": torch.__version__,
        "stages": STAGES,
        "dtype": "float16",
        "counts": counts,
    }
    with open(os.path.join(out_root, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("meta written:", meta["git_commit"][:7], "dirty =", meta["git_dirty"])


if __name__ == "__main__":
    main()