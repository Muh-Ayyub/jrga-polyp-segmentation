"""Per-image, per-stage metrics from saved logits (raw probabilities, threshold 0.5).

Run from the repo root:  python scripts/eval_stages.py --datasets Kvasir
Writes outputs/metrics/<tag>/<dataset>.csv  (one row per image and stage).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, os.getcwd())
from jrga.metrics import all_metrics  # noqa: E402
from jrga.pranet_io import list_pairs, load_mask  # noqa: E402

DATASETS = ["Kvasir", "CVC-ClinicDB", "CVC-300", "CVC-ColonDB", "ETIS-LaribPolypDB"]
STAGES = ["res5_coarse", "res4_after_RA4", "res3_after_RA3", "res2_final"]


def probs_at_original_size(logits16, h, w):
    """(4, 352, 352) float16 logits -> (4, h, w) float32 probabilities."""
    x = torch.from_numpy(logits16.astype(np.float32)).unsqueeze(0)
    x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
    return torch.sigmoid(x)[0].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--tag", default="PraNet-19")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--boundary-ratio", type=float, default=0.02)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    logit_dir = os.path.join(cfg["out_root"], "logits", args.tag)
    out_dir = os.path.join(cfg["out_root"], "metrics", args.tag)
    os.makedirs(out_dir, exist_ok=True)

    for ds in args.datasets:
        manifest = pd.read_csv(os.path.join(logit_dir, ds, "manifest.csv"))
        masks = {n: mp for n, _, mp in
                 list_pairs(os.path.join(cfg["data_root"], "TestDataset", ds))}
        rows, t0 = [], time.time()
        for _, r in manifest.iterrows():
            gt = load_mask(masks[r["name"]])
            assert gt.shape == (r["orig_h"], r["orig_w"]), r["name"]
            stem = os.path.splitext(r["name"])[0]
            logits = np.load(os.path.join(logit_dir, ds, stem + ".npy"))
            probs = probs_at_original_size(logits, r["orig_h"], r["orig_w"])
            for s, stage in enumerate(STAGES):
                m = all_metrics(probs[s] > args.thr, gt, args.boundary_ratio)
                rows.append({"dataset": ds, "name": r["name"], "stage": stage, **m})
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(out_dir, ds + ".csv"), index=False)

        summ = df.groupby("stage", sort=False)[["dice", "iou", "boundary_iou", "hd95"]].mean()
        summ["empty_rate"] = df.groupby("stage", sort=False)["pred_empty"].mean()
        print(f"\n{ds}: {len(manifest)} images, {time.time() - t0:.0f}s")
        print(summ.round(3))

    meta = {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
            "threshold": args.thr, "boundary_ratio": args.boundary_ratio,
            "datasets": args.datasets}
    with open(os.path.join(out_dir, "eval_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()