"""PraNet's natural coarse-map errors (res5) vs ground truth, and what each RA stage
does with them. Uses only saved logits and the metric CSVs (no GPU needed).

Run from the repo root:  python scripts/natural_errors.py
Writes outputs/natural_errors/<tag>/natural_errors.csv  (one row per image).
Outcome labels compare Dice before and after a stage, with tolerance eps:
corrected (> +eps), amplified (< -eps), preserved (within eps).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.getcwd())
from jrga.errors import measure  # noqa: E402
from jrga.logits_io import load_probs  # noqa: E402
from jrga.pranet_io import list_pairs, load_mask  # noqa: E402

DATASETS = ["Kvasir", "CVC-ClinicDB", "CVC-300", "CVC-ColonDB", "ETIS-LaribPolypDB"]
STAGES = ["res5_coarse", "res4_after_RA4", "res3_after_RA3", "res2_final"]
SHORT = ["coarse", "ra4", "ra3", "final"]
# (name, input stage, output stage). "total" = coarse map -> final output.
TRANSITIONS = [("ra4", STAGES[0], STAGES[1]), ("ra3", STAGES[1], STAGES[2]),
               ("ra2", STAGES[2], STAGES[3]), ("total", STAGES[0], STAGES[3])]
# PROVISIONAL rule for "a mostly-shifted coarse map" (to be fixed before the main study)
SHIFT_MIN, AREA_RANGE = 0.25, (0.7, 1.4)
QS = [0.1, 0.25, 0.5, 0.75, 0.9, 0.95]


def label_outcome(delta, in_empty, eps):
    lab = np.where(delta > eps, "corrected", np.where(delta < -eps, "amplified", "preserved"))
    return np.where(in_empty, "empty_input", lab)


def outcome_table(df, eps, max_input_dice=None):
    rows = []
    for tag, _, _ in TRANSITIONS:
        d = df[~df[f"in_empty_{tag}"]]
        if max_input_dice is not None:
            d = d[d[f"in_dice_{tag}"] < max_input_dice]
        delta = d[f"delta_{tag}"]
        rows.append({"transition": tag, "n": len(d),
                     "corrected_%": 100 * (delta > eps).mean(),
                     "preserved_%": 100 * (delta.abs() <= eps).mean(),
                     "amplified_%": 100 * (delta < -eps).mean()})
    return pd.DataFrame(rows).set_index("transition").round(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--tag", default="PraNet-19")
    ap.add_argument("--eps", type=float, default=0.02)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    out_root = cfg["out_root"]

    frames = []
    for ds in args.datasets:
        m = pd.read_csv(f"{out_root}/metrics/{args.tag}/{ds}.csv")
        dice = m.pivot(index="name", columns="stage", values="dice")
        empty = m.pivot(index="name", columns="stage", values="pred_empty").astype(bool)
        c = m[m.stage == STAGES[0]].set_index("name")
        man = pd.read_csv(f"{out_root}/logits/{args.tag}/{ds}/manifest.csv").set_index("name")
        rows = []
        for name, _, mask_path in list_pairs(os.path.join(cfg["data_root"], "TestDataset", ds)):
            h, w = int(man.loc[name, "orig_h"]), int(man.loc[name, "orig_w"])
            gt = load_mask(mask_path)
            prob = load_probs(out_root, args.tag, ds, name, h, w)[0]  # coarse map
            row = {"dataset": ds, "name": name, "gt_pct": 100 * gt.sum() / gt.size,
                   **measure(prob > 0.5, gt, prob),
                   "boundary_gap": float(c.loc[name, "iou"] - c.loc[name, "boundary_iou"])}
            for stage, short in zip(STAGES, SHORT):
                row[f"dice_{short}"] = float(dice.loc[name, stage])
            for tag, a, b in TRANSITIONS:
                row[f"in_empty_{tag}"] = bool(empty.loc[name, a])
                row[f"in_dice_{tag}"] = float(dice.loc[name, a])
                row[f"delta_{tag}"] = float(dice.loc[name, b] - dice.loc[name, a])
            rows.append(row)
        frames.append(pd.DataFrame(rows))
        print(ds, len(rows), "images measured")

    df = pd.concat(frames, ignore_index=True)
    for tag, _, _ in TRANSITIONS:
        df[f"out_{tag}"] = label_outcome(df[f"delta_{tag}"].to_numpy(),
                                         df[f"in_empty_{tag}"].to_numpy(), args.eps)
    df["shift_like"] = (df.shift_frac > SHIFT_MIN) & df.main_piece_area_ratio.between(*AREA_RANGE)
    out_dir = f"{out_root}/natural_errors/{args.tag}"
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(f"{out_dir}/natural_errors.csv", index=False)

    ne = df[~df.in_empty_total]
    print(f"\n{len(ne)} of {len(df)} images have a non-empty coarse map. "
          "Error sizes of those maps (quantiles):")
    cols = ["shift_frac", "pred_area_ratio", "missed_frac", "stray_area_ratio", "n_pieces","uncertain_in_gt","shift_frac_all",
            "boundary_gap", "mean_prob_in_pred", "mean_prob_in_gt", "dice_coarse"]
    print(ne[cols].quantile(QS).T.round(2))
    print(f"\nWhat each stage does, eps={args.eps} (Dice vs the stage's own input), all datasets:")
    print(outcome_table(df, args.eps))
    print("\nSame, only where the input Dice is below 0.9 (room to improve):")
    print(outcome_table(df, args.eps, max_input_dice=0.9))
    print("\nSensitivity to eps (coarse -> final, all non-empty):")
    for e in (0.01, 0.02, 0.05):
        print(f"eps={e}:", outcome_table(df, e).loc["total"].to_dict())
    print("\nCoarse -> final by dataset:")
    for ds in args.datasets:
        print(ds, outcome_table(df[df.dataset == ds], args.eps).loc["total"].to_dict())
    s = df[df.shift_like]
    print(f"\nShift-like maps (main piece displaced > {SHIFT_MIN} polyp widths, main piece of "
          f"roughly the right size): {len(s)} images, {int((s.n_pieces == 1).sum())} with no extra pieces.")
    print("Their coarse->final outcomes:", s.out_total.value_counts().to_dict())
    print("By dataset:", s.dataset.value_counts().to_dict())
    ex = s.sort_values("shift_frac", ascending=False)
    print(ex[["dataset", "name", "shift_frac", "main_piece_area_ratio", "n_pieces",
              "dice_coarse", "dice_final"]].head(12).round(2).to_string(index=False))
    ex.to_csv(f"{out_dir}/shift_like_examples.csv", index=False)
    print("Saved", f"{out_dir}/natural_errors.csv")


if __name__ == "__main__":
    main()