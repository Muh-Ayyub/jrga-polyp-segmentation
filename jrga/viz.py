"""Browse test images next to PraNet's predictions (used to choose pilot images)."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from jrga.pranet_io import load_mask


def _probs(out_root, tag, ds, name, h, w):
    """All four stages as probabilities at original size, from the saved logits."""
    stem = os.path.splitext(name)[0]
    lg = np.load(f"{out_root}/logits/{tag}/{ds}/{stem}.npy").astype(np.float32)
    x = F.interpolate(torch.from_numpy(lg).unsqueeze(0), size=(h, w),
                      mode="bilinear", align_corners=False)
    return torch.sigmoid(x)[0].numpy()


def table(ds, out_root="outputs", tag="PraNet-19"):
    """One row per image: size, original dimensions and Dice at each stage."""
    m = pd.read_csv(f"{out_root}/metrics/{tag}/{ds}.csv")
    t = pd.read_csv(f"{out_root}/logits/{tag}/{ds}/manifest.csv").set_index("name")
    t = t.join(m.pivot(index="name", columns="stage", values="dice"))
    gt_area = m[m.stage == "res2_final"].set_index("name")["gt_area"]
    t["gt_pct"] = 100 * gt_area / (t["orig_h"] * t["orig_w"])
    return t.reset_index()


def candidates(ds, n=20, min_dice=0.5, **kw):
    """n images spread evenly from the smallest to the largest polyp,
    keeping only those PraNet found (coarse and final Dice >= min_dice)."""
    t = table(ds, **kw)
    t = t[(t.res5_coarse >= min_dice) & (t.res2_final >= min_dice)].sort_values("gt_pct")
    idx = np.linspace(0, len(t) - 1, min(n, len(t))).round().astype(int)
    return t.iloc[idx].reset_index(drop=True)


def contact_sheet(ds, rows, data_root="data", out_root="outputs", tag="PraNet-19", ncols=4):
    nrows = int(np.ceil(len(rows) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.4 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for i, r in rows.iterrows():
        stem = os.path.splitext(r["name"])[0]
        img = Image.open(f"{data_root}/TestDataset/{ds}/images/{r['name']}").convert("RGB")
        gt = load_mask(f"{data_root}/TestDataset/{ds}/masks/{stem}.png")
        pred = _probs(out_root, tag, ds, r["name"], r["orig_h"], r["orig_w"])[0] > 0.5
        axes[i].imshow(img)
        for mask, color in ((gt, "lime"), (pred, "red")):
            if mask.any():
                axes[i].contour(mask.astype(float), levels=[0.5], colors=color, linewidths=1.2)
        axes[i].set_title(f"#{i}  size {r['gt_pct']:.1f}%  coarse Dice {r['res5_coarse']:.2f}",
                          fontsize=9)
    plt.tight_layout()
    plt.show()