"""Measure how a predicted mask is wrong, relative to the ground truth."""
import numpy as np
from scipy.ndimage import center_of_mass, label


def measure(pred, gt, prob):
    """pred, gt: bool masks. prob: the probability map that pred was thresholded from.
    Sizes are relative to the polyp itself so small and large polyps are comparable."""
    g_area, p_area = int(gt.sum()), int(pred.sum())
    assert g_area > 0, "ground truth is empty"
    width = float(np.sqrt(4.0 * g_area / np.pi))  # diameter of a circle with the polyp's area
    out = {
        "gt_width": width,
        "pred_area_ratio": p_area / g_area,                        # <1 too small, >1 too big
        "missed_frac": float((gt & ~pred).sum() / g_area),         # share of the polyp not found
        "mean_prob_in_gt": float(prob[gt].mean()),                 # how sure the map is on the polyp
    }
    if p_area == 0:
        out.update(shift_frac=np.nan, n_pieces=0, stray_area_ratio=0.0, mean_prob_in_pred=np.nan)
        return out
    cg = np.array(center_of_mass(gt.astype(float)))
    cp = np.array(center_of_mass(pred.astype(float)))
    lab, n = label(pred)                                           # separate pieces of the prediction
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    touching_gt = np.bincount(lab[gt], minlength=n + 1)
    stray = int(sizes[1:][touching_gt[1:] == 0].sum())             # pieces that do not touch the polyp
    out.update(
        shift_frac=float(np.linalg.norm(cp - cg) / width),         # centre displacement / polyp width
        n_pieces=int(n),
        stray_area_ratio=stray / g_area,
        mean_prob_in_pred=float(prob[pred].mean()),
    )
    return out