"""Measure how a predicted mask is wrong, relative to the ground truth."""
import numpy as np
from scipy.ndimage import center_of_mass, label


def _com(mask):
    return np.array(center_of_mass(mask.astype(float)))


def measure(pred, gt, prob):
    """pred, gt: bool masks. prob: the probability map that pred was thresholded from.

    Sizes are relative to the polyp itself so small and large polyps are comparable.
    The ground truth may contain several polyps. shift_frac compares the MAIN piece of
    the prediction (the piece overlapping the ground truth most) with the single true
    polyp it overlaps most, in units of that polyp's width. It is NaN when no piece of
    the prediction touches any polyp (that is a miss, not a shift).
    shift_frac_all (whole prediction vs whole ground truth) is kept only for comparison."""
    g_area, p_area = int(gt.sum()), int(pred.sum())
    assert g_area > 0, "ground truth is empty"
    width = float(np.sqrt(4.0 * g_area / np.pi))  # diameter of a circle with the polyp's area
    gt_lab, n_gt = label(gt)
    out = {
        "gt_width": width,
        "n_gt_polyps": int(n_gt),
        "pred_area_ratio": p_area / g_area,                        # <1 too small, >1 too big
        "missed_frac": float((gt & ~pred).sum() / g_area),         # share of the polyp not found
        "mean_prob_in_gt": float(prob[gt].mean()),                 # average over the whole polyp
        "uncertain_in_gt": float(((prob > 0.2) & (prob < 0.8))[gt].mean()),  # share of polyp pixels the map is unsure about
    }
    if p_area == 0:
        out.update(shift_frac=np.nan, shift_frac_all=np.nan, main_piece_area_ratio=np.nan,
                   n_pieces=0, stray_area_ratio=0.0, mean_prob_in_pred=np.nan)
        return out
    lab, n = label(pred)                                           # separate pieces of the prediction
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    overlap = np.bincount(lab[gt], minlength=n + 1)                # pixels of each piece inside the polyp
    stray = int(sizes[1:][overlap[1:] == 0].sum())                 # pieces that do not touch any polyp
    shift, main_ratio = np.nan, np.nan
    if overlap[1:].max() > 0:
        main_mask = lab == int(np.argmax(overlap[1:]) + 1)
        hit = np.bincount(gt_lab[main_mask], minlength=n_gt + 1)   # which true polyp does it cover?
        hit[0] = 0                                                 # label 0 is background
        target = gt_lab == int(np.argmax(hit))
        t_area = int(target.sum())
        t_width = float(np.sqrt(4.0 * t_area / np.pi))
        shift = float(np.linalg.norm(_com(main_mask) - _com(target)) / t_width)
        main_ratio = float(main_mask.sum() / t_area)
    out.update(
        shift_frac=shift,
        shift_frac_all=float(np.linalg.norm(_com(pred) - _com(gt)) / width),
        main_piece_area_ratio=main_ratio,
        n_pieces=int(n),
        stray_area_ratio=stray / g_area,
        mean_prob_in_pred=float(prob[pred].mean()),
    )
    return out