"""Measure how a predicted mask is wrong, relative to the ground truth."""
import numpy as np
from scipy.ndimage import center_of_mass, label


def measure(pred, gt, prob):
    """pred, gt: bool masks. prob: the probability map that pred was thresholded from.
    Sizes are relative to the polyp itself so small and large polyps are comparable.
    shift_frac is measured on the MAIN piece of the prediction (the piece overlapping the
    polyp most), so a stray blob elsewhere cannot fake a shift; shift_frac_all uses the
    whole prediction."""
    g_area, p_area = int(gt.sum()), int(pred.sum())
    assert g_area > 0, "ground truth is empty"
    width = float(np.sqrt(4.0 * g_area / np.pi))  # diameter of a circle with the polyp's area
    out = {
        "gt_width": width,
        "pred_area_ratio": p_area / g_area,                        # <1 too small, >1 too big
        "missed_frac": float((gt & ~pred).sum() / g_area),         # share of the polyp not found
        "mean_prob_in_gt": float(prob[gt].mean()),                 # average over the whole polyp
        "uncertain_in_gt": float(((prob > 0.2) & (prob < 0.8))[gt].mean()),  # share of polyp pixels the map is unsure about
    }
    if p_area == 0:
        out.update(shift_frac=np.nan, shift_frac_all=np.nan, main_piece_area_ratio=np.nan,
                   n_pieces=0, stray_area_ratio=0.0, mean_prob_in_pred=np.nan)
        return out
    cg = np.array(center_of_mass(gt.astype(float)))
    cp = np.array(center_of_mass(pred.astype(float)))
    lab, n = label(pred)                                           # separate pieces of the prediction
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    overlap = np.bincount(lab[gt], minlength=n + 1)                # pixels of each piece inside the polyp
    stray = int(sizes[1:][overlap[1:] == 0].sum())                 # pieces that do not touch the polyp
    main = int(np.argmax(overlap[1:]) + 1) if overlap[1:].max() > 0 else int(np.argmax(sizes[1:]) + 1)
    cm = np.array(center_of_mass((lab == main).astype(float)))
    out.update(
        shift_frac=float(np.linalg.norm(cm - cg) / width),         # main-piece centre displacement / polyp width
        shift_frac_all=float(np.linalg.norm(cp - cg) / width),
        main_piece_area_ratio=float(sizes[main] / g_area),
        n_pieces=int(n),
        stray_area_ratio=stray / g_area,
        mean_prob_in_pred=float(prob[pred].mean()),
    )
    return out