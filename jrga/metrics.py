"""Segmentation metrics on binary masks (numpy bool arrays, original resolution)."""
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def dice(pred, gt):
    total = pred.sum() + gt.sum()
    if total == 0:
        return 1.0  # both empty: perfect agreement
    return float(2.0 * np.logical_and(pred, gt).sum() / total)


def iou(pred, gt):
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(pred, gt).sum() / union)


def _inner_band(mask, d):
    """Mask pixels within d pixels of the mask's contour (image border = outside)."""
    padded = np.pad(mask, 1, constant_values=False)
    dist = distance_transform_edt(padded)  # distance to nearest background pixel
    return (padded & (dist <= d))[1:-1, 1:-1]


def boundary_iou(pred, gt, ratio=0.02):
    """IoU restricted to a band along the contours. Band width = ratio * image diagonal
    (at least 1 pixel). The ratio is a provisional choice, to be fixed in the methodology."""
    diag = float(np.hypot(*gt.shape))
    d = max(1, int(round(ratio * diag)))
    band_p, band_g = _inner_band(pred, d), _inner_band(gt, d)
    union = np.logical_or(band_p, band_g).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(band_p, band_g).sum() / union)


def _surface(mask):
    """Contour pixels: mask pixels that touch background (image border = background)."""
    return mask & ~binary_erosion(mask, border_value=0)


def hd95(pred, gt):
    """95th percentile of symmetric surface distances, in pixels.
    If exactly one mask is empty, returns the image diagonal; if both are empty, 0."""
    diag = float(np.hypot(*gt.shape))
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return diag
    sp, sg = _surface(pred), _surface(gt)
    dist_to_g = distance_transform_edt(~sg)  # distance of every pixel to GT contour
    dist_to_p = distance_transform_edt(~sp)
    return float(np.percentile(np.concatenate([dist_to_g[sp], dist_to_p[sg]]), 95))


def all_metrics(pred, gt, boundary_ratio=0.02):
    return {
        "dice": dice(pred, gt),
        "iou": iou(pred, gt),
        "boundary_iou": boundary_iou(pred, gt, boundary_ratio),
        "hd95": hd95(pred, gt),
        "pred_empty": int(not pred.any()),
        "pred_area": int(pred.sum()),
        "gt_area": int(gt.sum()),
    }