"""Synthetic corruptions of the PPD (coarse) map, applied on its native 44x44 logit grid.

A map is a 2-D numpy array of LOGITS (positive = polyp). "Polyp cells" are cells with
logit > 0, i.e. probability > 0.5. The corruptions only touch the map, never the image.
Each function returns (corrupted_map, info); info records what was actually done,
because on a coarse grid a requested share or ratio can only be met approximately.
"""
import numpy as np
from scipy.ndimage import binary_dilation


def _background_level(logits):
    """Typical logit of the cells the map calls background (median over logit <= 0)."""
    bg = logits[logits <= 0]
    return float(np.median(bg)) if bg.size else -10.0


def remove_region(logits, share, rng):
    """Erase one contiguous chunk holding `share` of the polyp cells.

    Draw a random direction, order the polyp cells by how far along that direction
    they lie, and set the first round(share * n) of them to the background level.
    The result is a polyp with one side cut away by a straight line."""
    out = logits.copy()  # never modify the caller's map
    pos = logits > 0
    n = int(pos.sum())
    k = int(round(share * n))
    if n == 0 or k == 0:
        return out, {"requested_share": share, "removed_cells": 0, "actual_share": 0.0}
    angle = rng.uniform(0, 2 * np.pi)
    direction = np.array([np.sin(angle), np.cos(angle)])  # (row, column) components
    rows, cols = np.nonzero(pos)
    order = np.argsort(rows * direction[0] + cols * direction[1], kind="stable")
    chosen = order[:k]
    out[rows[chosen], cols[chosen]] = _background_level(logits)
    return out, {"requested_share": share, "removed_cells": k, "actual_share": k / n}


def enlarge(logits, area_ratio, rng):
    """Grow the polyp region outward until it covers `area_ratio` times its area.

    The region grows one ring of cells at a time (4-neighbour dilation); in the last ring
    only a random subset is added so the target area is hit exactly. New cells get the
    median logit of the original polyp cells: the map is as sure about the halo as it is
    about the polyp, as natural PraNet maps are about their mistakes."""
    out = logits.copy()
    pos = logits > 0
    n = int(pos.sum())
    target = int(round(area_ratio * n))
    if n == 0 or target <= n:
        return out, {"requested_ratio": area_ratio, "added_cells": 0, "actual_ratio": 1.0}
    fill = float(np.median(logits[pos]))
    grown = pos.copy()
    while int(grown.sum()) < target:
        ring = binary_dilation(grown) & ~grown      # cells touching the region from outside
        if not ring.any():                          # the region already fills the grid
            break
        need = target - int(grown.sum())
        if int(ring.sum()) > need:                  # last ring: keep a random subset
            cells = np.flatnonzero(ring)
            keep = rng.choice(cells, size=need, replace=False)
            ring = np.zeros(ring.size, dtype=bool)
            ring[keep] = True
            ring = ring.reshape(grown.shape)
        grown |= ring
    out[grown & ~pos] = fill
    added = int((grown & ~pos).sum())
    return out, {"requested_ratio": area_ratio, "added_cells": added,
                 "actual_ratio": (n + added) / n}