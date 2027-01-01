import numpy as np
import pytest
from scipy.ndimage import label

from jrga.corruptions import enlarge, remove_region


def blob(size=10, top=15, left=15, shape=(44, 44), pos=8.0, neg=-9.0):
    m = np.full(shape, neg, dtype=np.float32)
    m[top:top + size, left:left + size] = pos
    return m


def test_remove_region_erases_the_requested_share_of_polyp_cells_only():
    m = blob()
    original = m.copy()
    out, info = remove_region(m, 0.4, np.random.default_rng(0))
    assert np.array_equal(m, original)                  # the input is never modified
    changed = out != m
    assert changed.sum() == 40 and info["actual_share"] == pytest.approx(0.4)
    assert (m[changed] > 0).all()                       # only polyp cells were erased
    assert (out[changed] == -9.0).all()                 # erased cells look like background
    assert (out > 0).sum() == 60


def test_remove_region_is_reproducible_and_seed_dependent():
    m = blob()
    a, _ = remove_region(m, 0.5, np.random.default_rng(3))
    b, _ = remove_region(m, 0.5, np.random.default_rng(3))
    c, _ = remove_region(m, 0.5, np.random.default_rng(4))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_enlarge_hits_the_requested_area_and_stays_in_one_piece():
    m = blob()
    out, info = enlarge(m, 2.0, np.random.default_rng(0))
    assert (out > 0).sum() == 200 and info["actual_ratio"] == pytest.approx(2.0)
    assert label(out > 0)[1] == 1                       # still one connected region
    assert ((out > 0) >= (m > 0)).all()                 # nothing of the original polyp is lost
    new = (out > 0) & ~(m > 0)
    assert (out[new] == 8.0).all()                      # new cells are as confident as the polyp
    assert (out[~(out > 0)] == -9.0).all()              # the rest of the background is untouched


def test_enlarge_with_ratio_of_one_changes_nothing():
    m = blob()
    out, info = enlarge(m, 1.0, np.random.default_rng(0))
    assert np.array_equal(out, m) and info["added_cells"] == 0