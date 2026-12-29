import numpy as np
import pytest

from jrga.errors import measure


def square(top, left, size, shape=(100, 100)):
    m = np.zeros(shape, dtype=bool)
    m[top:top + size, left:left + size] = True
    return m


def test_shifted_square():
    gt, pred = square(20, 20, 20), square(20, 30, 20)  # moved 10 px sideways
    r = measure(pred, gt, pred * 0.9)
    assert r["shift_frac"] == pytest.approx(10 / np.sqrt(4 * 400 / np.pi))
    assert r["pred_area_ratio"] == pytest.approx(1.0)
    assert r["missed_frac"] == pytest.approx(0.5)
    assert r["n_pieces"] == 1 and r["stray_area_ratio"] == 0


def test_stray_blob_is_counted():
    gt = square(20, 20, 20)
    pred = gt | square(80, 80, 5)  # extra piece far from the polyp
    r = measure(pred, gt, pred * 0.9)
    assert r["n_pieces"] == 2
    assert r["stray_area_ratio"] == pytest.approx(25 / 400)
    assert r["shift_frac"] < 0.2


def test_empty_prediction():
    gt = square(20, 20, 20)
    pred = np.zeros_like(gt)
    r = measure(pred, gt, pred * 0.0)
    assert r["n_pieces"] == 0 and r["missed_frac"] == 1.0 and np.isnan(r["shift_frac"])
    
def test_stray_blob_does_not_fake_a_shift():
    gt = square(20, 20, 20)
    pred = gt | square(80, 80, 10)  # perfectly placed polyp plus a far-away blob
    r = measure(pred, gt, pred * 0.9)
    assert r["shift_frac"] == pytest.approx(0.0)
    assert r["shift_frac_all"] > 0.5  # the old whole-prediction measure is fooled