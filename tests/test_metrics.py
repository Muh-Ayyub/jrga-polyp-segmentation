import numpy as np
import pytest

from jrga.metrics import all_metrics, boundary_iou, dice, hd95, iou


def square(top, left, size, shape=(60, 60)):
    m = np.zeros(shape, dtype=bool)
    m[top:top + size, left:left + size] = True
    return m


def test_identical_masks_are_perfect():
    a = square(10, 10, 20)
    m = all_metrics(a, a)
    assert m["dice"] == 1 and m["iou"] == 1 and m["boundary_iou"] == 1 and m["hd95"] == 0


def test_disjoint_masks_score_zero():
    a, b = square(2, 2, 10), square(40, 40, 10)
    assert dice(a, b) == 0 and iou(a, b) == 0 and boundary_iou(a, b) == 0


def test_known_overlap_values():
    a, b = square(10, 10, 10), square(10, 15, 10)  # overlap = 50 of 100 pixels each
    assert dice(a, b) == pytest.approx(0.5)
    assert iou(a, b) == pytest.approx(1 / 3)


def test_hd95_of_a_shifted_square_equals_the_shift():
    a, b = square(10, 10, 20), square(10, 13, 20)  # shifted 3 pixels sideways
    assert hd95(a, b) == pytest.approx(3.0, abs=0.01)


def test_empty_prediction_gets_the_image_diagonal():
    gt = square(10, 10, 20)
    empty = np.zeros_like(gt)
    m = all_metrics(empty, gt)
    assert m["pred_empty"] == 1 and m["dice"] == 0 and m["iou"] == 0
    assert m["hd95"] == pytest.approx(np.hypot(60, 60))


def test_both_empty_is_perfect_and_does_not_crash():
    e = np.zeros((60, 60), dtype=bool)
    m = all_metrics(e, e)
    assert m["dice"] == 1 and m["hd95"] == 0