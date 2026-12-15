"""Accuracy measurement: matching, AP, precision/recall."""
import numpy as np

from futbol.evaluate import average_precision, iou_matrix, match, precision_recall, wilson

A, B, FAR = [0, 0, 10, 10], [20, 0, 30, 10], [100, 100, 110, 110]


def _p(boxes, conf):
    return np.array(boxes, float).reshape(-1, 4), np.array(conf, float)


def test_iou_matrix():
    m = iou_matrix([A], [A, [5, 0, 15, 10], B])
    assert np.allclose(m[0], [1.0, 1 / 3, 0.0])


def test_perfect_and_duplicate():
    gts = {"i": np.array([A, B], float)}
    m = match({"i": _p([A, B], [0.9, 0.8])}, gts, 0.5)
    assert average_precision(m) == 1.0
    m = match({"i": _p([A, A], [0.9, 0.8])}, gts, 0.5)      # duplicate detection: one is a false positive
    r = precision_recall(m, 0.3)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 1)


def test_ap_with_false_positive_first():
    gts = {"i": np.array([A], float)}
    m = match({"i": _p([FAR, A], [0.9, 0.5])}, gts, 0.5)
    assert np.isclose(average_precision(m), 0.5)
    assert precision_recall(m, 0.6)["recall"] == 0.0         # the threshold removes the correct prediction
    assert precision_recall(m, 0.4)["precision"] == 0.5


def test_ap_partial_recall_101_points():
    gts = {"i": np.array([A, B], float)}
    m = match({"i": _p([A], [0.9])}, gts, 0.5)
    assert np.isclose(average_precision(m), 51 / 101)        # 51 points between 0 and 0.50


def test_ignored_ground_truth_counts_neither_way():
    gts = {"i": np.array([A, B], float)}
    m = match({"i": _p([A, B], [0.9, 0.8])}, gts, 0.5, ignore={"i": np.array([False, True])})
    r = precision_recall(m, 0.3)
    assert (r["tp"], r["fp"], r["n_gt"]) == (1, 0, 1)


def test_missing_images_and_wilson():
    m = match({"x": _p([A], [0.9])}, {"y": np.array([A], float)}, 0.5)
    r = precision_recall(m, 0.3)
    assert (r["tp"], r["fp"], r["fn"]) == (0, 1, 1)
    lo, hi = wilson(15, 35)
    assert 0.27 < lo < 0.29 and 0.58 < hi < 0.60
