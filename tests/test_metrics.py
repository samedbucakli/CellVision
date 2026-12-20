import unittest

import numpy as np

from cellvision.metrics import evaluate
from cellvision.experiment import summarize


class MetricsTests(unittest.TestCase):
    def test_partial_overlap(self):
        scores = evaluate(np.array([[4, 4, 9, 0]]), np.array([[0, 0, 7, 7]]))
        self.assertEqual(scores, dict(reference=2, predicted=1, error=1, iou=1/4, dice=2/5))

    def test_split_keeps_foreground(self):
        scores = evaluate(np.array([[1, 1]]), np.array([[2, 3]]))
        self.assertEqual(scores, dict(reference=1, predicted=2, error=1, iou=1, dice=1))

    def test_empty_foreground(self):
        empty = np.zeros((2, 2), int)
        self.assertEqual(evaluate(empty, empty),
                         dict(reference=0, predicted=0, error=0, iou=1, dice=1))
        for a, b in ((empty, empty + 1), (empty + 1, empty)):
            scores = evaluate(a, b)
            self.assertEqual((scores["iou"], scores["dice"], scores["error"]), (0, 0, 1))

    def test_invalid_labels(self):
        for bad in (np.array([1]), np.array([[-1]]), np.array([[0.5]]), np.ones((2, 1), int)):
            with self.assertRaises(ValueError):
                evaluate(np.array([[1]]), bad)

    def test_mean_absolute_error(self):
        rows = []
        for cc, ws in ((1, 2), (3, 4)):
            rows.append(dict(reference=2, cc_predicted=cc, ws_predicted=ws,
                             cc_error=abs(cc-2), ws_error=abs(ws-2),
                             cc_iou=1, ws_iou=1, cc_dice=1, ws_dice=1, cc_ms=1, ws_ms=2))
        a, b = summarize(rows)
        self.assertEqual((a["predicted"], b["predicted"]), (2, 3))
        self.assertEqual((a["error"], b["error"]), (1, 1))
