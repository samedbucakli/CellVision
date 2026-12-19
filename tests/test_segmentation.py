import unittest

import cv2
import numpy as np

from cellvision.segmentation import connected_components, watershed


class SegmentationTests(unittest.TestCase):
    def check_result(self, mask, method, expected):
        original = mask.copy()
        result = method(mask)
        np.testing.assert_array_equal(mask, original)
        self.assertEqual(result.count, expected)
        self.assertEqual(result.labels.dtype, np.int32)
        np.testing.assert_array_equal(result.labels > 0, mask == 255)
        self.assertTrue(np.all(result.labels[mask == 0] == 0))
        self.assertEqual(result.areas.sum(), np.count_nonzero(mask))
        for i, area in enumerate(result.areas, start=1):
            self.assertGreater(area, 0)
            self.assertEqual(area, np.count_nonzero(result.labels == i))
        return result

    def test_empty(self):
        for method in (connected_components, watershed):
            self.check_result(np.zeros((30, 40), np.uint8), method, 0)

    def test_single_flat_peak_and_image_border(self):
        for method in (connected_components, watershed):
            self.check_result(np.full((32, 48), 255, np.uint8), method, 1)

    def test_separate_including_small_neighbor(self):
        mask = np.zeros((60, 80), np.uint8)
        cv2.circle(mask, (20, 25), 14, 255, -1)
        mask[25, 36] = 255
        mask[:8, 65:] = 255
        for method in (connected_components, watershed):
            result = self.check_result(mask, method, 3)
            self.assertEqual(sorted(result.areas), [1, 120, 613])

    def test_touching_disks(self):
        mask = np.zeros((60, 80), np.uint8)
        for x in (25, 51):
            cv2.circle(mask, (x, 30), 16, 255, -1)
        self.check_result(mask, connected_components, 1)
        split = self.check_result(mask, watershed, 2)
        self.assertNotEqual(split.labels[30, 25], split.labels[30, 51])
        self.assertLess(abs(int(split.areas[0]) - int(split.areas[1])), 40)

    def test_invalid_mask(self):
        for method in (connected_components, watershed):
            for mask in (np.ones((3, 4), np.uint8), np.zeros((2, 3, 4), np.uint8),
                         np.zeros((3, 4), np.float32), np.zeros((0, 4), np.uint8)):
                with self.assertRaises(ValueError):
                    method(mask)
