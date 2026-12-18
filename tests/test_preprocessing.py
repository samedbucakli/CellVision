import unittest
from dataclasses import astuple

import cv2
import numpy as np

from cellvision.preprocessing import grayscale, preprocess


class PreprocessingTests(unittest.TestCase):
    def test_dim_16bit_nuclei(self):
        image = np.full((97, 143), 400, np.uint16)
        cv2.circle(image, (40, 50), 16, 900, -1)
        cv2.circle(image, (92, 50), 13, 850, -1)
        image[5, 5] = 65535
        original = image.copy()
        stages = preprocess(image)
        np.testing.assert_array_equal(original, image)
        for stage in astuple(stages):
            self.assertEqual(stage.shape, image.shape)
            self.assertEqual(stage.dtype, np.uint8)
        for binary in (stages.otsu, stages.mask):
            self.assertEqual(set(np.unique(binary)), {0, 255})
            self.assertEqual(binary[50, 40], 255)
            self.assertEqual(binary[50, 92], 255)
            self.assertEqual(binary[10, 110], 0)
        self.assertEqual(stages.mask[5, 5], 0)

    def test_constant_fields(self):
        for dtype in (np.uint8, np.uint16):
            for level in (0, 150):
                self.assertFalse(preprocess(np.full((50, 70), level, dtype)).mask.any())

    def test_opencv_color_order(self):
        bgr = np.array([[[255, 0, 0], [0, 0, 255]]], np.uint8)
        for image in (bgr, cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)):
            np.testing.assert_array_equal(grayscale(image), [[29, 76]])

    def test_bad_input(self):
        for image in (None, np.array([]), np.ones((4, 4)), np.zeros((3, 4, 2), np.uint8)):
            with self.assertRaises(ValueError):
                preprocess(image)
