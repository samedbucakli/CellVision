import unittest

import numpy as np

from cellvision.dataset import decode_labels, read_pair, sample_ids
from cellvision.preprocessing import preprocess


class DatasetTests(unittest.TestCase):
    def test_fixed_splits(self):
        tune, test = sample_ids("tune"), sample_ids("test")
        self.assertEqual((len(tune), len(test)), (50, 50))
        self.assertEqual(len(set(tune + test)), 100)

    def test_touching_colors_and_reused_color(self):
        mask = np.zeros((3, 5, 3), np.uint8)
        mask[:, :, 0] = 255
        mask[0, 0, 2] = mask[1, 1, 2] = mask[0, 4, 2] = 10
        mask[1, 2, 2] = 20
        labels = decode_labels(mask)
        self.assertEqual(labels[0, 0], labels[1, 1])
        self.assertEqual(len({labels[0, 0], labels[0, 4], labels[1, 2]}), 3)
        self.assertEqual(np.count_nonzero(labels), 4)
        self.assertEqual(labels.max(), 3)

    def test_tune_alignment_and_polarity(self):
        for name in sample_ids("tune")[:3]:
            with self.subTest(name=name):
                image, labels = read_pair(name)
                mask = preprocess(image).mask
                self.assertEqual(mask.shape, labels.shape)
                self.assertEqual(set(np.unique(mask)), {0, 255})
                self.assertGreater(labels.max(), 1)
                inside = labels > 0
                self.assertGreater(np.mean(mask[inside] == 255), .65)
                self.assertGreater(np.mean(mask[~inside] == 0), .85)
