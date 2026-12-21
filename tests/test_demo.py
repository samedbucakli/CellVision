import unittest

import cv2
import numpy as np
from PIL import Image as PILImage
from io import BytesIO

from cellvision.demo import compare_image, decode_upload


class DemoTests(unittest.TestCase):
    def test_upload_preserves_depth_and_counts(self):
        image = np.zeros((80, 120), np.uint16)
        for x in (30, 90):
            cv2.circle(image, (x, 40), 14, 4000, -1)
        for suffix in (".png", ".tif"):
            decoded = decode_upload(cv2.imencode(suffix, image)[1].tobytes())
            np.testing.assert_array_equal(decoded, image)
            original, stages, first, second = compare_image(decoded)
            self.assertEqual((first.count, second.count), (2, 2))
            np.testing.assert_array_equal(original[:, :, 0], stages.gray)
            for result in (first, second):
                np.testing.assert_array_equal(result.labels > 0, stages.mask > 0)

    def test_color_and_empty_foreground(self):
        image = np.full((30, 40, 3), (20, 50, 190), np.uint8)
        decoded = decode_upload(cv2.imencode(".jpg", image)[1].tobytes())
        original, _, first, second = compare_image(decoded)
        np.testing.assert_array_equal(original, decoded)
        self.assertEqual((first.count, second.count), (0, 0))

    def test_invalid_upload(self):
        for data in (b"", b"not an image", bytes(10 * 1024 * 1024 + 1),
                     cv2.imencode(".png", np.zeros((1, 8193), np.uint8))[1].tobytes()):
            with self.assertRaises(ValueError):
                decode_upload(data)
        stream = BytesIO()
        frame = PILImage.new("L", (10, 10))
        frame.save(stream, format="TIFF", save_all=True, append_images=[frame])
        with self.assertRaisesRegex(ValueError, "Tek kare"):
            decode_upload(stream.getvalue())
