import unittest
from unittest.mock import patch

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest


class AppTests(unittest.TestCase):
    def test_switch_to_upload_clears_scores(self):
        app = AppTest.from_file("../app/main.py", default_timeout=15).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("IoU" in c.value for c in app.caption))
        with patch("cellvision.metrics.evaluate") as evaluate:
            app.radio[0].set_value("Dosya yükle").run()
            image = np.zeros((64, 64), np.uint8)
            cv2.circle(image, (32, 32), 12, 255, -1)
            data = cv2.imencode(".png", image)[1].tobytes()
            app.file_uploader[0].upload("test.png", data, "image/png").run()
            self.assertFalse(app.exception)
            text = " ".join(c.value for c in [*app.markdown, *app.caption])
            self.assertIn("Watershed · 1", text)
            self.assertNotRegex(text, "IoU|Dice|Mutlak sayım")
            evaluate.assert_not_called()

    def test_bad_file(self):
        app = AppTest.from_file("../app/main.py", default_timeout=15).run()
        app.radio[0].set_value("Dosya yükle").run()
        app.file_uploader[0].upload("bozuk.png", b"bad", "image/png").run()
        self.assertFalse(app.exception)
        self.assertIn("Dosya okunamadı", app.error[0].value)
