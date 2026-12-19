import json
import unittest

from tools.build_notebook import TARGET, SRC, build


class NotebookTests(unittest.TestCase):
    def test_notebook_matches_sources_and_has_outputs(self):
        actual = json.loads(TARGET.read_text(encoding="utf8"))["cells"]
        expected = build()["cells"]
        self.assertEqual(len(actual), len(expected))
        counter = 0
        for current, generated in zip(actual, expected):
            self.assertEqual(current["cell_type"], generated["cell_type"])
            self.assertEqual(current["source"], generated["source"], generated["id"])
            if current["cell_type"] == "code":
                counter += 1
                self.assertEqual(current["execution_count"], counter)
                self.assertFalse(any(o["output_type"] == "error" for o in current["outputs"]))
        self.assertTrue(any("image/png" in o.get("data", {})
                            for c in actual for o in c.get("outputs", [])))

    def test_new_modules_need_notebook_coverage(self):
        covered = {"__init__", "dataset", "preprocessing", "preview",
                   "segmentation", "segmentation_preview"}
        self.assertEqual({p.stem for p in SRC.glob("*.py")}, covered,
                         "Yeni modülü Notebook akışına ve kapsama listesine ekle.")
