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
                   "segmentation", "segmentation_preview", "metrics", "experiment", "demo"}
        self.assertEqual({p.stem for p in SRC.glob("*.py")}, covered,
                         "Yeni modülü Notebook akışına ve kapsama listesine ekle.")

    def test_experiment_outputs(self):
        cells = json.loads(TARGET.read_text(encoding="utf8"))["cells"]
        code = {"".join(c["source"]): c["outputs"] for c in cells if c["cell_type"] == "code"}
        for snippet in ("goster(error_chart(rows)", "goster(analyze_error(rows)"):
            outputs = next(out for src, out in code.items() if snippet in src)
            self.assertTrue(any("image/png" in o.get("data", {}) for o in outputs))
        report = next(out for src, out in code.items() if "rows = run_experiment()" in src)
        text = "".join("".join(o.get("text", [])) for o in report)
        self.assertIn("24.36", text)
        self.assertIn("8.86", text)
        self.assertNotIn("import cellvision", "\n".join(code))
        self.assertNotIn("from cellvision", "\n".join(code))

    def test_demo_outputs(self):
        cells = json.loads(TARGET.read_text(encoding="utf8"))["cells"]
        demo = cells[next(i for i, c in enumerate(cells)
                          if "".join(c["source"]).startswith("## 04 ·")):]
        outputs = [o for c in demo for o in c.get("outputs", [])]
        self.assertEqual(sum("image/png" in o.get("data", {}) for o in outputs), 2)
        text = "".join("".join(o.get("text", [])) for o in outputs)
        self.assertIn("Bağlı bileşenler 91 · Watershed 103", text)
        self.assertIn("Referans 110", text)
