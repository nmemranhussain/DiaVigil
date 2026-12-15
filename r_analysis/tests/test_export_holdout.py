"""Small synthetic-data tests; no DiaVigil patient data or model files needed."""
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

EXPORT_PATH = Path(__file__).resolve().parents[1] / "export_holdout.py"
spec = importlib.util.spec_from_file_location("diavigil_export_holdout", EXPORT_PATH)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.holdout = pd.DataFrame({
            "encounter_id": [101, 102, 103, 104, 105, 106],
            "patient_nbr": [7, 7, 8, 9, 9, 10],
            "target": [0, 1, 1, 0, 1, 0],
            "age": ["[50-60)"] * 6,
            "gender": ["Female", "Female", "Male", "Male", "Male", "Female"],
            "race": ["Caucasian"] * 6,
        })
        self.orig = {"y_test": np.array([0, 1, 1, 0, 1, 0]),
                     "test_cal_probs": np.array([.1, .6, .8, .1, .2, .1]),
                     "test_preds": np.array([0, 1, 1, 0, 0, 0])}
        self.revised = {"y_test": self.orig["y_test"].copy(),
                        "test_cal_probs": np.array([.15, .7, .6, .2, .7, .15]),
                        "test_preds": np.array([0, 1, 1, 0, 1, 0])}

    def test_valid_export(self):
        out = module.make_export(self.holdout, self.orig, self.revised,
                                 strict_reference=False)
        self.assertEqual(len(out), 6)
        self.assertEqual(out.patient_group_id.nunique(), 4)
        self.assertEqual(out.revised_pred.sum(), 3)
        self.assertEqual(out.target.sum(), 3)

    def test_rejects_misaligned_labels(self):
        self.revised["y_test"][0] = 1
        with self.assertRaises(ValueError):
            module.make_export(self.holdout, self.orig, self.revised,
                               strict_reference=False)

    def test_rejects_duplicate_encounter_ids(self):
        self.holdout.loc[1, "encounter_id"] = 101
        with self.assertRaises(ValueError):
            module.make_export(self.holdout, self.orig, self.revised,
                               strict_reference=False)

    def test_rejects_invalid_probability(self):
        self.orig["test_cal_probs"][0] = 1.1
        with self.assertRaises(ValueError):
            module.make_export(self.holdout, self.orig, self.revised,
                               strict_reference=False)


if __name__ == "__main__":
    unittest.main()
