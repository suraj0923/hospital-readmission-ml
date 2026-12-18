import unittest
import json
import pandas as pd
from serve import predict, MODEL
from monitor import drift
from train import engineer
from pathlib import Path
from math import exp

ROW = json.loads(Path("example.json").read_text())


class ScoreTest(unittest.TestCase):
    def test_parity(self):
        features = engineer(pd.DataFrame([ROW])).iloc[0]
        z = MODEL["intercept"] + features.dot(pd.Series(MODEL["weights"]))
        self.assertAlmostEqual(predict(ROW)["demo_score"], 1/(1+exp(-z)))

    def test_reject(self):
        for bad in (dict(ROW, patient_id=3), dict(ROW, time_in_hospital=0), {}):
            with self.assertRaises(ValueError):
                predict(bad)

    def test_shift(self):
        self.assertIn("number_inpatient", drift(pd.DataFrame([ROW]*150))["review"])
