import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np

from readmit import api, data, features, metrics, monitor, scoring, train
from tests.synthetic import frame


class CohortAndFeatureTests(unittest.TestCase):
    def test_cohort_removes_deaths_and_hospice(self):
        kept, counts = data.cohort(frame())
        self.assertFalse(set(kept.discharge_disposition_id) & (data.EXPIRED | data.HOSPICE))
        self.assertEqual(counts["raw"] - counts["expired"] - counts["hospice"], counts["eligible"])

    def test_outcome_and_identifiers_never_enter_features(self):
        df = frame(50)
        x = features.build(df)
        self.assertFalse({"readmitted", "patient_nbr", "encounter_id", "race", "gender",
                          "payer_code"} & set(x.columns))
        flipped = df.assign(readmitted="NO", patient_nbr=1)
        self.assertTrue(features.build(flipped).equals(x))

    def test_diagnosis_groups(self):
        for code, group in [("250.83", "Diabetes"), ("428", "Circulatory"), ("786", "Respiratory"),
                            ("V58", "Other"), (None, "Missing"), ("820", "Injury")]:
            self.assertEqual(features.diagnosis_group(code), group)


class MetricTests(unittest.TestCase):
    def test_capacity_and_net_benefit(self):
        y, p = np.array([1, 0, 1, 0]), np.array([.9, .8, .2, .1])
        self.assertEqual(metrics.top_fraction(y, p, .25)["precision"], 1.0)
        self.assertAlmostEqual(metrics.net_benefit(y, p, .5), 0.0)

    def test_selection_prefers_simple_without_clear_gain(self):
        gains = {"b - a": [-.01, .02], "c - a": [.01, .02], "c - b": [-.1, .1]}
        self.assertEqual(train.select(["a", "b"], gains), "a")
        self.assertEqual(train.select(["a", "b", "c"], gains), "c")


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        path = Path(cls.tmp.name) / "data.csv"
        frame(2000).to_csv(path, index=False)
        cls.report = train.run(path, Path(cls.tmp.name) / "out",
                               names=("counts_logistic", "full_logistic"), folds=3, draws=20,
                               log=lambda *_: None)
        cls.bundle = scoring.load_bundle(Path(cls.tmp.name) / "out" / "model.joblib")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_learns_planted_signal(self):
        self.assertGreater(self.report["models"][self.report["selected"]]["auc"], 0.6)

    def test_scoring_and_validation(self):
        out = scoring.score(self.bundle, [{"number_inpatient": 5}], explain=True)[0]
        self.assertTrue(0 < out["risk"] < 1)
        self.assertIn("age", out["assumed"])
        for bad in ([], [{}], [{"race": "x"}], [{"number_inpatient": -1}],
                    [{"discharge_disposition_id": 11}], [{"insulin": "lots"}],
                    [{"diag_1": "abc"}]):
            with self.assertRaises(ValueError):
                scoring.score(self.bundle, bad)

    def test_drift(self):
        same = monitor.drift(self.bundle, data.cohort(frame(2000))[0])
        moved = data.cohort(frame(2000))[0].assign(number_inpatient=20)
        self.assertNotIn("number_inpatient", same["review"])
        self.assertIn("number_inpatient", monitor.drift(self.bundle, moved)["review"])

    def test_http(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), api.make_handler(self.bundle))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            self.assertEqual(json.load(urlopen(url + "/health", timeout=5))["status"], "ok")
            body = json.dumps({"encounters": [{"number_inpatient": 2}]}).encode()
            self.assertEqual(len(json.load(urlopen(url + "/score", body, timeout=5))["results"]), 1)
            with self.assertRaises(HTTPError) as error:
                urlopen(url + "/score", b"[]", timeout=5)
            self.assertEqual(error.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()
