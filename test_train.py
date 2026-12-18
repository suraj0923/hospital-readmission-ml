import unittest
import pandas as pd
from train import split, FEATURES


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(dict(encounter_id=range(20), patient_nbr=list(range(10))*2,
                                    readmitted=["NO", "<30"]*10))

    def test_no_overlap(self):
        a, b = split(self.df)
        patients = self.df.patient_nbr
        self.assertTrue(set(patients.iloc[a]).isdisjoint(patients.iloc[b]))
        self.assertTrue(set(FEATURES).isdisjoint(self.df.columns))

    def test_bad_label(self):
        self.df.loc[0, "readmitted"] = "?"
        with self.assertRaises(ValueError):
            split(self.df)

    def test_derived_features_and_log_odds(self):
        from train import engineer, linear_shap, make_pipeline, StandardScaler, LogisticRegression
        x = engineer(pd.DataFrame({k: [0, 1, 2, 3] for k in FEATURES}))
        self.assertEqual(x.prior_inpatient_share.iloc[0], 0)
        self.assertEqual(x.repeat_admission.tolist(), [0, 0, 1, 1])
        model = make_pipeline(StandardScaler(), LogisticRegression()).fit(x, [0, 0, 1, 1])
        self.assertEqual(len(linear_shap(model, x)), 12)
