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
