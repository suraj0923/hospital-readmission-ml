import unittest
from analyze import summarize

class TestAnalysis(unittest.TestCase):
    def test_only_early_counts(self):
        rows = [{"readmitted": x} for x in ["NO", ">30", "<30"]]
        self.assertEqual(summarize(rows), (3, 1, 1/3))

    def test_invalid_inputs(self):
        for rows in ([], [{"readmitted": "?"}]):
            with self.assertRaises(ValueError):
                summarize(rows)
