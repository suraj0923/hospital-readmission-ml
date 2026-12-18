"""Invoked only by the optional runtime job."""
import os
import unittest


@unittest.skipUnless(os.getenv("CHECK_APPS") == "1", "Install optional runtimes first")
class IntegrationTests(unittest.TestCase):
    def test_app(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file("app.py").run(timeout=30)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertIn("%", app.metric[0].value)

    def test_tracking(self):
        from pathlib import Path
        import tempfile
        import mlflow
        import runpy
        with tempfile.TemporaryDirectory() as tmp:
            mlflow.set_tracking_uri("sqlite:///" + str(Path(tmp)/"runs.db"))
            runpy.run_path("track.py")
            runs = mlflow.search_runs(experiment_names=["readmission-grouped"])
            self.assertEqual(len(runs), 4)
            self.assertEqual(runs["metrics.test_auc"].count(), 1)
