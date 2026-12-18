"""Optional local experiment ledger. Run after evaluate.py."""
import json
from pathlib import Path
import mlflow

data = json.loads(Path("evaluation.json").read_text())
mlflow.set_experiment("readmission-grouped")
for c, result in data["cv"].items():
    with mlflow.start_run(run_name=f"logit-C-{c}"):
        mlflow.log_param("C", c)
        mlflow.log_metric("mean_validation_ap", result["mean"])
        for i, ap in enumerate(result["folds"]):
            mlflow.log_metric("validation_ap", ap, step=i)
        if float(c) == data["best_C"]:
            mlflow.log_metric("test_auc", data["auc"])
            mlflow.log_artifact("evaluation.json")
