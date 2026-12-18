"""Compare three discharge-time risk scores on patients unseen in training."""
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["time_in_hospital", "num_lab_procedures", "num_procedures",
            "num_medications", "number_outpatient", "number_emergency",
            "number_inpatient", "number_diagnoses"]


def split(df):
    if not df.readmitted.isin(["NO", "<30", ">30"]).all():
        raise ValueError("Unknown outcome")
    groups = df.patient_nbr
    if groups.isna().any() or not df.encounter_id.is_unique:
        raise ValueError("Check patient and encounter keys")
    splitter = GroupShuffleSplit(test_size=0.2, random_state=42)
    return next(splitter.split(df, groups=groups))


def main():
    df = pd.read_csv("data/diabetic_data.csv")
    train, test = split(df)
    x = df[FEATURES]
    y = df.readmitted.eq("<30").astype(int)
    actual = y.iloc[test]
    models = {
        "Training prevalence": DummyClassifier(strategy="prior"),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
        "Gradient boosting": HistGradientBoostingClassifier(
            max_iter=80, max_leaf_nodes=15, early_stopping=False, random_state=42),
    }
    print(f"Test encounters: {len(test):,}. Early returns: {actual.mean():.2%}.\n")
    print("| Model | ROC AUC | Average precision | Brier score |")
    print("|---|---:|---:|---:|")
    for name, model in models.items():
        model.fit(x.iloc[train], y.iloc[train])
        scores = model.predict_proba(x.iloc[test])[:, 1]
        metrics = [f(actual, scores) for f in
                   (roc_auc_score, average_precision_score, brier_score_loss)]
        print(f"| {name} | " + " | ".join(f"{m:.4f}" for m in metrics) + " |")


if __name__ == "__main__":
    main()
