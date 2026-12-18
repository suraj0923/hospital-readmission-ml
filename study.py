"""Exploratory paired comparison. All scores are out of patient group."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from train import engineer, FEATURES, split


def features(df):
    x = engineer(df)
    x["age_decade"] = df.age.str.extract(r"(\d+)")[0].astype(float) / 10
    x["emergency_admission"] = df.admission_type_id.eq(1).astype(int)
    x["on_insulin"] = df.insulin.ne("No").astype(int)
    x["medication_change"] = df.change.eq("Ch").astype(int)
    x["diabetes_meds"] = df.diabetesMed.eq("Yes").astype(int)
    return x


def paired_interval(y, base, new, groups, draws=400):
    codes = np.unique(groups, return_inverse=True)[1]
    n = codes.max()+1
    rng = np.random.default_rng(75)
    def prepare(scores):
        order = np.argsort(-scores)
        ends = np.r_[scores[order][1:] != scores[order][:-1], True]
        def ap(weights):
            w = weights[order]
            tp = np.cumsum(w*y[order])[ends]
            size = np.cumsum(w)[ends]
            return (np.diff(tp, prepend=0) @ (tp/np.maximum(size,1))) / tp[-1]
        assert np.isclose(ap(np.ones(len(y))), average_precision_score(y, scores))
        return ap
    a, b = prepare(base), prepare(new)
    diffs = []
    for _ in range(draws):
        w = np.bincount(rng.integers(n,size=n), minlength=n)[codes]
        if w@y:
            diffs.append(b(w)-a(w))
    return np.quantile(diffs,[.025,.975]).tolist()


def study(df):
    split(df)  # apply the same input checks as the original benchmark
    x = features(df)
    y = df.readmitted.eq("<30").astype(int).to_numpy()
    patients = df.patient_nbr.to_numpy()
    designs = {"Prior stays": ["number_inpatient"], "Eight counts": FEATURES,
               "Derived counts": list(x.columns[:12]), "Extended": list(x.columns),
               "Boosted": list(x.columns)}
    results = {}
    scores = {}
    for label, cols in designs.items():
        out = np.full(len(y), np.nan)
        folds = []
        for a,b in GroupKFold(5).split(x,y,patients):
            assert not set(patients[a]).intersection(patients[b])
            if label == "Boosted":
                model = HistGradientBoostingClassifier(max_leaf_nodes=12,max_iter=65,
                        early_stopping=False,random_state=75)
            else:
                model = make_pipeline(StandardScaler(),LogisticRegression())
            model.fit(x[cols].iloc[a],y[a])
            out[b] = model.predict_proba(x[cols].iloc[b])[:,1]
            folds.append(float(average_precision_score(y[b],out[b])))
        assert np.isfinite(out).all()
        scores[label] = out
        results[label] = dict(ap=average_precision_score(y,out),auc=roc_auc_score(y,out),
                              brier=brier_score_loss(y,out),fold_ap=folds)
    return dict(n=len(y), prevalence=float(y.mean()), models=results,
                extended_vs_eight=paired_interval(y,scores["Eight counts"],scores["Extended"],patients))


if __name__ == "__main__":
    result = study(pd.read_csv("data/diabetic_data.csv"))
    Path("study.json").write_text(json.dumps(result,indent=2))
    print({k:round(v["ap"],5) for k,v in result["models"].items()},result["extended_vs_eight"])
