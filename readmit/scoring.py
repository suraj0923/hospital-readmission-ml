"""Validate inputs, score encounters and explain individual scores."""
import numpy as np
import pandas as pd
import sklearn
import joblib

from . import features

MAX_BATCH = 500
MEDICATION_VALUES = {"No", "Steady", "Up", "Down"}


def load_bundle(path="artifacts/model.joblib"):
    # joblib executes code on load: only open artifacts you trained yourself.
    bundle = joblib.load(path)
    if bundle["sklearn"] != sklearn.__version__:
        raise RuntimeError("Model was built with another scikit-learn version; retrain it")
    return bundle


def validate(rows, reference):
    """Fill omitted fields with reference values; reject unknown or invalid ones."""
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_BATCH:
        raise ValueError(f"Send 1 to {MAX_BATCH} encounters")
    clean = []
    for row in rows:
        if not isinstance(row, dict) or not row:
            raise ValueError("Each encounter must be a non-empty object")
        unknown = set(row) - set(features.RAW)
        if unknown:
            raise ValueError(f"Unknown fields: {sorted(unknown)}")
        for k, v in row.items():
            if k in features.COUNTS or k in features.CODES:
                low = 1 if k == "time_in_hospital" or k in features.CODES else 0
                high = 14 if k == "time_in_hospital" else 500
                if type(v) is not int or not low <= v <= high:
                    raise ValueError(f"{k} must be an integer from {low} to {high}")
            elif not isinstance(v, str) or len(v) > 60:
                raise ValueError(f"{k} must be a short string")
            elif k in features.DRUGS and v not in MEDICATION_VALUES:
                raise ValueError(f"{k} must be one of {sorted(MEDICATION_VALUES)}")
            elif k == "age" and not v.startswith("["):
                raise ValueError("age must be a band such as [60-70)")
            elif k.startswith("diag_"):
                try:
                    features.diagnosis_group(v)
                except (ValueError, OverflowError):
                    raise ValueError(f"{k} must be an ICD-9 code") from None
        if row.get("discharge_disposition_id") in (11, 13, 14, 19, 20, 21):
            raise ValueError("Deaths and hospice discharges are outside this model's cohort")
        clean.append({**reference, **row})
    return pd.DataFrame(clean)


def log_odds(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def score(bundle, rows, explain=False):
    frame = validate(rows, bundle["reference"])
    p = bundle["model"].predict_proba(features.build(frame))[:, 1]
    results = [dict(risk=float(v), flagged=bool(v >= bundle["threshold"]),
                    assumed=sorted(set(features.RAW) - set(row)))
               for v, row in zip(p, rows)]
    if explain:
        for i, row in enumerate(rows):
            # Change in log-odds versus swapping one supplied field for its typical value.
            changed = [k for k in row if row[k] != bundle["reference"][k]]
            effects = []
            if changed:
                variants = pd.DataFrame(
                    [{**frame.iloc[i].to_dict(), k: bundle["reference"][k]} for k in changed])
                alt = bundle["model"].predict_proba(features.build(variants))[:, 1]
                effects = sorted(zip(changed, (log_odds(p[i]) - log_odds(alt)).tolist()),
                                 key=lambda t: -abs(t[1]))[:5]
            results[i]["reasons"] = [dict(field=k, log_odds_effect=round(v, 4))
                                     for k, v in effects]
    return results
