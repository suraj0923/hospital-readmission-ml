"""Nested patient-grouped cross-validation, model selection and final fit."""
import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from . import __version__, data, features, metrics
from .models import CANDIDATES, SEED

CAPACITY = 0.10


def tune(factory, grid, x, y, groups, folds=3):
    """Pick parameters by inner out-of-fold AP; also return those predictions."""
    splits = list(GroupKFold(folds).split(x, y, groups))
    best = None
    for params in grid:
        oof = np.zeros(len(y))
        for a, b in splits:
            oof[b] = factory(**params).fit(x.iloc[a], y[a]).predict_proba(x.iloc[b])[:, 1]
        score = average_precision_score(y, oof)
        if best is None or score > best[0]:
            best = (score, params, oof)
    return best


def nested_cv(x, y, groups, names, folds=5, log=print):
    """Outer folds measure performance. Tuning and thresholds use inner folds only."""
    outer = list(StratifiedGroupKFold(folds, shuffle=True, random_state=SEED).split(x, y, groups))
    result = {n: dict(p=np.zeros(len(y)), flagged=np.zeros(len(y), bool),
                      fold_ap=[], params=[]) for n in names}
    for i, (tr, te) in enumerate(outer):
        assert set(groups[tr]).isdisjoint(groups[te])
        for name in names:
            _, factory, grid = CANDIDATES[name]
            _, params, inner = tune(factory, grid, x.iloc[tr], y[tr], groups[tr])
            p = factory(**params).fit(x.iloc[tr], y[tr]).predict_proba(x.iloc[te])[:, 1]
            r = result[name]
            r["p"][te] = p
            r["flagged"][te] = p >= np.quantile(inner, 1 - CAPACITY)
            r["fold_ap"].append(float(average_precision_score(y[te], p)))
            r["params"].append(params)
            log(f"fold {i + 1}/{folds} {name}: AP {r['fold_ap'][-1]:.4f} {params}")
    return result, outer


def select(names, gains):
    """Move to a more complex model only if its AP gain interval is wholly above zero."""
    chosen = names[0]
    for name in names[1:]:
        if gains[f"{name} - {chosen}"][0] > 0:
            chosen = name
    return chosen


def ablation(x, y, groups, params, outer):
    """AP lost when one block of inputs is removed from the full logistic model."""
    from .models import logistic
    blocks = {
        "prior use": ["number_outpatient", "number_emergency", "number_inpatient",
                      "prior_visits", "prior_inpatient_share"],
        "discharge destination": ["discharge_disposition_id"],
        "diagnoses": ["diag_1_group", "diag_2_group", "diag_3_group", "number_diagnoses"],
        "medications": ["insulin", "change", "diabetesMed", "drugs_on", "drugs_up",
                        "drugs_down", "num_medications", "medications_per_day"],
        "lab results": ["A1Cresult", "max_glu_serum"],
    }
    out = {}
    for label, drop in [("nothing", [])] + list(blocks.items()):
        numeric = [c for c in features.NUMERIC if c not in drop]
        categorical = [c for c in features.CATEGORICAL if c not in drop]
        p = np.zeros(len(y))
        for (tr, te), prm in zip(outer, params):
            p[te] = logistic(numeric, categorical, **prm).fit(
                x.iloc[tr], y[tr]).predict_proba(x.iloc[te])[:, 1]
        out[label] = float(average_precision_score(y, p))
    base = out.pop("nothing")
    return {k: base - v for k, v in out.items()}


def reference_values(x):
    """A 'typical' value per raw input, used to explain single predictions."""
    ref = {c: float(x[c].median()) for c in features.COUNTS}
    for c in features.CODES + features.TEXT + [d for d in features.DRUGS if d != "insulin"]:
        ref[c] = x[c].mode().iloc[0]
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in ref.items()}


def run(path=data.DATA_PATH, out="artifacts", names=tuple(CANDIDATES), folds=5,
        draws=300, log=print):
    raw = data.load(path)
    df, exclusions = data.cohort(raw)
    x, y = features.build(df), data.outcome(df)
    groups = df.patient_nbr.to_numpy()
    names = list(names)
    result, outer = nested_cv(x, y, groups, names, folds, log)

    predictions = {n: result[n]["p"] for n in names}
    intervals, gains = metrics.bootstrap(y, predictions, groups, draws)
    chosen = select(names, gains)
    p, flagged = predictions[chosen], result[chosen]["flagged"]
    log(f"selected: {chosen}")

    models = {n: dict(label=CANDIDATES[n][0], **metrics.summary(y, predictions[n]),
                      **intervals[n], fold_ap=result[n]["fold_ap"],
                      top10=metrics.top_fraction(y, predictions[n], CAPACITY)) for n in names}
    audit_columns = dict(
        race=raw.race, gender=raw.gender, age=raw.age, payer=raw.payer_code)
    eligible = ~raw.discharge_disposition_id.isin(data.EXPIRED | data.HOSPICE)
    audit = {k: metrics.subgroups(y, p, flagged,
                                  v[eligible].fillna("Unknown").to_numpy().astype(str), groups)
             for k, v in audit_columns.items()}

    # Final refit on every eligible encounter; its performance is estimated by the nested CV.
    _, factory, grid = CANDIDATES[chosen]
    cv_score, params, oof = tune(factory, grid, x, y, groups, folds=min(5, folds))
    model = factory(**params).fit(x, y)
    threshold = float(np.quantile(oof, 1 - CAPACITY))

    tr, te = outer[0]
    held = factory(**params).fit(x.iloc[tr], y[tr])
    sample = np.random.default_rng(SEED).choice(te, min(len(te), 6000), replace=False)
    imp = permutation_importance(held, x.iloc[sample], y[sample], scoring="average_precision",
                                 n_repeats=5, random_state=SEED)
    importance = sorted(zip(x.columns, imp.importances_mean.tolist()), key=lambda t: -t[1])[:12]

    report = dict(
        version=__version__, sklearn=sklearn.__version__, python=platform.python_version(),
        data_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        cohort=dict(**exclusions, patients=int(len(np.unique(groups))),
                    positives=int(y.sum()), prevalence=float(y.mean())),
        protocol=dict(outer_folds=folds, inner_folds=3, bootstrap_draws=draws,
                      capacity=CAPACITY),
        models=models, ap_gain95=gains, selected=chosen, final_params=params,
        threshold=threshold,
        operating=metrics.at_flags(y, flagged),
        capacity=[metrics.top_fraction(y, p, c) for c in metrics.CAPACITIES],
        calibration_bins=metrics.calibration_bins(y, p),
        decision_curve=metrics.decision_curve(y, p),
        importance=importance, subgroups=audit)
    if "full_logistic" in names:
        report["ablation"] = ablation(x, y, groups, result["full_logistic"]["params"], outer)

    out = Path(out)
    out.mkdir(exist_ok=True)
    joblib.dump(dict(model=model, threshold=threshold, name=chosen, version=__version__,
                     sklearn=sklearn.__version__, reference=reference_values(df),
                     baseline=drift_baseline(x, model.predict_proba(x)[:, 1])),
                out / "model.joblib", compress=3)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


def drift_baseline(x, scores):
    """Bin edges and shares for numeric inputs and scores; level shares for categories."""
    base = dict(numeric={}, categorical={})
    for name, values in [(c, x[c].to_numpy()) for c in features.NUMERIC] + [("score", scores)]:
        edges = np.unique(np.quantile(values, np.linspace(0, 1, 11))[1:-1])
        counts = np.bincount(np.searchsorted(edges, values, side="right"),
                             minlength=len(edges) + 1)
        base["numeric"][name] = dict(edges=edges.tolist(), share=(counts / len(values)).tolist())
    for c in features.CATEGORICAL:
        share = x[c].value_counts(normalize=True)
        base["categorical"][c] = share[share >= 0.01].to_dict()
    return base
