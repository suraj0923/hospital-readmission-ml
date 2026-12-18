"""Patient-grouped tuning, threshold selection and cluster uncertainty."""
from train import *
from sklearn.model_selection import GroupKFold
from sklearn.metrics import precision_recall_curve
from pathlib import Path


def operating_point(y, p, threshold):
    flagged = p >= threshold
    hits = int(y[flagged].sum())
    return dict(alerts=int(flagged.sum()), hits=hits, positives=int(y.sum()),
                precision=hits/max(1, int(flagged.sum())), recall=hits/max(1, int(y.sum())))


def interval(y, scores, groups, repeats=300):
    rng = np.random.default_rng(42)
    ids, index = np.unique(groups, return_inverse=True)
    estimates = []
    for _ in range(repeats):
        weights = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))[index]
        estimates.append(roc_auc_score(y, scores, sample_weight=weights))
    return np.quantile(estimates, [.025, .975]).tolist()


def evaluate():
    df = pd.read_csv("data/diabetic_data.csv")
    tr, te = split(df)
    x, y = engineer(df), df.readmitted.eq("<30").astype(int).to_numpy()
    groups = df.patient_nbr.to_numpy()
    cv = list(GroupKFold(5).split(x.iloc[tr], y[tr], groups[tr]))
    candidates = {}
    for c in [.001, .01, .1, 1.0]:
        pred = np.zeros(len(tr))
        folds, effects = [], []
        for a, b in cv:
            assert set(groups[tr[a]]).isdisjoint(groups[tr[b]])
            model = make_pipeline(StandardScaler(), LogisticRegression(C=c))
            model.fit(x.iloc[tr[a]], y[tr[a]])
            pred[b] = model.predict_proba(x.iloc[tr[b]])[:, 1]
            folds.append(float(average_precision_score(y[tr[b]], pred[b])))
            effects.append(linear_shap(model, x.iloc[tr[b]]))
        candidates[c] = (float(np.mean(folds)), pred, folds, effects)
    best = max(candidates, key=lambda k: candidates[k][0])
    _, pred, _, effects = candidates[best]
    threshold = float(np.quantile(pred, .9))
    model = make_pipeline(StandardScaler(), LogisticRegression(C=best)).fit(x.iloc[tr], y[tr])
    p = model.predict_proba(x.iloc[te])[:, 1]
    actual = y[te]
    precision, recall, _ = precision_recall_curve(actual, p)
    bins = np.array_split(np.argsort(p), 10)
    subgroups = {}
    for age in sorted(df.age.unique()):
        mask = df.age.iloc[te].to_numpy() == age
        if mask.sum() >= 300:
            subgroups[age] = dict(n=int(mask.sum()), **operating_point(actual[mask], p[mask], threshold))
    report = dict(cv={str(k):dict(mean=v[0], folds=v[2]) for k,v in candidates.items()},
                  best_C=best, threshold=threshold, test=operating_point(actual, p, threshold),
                  auc=float(roc_auc_score(actual,p)), auc95=interval(actual,p,groups[te]),
                  average_precision=float(average_precision_score(actual,p)),
                  calibration=[[float(p[i].mean()), float(actual[i].mean())] for i in bins],
                  pr=[[float(recall[i]),float(precision[i])] for i in np.linspace(0,len(recall)-2,150,dtype=int)],
                  age=subgroups, shap_stability=pd.DataFrame(effects).agg(["mean","std"]).to_dict())
    Path("evaluation.json").write_text(json.dumps(report, indent=2))
    # Portable logit coefficients on the original feature scale.
    weights = model[1].coef_[0] / model[0].scale_
    baseline = dict(weights=dict(zip(x.columns,weights.tolist())),
                    intercept=float(model[1].intercept_[0]-weights@model[0].mean_),
                    means=x.iloc[tr].mean().to_dict(), sd=x.iloc[tr].std().to_dict())
    np.testing.assert_allclose(p,1/(1+np.exp(-(x.iloc[te].to_numpy()@weights+baseline["intercept"]))))
    Path("model.json").write_text(json.dumps(baseline,indent=2))
    print({k:v for k,v in report.items() if k not in ("pr","age","cv","calibration","shap_stability")})


if __name__ == "__main__":
    evaluate()
