"""Discrimination, calibration, capacity, decision value and subgroup metrics."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

CAPACITIES = (0.01, 0.05, 0.10, 0.20, 0.30)


def calibration_fit(y, p):
    """Slope 1 and observed/expected 1 are ideal."""
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    fit = LogisticRegression(C=np.inf, max_iter=1000).fit(z[:, None], y)
    return dict(slope=float(fit.coef_[0, 0]), intercept=float(fit.intercept_[0]),
                observed_over_expected=float(y.mean() / p.mean()))


def summary(y, p):
    return dict(auc=float(roc_auc_score(y, p)), ap=float(average_precision_score(y, p)),
                brier=float(brier_score_loss(y, p)), log_loss=float(log_loss(y, p)),
                calibration=calibration_fit(y, p))


def at_flags(y, flagged):
    n, hits = int(flagged.sum()), int(y[flagged].sum())
    return dict(flagged=n, hits=hits, precision=hits / max(n, 1),
                recall=hits / max(int(y.sum()), 1), flag_rate=n / len(y))


def top_fraction(y, p, fraction):
    k = int(round(len(y) * fraction))
    flagged = np.zeros(len(y), bool)
    flagged[np.argsort(-p, kind="stable")[:k]] = True
    return dict(capacity=fraction, **at_flags(y, flagged))


def net_benefit(y, p, threshold):
    flagged = p >= threshold
    n, odds = len(y), threshold / (1 - threshold)
    tp, fp = y[flagged].sum(), flagged.sum() - y[flagged].sum()
    return float(tp / n - fp / n * odds)


def decision_curve(y, p, thresholds=np.arange(0.05, 0.31, 0.01)):
    prevalence = y.mean()
    return [dict(threshold=round(float(t), 2), model=net_benefit(y, p, t),
                 flag_all=float(prevalence - (1 - prevalence) * t / (1 - t)), flag_none=0.0)
            for t in thresholds]


def calibration_bins(y, p, bins=10):
    return [[float(p[i].mean()), float(y[i].mean())]
            for i in np.array_split(np.argsort(p), bins)]


def cluster_weights(groups, draws, seed=75):
    """Bootstrap weights that resample whole patients."""
    ids, index = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    for _ in range(draws):
        yield np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))[index]


def bootstrap(y, predictions, groups, draws=300):
    """95% intervals for each model, plus AP gain over the previous (simpler) model."""
    names = list(predictions)
    ap = {n: [] for n in names}
    auc = {n: [] for n in names}
    for w in cluster_weights(groups, draws):
        for n in names:
            ap[n].append(average_precision_score(y, predictions[n], sample_weight=w))
            auc[n].append(roc_auc_score(y, predictions[n], sample_weight=w))

    def interval(v):
        return [float(q) for q in np.quantile(v, [0.025, 0.975])]

    out = {n: dict(ap95=interval(ap[n]), auc95=interval(auc[n])) for n in names}
    gains = {f"{b} - {a}": interval(np.subtract(ap[b], ap[a]))
             for i, a in enumerate(names) for b in names[i + 1:]}
    return out, gains


def subgroups(y, p, flagged, values, groups, min_n=500, draws=200):
    rows = []
    for level in sorted(set(values)):
        m = values == level
        if m.sum() < min_n or y[m].sum() < 30:
            continue
        recalls = [(w * y[m] * flagged[m]).sum() / max((w * y[m]).sum(), 1)
                   for w in cluster_weights(groups[m], draws)]
        rows.append(dict(group=str(level), n=int(m.sum()), prevalence=float(y[m].mean()),
                         auc=float(roc_auc_score(y[m], p[m])),
                         observed_over_expected=float(y[m].mean() / p[m].mean()),
                         **{k: v for k, v in at_flags(y[m], flagged[m]).items()
                            if k in ("flag_rate", "precision", "recall")},
                         recall95=[float(q) for q in np.quantile(recalls, [.025, .975])]))
    return rows
