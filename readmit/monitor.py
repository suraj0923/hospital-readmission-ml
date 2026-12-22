"""Population stability checks for a new batch against the training baseline."""
import numpy as np

from . import features

PSI_REVIEW = 0.2  # common rule of thumb, not a validated limit
MIN_ROWS = 500


def psi(expected, actual):
    e = np.clip(np.asarray(expected, float), 1e-4, None)
    a = np.clip(np.asarray(actual, float), 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift(bundle, frame):
    if len(frame) < MIN_ROWS:
        raise ValueError(f"Need at least {MIN_ROWS} encounters")
    x = features.build(frame)
    scores = bundle["model"].predict_proba(x)[:, 1]
    out = {}
    for name, base in bundle["baseline"]["numeric"].items():
        values = scores if name == "score" else x[name].to_numpy()
        counts = np.bincount(np.searchsorted(base["edges"], values, side="right"),
                             minlength=len(base["edges"]) + 1)
        out[name] = psi(base["share"], counts / len(values))
    for name, base in bundle["baseline"]["categorical"].items():
        now = x[name].value_counts(normalize=True)
        shares = [float(now.get(k, 0)) for k in base]
        out[name] = psi(list(base.values()) + [1 - sum(base.values())],
                        shares + [1 - sum(shares)])
    return dict(rows=len(x), flag_rate=float((scores >= bundle["threshold"]).mean()),
                psi={k: round(v, 4) for k, v in sorted(out.items(), key=lambda t: -t[1])},
                review=[k for k, v in out.items() if v >= PSI_REVIEW])
