"""Candidate models, ordered from simplest to most complex."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .features import CATEGORICAL, COUNTS, NUMERIC

SEED = 42


def _onehot(numeric, categorical):
    parts = [("num", StandardScaler(), numeric)]
    if categorical:
        parts.append(("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                           min_frequency=100), categorical))
    return ColumnTransformer(parts)


def logistic(numeric, categorical, C):
    return Pipeline([("prep", _onehot(numeric, categorical)),
                     ("model", LogisticRegression(C=C, max_iter=2000))])


def forest(min_samples_leaf):
    return Pipeline([("prep", _onehot(NUMERIC, CATEGORICAL)),
                     ("model", RandomForestClassifier(
                         n_estimators=200, min_samples_leaf=min_samples_leaf,
                         max_features="sqrt", n_jobs=-1, random_state=SEED))])


def boosting(learning_rate, max_leaf_nodes):
    encode = ColumnTransformer([
        ("num", "passthrough", NUMERIC),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               min_frequency=100), CATEGORICAL)])
    mask = [False] * len(NUMERIC) + [True] * len(CATEGORICAL)
    return Pipeline([("prep", encode), ("model", HistGradientBoostingClassifier(
        learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes, max_iter=250,
        min_samples_leaf=100, l2_regularization=1.0, categorical_features=mask,
        early_stopping=False, random_state=SEED))])


# name -> (label, factory, parameter grid)
CANDIDATES = {
    "counts_logistic": ("Logistic, 8 counts", lambda **p: logistic(COUNTS, [], **p),
                        [dict(C=c) for c in (0.01, 0.1, 1.0)]),
    "full_logistic": ("Logistic, full features", lambda **p: logistic(NUMERIC, CATEGORICAL, **p),
                      [dict(C=c) for c in (0.01, 0.1, 1.0)]),
    "random_forest": ("Random forest, full features", forest,
                      [dict(min_samples_leaf=n) for n in (25, 100)]),
    "boosting": ("Gradient boosting, full features", boosting,
                 [dict(learning_rate=r, max_leaf_nodes=n) for r, n in
                  ((0.02, 15), (0.03, 31), (0.06, 15))]),
}
