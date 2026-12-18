"""Compare aggregate feature means against the training baseline."""
import json
import sys
import pandas as pd
from serve import MODEL, KEYS


def drift(batch):
    x = batch[KEYS]
    if len(x) < 100 or x.isna().any().any():
        raise ValueError("Need at least 100 complete encounters")
    changes = {k: float((x[k].mean()-MODEL["means"][k])/MODEL["sd"][k]) for k in KEYS}
    return {"standardized_change": changes, "review": [k for k,v in changes.items() if abs(v) >= .25]}


if __name__ == "__main__":
    print(json.dumps(drift(pd.read_csv(sys.argv[1])), indent=2))
