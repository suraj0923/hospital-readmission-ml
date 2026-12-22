"""Fictional encounters shaped like the UCI table, so tests need no download."""
import numpy as np
import pandas as pd

from readmit import features


def frame(n=1200, seed=0):
    rng = np.random.default_rng(seed)
    d = {c: rng.integers(0, 6, n) for c in features.COUNTS}
    d["time_in_hospital"] = rng.integers(1, 15, n)
    d.update(encounter_id=np.arange(n), patient_nbr=rng.integers(0, n // 2, n),
             age=rng.choice(["[50-60)", "[60-70)", "[70-80)"], n),
             admission_type_id=rng.integers(1, 4, n), admission_source_id=rng.choice([1, 7], n),
             discharge_disposition_id=rng.choice([1, 3, 6, 11, 13], n, p=[.6, .15, .15, .05, .05]),
             medical_specialty=rng.choice(["Cardiology", None], n),
             race=rng.choice(["Caucasian", "AfricanAmerican"], n),
             gender=rng.choice(["Female", "Male"], n), payer_code=rng.choice(["MC", None], n),
             max_glu_serum="None", A1Cresult=rng.choice(["None", ">8"], n))
    for c in features.DRUGS:
        d[c] = rng.choice(["No", "Steady", "Up", "Down"], n, p=[.85, .09, .03, .03])
    d["change"], d["diabetesMed"] = rng.choice(["No", "Ch"], n), rng.choice(["No", "Yes"], n)
    for i in (1, 2, 3):
        d[f"diag_{i}"] = rng.choice(["250.01", "428", "486", "V58", None], n)
    risk = 1 / (1 + np.exp(2.6 - 0.45 * d["number_inpatient"]))
    d["readmitted"] = np.where(rng.random(n) < risk, "<30", "NO")
    return pd.DataFrame(d)
