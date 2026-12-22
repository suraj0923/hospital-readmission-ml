"""Turn raw discharge-time columns into model inputs. No fitting happens here."""
import numpy as np
import pandas as pd

COUNTS = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
          "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
CODES = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]
DRUGS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
         "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
         "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide", "examide",
         "citoglipton", "insulin", "glyburide-metformin", "glipizide-metformin",
         "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone"]
TEXT = ["age", "medical_specialty", "diag_1", "diag_2", "diag_3", "max_glu_serum",
        "A1Cresult", "insulin", "change", "diabetesMed"]
RAW = COUNTS + CODES + TEXT + [d for d in DRUGS if d != "insulin"]

NUMERIC = COUNTS + ["age_years", "prior_visits", "prior_inpatient_share",
                    "medications_per_day", "labs_per_day", "drugs_on", "drugs_up", "drugs_down"]
CATEGORICAL = CODES + ["medical_specialty", "diag_1_group", "diag_2_group", "diag_3_group",
                       "max_glu_serum", "A1Cresult", "insulin", "change", "diabetesMed"]


def diagnosis_group(code):
    """ICD-9 grouping following Strack et al. (2014)."""
    if pd.isna(code) or str(code) == "":
        return "Missing"
    code = str(code)
    if code[0] in "VE":
        return "Other"
    n = int(float(code))
    if n == 250:
        return "Diabetes"
    for name, low, high, extra in (("Circulatory", 390, 459, 785), ("Respiratory", 460, 519, 786),
                                   ("Digestive", 520, 579, 787), ("Genitourinary", 580, 629, 788),
                                   ("Injury", 800, 999, None), ("Musculoskeletal", 710, 739, None),
                                   ("Neoplasm", 140, 239, None)):
        if low <= n <= high or n == extra:
            return name
    return "Other"


def build(df):
    """Model matrix with stable column order: NUMERIC then CATEGORICAL."""
    x = df[COUNTS].astype(float).copy()
    x["age_years"] = df.age.str.extract(r"(\d+)")[0].astype(float) + 5
    x["prior_visits"] = x.number_inpatient + x.number_emergency + x.number_outpatient
    x["prior_inpatient_share"] = x.number_inpatient / x.prior_visits.clip(lower=1)
    x["medications_per_day"] = x.num_medications / x.time_in_hospital.clip(lower=1)
    x["labs_per_day"] = x.num_lab_procedures / x.time_in_hospital.clip(lower=1)
    drugs = df[DRUGS]
    x["drugs_on"] = drugs.ne("No").sum(axis=1).astype(float)
    x["drugs_up"] = drugs.eq("Up").sum(axis=1).astype(float)
    x["drugs_down"] = drugs.eq("Down").sum(axis=1).astype(float)
    for c in CODES:
        x[c] = df[c].astype(int).astype(str)
    for c in ["medical_specialty", "max_glu_serum", "A1Cresult", "insulin", "change", "diabetesMed"]:
        x[c] = df[c].where(df[c].notna(), "Missing").astype(str)
    for i in (1, 2, 3):
        x[f"diag_{i}_group"] = df[f"diag_{i}"].map(diagnosis_group)
    assert np.isfinite(x[NUMERIC].to_numpy()).all(), "Missing or invalid numeric input"
    return x[NUMERIC + CATEGORICAL]
