"""Load the UCI table and apply the documented cohort rules."""
import pandas as pd

# discharge_disposition_id codes where readmission is impossible or not the goal of care
EXPIRED = {11, 19, 20, 21}
HOSPICE = {13, 14}
DATA_PATH = "data/diabetic_data.csv"


def load(path=DATA_PATH):
    # Only "?" means missing. "None" is a real value in the A1C and glucose columns.
    return pd.read_csv(path, na_values=["?"], keep_default_na=False, low_memory=False)


def cohort(df):
    """Return (eligible rows, exclusion counts)."""
    if not df.readmitted.isin(["NO", "<30", ">30"]).all():
        raise ValueError("Unknown outcome")
    if df.patient_nbr.isna().any() or not df.encounter_id.is_unique:
        raise ValueError("Check patient and encounter keys")
    code = df.discharge_disposition_id
    expired, hospice = code.isin(EXPIRED), code.isin(HOSPICE)
    kept = df[~(expired | hospice)].reset_index(drop=True)
    return kept, dict(raw=len(df), expired=int(expired.sum()),
                      hospice=int(hospice.sum()), eligible=len(kept))


def outcome(df):
    return df.readmitted.eq("<30").astype(int).to_numpy()
