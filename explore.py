"""Explore the original encounter table without changing the CSV."""
import pandas as pd

# A DataFrame is a table in memory. Treat question marks as missing.
df = pd.read_csv("data/diabetic_data.csv", keep_default_na=False, na_values=["?", ""], dtype="string")

print(f"Rows: {len(df):,} | Columns: {df.shape[1]}")
print(f"Unique patients: {df['patient_nbr'].nunique():,}")
print(f"Repeated encounter IDs after the first: {df['encounter_id'].duplicated().sum():,}")
print("\nFirst five encounters")
print(df[["age", "time_in_hospital", "readmitted"]].head().to_string(index=False))

print("\nEncounters by readmission label")
print(df["readmitted"].value_counts(dropna=False).to_string())

print("\nMissing values by column")
missing = df.isna().sum()
print(missing[missing > 0].sort_values(ascending=False).to_string())
