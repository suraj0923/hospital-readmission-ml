"""Count encounters with a recorded early readmission."""
import csv
from collections import Counter
from pathlib import Path

def summarize(rows):
    counts = Counter(row["readmitted"] for row in rows)
    if not counts or counts.keys() - {"<30", ">30", "NO"}:
        raise ValueError("Expected nonempty data with labels <30, >30 or NO")
    total = counts.total()
    early = counts["<30"]
    return total, early, early / total

if __name__ == "__main__":
    path = Path("data/diabetic_data.csv")
    if path.exists():
        print("Local dataset")
        with path.open(encoding="utf-8-sig", newline="") as source:
            result = summarize(csv.DictReader(source))
    else:
        print("Practice data (fictional)")
        labels = ["<30", "NO", ">30", "NO", "NO"]
        result = summarize({"readmitted": label} for label in labels)
    total, early, rate = result
    print(f"Encounters: {total:,}")
    print(f"Early readmissions: {early:,}")
    print(f"Early readmission rate: {rate:.2%}")
