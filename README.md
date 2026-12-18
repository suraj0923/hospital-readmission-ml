# Predicting early readmission after a diabetes encounter

[Interactive results](https://suraj0923.github.io/hospital-readmission-ml/) · [Dashboard source](docs/index.html)

```mermaid
flowchart TD
    UCI[UCI CSV] --> Features --> PatientSplit --> Models --> Evaluation
```

How much can eight raw measures and four derived features tell us about an early return?
Across 101,766 encounters from 71,518 patients, 11,357 had a recorded return in fewer than 30 days. A simple logistic model nearly matched boosted trees.

## Held-out performance

Test encounters: 20,153. Early returns: 10.67%.

| Model | ROC AUC | Average precision | Brier score |
|---|---:|---:|---:|
| Training prevalence | 0.5000 | 0.1067 | 0.0954 |
| Logistic regression | 0.6304 | 0.1819 | 0.0929 |
| Gradient boosting | 0.6311 | 0.1791 | 0.0929 |

Higher ROC AUC and average precision are better. Lower Brier scores mean smaller squared probability errors. Logistic regression had slightly higher average precision, so I would keep it as the simpler starting point. These small differences come from one split and may reflect sampling noise.

## Reproduce the analysis

Use Python 3.14 in a fresh virtual environment.

```sh
python3 -m pip install -r requirements.txt
python3 download_data.py
python3 explore.py
python3 -m unittest
python3 train.py
```

The download stays in data/. The separate analyze.py script includes a fictional fallback for practicing without a download.

## Design and limitations

GroupShuffleSplit reserves 20% of patients and keeps every encounter for a patient on one side. Scaling is fitted on training data only. The models use stay length, lab, procedure, medication and diagnosis counts plus prior inpatient, outpatient and emergency visits. Neither identifiers nor the outcome enter the features.

The target is the supplied <30 label versus NO or >30. All rows are retained, including potentially ineligible discharges. This historical benchmark lacks a prospective validation cohort and does not establish clinical suitability. No patient-level predictions are published.

Source: [UCI Diabetes 130-US Hospitals, 1999–2008](https://doi.org/10.24432/C5230J).

## Feature attribution

Derived features capture total prior visits, inpatient share, medications per day and two or more prior stays. For the standardized logistic model, exact interventional SHAP in log-odds equals each coefficient times its centered standardized input. The code checks additivity on every held-out row. Prior inpatient count has the largest mean absolute contribution. Correlated features share information and these rankings do not imply causality.

## Verification and container

Run `python3 -m unittest` in the project environment. Build the aggregate dashboard with `docker build -t portfolio-demo .` and start it with `docker run --rm -p 127.0.0.1:8080:8080 portfolio-demo`. Open http://localhost:8080. The image serves only the saved dashboard. Rerunning the analysis does not update the static snapshot.
