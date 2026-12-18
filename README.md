# Predicting early readmission after a diabetes encounter
[Feature study and model selection decision](STUDY.md) · [Fold results](study.json)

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

Run `python3 -m unittest` in the project environment. Build the aggregate dashboard with `docker build -t portfolio-demo .` and start it with `docker run --rm -p 127.0.0.1:8080:8080 portfolio-demo`. Open http://localhost:8080. The image serves a browser application and aggregate snapshots. Regenerating analysis files does not automatically refresh the embedded data.

## What happens with capacity to review roughly 10% of encounters?

Run `python evaluate.py` after downloading the data. Five patient-grouped folds compare four regularization strengths using mean average precision. C = 0.1 won. The 90th percentile of out-of-fold training scores sets a 0.179 threshold before testing. The original holdout has been examined before, so these results remain exploratory.

Of 20,153 test encounters, 1,921 were flagged. They included 431 of 2,151 early returns (22.4% precision and 20.0% recall). This misses 1,720 returns. The model alone would be a poor screening rule. ROC AUC was 0.6304 with a 95% patient-cluster bootstrap interval of 0.616–0.644 across 300 resamples, conditional on the fitted model.

[evaluation.json](evaluation.json) includes calibration deciles, a sampled precision-recall curve, age groups with 300+ encounters, and fold-level attribution variability. Small subgroup estimates are uncertain. To record each candidate locally, install mlflow separately and run `python track.py`.

## Local scoring demo and batch monitoring

Run `python serve.py`, then in another shell:

    curl -H 'Content-Type: application/json' --data @example.json http://127.0.0.1:8091/score
    python monitor.py data/diabetic_data.csv

Use fictional inputs only. The API runs on loopback. The monitor flags feature means that shift by at least 0.25 training standard deviations, a demonstration threshold. The original file is a smoke test only. Actual performance monitoring requires new labels.

Optional Streamlit interface: install streamlit and run `streamlit run app.py`. The public dashboard uses browser-side calculations on fictional counts. The Python API and Streamlit app run separately.
