# Hospital readmission prediction

Can we predict an early return to hospital using information available at discharge?

## Milestone 1 · Measure the outcome

Run `python3 analyze.py` with Python 3.10 or newer. Run `python3 -m unittest -v` to check the calculation. No external packages required.

The demo uses five fictional encounters. One has the label `<30`, giving 1 / 5 = 20%. Each row represents an encounter. One patient may have multiple encounters.

For the full analysis, extract diabetic_data.csv from [UCI Diabetes 130-US Hospitals](https://doi.org/10.24432/C5230J) into data/ and run the same command. Keep raw data local. The script counts rows labeled `<30` and divides by all rows, including `NO` and `>30`. This descriptive fraction uses the supplied labels without clinical exclusions or risk adjustment.

## Next steps

Check duplicate encounters and missing values, define eligible discharges, then split by patient to avoid overlap between training and testing. Compare logistic regression with a simple baseline using precision, recall and calibration. No model has been trained yet.
