# Final Completion Report (PRCL-0017)

## Status: PARTIALLY COMPLETE

The software is implemented and verified on synthetic data. Validation, training and evaluation on
the client dataset have not been done.

## A. Completed

Ingestion (CSV and read-only MySQL code), validation, quality report, EDA and figures, five
executed notebooks, feature selection, preprocessing pipeline, four models, calibration and
threshold selection, evaluation, explanations, risk scoring, six-page app, batch prediction and
export, tests, documentation, Docker files, Windows batch file.

## B. Pending

- Authorization for and loading of the client data.
- All analysis, training and metrics on that data.
- Building the Docker image (no Docker daemon was available).
- Running `run_project.bat` on Windows (only the same Python steps were run, on Linux).
- A live MySQL connection (tested with a fake driver only).
- Deployment (not performed).

## C. Dataset source and verification

`data/synthetic/SYNTHETIC_telecom_churn.csv`, generated with seed 42. No client data was accessed
and no connection to the client database was attempted.

## D. Records and columns

1,000 rows, 14 columns (synthetic).

## E. Data quality

No missing columns, unexpected columns, missing values, duplicates, out-of-range values or invalid
targets. Expected for generated data; says nothing about the client's.

## F. Models trained

Logistic Regression, Decision Tree, Random Forest, Gradient Boosting.

## G. Test metrics (synthetic, 200 rows, threshold 0.20)

| Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|---|
| 0.690 | 0.422 | 0.792 | 0.551 | 0.782 | 0.529 | 0.149 |

Confusion matrix: TN 100, FP 52, FN 10, TP 38.

## H. Selected model

Logistic Regression with sigmoid calibration: highest CV PR-AUC (0.616) and the simplest
candidate.

## I. Artifacts

`models/churn_model.joblib`, `models/model_metadata.json`, `models/metrics.json`.

## J. Application startup

Started on port 8501, health check returned `ok`, all seven views loaded in Chromium with no
exceptions and no page errors.

## K. Individual prediction

Form submitted in the browser with default values: probability 13.8%, score 14, flag NO, Low.

## L. Batch prediction

20-row upload with planted faults: 18 scored, 2 rejected, unseen partner warned. Both CSV
downloads opened with the expected columns. Upload without `age` showed a missing-column error.
Full file: 1,000 scored, 0 rejected, 435 flagged.

## M. Automated tests

56 passed, 0 failed, 0 skipped. `ruff check` passed. A clean copy with a fresh Python 3.12
environment ran every script, passed the 56 tests and reproduced identical test metrics.
The app tests skip if no model has been trained.

## N. Security checks

- The brief's password, username and host appear in none of the 145 project files scanned
  (virtual environment excluded).
- No `.env` file created; `.env` is git-ignored and excluded from Docker.
- Database access is refused without explicit authorization.
- Logs contain no customer identifiers.
- Not done: dependency vulnerability audit, penetration testing.

## O. Known limitations

See section 13 of `reports/final_project_report.md`.

## P. Needed from you or the client

1. Written authorization to read `telecom_churn_data`, or an approved CSV export.
2. A SELECT-only database account and a changed password.
3. Cost of a retention offer and of a lost customer.
4. Definition of the churn and usage time windows, `data_used` units, and any tenure reference date.
