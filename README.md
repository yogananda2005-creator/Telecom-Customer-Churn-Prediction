# Telecom Customer Churn Prediction (PRCL-0017)

> **Status: PARTIALLY COMPLETE.** Built and tested on **synthetic demonstration data**. The client
> dataset has not been accessed. No score here says anything about real customers.

## Business problem and objectives

A telecom provider wants to find customers who may leave. The system identifies patterns associated
with churn, estimates churn probability, produces a 0-100 risk score, sets a CHURN-FLAG
(YES=1 / NO=0) and ranks customers for retention campaigns.

## Dataset

Specification: 1,000 rows, 14 columns, target `churn`.

`customer_id, telecom_partner, gender, age, state, city, pincode, date_of_registration,
num_dependents, estimated_salary, calls_made, sms_sent, data_used, churn`

## Technology

Python 3.12, pandas, NumPy, scikit-learn, SciPy, Matplotlib, Seaborn, Plotly, Streamlit, Joblib,
pytest, MySQL Connector/Python, python-dotenv, PyYAML. Exact versions: `requirements.txt`
(direct) and `requirements-lock.txt` (full Linux freeze).

## Architecture

```
CSV or read-only MySQL -> validation -> FeatureBuilder -> ColumnTransformer -> classifier
   -> calibration -> probability -> score / flag / risk band -> Streamlit app, CSV export
```

`src/` library code, `scripts/` command line steps, `app/` Streamlit, `tests/`, `config/`,
`notebooks/`, `reports/`, `models/` (generated artifacts).


## Model performance (synthetic test data)

The Logistic Regression model was selected for the demonstration.

| Metric | Result |
|---|---:|
| Accuracy | 69.0% |
| Precision | 42.2% |
| Recall | 79.2% |
| F1-score | 55.1% |
| ROC-AUC | 78.2% |
| PR-AUC | 52.9% |
| Brier score | 0.149 |

- Training dataset: 1,000 synthetic records.
- Test evaluation: 200 records.
- Churn recall: 79.2%.
- Prediction output: 1,000 scored records in the demonstration run.

**Disclaimer:** These results are from synthetic demonstration data only. They do not represent actual telecom customer performance or production effectiveness.

## Installation (Windows)


Install Python 3.12, then either double-click `run_project.bat` or run:

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Linux/macOS: `python3.12 -m venv .venv && . .venv/bin/activate`, then the same `pip` command.

## Run (from the project root)

```bash
python scripts/make_synthetic_data.py   # demonstration data only
python scripts/validate_data.py         # reports/data_quality_report.md
python scripts/run_eda.py               # reports/eda_summary.md and figures
python scripts/train_model.py           # models/
python scripts/evaluate_model.py        # reports/model_evaluation_report.md
python scripts/generate_predictions.py  # data/processed/predictions.csv
python -m pytest -q --basetemp=.pytest_tmp
streamlit run app/app.py                # http://localhost:8501
```

## Using the real data

1. Get written approval from the data owner.
2. Either put the approved export at `data/raw/telecom_churn_data.csv` and set
   `data.source: csv` in `config/config.yaml`, **or** copy `.env.example` to `.env`, fill it in,
   set `DB_ACCESS_AUTHORIZED=true` and set `data.source: mysql`.
3. Run `validate_data.py` first and read the quality report.
4. Run the EDA, training and evaluation steps again.

There is no automatic fallback: a missing real dataset raises an error.

## Configuration (`config/config.yaml`)

- `decision.cost_false_negative` / `cost_false_positive`: assumed 3:1; sets the flag threshold.
- `decision.threshold_override`: fixed threshold instead of the cost-based one.
- `risk.medium_from`, `risk.high_from`: 0.30 and 0.60. Demonstration values, not policy.
- `features.tenure_reference_date`: enables tenure; set only if the client documents a date.

Retrain after changing anything under `features`, `training` or `decision`.

## Batch prediction

Upload a CSV on the Batch Prediction page (5 MB limit) or run
`python scripts/generate_predictions.py --input file.csv --output out.csv`.
Required: `customer_id` and the ten model features. Invalid rows are listed with a reason; valid
rows are still scored. Blank values are imputed and reported.

## Docker

```bash
docker compose up --build
```

Train the model first: the image copies `models/`. **The image has not been built or tested.**
The port is bound to `127.0.0.1` because the app has no login. Before any shared deployment add
authentication and HTTPS. Nothing has been deployed.

## Security

- Credentials only in `.env` (git-ignored). Never put them in code or tickets.
- Database code runs one `SELECT` in a read-only transaction. Also ask for a SELECT-only account.
- The client brief contains a database password in plain text. Restrict that file and ask for the
  password to be changed.
- Load `.joblib` files only if this project produced them; the checksum detects accidental change,
  not a deliberate attacker who can edit both files.
- Logs hold counts and model versions, not customer identifiers.

## Troubleshooting

| Message | Action |
|---|---|
| Model not found | `python scripts/train_model.py` |
| Model file does not match its metadata checksum | Retrain |
| Evaluation is missing or belongs to another model | `python scripts/evaluate_model.py` |
| This dataset differs from the training dataset | Retrain on the current data |
| Database access is not authorized | See "Using the real data" |
| `py` not recognised | Install Python 3.12 from python.org with the launcher |

## Limitations

See section 13 of `reports/final_project_report.md`.

## Application Screenshots

The following screenshots demonstrate the Streamlit application and its main features. All screenshots are from the synthetic-data demonstration.

### 1. Executive Dashboard

![Executive Dashboard](screenshots/01_Executive_Dashboard/app_Executive_Dashboard.png)

### 2. Customer Analysis

![Customer Analysis](screenshots/02_Customer_Analysis/app_Customer_Analysis.png)

### 3. Churn Prediction

![Churn Prediction](screenshots/03_Churn_Prediction/app_Churn_Prediction.png)

### 4. Batch Prediction

![Batch Prediction](screenshots/04_Batch_Prediction/app_Batch_Prediction.png)

### 5. Model Performance

![Model Performance](screenshots/05_Model_Performance/app_Model_Performance.png)

### 6. About Project

![About Project](screenshots/06_About_Project/app_About_Project.png)

### 7. Exploratory Data Analysis (EDA)

The project includes visualizations for churn distribution, customer demographics, usage behaviour, correlations, and customer segments.

See the complete collection in [`screenshots/07_EDA_Graphs/`](screenshots/07_EDA_Graphs/).

**Note:** All displayed results are generated using synthetic demonstration data and do not represent actual telecom customer records.
