# Final Project Report: Telecom Customer Churn Prediction (PRCL-0017)

> **SYNTHETIC DEMONSTRATION.** All numbers come from generated records with a churn pattern
> planted by `scripts/make_synthetic_data.py`. They are not client findings.

## 1. Executive summary

A working pipeline and six-page application were built and tested. On the synthetic hold-out set
the chosen logistic regression reached ROC-AUC 0.782 and PR-AUC 0.529 (no-skill 0.240). At the
cost-based threshold of 0.20 it found 38 of 48 churners and also flagged 52 non-churners.
Status: **PARTIALLY COMPLETE**, because the real data has not been analysed.

## 2. Business understanding

Missing a customer who leaves loses revenue; contacting one who would have stayed costs an offer.
The client has not given either cost, so a 3:1 ratio is assumed and configurable.

## 3. Data understanding

1,000 synthetic rows, 14 columns, churn rate 24.0%. The specification states 1,000 rows with no
missing values for the client data; this has not been independently verified.

## 4. Data cleaning

The synthetic file needed none. The code handles negative usage values (treated as missing),
missing values (median or most frequent, learned from training rows), duplicate IDs and invalid
targets (training stops). Source files are never edited. See `data_quality_report.md`.

## 5. Exploratory analysis

Full output: `eda_summary.md`. Churners had lower data use (median 2,626 vs 5,725), fewer calls
(33 vs 55) and were younger (39 vs 48). These match the planted pattern.

**Caution worth carrying to the real data:** the tests also reported a state/city difference
(Telangana 33.9% vs Karnataka 15.9%, Holm p = 0.011) although the generator gives location **no
effect**. A chance result can pass a significance test. Treat single findings on 1,000 rows as
leads to confirm, not facts.

## 6. Feature engineering

Used: age, num_dependents, estimated_salary, calls_made, sms_sent, data_used, telecom_partner,
gender, state, city. Excluded: customer_id (identifier), pincode (high cardinality),
date_of_registration (no documented reference date). State and city map one-to-one in the
synthetic data, so they duplicate each other.

## 7. Model development

Stratified 80/20 split, 5-fold CV on the 800 training rows, grid search, class weights offered as
a tuning option, no resampling.

## 8. Model comparison (CV PR-AUC, mean and standard deviation)

| Model | PR-AUC | ROC-AUC |
|---|---|---|
| Logistic Regression | 0.616 ± 0.057 | 0.826 |
| Gradient Boosting | 0.592 ± 0.055 | 0.813 |
| Random Forest | 0.563 ± 0.030 | 0.805 |
| Decision Tree | 0.482 ± 0.030 | 0.765 |

Logistic regression is both best and simplest. The synthetic pattern is logistic, which favours
it; the ranking may differ on real data.

## 9. Evaluation results (200 test rows)

Accuracy 0.690, precision 0.422, recall 0.792, F1 0.551, ROC-AUC 0.782 (95% interval
0.701-0.856), PR-AUC 0.529 (0.396-0.685). At threshold 0.50 recall falls to 0.375. Sigmoid
calibration improved out-of-fold Brier score from 0.146 to 0.135. Removing gender, state and city
barely changed CV PR-AUC (0.616 with, 0.615 without), so consider dropping them. Details and group
comparison: `model_evaluation_report.md`.

## 10. Churn risk scoring

Score = probability × 100, rounded. Flag YES at probability ≥ 0.20. Bands: Low < 0.30,
Medium 0.30 to < 0.60, High ≥ 0.60. Because flag and bands are separate, probabilities from 0.20
to 0.30 are **flagged YES but banded Low**. The client should decide whether to align them.
On all 1,000 synthetic rows: 435 flagged; 684 Low, 223 Medium, 93 High.

## 11. Screenshots

![Dashboard](figures/app_Executive_Dashboard.png)
![Individual prediction](figures/app_individual_result.png)
![Batch prediction](figures/app_batch_result.png)
![Model performance](figures/app_Model_Performance.png)

## 12. Recommendations

These concern how to proceed, not what drives the client's churn.

1. Confirm **when** usage is measured relative to churn. If it includes the period after a
   customer started leaving, low usage would leak the outcome and inflate scores.
2. Agree the retention offer cost and the value of a saved customer, then reset the threshold.
3. Ask what `data_used` units are and whether a registration reference date exists.
4. Before scaling a campaign, hold out a random control group to measure whether offers change
   behaviour. A churn model does not show who can be persuaded.

## 13. Limitations

- Synthetic data only; real performance is unknown and could be near chance.
- 200 test rows give wide intervals; subgroup figures are far less certain.
- Associations are not causes. No fairness certification.
- Individual explanations change one field at a time and ignore interactions.
- No drift monitoring, login, HTTPS or deployment.
- Negative usage is imputed in training but rejected at prediction time.
- Priority ranking ignores customer value.

## 14. Future improvements

Validate on real data; drop redundant or sensitive features if performance holds; rank by expected
value; time-based validation if dated history exists; drift and calibration monitoring.

## 15. Implementation status

See `../FINAL_COMPLETION_REPORT.md`.
