# Model Evaluation Report

> **SYNTHETIC DEMONSTRATION DATA.** These results describe generated records, not the client's customers.

- Model version: `20261217022043-de9629eb`
- Selected model: **Logistic Regression**, calibration: sigmoid
- Rows: 800 train / 200 test (stratified, seed 42)

## Selection protocol

1. Each model is tuned with stratified 5-fold CV on training data, scored by PR-AUC.
2. The simplest model within one standard error of the best CV PR-AUC is chosen.
3. Calibration (none, sigmoid, isotonic) is chosen by out-of-fold Brier score: none 0.1460, sigmoid 0.1350, isotonic 0.1363.
4. Threshold 0.20 minimises expected cost on out-of-fold training predictions, assuming a missed churner costs 3.0 and a wasted offer costs 1.0. These costs are assumptions, not client figures.
5. The test set is not used for any of these choices.

## Cross-validation (training data)

| Model | PR-AUC | std | ROC-AUC | std | Best parameters |
|---|---|---|---|---|---|
| Logistic Regression | 0.616 | 0.057 | 0.826 | 0.029 | {'alpha': 100.0, 'class_weight': None} |
| Decision Tree | 0.482 | 0.030 | 0.765 | 0.032 | {'class_weight': 'balanced', 'max_depth': 5, 'min_samples_leaf': 30} |
| Gradient Boosting | 0.592 | 0.055 | 0.813 | 0.039 | {'learning_rate': 0.1, 'max_depth': 1, 'n_estimators': 150} |
| Random Forest | 0.563 | 0.030 | 0.805 | 0.023 | {'class_weight': 'balanced', 'max_depth': 6, 'min_samples_leaf': 20} |

## Final model on the test set

| Metric | Threshold 0.20 | Threshold 0.50 | No-skill baseline |
|---|---|---|---|
| accuracy | 0.690 | 0.775 | 0.240 |
| precision | 0.422 | 0.545 | 0.240 |
| recall | 0.792 | 0.375 | 1.000 |
| f1 | 0.551 | 0.444 | 0.387 |
| roc_auc | 0.782 | 0.782 | 0.500 |
| pr_auc | 0.529 | 0.529 | 0.240 |
| brier | 0.149 | 0.149 | 0.182 |

95% bootstrap intervals: ROC-AUC 0.701 to 0.856, PR-AUC 0.396 to 0.685.

Confusion matrix: TN 100, FP 52, FN 10, TP 38.

### Classification report

```
              precision    recall  f1-score   support

          NO       0.91      0.66      0.76       152
         YES       0.42      0.79      0.55        48

    accuracy                           0.69       200
   macro avg       0.67      0.72      0.66       200
weighted avg       0.79      0.69      0.71       200

```
## All models on the test set (threshold 0.50, information only)

| Model | accuracy | precision | recall | f1 | roc_auc | pr_auc | brier |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.775 | 0.667 | 0.125 | 0.211 | 0.783 | 0.537 | 0.152 |
| Decision Tree | 0.650 | 0.369 | 0.646 | 0.470 | 0.730 | 0.449 | 0.212 |
| Gradient Boosting | 0.775 | 0.560 | 0.292 | 0.384 | 0.784 | 0.521 | 0.148 |
| Random Forest | 0.715 | 0.433 | 0.604 | 0.504 | 0.768 | 0.483 | 0.195 |

## Threshold trade-off on the test set (illustration, not used to choose)

| Threshold | Precision | Recall | Share flagged | Assumed cost |
|---|---|---|---|---|
| 0.100 | 0.341 | 0.896 | 0.630 | 98.000 |
| 0.200 | 0.422 | 0.792 | 0.450 | 82.000 |
| 0.300 | 0.477 | 0.646 | 0.325 | 85.000 |
| 0.400 | 0.545 | 0.500 | 0.220 | 92.000 |
| 0.500 | 0.545 | 0.375 | 0.165 | 105.000 |
| 0.600 | 0.650 | 0.271 | 0.100 | 112.000 |

## Permutation importance (test set, drop in PR-AUC)

| feature | importance | std |
|---|---|---|
| data_used | 0.172 | 0.048 |
| calls_made | 0.109 | 0.034 |
| age | 0.031 | 0.033 |
| estimated_salary | 0.001 | 0.010 |
| state | -0.002 | 0.011 |
| city | -0.002 | 0.011 |
| telecom_partner | -0.004 | 0.006 |
| gender | -0.009 | 0.005 |
| num_dependents | -0.017 | 0.021 |
| sms_sent | -0.019 | 0.006 |

## Model-specific weights (Logistic Regression, before calibration)

| feature | coefficient |
|---|---|
| data_used | -0.546 |
| calls_made | -0.315 |
| age | -0.267 |
| num_dependents | -0.169 |
| city_Hyderabad | 0.099 |
| state_Telangana | 0.099 |
| estimated_salary | 0.058 |
| state_Karnataka | -0.058 |
| city_Bangalore | -0.058 |
| sms_sent | 0.045 |
| city_Mumbai | -0.031 |
| state_Maharashtra | -0.031 |

Importance and weights show association inside this model. They do not show that a feature causes churn.

## Group comparison (test set)

| attribute | group | customers | churners | churn_rate | flagged_rate | recall | false_positive_rate |
|---|---|---|---|---|---|---|---|
| gender | F | 99 | 29 | 0.293 | 0.444 | 0.793 | 0.300 |
| gender | M | 101 | 19 | 0.188 | 0.455 | 0.789 | 0.378 |
| telecom_partner | Airtel | 56 | 12 | 0.214 | 0.464 | 0.750 | 0.386 |
| telecom_partner | BSNL | 50 | 13 | 0.260 | 0.460 | 0.692 | 0.378 |
| telecom_partner | Reliance Jio | 40 | 11 | 0.275 | 0.500 | 1.000 | 0.310 |
| telecom_partner | Vodafone | 54 | 12 | 0.222 | 0.389 | 0.750 | 0.286 |
| state | Delhi | 38 | 10 | 0.263 | 0.368 | 0.600 | 0.286 |
| state | Karnataka | 31 | 4 | 0.129 | 0.387 | 1.000 | 0.296 |
| state | Maharashtra | 32 | 5 | 0.156 | 0.562 | 0.600 | 0.556 |
| state | Tamil Nadu | 32 | 7 | 0.219 | 0.312 | 0.857 | 0.160 |
| state | Telangana | 31 | 7 | 0.226 | 0.516 | 0.857 | 0.417 |
| state | West Bengal | 36 | 15 | 0.417 | 0.556 | 0.867 | 0.333 |
| age_band | 31-45 | 51 | 8 | 0.157 | 0.529 | 0.625 | 0.512 |
| age_band | 46-60 | 57 | 12 | 0.211 | 0.263 | 0.500 | 0.200 |
| age_band | 61+ | 44 | 9 | 0.205 | 0.318 | 0.889 | 0.171 |
| age_band | <=30 | 48 | 19 | 0.396 | 0.708 | 1.000 | 0.517 |

Groups are small, so differences are very uncertain. This is not a fairness certification.
CV PR-AUC with all features: 0.616; without gender, state and city: 0.615.

## Figures

![roc](figures/model_roc.png)
![pr](figures/model_pr.png)
![confusion_matrix](figures/model_confusion_matrix.png)
![comparison](figures/model_comparison.png)
![feature_importance](figures/model_feature_importance.png)
