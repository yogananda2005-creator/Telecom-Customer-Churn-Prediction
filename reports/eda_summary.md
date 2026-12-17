# Exploratory Data Analysis Summary

> **SYNTHETIC DEMONSTRATION DATA.** These results describe generated records, not the client's customers.

## Insights

- Overall churn rate is 24.0% (240 of 1000).
- Churners tend to have lower data_used (median 2626 vs 5724.5; rank-biserial -0.48, Holm p 3.8e-28).
- Churners tend to have lower calls_made (median 33 vs 55; rank-biserial -0.32, Holm p 3.7e-13).
- Churners tend to have lower age (median 39 vs 48; rank-biserial -0.25, Holm p 6.8e-08).
- Churn differs by state: Telangana 33.9% vs Karnataka 15.9% (Holm p 0.011).
- Churn differs by city: Hyderabad 33.9% vs Bangalore 15.9% (Holm p 0.011).
- Churners tend to have lower num_dependents (median 2 vs 2; rank-biserial -0.11, Holm p 0.04).
- No clear association after multiple-test correction: estimated_salary, gender, telecom_partner, sms_sent. This does not prove there is none.

These are associations, not causes.

## Numerical features

```
                      mean   median     mode       std      min        q1        q3       max  skew  iqr_outliers
age                  45.82     46.0     31.0     16.62     18.0     32.00      60.0      74.0  0.03           0.0
num_dependents        2.00      2.0      4.0      1.42      0.0      1.00       3.0       4.0  0.01           0.0
estimated_salary  83185.25  80971.5  20313.0  37722.79  20054.0  50107.75  115549.5  149619.0  0.06           0.0
calls_made           50.10     50.0     75.0     28.88      0.0     24.00      75.0     100.0  0.03           0.0
sms_sent             24.43     24.0     13.0     14.91      0.0     12.00      38.0      50.0  0.07           0.0
data_used          5052.50   5180.5   1577.0   2806.89    100.0   2572.50    7470.5    9994.0  0.00           0.0
```

## Categorical distributions and churn rates

### telecom_partner

```
                 customers  churn_rate
telecom_partner                       
Airtel                 243       0.226
BSNL                   245       0.224
Reliance Jio           267       0.251
Vodafone               245       0.257
```

### gender

```
        customers  churn_rate
gender                       
F             510       0.249
M             490       0.231
```

### state

```
             customers  churn_rate
state                             
Delhi              159       0.233
Karnataka          182       0.159
Maharashtra        152       0.204
Tamil Nadu         157       0.217
Telangana          177       0.339
West Bengal        173       0.283
```

### city

```
           customers  churn_rate
city                            
Bangalore        182       0.159
Chennai          157       0.217
Delhi            159       0.233
Hyderabad        177       0.339
Kolkata          173       0.283
Mumbai           152       0.204
```

## Association tests

```
         feature           test  effect  p_value  p_holm
       data_used Mann-Whitney U -0.4793   0.0000  0.0000
      calls_made Mann-Whitney U -0.3232   0.0000  0.0000
             age Mann-Whitney U -0.2462   0.0000  0.0000
           state     Chi-square  0.1392   0.0016  0.0115
            city     Chi-square  0.1392   0.0016  0.0115
  num_dependents Mann-Whitney U -0.1111   0.0080  0.0400
estimated_salary Mann-Whitney U  0.0671   0.1166  0.4664
          gender     Chi-square  0.0192   0.5437  1.0000
 telecom_partner     Chi-square  0.0338   0.7670  1.0000
        sms_sent Mann-Whitney U  0.0117   0.7850  1.0000
```

## Tenure

Not analysed: the specification gives no valid reference date. Registration dates run from 2020-01-02 to 2023-04-13.

## Figures

![eda_age_distribution](figures/eda_age_distribution.png)
![eda_boxplots](figures/eda_boxplots.png)
![eda_churn_by_city](figures/eda_churn_by_city.png)
![eda_churn_by_gender](figures/eda_churn_by_gender.png)
![eda_churn_by_state](figures/eda_churn_by_state.png)
![eda_churn_by_telecom_partner](figures/eda_churn_by_telecom_partner.png)
![eda_churn_distribution](figures/eda_churn_distribution.png)
![eda_churn_percentage_by_feature](figures/eda_churn_percentage_by_feature.png)
![eda_correlation_heatmap](figures/eda_correlation_heatmap.png)
![eda_customer_segments](figures/eda_customer_segments.png)
![eda_histograms](figures/eda_histograms.png)
![eda_usage_behaviour](figures/eda_usage_behaviour.png)
