# Data Quality Report

> **SYNTHETIC DEMONSTRATION DATA.** These results describe generated records, not the client's customers.

- Data source: `synthetic`
- Records: 1000 (specification: 1000, match: yes)
- Columns: 14 (specification: 14)
- Missing columns: none
- Unexpected columns: none
- Missing values: none
- Duplicate rows: 0
- Duplicate customer_id values: 0
- Non-integer values in numeric columns: none
- Out-of-range values: none
- Invalid target values: 0
- Unparseable registration dates: 0
- Registration date range: ['2020-01-02', '2023-04-13']

## Data types

| Column | Type |
|---|---|
| customer_id | int64 |
| telecom_partner | str |
| gender | str |
| age | int64 |
| state | str |
| city | str |
| pincode | int64 |
| date_of_registration | str |
| num_dependents | int64 |
| estimated_salary | int64 |
| calls_made | int64 |
| sms_sent | int64 |
| data_used | int64 |
| churn | int64 |

## Categorical values (top 20)

- **telecom_partner**: Reliance Jio: 267, BSNL: 245, Vodafone: 245, Airtel: 243
- **gender**: F: 510, M: 490
- **state**: Karnataka: 182, Telangana: 177, West Bengal: 173, Delhi: 159, Tamil Nadu: 157, Maharashtra: 152
- **city**: Bangalore: 182, Hyderabad: 177, Kolkata: 173, Delhi: 159, Chennai: 157, Mumbai: 152

## Treatment

The source file is never modified. In the model pipeline, negative usage values are treated as missing and median-imputed using training rows only. At prediction time, out-of-range rows are rejected with an error message.
