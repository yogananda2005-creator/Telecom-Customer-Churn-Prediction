import io

import pandas as pd
import pytest

from src.prediction.batch_prediction import predict_batch, to_safe_csv
from src.prediction.predict import predict_frame


def batch(trained, frame, cfg):
    return predict_batch(trained["model"], trained["meta"], frame, cfg)


def test_probability_output(trained, df, cfg):
    out = predict_frame(trained["model"], trained["meta"], df, cfg)
    assert len(out) == len(df) and out.churn_probability.between(0, 1).all()


def test_batch_columns_and_ranking(trained, df, cfg):
    results, rejected, _ = batch(trained, df.drop(columns="churn"), cfg)
    assert list(results.columns) == [
        "customer_id",
        "churn_probability",
        "churn_risk_score",
        "predicted_churn",
        "churn_flag",
        "risk_category",
        "retention_priority",
    ]
    assert results.churn_probability.is_monotonic_decreasing and rejected.empty


def test_invalid_rows_reported_and_valid_rows_scored(trained, df, cfg):
    frame = df.head(6).copy().astype({"age": object})
    frame.loc[0, "age"] = "abc"
    frame.loc[1, "data_used"] = -1
    frame.loc[2, "customer_id"] = frame.loc[3, "customer_id"]
    results, rejected, _ = batch(trained, frame, cfg)
    assert len(results) == 2 and len(rejected) == 4
    assert rejected.row_number.tolist() == [2, 3, 4, 5]
    assert "not a number" in rejected.error.iloc[0]


def test_all_rows_invalid(trained, df, cfg):
    results, rejected, _ = batch(trained, df.head(3).assign(age=5), cfg)
    assert results.empty and len(rejected) == 3


def test_blank_and_unseen_values_warn(trained, df, cfg):
    frame = df.head(3).copy()
    frame.loc[0, "gender"] = None
    frame.loc[1, "state"] = "Atlantis"
    results, _, warnings = batch(trained, frame, cfg)
    assert len(results) == 3
    assert any("blank" in w for w in warnings) and any("Atlantis" in w for w in warnings)


@pytest.mark.parametrize(
    "change",
    [
        lambda f: f.drop(columns="age"),
        lambda f: f.drop(columns="customer_id"),
        lambda f: f.head(0),
    ],
)
def test_invalid_upload_rejected(trained, df, cfg, change):
    with pytest.raises(ValueError):
        batch(trained, change(df), cfg)


def test_export_round_trip_and_formula_safety():
    frame = pd.DataFrame({"customer_id": ["=cmd()", "7"], "churn_probability": [0.5, 0.1]})
    back = pd.read_csv(io.StringIO(to_safe_csv(frame)))
    assert back.customer_id.iloc[0] == "'=cmd()"
    assert back.churn_probability.tolist() == [0.5, 0.1]
