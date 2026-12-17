import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.preprocessing.feature_engineering import FeatureBuilder
from src.preprocessing.preprocessing_pipeline import build_pipeline


@pytest.fixture
def fitted(df, cfg):
    pipe = build_pipeline(cfg["features"], LogisticRegression())
    return pipe.fit(df.drop(columns="churn"), df.churn)


def test_identifier_and_leaky_columns_excluded(fitted):
    names = " ".join(fitted.named_steps["preprocess"].get_feature_names_out())
    for column in ("customer_id", "pincode", "churn", "date_of_registration"):
        assert column not in names


def test_fit_uses_training_rows_only(df, cfg):
    train, other = df.iloc[:200], df.iloc[200:].assign(data_used=10**7)
    pipe = build_pipeline(cfg["features"], LogisticRegression()).fit(train, train.churn)
    impute = pipe.named_steps["preprocess"].named_transformers_["num"].named_steps["impute"]
    assert impute.statistics_[-1] == train.data_used.median()
    pipe.predict_proba(other)
    assert impute.statistics_[-1] == train.data_used.median()


def test_unseen_category_and_missing_values(fitted, df):
    row = df.drop(columns="churn").head(2).copy()
    row["telecom_partner"] = "NewTel"
    row["age"] = np.nan
    row["gender"] = None
    prob = fitted.predict_proba(row)[:, 1]
    assert np.isfinite(prob).all() and ((prob >= 0) & (prob <= 1)).all()


def test_missing_column_rejected(fitted, df):
    with pytest.raises(ValueError, match="Missing input columns"):
        fitted.predict_proba(df.drop(columns="calls_made"))


def test_negative_usage_becomes_missing(df):
    builder = FeatureBuilder(numeric=["data_used"]).fit(df)
    assert builder.transform(df.head(1).assign(data_used=-1)).data_used.isna().all()


def test_tenure_only_with_reference_date(df):
    assert "tenure_days" not in FeatureBuilder(numeric=["age"]).fit(df).transform(df)
    builder = FeatureBuilder(numeric=["age"], tenure_reference_date="2021-01-01").fit(df)
    out = builder.transform(df.head(2).assign(date_of_registration=["2020-12-31", "2022-01-01"]))
    assert out.tenure_days.iloc[0] == 1 and np.isnan(out.tenure_days.iloc[1])
