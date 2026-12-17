"""Feature selection as a scikit-learn step, so it is saved with the model."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.data.data_validation import parse_dates

NON_NEGATIVE = ["num_dependents", "estimated_salary", "calls_made", "sms_sent", "data_used"]


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Keep approved columns only; optionally derive tenure from a documented reference date."""

    def __init__(self, numeric=(), categorical=(), tenure_reference_date=None):
        self.numeric = numeric
        self.categorical = categorical
        self.tenure_reference_date = tenure_reference_date

    @property
    def input_columns(self) -> list[str]:
        extra = ["date_of_registration"] if self.tenure_reference_date else []
        return [*self.numeric, *self.categorical, *extra]

    @property
    def numeric_output(self) -> list[str]:
        extra = ["tenure_days"] if self.tenure_reference_date else []
        return [*self.numeric, *extra]

    def fit(self, X, y=None):
        self._check(X)
        self.fitted_ = True
        return self

    def _check(self, X):
        missing = [c for c in self.input_columns if c not in X.columns]
        if missing:
            raise ValueError(f"Missing input columns: {missing}")

    def transform(self, X):
        self._check(X)
        out = pd.DataFrame(index=X.index)
        for col in self.numeric:
            values = pd.to_numeric(X[col], errors="coerce").astype(float)
            if col in NON_NEGATIVE:
                values = values.mask(values < 0)
            out[col] = values
        if self.tenure_reference_date:
            reference = pd.Timestamp(self.tenure_reference_date)
            days = (reference - parse_dates(X["date_of_registration"])).dt.days.astype(float)
            out["tenure_days"] = days.mask(days < 0)
        for col in self.categorical:
            values = X[col].astype("object")
            out[col] = values.where(values.notna(), np.nan)
        return out
