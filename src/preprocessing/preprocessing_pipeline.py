"""FeatureBuilder -> ColumnTransformer -> model, fitted on training rows only."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing.feature_engineering import FeatureBuilder


def build_pipeline(features: dict, model) -> Pipeline:
    builder = FeatureBuilder(
        numeric=list(features["numeric"]),
        categorical=list(features["categorical"]),
        tenure_reference_date=features.get("tenure_reference_date"),
    )
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocess = ColumnTransformer(
        [
            ("num", numeric, builder.numeric_output),
            ("cat", categorical, builder.categorical),
        ]
    )
    return Pipeline([("features", builder), ("preprocess", preprocess), ("model", model)])
