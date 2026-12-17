import pytest

from src.modeling.model_selection import choose_threshold, select_model
from src.modeling.train import candidates, split
from src.prediction.predict import load_model


def test_all_four_models_defined():
    assert set(candidates(1)) == {
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
    }


def test_split_is_stratified_and_reproducible(df, cfg):
    a, b = split(df, cfg), split(df, cfg)
    assert list(a[1].index) == list(b[1].index)
    assert not set(a[0].index) & set(a[1].index)
    assert abs(a[2].mean() - a[3].mean()) < 0.03


def test_training_produces_artifact_and_metadata(trained):
    meta = trained["meta"]
    assert trained["paths"][0].is_file()
    assert meta["data_source"] == "synthetic" and meta["selected_model"] in trained["results"]
    assert 0 < meta["threshold"] < 1
    assert "customer_id" not in meta["input_columns"]


def test_artifact_loads_and_matches(trained, df):
    model, meta = load_model(*trained["paths"])
    columns = meta["input_columns"]
    assert (model.predict_proba(df[columns]) == trained["model"].predict_proba(df[columns])).all()


def test_tampered_artifact_rejected(trained, tmp_path):
    bad = tmp_path / "model.joblib"
    bad.write_bytes(trained["paths"][0].read_bytes() + b"x")
    with pytest.raises(ValueError, match="checksum"):
        load_model(bad, trained["paths"][1])


def test_missing_artifact(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "a", tmp_path / "b")


def test_simplest_model_within_one_standard_error(cfg):
    def result(mean, std):
        return {"cv_average_precision_mean": mean, "cv_average_precision_std": std}

    results = {"Logistic Regression": result(0.60, 0.05), "Random Forest": result(0.61, 0.05)}
    assert select_model(results, cfg) == "Logistic Regression"
    results["Random Forest"] = result(0.80, 0.02)
    assert select_model(results, cfg) == "Random Forest"


def test_threshold_follows_costs():
    y = [0, 0, 0, 1, 0, 1, 1, 1]
    p = [0.1, 0.2, 0.3, 0.35, 0.6, 0.7, 0.8, 0.9]
    base = {"threshold_override": None, "cost_false_positive": 1}
    low = choose_threshold(y, p, {**base, "cost_false_negative": 10})
    high = choose_threshold(y, p, {**base, "cost_false_negative": 0.1})
    assert low < high
    assert choose_threshold(y, p, {**base, "threshold_override": 0.4}) == 0.4
