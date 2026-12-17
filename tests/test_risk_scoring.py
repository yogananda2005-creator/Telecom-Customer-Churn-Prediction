import numpy as np
import pytest

from src.prediction.risk_scoring import score

RISK = {"medium_from": 0.30, "high_from": 0.60}


def test_boundaries_and_scores():
    out = score([0, 0.2999, 0.30, 0.5999, 0.60, 1], 0.5, RISK)
    assert out.risk_category.tolist() == ["Low", "Low", "Medium", "Medium", "High", "High"]
    assert out.churn_risk_score.tolist() == [0, 30, 30, 60, 60, 100]


def test_flag_matches_threshold():
    out = score([0.19, 0.20], 0.20, RISK)
    assert out.predicted_churn.tolist() == [0, 1]
    assert out.churn_flag.tolist() == ["NO", "YES"]


@pytest.mark.parametrize("probs", [[-0.1], [1.1], [np.nan], [[0.5]]])
def test_invalid_probability(probs):
    with pytest.raises(ValueError):
        score(probs, 0.5, RISK)


@pytest.mark.parametrize("threshold", [0, 1, 2])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        score([0.5], threshold, RISK)
