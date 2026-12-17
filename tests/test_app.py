"""Run every page headlessly. Needs a trained model in models/."""

import pytest
from streamlit.testing.v1 import AppTest

from src.utils.config import METADATA_PATH, MODEL_PATH, ROOT

PAGES = [ROOT / "app" / "app.py", *sorted((ROOT / "app" / "pages").glob("*.py"))]
pytestmark = pytest.mark.skipif(
    not (MODEL_PATH.exists() and METADATA_PATH.exists()), reason="no trained model in models/"
)


def test_six_pages_present():
    assert len(PAGES) == 7  # home plus six pages


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_page_runs_without_errors(page):
    app = AppTest.from_file(str(page), default_timeout=60).run()
    assert not app.exception and not app.error


def test_individual_prediction_form():
    page = ROOT / "app" / "pages" / "3_Churn_Prediction.py"
    app = AppTest.from_file(str(page), default_timeout=60).run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    values = {m.label: m.value for m in app.metric}
    assert values["Churn flag"] in ("YES", "NO")
    assert values["Risk category"] in ("Low", "Medium", "High")
    assert 0 <= int(values["Risk score (0-100)"]) <= 100
