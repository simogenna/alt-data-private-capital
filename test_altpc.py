import numpy as np
import pytest

from altpc import build_dataset, evaluate, lexicon_tone, simulate_panel
from altpc.features import MARKET_FEATURES, TEXT_FEATURES
from altpc.model import _ridge


@pytest.fixture(scope="module")
def panel():
    return simulate_panel(n_funds=40, n_quarters=36, seed=2)


@pytest.fixture(scope="module")
def data(panel):
    return build_dataset(panel)


def test_lexicon_tone():
    assert lexicon_tone("Strong growth and robust demand.") == 1.0
    assert lexicon_tone("Weak demand and an impairment.") == -1.0
    assert lexicon_tone("The fund held its annual meeting.") == 0.0


def test_panel_shape_and_smoothing(panel):
    assert len(panel) == 40 * 36
    # smoothing: reported returns are less volatile than true returns
    assert panel["reported_return"].std() < panel["true_return"].std()


def test_text_tracks_true_performance(panel):
    tone = panel["text"].map(lexicon_tone)
    assert np.corrcoef(tone, panel["true_return"])[0, 1] > 0.3


def test_target_and_lags_are_aligned(panel, data):
    row = data.iloc[10]
    fund = panel[panel.fund == row.fund].set_index("quarter")["reported_return"]
    assert row.target == pytest.approx(fund[row.quarter])
    assert row.reported_lag1 == pytest.approx(fund[row.quarter - 1])


def test_current_nav_is_not_a_feature(data):
    # the NAV being nowcast must never appear among the inputs
    for col in ["reported_lag1", "reported_lag2"]:
        assert not np.isclose(data[col], data["target"]).all()


def test_text_adds_predictive_power(data):
    models = {
        "market": _ridge(MARKET_FEATURES),
        "market+tone": _ridge(MARKET_FEATURES + TEXT_FEATURES),
    }
    metrics, _ = evaluate(data, models, first_test_quarter=12)
    assert metrics.loc["Historical mean", "oos_r2"] == pytest.approx(0.0)
    assert metrics.loc["market", "oos_r2"] > 0
    assert metrics.loc["market+tone", "oos_r2"] > metrics.loc["market", "oos_r2"]
