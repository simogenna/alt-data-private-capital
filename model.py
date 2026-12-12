"""Out-of-sample nowcasting of reported NAV returns.

The forecast for quarter t is made before the fund reports its NAV for t.

Models are re-estimated every quarter on all earlier quarters (expanding
window) and predict the current one, so no future information is used.
Performance is measured with the out-of-sample R^2 of Campbell & Thompson
(2008) against the historical-mean forecast, RMSE, and the hit rate on
NAV markdowns (negative reported returns).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from altpc.features import MARKET_FEATURES, TEXT_FEATURES
from altpc.text import tfidf_vectorizer

Predictor = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


def _ridge(cols: list[str]) -> Predictor:
    def fit_predict(train, test):
        m = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        m.fit(train[cols], train["target"])
        return m.predict(test[cols])
    return fit_predict


def _boosting(cols: list[str]) -> Predictor:
    def fit_predict(train, test):
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=3,
                                          random_state=0)
        m.fit(train[cols], train["target"])
        return m.predict(test[cols])
    return fit_predict


def _ridge_tfidf(cols: list[str]) -> Predictor:
    """Numeric features plus TF-IDF of the text in one ridge regression."""
    def fit_predict(train, test):
        vec = tfidf_vectorizer()
        scaler = StandardScaler()
        x_tr = hstack([csr_matrix(scaler.fit_transform(train[cols])),
                       vec.fit_transform(train["text"])])
        x_te = hstack([csr_matrix(scaler.transform(test[cols])),
                       vec.transform(test["text"])])
        m = Ridge(alpha=3.0).fit(x_tr, train["target"])
        return m.predict(x_te)
    return fit_predict


def default_models() -> dict[str, Predictor]:
    both = MARKET_FEATURES + TEXT_FEATURES
    return {
        "Ridge, market data": _ridge(MARKET_FEATURES),
        "Ridge, market + tone": _ridge(both),
        "Ridge, market + TF-IDF": _ridge_tfidf(MARKET_FEATURES),
        "Boosting, market + tone": _boosting(both),
    }


def evaluate(data: pd.DataFrame, models: dict[str, Predictor] | None = None,
             first_test_quarter: int = 16) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Expanding-window evaluation.

    Returns (metrics by model, out-of-sample predictions).
    """
    models = models or default_models()
    quarters = sorted(q for q in data["quarter"].unique() if q >= first_test_quarter)
    preds = []
    for q in quarters:
        train, test = data[data["quarter"] < q], data[data["quarter"] == q]
        out = test[["fund", "quarter", "target"]].copy()
        out["Historical mean"] = train["target"].mean()
        for name, fp in models.items():
            out[name] = fp(train, test)
        preds.append(out)
    preds = pd.concat(preds, ignore_index=True)

    y = preds["target"].to_numpy()
    bench_sse = np.sum((y - preds["Historical mean"]) ** 2)
    rows = {}
    for name in ["Historical mean", *models]:
        p = preds[name].to_numpy()
        rows[name] = {
            "oos_r2": 1 - np.sum((y - p) ** 2) / bench_sse,
            "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
            "markdown_hit_rate": float(np.mean((p < 0) == (y < 0))),
        }
    return pd.DataFrame(rows).T, preds
