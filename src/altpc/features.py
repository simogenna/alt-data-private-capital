"""Turn the fund panel into a nowcasting dataset.

Timing reflects how LPs actually receive information. At the end of
quarter t an LP must estimate its private holdings, but the fund's NAV for
quarter t arrives only 60-120 days later. What the LP already has:

* NAVs reported up to quarter t-1;
* public market returns up to quarter t;
* timely text about the portfolio (news, GP updates) published during t.

The target is the NAV return the fund will report for quarter t.
"""

from __future__ import annotations

import pandas as pd

from altpc.text import lexicon_tone

MARKET_FEATURES = ["reported_lag1", "reported_lag2", "market_lag0", "market_lag1"]
TEXT_FEATURES = ["tone"]


def build_dataset(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.sort_values(["fund", "quarter"]).copy()
    g = df.groupby("fund")
    df["reported_lag1"] = g["reported_return"].shift(1)
    df["reported_lag2"] = g["reported_return"].shift(2)
    df["market_lag0"] = df["market_return"]
    df["market_lag1"] = g["market_return"].shift(1)
    df["tone"] = df["text"].map(lexicon_tone)
    df["target"] = df["reported_return"]
    cols = ["fund", "quarter", *MARKET_FEATURES, *TEXT_FEATURES, "text", "target"]
    return df[cols].dropna().reset_index(drop=True)
