"""Synthetic panel of private funds with reported NAVs and timely text.

The data-generating process mirrors the mechanism studied in the paper:

* each fund has a true quarterly return driven by public markets
  (beta) and by idiosyncratic performance;
* the reported NAV return is a smoothed, lagged version of the true
  return (Getmansky-Lo-Makarov weights);
* during each quarter, text about the portfolio becomes public (news on
  portfolio companies, GP flash updates) whose tone reflects the true
  return, with noise.

The NAV for quarter t reaches the LP with a delay, while market returns and
text are available at once. The question is how much each source helps to
nowcast the NAV before it is reported.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

POSITIVE_SENTENCES = [
    "Portfolio companies delivered strong revenue growth this quarter.",
    "We achieved a successful exit at an attractive multiple.",
    "Operating margins improved across the portfolio.",
    "Management teams exceeded their budget targets.",
    "We see robust demand and favorable pricing in our core sectors.",
    "The add-on acquisition strengthened the platform and its growth outlook.",
    "Cash generation was solid and leverage declined.",
]
NEGATIVE_SENTENCES = [
    "Several portfolio companies faced weak demand and margin pressure.",
    "We recorded an impairment on one investment.",
    "Input cost inflation and delays affected operating results.",
    "One company breached a covenant and we are negotiating with lenders.",
    "The exit process was postponed given challenging market conditions.",
    "Revenue declined and the outlook remains uncertain.",
    "We increased reserves for potential losses in the credit book.",
]
NEUTRAL_SENTENCES = [
    "The fund called capital to complete a follow-on investment.",
    "We held the annual meeting with limited partners in Milan.",
    "The investment team continued to review new opportunities.",
    "Valuations follow the IPEV guidelines.",
    "The portfolio comprises companies in industrials, healthcare and software.",
]


def _letter(rng: np.random.Generator, tone: float) -> str:
    p = 1 / (1 + np.exp(-tone))  # probability that a sentence is positive
    n_tone = rng.poisson(6) + 1
    n_pos = rng.binomial(n_tone, p)
    sentences = (
        list(rng.choice(POSITIVE_SENTENCES, n_pos))
        + list(rng.choice(NEGATIVE_SENTENCES, n_tone - n_pos))
        + list(rng.choice(NEUTRAL_SENTENCES, rng.integers(1, 4)))
    )
    rng.shuffle(sentences)
    return " ".join(sentences)


def simulate_panel(
    n_funds: int = 80,
    n_quarters: int = 48,
    theta: tuple[float, float, float] = (0.40, 0.35, 0.25),
    tone_signal: float = 12.0,
    tone_noise: float = 1.0,
    seed: int | None = 0,
) -> pd.DataFrame:
    """Return a long panel: one row per fund-quarter.

    Columns: fund, quarter, market_return, true_return, reported_return,
    text. `tone_signal` scales how strongly text reflects true returns;
    `tone_noise` adds GP-specific spin unrelated to performance.
    """
    rng = np.random.default_rng(seed)
    market = rng.normal(0.02, 0.08, n_quarters)
    th = np.asarray(theta)
    rows = []
    for f in range(n_funds):
        beta = rng.uniform(0.8, 1.4)
        alpha = rng.normal(0.005, 0.005)
        true = alpha + beta * market + rng.normal(0, 0.05, n_quarters)
        padded = np.r_[np.full(len(th) - 1, true.mean()), true]
        reported = np.array([th @ padded[t + len(th) - 1 - np.arange(len(th))]
                             for t in range(n_quarters)])
        spin = rng.normal(0, 0.3)  # some GPs are structurally more upbeat
        for t in range(n_quarters):
            tone = tone_signal * (true[t] - 0.02) + spin + rng.normal(0, tone_noise)
            rows.append((f, t, market[t], true[t], reported[t], _letter(rng, tone)))
    return pd.DataFrame(rows, columns=["fund", "quarter", "market_return", "true_return",
                                       "reported_return", "text"])
