"""Generate the charts and tables shown in the README (simulated data only).

Run from the repository root:  python examples/showcase.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from altpc import build_dataset, evaluate, lexicon_tone, simulate_panel

DOCS = Path(__file__).resolve().parents[1] / "docs"
DOCS.mkdir(exist_ok=True)
INK, TEAL, ORANGE, GREY, PLUM = "#1f2933", "#2f6f73", "#c06c34", "#9aa5b1", "#6b4c7a"

panel = simulate_panel()
data = build_dataset(panel)
metrics, preds = evaluate(data)
print("Out-of-sample nowcasting performance")
print(metrics.round(3).to_string())

# 1. Out-of-sample R^2 by model ---------------------------------------------
models = [m for m in metrics.index if m != "Historical mean"]
colors = [GREY, TEAL, ORANGE, PLUM]
fig, ax = plt.subplots(figsize=(8.5, 3.8))
vals = metrics.loc[models, "oos_r2"] * 100
bars = ax.barh(models, vals, color=colors)
ax.bar_label(bars, labels=[f"{v:.1f}%" for v in vals], padding=4, fontsize=9)
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("Out-of-sample R² vs historical-mean forecast")
ax.set_title("Nowcasting the NAV before it is reported: simulated panel, 80 funds, 32 test quarters",
             fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(DOCS / "oos_r2.png", dpi=150)

# 2. Text tone vs true performance -----------------------------------------
tone = panel["text"].map(lexicon_tone)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
ax1.scatter(panel["true_return"] * 100, tone, s=4, alpha=0.15, color=TEAL)
bins = np.quantile(panel["true_return"], np.linspace(0, 1, 11))
mid = panel.groupby(np.digitize(panel["true_return"], bins[1:-1]))
ax1.plot(mid["true_return"].mean() * 100, tone.groupby(np.digitize(panel["true_return"],
         bins[1:-1])).mean(), color=ORANGE, lw=2.2, marker="o", label="Decile average")
ax1.set_xlabel("True quarterly return (%)")
ax1.set_ylabel("Net tone of portfolio text")
ax1.set_title("Text tone tracks true performance", fontsize=10)
ax1.spines[["top", "right"]].set_visible(False)
ax1.legend(frameon=False, fontsize=9)

fund = preds["fund"].iloc[0]
f = preds[preds["fund"] == fund]
ax2.plot(f["quarter"], f["target"] * 100, color=INK, lw=2, label="Reported NAV return")
ax2.plot(f["quarter"], f["Ridge, market data"] * 100, color=GREY, lw=1.6, ls="--",
         label="Nowcast: market data")
ax2.plot(f["quarter"], f["Ridge, market + tone"] * 100, color=ORANGE, lw=1.6,
         label="Nowcast: market + tone")
ax2.axhline(0, color=INK, lw=0.6)
ax2.set_xlabel("Quarter")
ax2.set_ylabel("Return (%)")
ax2.set_title(f"One fund out of sample (fund {fund})", fontsize=10)
ax2.spines[["top", "right"]].set_visible(False)
ax2.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(DOCS / "text_signal.png", dpi=150)
print(f"\nCorrelation tone / true return: {np.corrcoef(tone, panel['true_return'])[0, 1]:.2f}")
print(f"Test quarters: {preds['quarter'].nunique()}, observations: {len(preds)}")
