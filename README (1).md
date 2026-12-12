# Alternative Data for Private Capital

![tests](https://github.com/simogenna/alt-data-private-capital/actions/workflows/tests.yml/badge.svg)

Research code for a working paper on a simple idea: **alternative assets call for
alternative data**. Private fund NAVs reach investors months late and are smoothed by
appraisals, while public markets and text about portfolio companies are available
immediately. Can they tell an LP what its private holdings are worth before the
manager reports?

## Research question

At the end of quarter *t* an LP has to value its private funds, but the NAV for *t*
arrives 60 to 120 days later. Using only information available at that date:

1. How much of the next reported NAV return can be nowcast from public markets?
2. Does timely text (news on portfolio companies, GP updates) add information beyond
   market data?
3. Do flexible machine-learning models beat simple linear ones in this setting?

## Results on simulated data

The repository first establishes the method on a simulated panel where the answer is
known, before moving to real data. 80 funds, 48 quarters; models re-estimated every
quarter on past data only and tested on the last 32 quarters.

![Out-of-sample R²](docs/oos_r2.png)

| Model | OOS R² | RMSE | Sign accuracy |
|---|---|---|---|
| Historical mean (benchmark) | 0.0% | 5.8% | 76.1% |
| Ridge, market data | 81.7% | 2.5% | 89.6% |
| Ridge, market + tone | **83.1%** | 2.4% | 90.3% |
| Ridge, market + TF-IDF | 82.9% | 2.4% | 90.1% |
| Gradient boosting, market + tone | 77.1% | 2.8% | 89.3% |

![Text signal](docs/text_signal.png)

What the simulation shows:

- **Public markets do most of the work.** Lagged NAVs and index returns explain over 80%
  of the variance of the next report, because smoothing makes NAVs follow markets with a
  delay. This is the main source of value for an LP.
- **Text adds a small but consistent gain** of 1.4 points of R², because it carries
  information on fund-specific performance that indices miss. A fixed finance
  dictionary works about as well as TF-IDF features learned from the data.
- **Boosting does worse than ridge.** With a few thousand observations and mostly linear
  relationships, a flexible model overfits. More complex is not better by default.

The size of the text effect is a property of the simulation: estimating it on real data
is the purpose of the paper.

## Modules

| Module | What it does |
|---|---|
| `altpc.simulate` | Fund panel: market-driven true returns, GLM-smoothed NAVs, text whose tone reflects true performance |
| `altpc.text` | Dictionary tone (Loughran–McDonald style) and TF-IDF features |
| `altpc.features` | Nowcasting dataset with realistic information timing |
| `altpc.model` | Ridge, ridge + TF-IDF and gradient boosting; expanding-window evaluation with Campbell–Thompson out-of-sample R² |

```bash
pip install -e ".[dev]"
pytest -q                      # 6 tests, including a check that no future data is used
python examples/showcase.py    # charts and tables above
```

## From simulation to the paper

The working paper outline is in [`paper/outline.md`](paper/outline.md). Next steps:

1. Replace the simulated panel with real fund-level NAVs (public pension fund
   disclosures, listed private equity) and public news on portfolio companies.
2. Replace the illustrative word list with the full Loughran–McDonald dictionary and
   test transformer-based sentiment (FinBERT).
3. Add robustness checks: by strategy and vintage, around market drawdowns, and with
   reporting lags of different lengths.

## References

- Ang, A., Chen, B., Goetzmann, W. & Phalippou, L. (2018). Estimating Private Equity
  Returns from Limited Partner Cash Flows. *Journal of Finance*, 73(4).
- Campbell, J. & Thompson, S. (2008). Predicting Excess Stock Returns Out of Sample.
  *Review of Financial Studies*, 21(4).
- Getmansky, M., Lo, A. & Makarov, I. (2004). An Econometric Model of Serial Correlation
  and Illiquidity in Hedge Fund Returns. *Journal of Financial Economics*, 74(3).
- Loughran, T. & McDonald, B. (2011). When Is a Liability Not a Liability? Textual
  Analysis, Dictionaries, and 10-Ks. *Journal of Finance*, 66(1).
- Gu, S., Kelly, B. & Xiu, D. (2020). Empirical Asset Pricing via Machine Learning.
  *Review of Financial Studies*, 33(5).

## Author

**Simone Genna**, Investment Analyst, Private Markets & Quant ·
[LinkedIn](https://www.linkedin.com/in/simone-genna)
