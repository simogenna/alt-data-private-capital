# Reading Between the NAVs: Alternative Data and the Nowcasting of Private Fund Valuations

*Working paper outline, draft*

## Abstract (draft)

Private fund valuations reach investors with a lag of one to two quarters and are
smoothed by appraisal practices. This paper asks whether information available in real
time (public market returns and the tone of text about portfolio companies) can nowcast
the NAV that managers will later report. We build an out-of-sample framework with
realistic information timing, compare dictionary-based and learned text features, and
test linear against machine-learning models.

## 1. Introduction

- Why it matters: LPs value their books, rebalance and manage liquidity on stale data.
- Contribution: a nowcasting framework with realistic timing; evidence on the
  incremental value of text over market data; a comparison of simple and flexible
  models.

## 2. Related literature

- Private equity performance and NAV measurement: Kaplan & Schoar (2005); Harris,
  Jenkinson & Kaplan (2014); Phalippou (2020); Ang, Chen, Goetzmann & Phalippou (2018).
- Smoothing and stale prices: Geltner (1993); Getmansky, Lo & Makarov (2004).
- Textual analysis in finance: Loughran & McDonald (2011, 2016); FinBERT.
- Machine learning and return prediction: Gu, Kelly & Xiu (2020).

## 3. Hypotheses

- H1: Public market returns nowcast reported NAV changes (smoothing creates predictable lags).
- H2: Text tone adds information beyond market data, especially for fund-specific moves.
- H3: The text effect is larger for funds with lower beta and in market drawdowns.

## 4. Data

- Fund NAVs and cash flows: public pension fund disclosures; listed private equity as
  a cross-check.
- Public markets: sector and size indices matched to fund strategy.
- Text: news on portfolio companies and public GP communications, with timestamps.
- Simulated panel (this repository) to validate the method where the truth is known.

## 5. Method

- Timing: at quarter-end *t*, inputs are NAVs up to *t−1*, markets and text up to *t*.
- Models: ridge, ridge with TF-IDF, gradient boosting; FinBERT sentiment as extension.
- Evaluation: expanding window; out-of-sample R² vs historical mean (Campbell &
  Thompson, 2008); RMSE; accuracy on markdowns; Diebold–Mariano tests.

## 6. Results

- Simulation results (see README).
- Real-data results: to do.

## 7. Robustness

- By strategy (buyout, venture, credit, infrastructure) and vintage.
- Crisis periods (2008, 2020, 2022).
- Alternative reporting lags and text sources.

## 8. Conclusion and implications for LPs

## Timeline

| Weeks | Task |
|---|---|
| 1–2 | Literature review, refine question |
| 3–5 | Data collection |
| 6–8 | Models on real data |
| 9–10 | Results and robustness |
| 11–12 | Writing, code release, SSRN |
