# Validation and model risk

## Purpose

Keep uncertainty visible and prevent a precise-looking result from being mistaken for a reliable promise.

## Plain-English explanation

Models answer conditional questions. Multiple assumptions and methods are needed because historical averages, correlations, and market regimes can change. A backtest can also look good for the wrong reason.

## Formal / technical definition

| Area | Risk | Planned mitigation |
| --- | --- | --- |
| Goal Engine | Expected-return uncertainty | Multiple documented capital-market assumption sets and sensitivity analysis |
| Goal Engine | Volatility estimation, correlation instability | Alternative estimates and stress across changing dependence |
| Goal Engine | Tail risk, regime change, distribution choice | Gaussian baseline compared with heavy-tail exploration, block bootstrap, and deterministic stresses |
| Goal Engine | Limited history | Report sample limits and parameter uncertainty; do not claim a scenario frequency is a guarantee |
| Goal Engine V1 | Gaussian simple returns can fall below −100% on held assets | Stop the run with an explicit error; do not silently clip or resample; examine alternative return models in later phases |
| Goal Engine V1 | 2033 PV coverage mistaken for ten-year payment success | Label the output as conditional 2033 reserve-proxy coverage; validate actual reserve implementation later |
| Security Engine | Overfitting and factor decay | Transparent primary model, simple baseline, robustness and out-of-sample evaluation |
| Security Engine | Look-ahead bias and data leakage | Point-in-time availability rules and chronological walk-forward validation |
| Security Engine | Survivorship bias and sector effects | Historical universe awareness and sector-aware diagnostics |
| Security Engine | Unstable ML | Compare to simple baseline and expose disagreement; require incremental decision value |

Validation will distinguish unit/regression tests, data checks, model diagnostics, sensitivity analysis, historical evidence, and actual forward decisions. A simulation seed makes an experiment reproducible; it does not make assumptions true. No random temporal train/test split for financial backtests.

## Inputs

Versioned case and model configs, historical data with availability timestamps, candidate methods, and documented evaluation windows.

## Outputs

Validation reports with inputs, assumptions, methods, uncertainty, adverse cases, known limitations, and decisions affected.

## Assumptions

The 99% funding-success target is provisional. Comparison with 97.5% and 99.5% is required before policy choice. No current model estimates funding success.

## Failure modes / limitations

Testing against a narrow period or tuning repeatedly on the same history can produce false confidence. Even rigorous tests cannot remove future uncertainty. Human judgment remains fallible.

## How this affects an investment decision

A model is worth adding only if it improves a real client or investment decision. Confidence claims must be tied to assumptions and independent checks.

## Implementation status

Deterministic accounting and V1 mechanics have regression tests for timing, conservation, seed reproducibility, covariance validity, singular correlation, and manual zero-volatility cases. Statistical calibration, convergence diagnostics, parameter sensitivity, and independent method comparison remain to be completed before policy use.
