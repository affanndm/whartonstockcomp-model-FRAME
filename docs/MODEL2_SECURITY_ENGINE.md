# Model 2: Security Research Engine

## Purpose

Research securities for the growth allocation authorized by Model 1, without changing Laura's total growth-risk budget.

## Plain-English explanation

QARP means Quality at a Reasonable Price. A good business is not automatically a good investment at any price. A transparent screen can narrow a WInS-compatible universe, but a team member must check business quality, financial statements, valuation, risks, and portfolio fit before a proposed trade.

## Formal / technical definition

Planned pipeline: universe → data validation → dated feature engineering → normalization → transparent factor score → shortlist → human fundamental research → valuation / reverse DCF → portfolio fit → human approval. Candidate dimensions are Quality, Valuation, Sustainable Growth, Resilience, and modest Momentum/market confirmation. The conceptual 30/25/20/15/10 weights are provisional discussion material, not adopted parameters or historically optimized weights. Sector-aware comparisons may reduce structural sector differences, but must be tested for small samples and missing data. Reverse DCF asks what growth and margins a market price implies rather than treating one forecast as truth.

Historical tests must use point-in-time securities, filings, availability timestamps, and chronological walk-forward validation. A regularized linear model such as Elastic Net may be a simple challenger baseline; a boosted-tree challenger may follow if it adds robust out-of-sample value. Model disagreement should be shown to researchers, not resolved by automatic trading. **ML is a challenger, not a trade-authority system.**

## Inputs

Approved strategic risk budget, dated eligible universe, price and fundamental data with provenance, documented features, and human research. Missingness is recorded; no silent filling.

## Outputs

Eventually, a dated shortlist with raw and normalized features, missing-data flags, transparent scores, valuation assumptions, model disagreement, research status, and portfolio-fit observations.

## Assumptions

No final factor weights, expected stock returns, universe rules, valuation parameters, or ML hyperparameters are approved yet. A score is a research aid, not a forecast or trade authorization.

## Failure modes / limitations

Look-ahead and survivorship bias, sector composition, stale statements, factor decay, overfitting, and leakage can make a backtest deceptive. Human interpretation and valuation can also be wrong.

## How this affects an investment decision

The engine proposes which securities deserve review within the authorized sleeve. A human team decides whether evidence and price support ownership.

## Implementation status

Only the boundary and roadmap are documented. There is no data pipeline, score, backtest, valuation model, or ML model in this foundation.
