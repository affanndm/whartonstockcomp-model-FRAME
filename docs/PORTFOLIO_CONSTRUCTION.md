# Portfolio construction

## Purpose

Translate Model 1's strategic risk budget and Model 2's researched candidates into a transparent implementation that fits the client policy.

## Plain-English explanation

An attractive stock can still be a poor addition if it duplicates existing risk or makes one company, sector, or theme too important. A likely ETF/core plus active sleeve structure can be evaluated later; no final percentage is set now.

## Formal / technical definition

The portfolio layer will receive a dated risk-budget contract and researched candidates. It will check position sizes, single-name and aggregate concentration, sector/theme exposure, covariance and correlation, volatility, historical drawdown, and potentially risk contribution. It should compare ex-ante implementation risk with the Goal Engine assumptions and report breaches. Begin with understandable constraints and rules before considering optimization.

**Allowed feedback to Model 1:** historical or estimated volatility, covariance/correlation structure, sector/theme/single-name concentration, drawdown characteristics, core/active weights, and other ex-ante risk measures, with dates and uncertainty.

**Prohibited feedback:** last week's WInS return, current WInS P&L, recent stock gains treated as long-term expected returns, or a short-term forecast treated as guaranteed return.

## Inputs

Approved strategic budget, security research, candidate weights, dated holdings, and sourced risk observations.

## Outputs

Eventually, a proposed portfolio with weights, constraint pass/fail results, risk summary, model-assumption comparison, and approval status.

## Assumptions

No allocation, active/core split, position limit, or optimizer objective is adopted yet. `configs/portfolio_limits.yaml` records this absence explicitly.

## Failure modes / limitations

Historical covariance and drawdowns may fail in a new regime. A low measured volatility does not imply that mandatory payments are safe. Overlapping ETF and stock exposures can hide concentration.

## How this affects an investment decision

If a candidate exceeds the Model 1 budget, first reduce or diversify its risk. Any proposal to change the client policy requires an explicit Goal Engine and human review.

## Implementation status

Portfolio weight validation is implemented. Holdings ingestion, risk estimation, and construction are future work.
