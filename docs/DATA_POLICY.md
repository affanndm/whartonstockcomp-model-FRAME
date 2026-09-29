# Data policy

## Purpose

Make every future external observation reproducible and safe for chronological research.

## Plain-English explanation

A historical test may only use information investors could actually have known at the time. The same reported value can have an effective period, a later publication date, and an even later retrieval date. Keep all three meanings separate.

## Formal / technical definition

Every external dataset must carry source name, source URL or API identifier, retrieval timestamp, effective/as-of date, release/publication timestamp where relevant, security/entity identifier, and transformation notes/version. Store untouched raw source data immutably and derive versioned interim/processed data. Feature eligibility is based on information availability, not merely a fiscal-period date. A future backtest must choose a documented decision timestamp and enforce `available_at <= decision_at`.

## Inputs

Licensed or otherwise permitted source records, provider documentation, timestamps, identifiers, and transformation code.

## Outputs

Source-stamped records and traceable derived features. `src/frame/data/schemas.py` defines a minimal provenance schema now; provider adapters are future work.

## Assumptions

No provider, ticker universe, lag convention, corporate-action treatment, or missing-data imputation policy is selected in this foundation.

## Failure modes / limitations

Look-ahead bias is a critical defect. Survivorship bias, restated filings, symbol changes, split errors, vendor revisions, and unavailable timestamps also distort results. Never silently forward fill, repair, or discard missing observations; record and justify each treatment.

## How this affects an investment decision

Researchers can tell whether a score or backtest used data available when the decision was possible. Unverifiable observations cannot support a trade thesis.

## Implementation status

Provenance fields are typed. No external data is fetched or transformed.
