# Architecture and contracts

## Purpose

Keep the research modules independently runnable, auditable, and ordered by client authority.

## Plain-English explanation

One repository contains the case, Goal Engine, Security Engine, portfolio checks, WInS records, and evidence. Each stage hands an explicit result to the next. Running a screen does not silently change the approved risk budget or long-term projections.

## Formal / technical definition

`CASE → MODEL 1 → RISK BUDGET → MODEL 2 → PORTFOLIO CONSTRUCTION → RISK CHECK → WInS → DECISION LOG / DELIVERABLE EVIDENCE`.

`src/frame/case` owns cash-flow truth, deterministic liability calculations, and 2033 operating reconciliation. `goal_engine` owns the V1 asset-class simulator and will later own policy research. Its simulation calls the case reconciliation rather than repeating reserve arithmetic. `security_engine` will own point-in-time security research. `portfolio` will compare proposed holdings with the authorized risk budget. `wins` will represent competition implementation and must not import or mutate long-term cash flows. `data` owns provenance contracts. Reports consume immutable result snapshots. Models run separately; no shared mutable hidden state, global portfolio, or implicit latest-file dependency is permitted.

Future output contracts should be versioned, timestamped, and carry config/data hashes and method identifiers. Examples, only after producers exist: `outputs/goal_engine/latest_policy.json`, `outputs/security_engine/latest_screen.parquet`, `outputs/portfolio/candidate_portfolio.json`. The policy should report its funding threshold, tested assumptions, growth-risk bounds, and limitations. A screen should report security identifiers, as-of dates, feature provenance, scores, missingness, and research status. A candidate portfolio should report weights, risk measures, constraint results, and human approval status. `latest` is a convenience pointer, never the sole evidence copy.

## Inputs

Versioned YAML configurations, validated case, and later source-stamped market data and approved research.

## Outputs

Typed objects now; later serialized, immutable run artifacts with explicit provenance and separate directories per engine.

## Assumptions

The package uses Python 3.12+, Pydantic v2 for external/config boundaries, and Decimal for deterministic money. A flat annual effective rate is supported only as a baseline liability illustration.

## Failure modes / limitations

Hidden state, stale `latest` files, unversioned data, or a screen that exceeds the policy's risk budget can mislead. No later-stage artifact is implemented yet; typed future contracts do not imply an approved methodology.

## How this affects an investment decision

Reviewers can trace a proposed holding from case and policy through research, portfolio risk, team approval, and manual WInS execution.

## Implementation status

Case contracts, deterministic primitives, and the 2033 reconciliation are implemented. The Goal Engine V1 simulator produces conditional research results with synthetic checked-in inputs; it does not authorize policy. Security research, portfolio construction, and WInS implementation retain boundary types/documentation only. No fabricated market data or trade outputs are generated.
