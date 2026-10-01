# Architecture, code map, and roadmap

## One repository, explicit authority

**Case → Goal Engine → strategic risk budget → Security Engine → portfolio construction → risk check → WInS → human decision/evidence.** The modules run separately. Model 2 cannot raise Model 1's risk budget, and WInS results cannot change Laura's long-term cash flows or expected returns. No module may submit a WInS trade.

The repository keeps **implemented code only**. Future engines, data adapters, notebooks, and output directories should be added when their input contract and decision use are known. This avoids empty packages that look operational but are not.

| Where | Owns | Start here when troubleshooting |
| --- | --- | --- |
| `configs/case.yaml`, `frame.case.models` | Exact official facts and WInS separation | Wrong amount, date, sign, or rejected case edit |
| `frame.case.cashflows` | Canonical timeline and nominal totals | Missing or repeated contribution |
| `frame.case.liabilities` | Flat PV and funded ratio | Discount periods, due-today treatment, zero liability |
| `frame.case.reconciliation` | 2033 before/after first payment | Reserve-proxy or potential-surplus discrepancy |
| `configs/goal_model.yaml`, `frame.goal_engine.assumptions` | Synthetic V1 inputs and matrix validation | Invalid weights, volatility, correlation, horizon |
| `frame.goal_engine.simulation` and `contracts` | Annual path accounting and results | Seed, annual clock, return draw, output statistic |
| `frame.portfolio` | Validated candidate weights | Mutability or weight-sum error |
| `frame.provenance` | Future source/availability metadata | Point-in-time data lineage |
| `scripts/` | Thin inspection commands | CLI input or display problem |
| `tests/` | Regression examples | Expected financial and numerical behavior |

There is no shared mutable global portfolio and no implicit `latest` output dependency. Important runs should eventually carry versioned configuration, input snapshots, method ID, timestamp, and limitations. Future artifacts might include `outputs/goal_engine/latest_policy.json`, a dated security screen, and a candidate portfolio, **after** their producers exist; `latest` must never be the only evidence copy.

## Engineering conventions

- Python 3.12+, typed package logic under `src/frame`; scripts are thin, notebooks exploratory only.
- Pydantic v2 guards external/config boundaries. `Decimal` carries exact case money and PV; NumPy float64 carries stochastic paths. The conversion happens at the documented 2033 boundary.
- Keep case facts, research assumptions, and WInS observations separate. Do not invent a return, curve, allocation, data treatment, or policy objective.
- Raw provider data will be immutable and source stamped. No silent filling, repairs, future filings, or random temporal train/test split.
- Prefer small functions, direct naming, comments explaining financial timing or numerical choices, and plain-English result limits. Add dependencies only for a concrete need.
- Before calling a change complete: inspect relevant docs and callers, preserve cash-flow invariants, run meaningful checks, and record any unresolved model risk. Local software success is not financial model approval.

Setup, CLI commands, and quality-check commands live in the root [README](../README.md). `AGENTS.md` is the concise instruction map for future agents.

## Implementation sequence

| Phase | Deliverable and validation gate | Status |
| --- | --- | --- |
| 0 Foundation | Exact case, typed contracts, docs, tooling; parsing and quality checks | Implemented |
| 1 Deterministic liabilities | PV, funded ratio, 2033 payment/reserve reconciliation; timing and accounting invariants | Implemented under illustrative curve |
| 2 Goal Engine Gaussian V1 | Seeded asset-class paths and 2033 PV coverage; analytic toy cases, then sourced assumption review, sensitivity, convergence | Mechanics implemented; financial validation open |
| 3 Robust Goal Engine | Heavy-tail exploration, block bootstrap, stress, parameter uncertainty, policy comparison; chronology and adverse cases | Future |
| 4 Security data and QARP screen | Point-in-time universe, features, interpretable shortlist; missingness and sector diagnostics | Future |
| 5 Research, valuation, backtest | Human memos, reverse DCF, chronological out-of-sample evaluation | Future |
| 6 Optional ML challenger | Elastic Net baseline, then boosted tree only if robust incremental decision value | Future |
| 7 Portfolio construction | Transparent constraints and risk feedback against Model 1's budget | Future |
| 8 WInS implementation | Human-approved proposals, manual execution, reconciliation and decision trail | Future |
| 9 Deliverable evidence | Traceable Trading Notes, IPS, and Final Report exhibits with limitations | Future |

The **next task** is Phase 2 financial validation: source and review capital-market assumptions and the reserve basis, then assess funding-threshold sensitivity and Monte Carlo convergence. Do not treat the synthetic V1 output as a recommendation or move to a more complex return model merely because it is available.
