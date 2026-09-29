# Execution plan

## Purpose

Sequence development so each added method has a decision use, prerequisite evidence, and validation gate.

## Plain-English explanation

Finish the exact case and liability math before simulating markets. Establish a defensible policy before scoring securities; establish data lineage before claiming historical performance. Each phase stops at a reviewable output.

## Formal / technical definition

| Phase | Objective | Required inputs and prerequisites | Outputs | Validation gate | Do not build yet |
| --- | --- | --- | --- | --- | --- |
| 0 Foundation | Establish repo, docs, typed boundaries, tooling | Official case brief; no earlier phase | Package, configs, docs, tests, CLI | Structure, parsing, lint/type/test checks | Market models or data adapters |
| 1 Deterministic case and liabilities | Reconcile January 1, 2033 before/after first payment under one curve | Phase 0; official case and an explicit analytical curve | Reviewed timeline, liability PV, funded status, reserve-proxy/surplus reconciliation | Date/sign/PV/accounting invariants and below-reserve cases | Facility policy or payment-success claim |
| 2 Goal Engine Gaussian baseline | Establish conditional asset-class mechanics, then review inputs before policy use | Phase 1; synthetic inputs suffice for software checks; sourced assumptions require later human review | Seeded 2033 distribution and reserve-proxy coverage | Reproducibility, analytic toy cases, covariance checks; calibration, convergence, and sensitivity before policy use | Student-t or optimizer |
| 3 Bootstrap, stress, sensitivity, policy search | Challenge baseline and compare dynamic rules | Phase 2; usable dated return history and stress definitions | Comparative robustness and policy research | Block chronology, adverse cases, parameter sensitivity | A single unquestioned optimum |
| 4 Security data and QARP screen | Build transparent dated shortlist | Approved risk budget; eligible universe; provenance | Validated features and interpretable screen | Missingness, point-in-time checks, sector diagnostics | ML trade engine |
| 5 Company research, valuation, backtest | Test and explain candidate merits | Phase 4; human memos and historical availability | Valuation cases, reverse DCF, chronological test | Independent thesis review, walk-forward evidence | Backtest-tuned factor weights |
| 6 Optional ML challenger | Measure incremental value over simple baseline | Phase 5 with enough clean history | Elastic Net baseline; optional boosted-tree disagreement | Out-of-sample gains, calibration, stability | Autonomous approvals |
| 7 Portfolio construction and risk interface | Check proposed holdings against policy | Model 1 budget; researched securities; risk data | Candidate weights and breach report | Exposure/risk calculations and assumption comparison | Opaque optimizer |
| 8 WInS implementation and log | Apply approved policy in competition | Phase 7; current WInS rules; human decisions | Proposals, manual transactions, decision trail | Reconcile account records and approvals | Auto execution or P&L feedback into Model 1 |
| 9 Deliverable evidence | Support Trading Notes, IPS, Final Report | Reviewed outputs and decisions from prior phases | Auditable exhibits and limitations | Trace every statement to a snapshot/source | Unsupported performance claims |

## Inputs

The phase prerequisites in the table and explicit human review for changes to facts, objectives, risk threshold, return assumptions, and policy choice.

## Outputs

Small, versioned, reviewable deliverables at each gate. The next task is to complete Phase 2's **financial** validation: review sourced capital-market assumptions and the reserve discount/implementation basis, run threshold and parameter sensitivity, and check Monte Carlo convergence. Keep any policy recommendation on hold until that review.

## Assumptions

Phase labels are planning boundaries, not evidence that later methods are approved. Phase 0 includes V0 deterministic implementation. Phase 1's accounting mechanics are complete under an explicitly illustrative flat curve. Phase 2's V1 code uses synthetic examples; its economic calibration and policy gate remain open.

## Failure modes / limitations

Building later modules before data and conventions are settled can create inconsistent policy results. A passing software gate does not resolve financial or statistical approval.

## How this affects an investment decision

Only validated phase outputs should support a client-facing claim; limits travel with each output.

## Implementation status

Phases 0 and 1 deterministic mechanics are implemented and tested. Phase 2 V1 simulation mechanics are implemented and tested with synthetic inputs, but approved assumptions, convergence evidence, and policy validation remain open. Phases 3–9 are unimplemented.
