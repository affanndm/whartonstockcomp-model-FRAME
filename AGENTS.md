# FRAME repository instructions

Mission: build auditable research for Laura Gao's 2027–2042 plan. FRAME funds mandatory operations before taking risk for an optional facility contribution. The `docs/` directory is the system of record.

Hierarchy: case facts → Goal Engine → strategic risk budget → Security Engine → portfolio construction and risk check → WInS implementation → human decision and evidence.

Read before changing:

| Work | Required documents |
| --- | --- |
| Architecture or shared contracts | `docs/CASE_AND_OBJECTIVES.md`, `docs/STRATEGY.md`, `docs/ARCHITECTURE.md` |
| Goal Engine | `docs/MODEL1_GOAL_ENGINE.md`, `docs/VALIDATION_AND_MODEL_RISK.md` |
| Security Engine or portfolio | `docs/MODEL2_SECURITY_ENGINE.md`, `docs/DATA_POLICY.md`, `docs/PORTFOLIO_CONSTRUCTION.md` |
| WInS or decisions | `docs/WINS_WORKFLOW.md`, `docs/DECISION_PROCESS.md` |

Rules:

- Preserve official cash-flow amounts and beginning-of-year timing. Never silently change a case fact, financial assumption, objective, or statistical method; escalate material choices for human review.
- Keep WInS cash flows and P&L separate from long-term projections. Model 2 cannot expand Model 1's risk budget. No automatic WInS trading.
- Keep raw data immutable and point-in-time correct. Never silently fill missing data or use future information in a historical test.
- Prefer clear, typed, deterministic code over complexity. Put production logic in `src/frame`; notebooks are exploratory.
- Record configuration, provenance, limitations, and human decisions. Explain financial meaning in plain English.

Workflow: inspect code and relevant docs; identify the decision affected; make the smallest coherent change; add meaningful regression tests; run tests, lint, and type checks; update docs and report limitations. Completion requires passing checks and a clear account of what the implementation can and cannot establish.
