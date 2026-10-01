# FRAME repository instructions

Mission: build auditable research for Laura Gao's 2027–2042 plan. FRAME funds mandatory operations before taking risk for an optional facility contribution. The `docs/` directory is the system of record.

Hierarchy: case facts → Goal Engine → strategic risk budget → Security Engine → portfolio construction and risk check → WInS implementation → human decision and evidence.

Read before changing:

| Work | Required documents |
| --- | --- |
| Case, objectives, or strategy | `docs/CASE_AND_OBJECTIVES.md` |
| Goal Engine or model risk | `docs/MODEL1_GOAL_ENGINE.md` |
| Module boundaries, engineering, or roadmap | `docs/ARCHITECTURE.md` |
| Data, securities, portfolio, WInS, or decisions | `docs/IMPLEMENTATION.md` |

Rules:

- Preserve official cash-flow amounts and beginning-of-year timing. Never silently change a case fact, financial assumption, objective, or statistical method; escalate material choices for human review.
- Keep WInS cash flows and P&L separate from long-term projections. Model 2 cannot expand Model 1's risk budget. No automatic WInS trading.
- Keep raw data immutable and point-in-time correct. Never silently fill missing data or use future information in a historical test.
- Prefer clear, typed, deterministic code over complexity. Put production logic in `src/frame`; add future packages and folders only when they have real behavior or data.
- Give every Python module a short purpose docstring. Explain financial timing, signs, numerical methods, validation boundaries, and non-obvious assertions near the relevant code; avoid comments that merely restate syntax.
- Record configuration, provenance, limitations, and human decisions. Explain financial meaning in plain English.

Workflow: inspect code and relevant docs; identify the decision affected; make the smallest coherent change; add meaningful regression tests; run tests, lint, and type checks; update docs and report limitations. Completion requires passing checks and a clear account of what the implementation can and cannot establish.
