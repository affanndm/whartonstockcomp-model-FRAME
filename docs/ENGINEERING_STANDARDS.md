# Engineering standards

## Purpose

Keep financial meaning traceable while multiple developers and agents extend the system.

## Plain-English explanation

Each important number must have a clear source, date, convention, and test. Small typed functions make timing errors easier to find. Notebooks are for exploration; reviewed package code performs production calculations.

## Formal / technical definition

Use Python 3.12+, typed modules under `src/frame`, Pydantic v2 at configuration/data boundaries, and `Decimal` for deterministic cash-flow amounts. Use explicit YAML configuration and no hidden mutable global state. Keep provider data immutable, stamp transformations, and retain stochastic seeds, input snapshots, and method versions. Use `pytest` for meaningful tests, `ruff` for lint and formatting, and `mypy` for static checks. Keep CLI entry points thin and reuse pure library functions.

## Inputs

Code, configs, docs, source data, and human-reviewed changes to financial meaning.

## Outputs

Reproducible calculations, validation results, and documented limitations.

## Assumptions

Dependencies stay small until a concrete feature requires more. Numerical arrays/dataframes can be added when simulation or data pipelines actually need them.

## Failure modes / limitations

Passing software tests cannot validate a market assumption. Type checks cannot prevent conceptual financial errors. Time conventions, sign conventions, and case facts therefore need explicit regression tests and peer review.

## How this affects an investment decision

Decision makers can distinguish verified cash-flow arithmetic from scenario estimates and can reproduce the inputs behind a conclusion.

## Implementation status

Package, configuration, test, lint, type-check, and demo interfaces are established for V0.
