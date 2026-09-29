# FRAME: liability-first investment research foundation

This repository supports Laura Gao's 2027–2042 competition case and the FRAME strategy: **Fund the Floor, Risk only Surplus Capital, Allocate using Evidence, Model and Monitor Uncertainty, Evolve toward 2033**. The mandatory $500,000 nominal operating commitment governs the risk budget; the 2033 facility contribution is optional and has no preset amount. WInS is a separate $300,000 virtual account.

This release is the deterministic foundation. It does **not** estimate a funding probability, recommend a reserve size, choose an asset allocation, screen securities, or trade. The `docs/` directory is the [system of record](docs/README.md); [AGENTS.md](AGENTS.md) gives the short working rules.

## Setup (PowerShell, Python 3.12+)

From the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
```

The package uses only Pydantic and PyYAML at runtime. No live data or credentials are needed.

## Inspect the case and liability baseline

```powershell
.\.venv\Scripts\python.exe scripts/show_case.py
.\.venv\Scripts\python.exe scripts/value_liabilities.py --rate 0.04
.\.venv\Scripts\python.exe scripts/value_liabilities.py --rate 0 --valuation-year 2034
```

`--rate` is an illustrative **annual effective** flat rate, supplied by the user. January 1 payments due on the valuation date are included because the tool values liabilities before that day's payment. This is a present-value illustration, not a reserve rule or a funding guarantee.

## Quality checks

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m mypy
```

## Layout

| Path | Role |
| --- | --- |
| `configs/case.yaml` | Official case facts, guarded by exact-value validation |
| `configs/*_model.yaml`, `portfolio_limits.yaml`, `data_sources.yaml` | Separate future research settings; unset assumptions remain `null` |
| `src/frame/case` | Typed case, timeline, nominal totals, discounting, liability PV |
| `src/frame/goal_engine` | Funded-ratio primitive and future result contracts |
| `src/frame/data`, `security_engine`, `portfolio`, `wins` | Provenance and later-stage boundaries; no fabricated models |
| `docs/` | Objectives, methods, risk, workflow, engineering, and execution plan |
| `decisions/decision_log.csv` | Header-only human decision record |
| `data/`, `research/`, `notebooks/`, `outputs/` | Source snapshots, memos, exploration, and future run artifacts |

The next task is [Phase 1 financial review](docs/EXECUTION_PLAN.md): confirm 2033 reserve accounting and valuation conventions with a dated reconciliation before implementing a funding-probability model.
