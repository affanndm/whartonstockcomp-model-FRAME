# FRAME: Liability first investment research foundation

This repository supports Laura Gao's 2027–2042 competition case and the FRAME strategy: **Fund the Floor, Risk only Surplus Capital, Allocate using Evidence, Model and Monitor Uncertainty, Evolve toward 2033**. The mandatory $500,000 nominal operating commitment governs the risk budget; the 2033 facility contribution is optional and has no preset amount. WInS is a separate $300,000 virtual account.

This release includes deterministic 2033 operating reconciliation and a conditional Gaussian Goal Engine V1 baseline. It does **not** establish payment success through 2042, recommend a reserve size, choose an asset allocation, screen securities, or trade.

Read the [case and strategy](docs/CASE_AND_OBJECTIVES.md), [Goal Engine method](docs/MODEL1_GOAL_ENGINE.md), [architecture and roadmap](docs/ARCHITECTURE.md), or [future implementation rules](docs/IMPLEMENTATION.md) as needed. [AGENTS.md](AGENTS.md) gives the short working rules.

## Setup (PowerShell, Python 3.12+)

From the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
```

The package uses NumPy, Pydantic, and PyYAML at runtime. No live data or credentials are needed.

## Inspect the case and liability baseline

```powershell
.\.venv\Scripts\python.exe scripts/show_case.py
.\.venv\Scripts\python.exe scripts/value_liabilities.py --rate 0.04
.\.venv\Scripts\python.exe scripts/value_liabilities.py --rate 0 --valuation-year 2034
.\.venv\Scripts\python.exe scripts/reconcile_2033.py --portfolio-value 600000 --discount-rate 0.04
.\.venv\Scripts\python.exe scripts/run_goal_engine.py --config configs/goal_model.yaml
```

`--rate` is an illustrative **annual effective** flat rate, supplied by the user. January 1 payments due on the valuation date are included because the tool values liabilities before that day's payment. This is a present-value illustration, not a reserve rule or a funding guarantee.

`reconcile_2033.py` shows the first $50,000 payment, nine remaining liabilities, and equal pre/post-payment potential surplus. `run_goal_engine.py` uses **synthetic example** returns, volatility, correlation, weights, and discount rate from `configs/goal_model.yaml`. It reports conditional **2033 PV reserve coverage**, not the probability of paying every obligation through 2042. A Gaussian simple-return draw below −100% on a held asset class aborts rather than silently changing the model.

## Quality checks

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m mypy
```

## Find the code

| Path | Role |
| --- | --- |
| `configs/case.yaml` | Official case facts, guarded by exact-value validation |
| `configs/goal_model.yaml` | Labeled synthetic V1 inputs, separate from case facts |
| `src/frame/case` | Typed case, dated cash flows, liability PV, funded ratio, 2033 reconciliation |
| `src/frame/goal_engine` | Validated V1 assumptions, Gaussian simulation, result contracts |
| `src/frame/portfolio.py`, `provenance.py` | Current weight and source-metadata primitives |
| `docs/` | Four focused guides: case, Goal Engine, architecture, future implementation |
| `decisions/decision_log.csv` | Header-only human decision record |

Future engines, market-data folders, research memos, notebooks, and outputs will be added when their inputs and actual use exist. The [architecture map](docs/ARCHITECTURE.md) shows which file to open for each calculation or failure.

## Read the calculation from input to result

Start with `configs/case.yaml` and `frame.case.models` to see the guarded facts. `frame.case.cashflows` builds the dated timeline that `frame.goal_engine.simulation` applies each January. The simulator calls `frame.case.reconciliation` at January 1, 2033; that function uses `frame.case.liabilities` for both reserve views. `frame.goal_engine.contracts` defines how the conditional results are reported. Module docstrings describe each file's role, while comments beside timing, sign, matrix, and reserve calculations explain why those lines matter. The tests show manually calculable examples of those conventions.

The next task is [Phase 2 financial validation](docs/ARCHITECTURE.md): review sourced asset-class assumptions and a real reserve basis, then evaluate sensitivity and Monte Carlo convergence before any policy recommendation.
