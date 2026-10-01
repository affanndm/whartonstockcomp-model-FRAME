# FRAME experimental modelling

This repository explores Laura Gao's 2027–2042 case. The mandatory operating payments take priority over an optional facility contribution. WInS remains a separate virtual account.

The models, experiment pipelines, and generated outputs are experimental and unvalidated. The Gaussian inputs are synthetic examples. A 2033 liability PV coverage frequency does not establish payment success through 2042 or authorize an investment policy.

## Setup

From the repository root in PowerShell, with Python 3.12+:

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
~~~

Runtime dependencies are NumPy, Pydantic, and PyYAML. No live data or credentials are needed.

## Experiments

~~~powershell
.\.venv\Scripts\python.exe experiments/deterministic_baseline.py --rate 0.04 --portfolio-value 600000
.\.venv\Scripts\python.exe experiments/gaussian_baseline.py --config configs/gaussian_baseline.yaml
~~~

The deterministic experiment requires an illustrative annual effective discount rate and pre-payment 2033 wealth. Its optional --valuation-year selects the liability-table date; the reconciliation always uses January 1, 2033. It writes liabilities.csv and summary.json under outputs/deterministic_baseline/.

The Gaussian experiment applies the configured 2027–2032 annual returns and writes summary.json and paths.npz under outputs/gaussian_baseline/. Annual asset arrays have axes [year, path, asset class]; annual wealth arrays have axes [year, path]; terminal arrays have axis [path]. The NPZ includes year and asset-class labels and contains no pickled objects.

Both experiments accept --case and --output-dir. An existing output directory is rejected; select a new directory for another run. Output folders are created when experiments run and are excluded from Git. No hashes, manifests, environment records, or decision tracker are generated.

## Code map

| Path | Purpose |
| --- | --- |
| configs/case.yaml | Official case facts |
| configs/gaussian_baseline.yaml | Experimental assumptions, allocation, seed, and path count |
| experiments/ | Two runnable experiments and their output writing |
| src/frame/case.py | Case types, loading, cash-flow timeline and totals |
| src/frame/liabilities.py | Decimal PV, funded ratio, and 2033 reconciliation |
| src/frame/gaussian.py | Gaussian inputs, simulation, and result summaries |
| docs/ | Case authority, method, structure, and future implementation notes |

Input checks remain inside the calculations to reject changed case facts, invalid timing, invalid weights or matrices, and unusable numerical outcomes. Dedicated tests and validation tooling are deferred. No scientific validation is claimed.

Read docs/CASE_AND_OBJECTIVES.md for the facts and docs/MODEL1_GOAL_ENGINE.md for the method. Future engines and infrastructure should be added only when an experiment needs them.
