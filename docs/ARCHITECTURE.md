# Experimental structure and modelling boundaries

The active repository contains two experiments and three shared modelling modules. Models, pipelines, and outputs are experimental and unvalidated.

| Location | Role |
| --- | --- |
| configs/case.yaml | Official case inputs |
| configs/gaussian_baseline.yaml | Synthetic Gaussian assumptions and execution settings |
| experiments/deterministic_baseline.py | Liability table and 2033 reserve reconciliation outputs |
| experiments/gaussian_baseline.py | Gaussian summaries and numerical path outputs |
| src/frame/case.py | Guarded case types, YAML loading, dated timeline and nominal totals |
| src/frame/liabilities.py | Discounting, funded ratio and first-payment accounting |
| src/frame/gaussian.py | Model configuration, Gaussian simulation and summaries |
| outputs/ | Generated only when experiments run; excluded from Git |
| docs/ | Authoritative facts, methods, limitations and future plans |

The calculation flow is case inputs → annual contributions and returns → pre-payment 2033 wealth → liability reconciliation → experimental summaries. Exact case money and liability accounting use Decimal; stochastic arrays use NumPy float64. Terminal wealth crosses to Decimal at the reconciliation boundary.

Official facts remain separate from model assumptions. Contributions and operating payments retain their January 1 timing. WInS has no input path into the long-term simulation. The present-value reserve remains an illustrative proxy.

Hashing, source metadata schemas, decision-log scaffolding, and separate validation tooling have been removed from the active structure. Keep seed and model assumptions as calculation inputs. Experimental output writers save numerical results directly; they do not create manifests or run registries.

The current scope is deterministic accounting and the Gaussian baseline. Scientific validation, reserve-policy selection, sensitivity and convergence assessment remain open. Security research, robust return models, dynamic policies, portfolio construction and WInS implementation are future work. Add modules only when an actual experiment needs them.

Setup and experiment commands are in the root README. Future work must preserve the authority order: case facts → Goal Engine → strategic risk budget → Security Engine → portfolio construction and risk check → WInS → human decision. No automatic trading is permitted.
