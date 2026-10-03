# Goal Engine: method, validation, and model risk

## What it answers

Model 1 studies how much **asset-class** risk Laura can responsibly take while protecting mandatory operations. It governs the security and portfolio layers. The current V1 is a transparent research baseline, **not** a risk-budget authorization or a forecast.

Inputs come from the exact [case](CASE_AND_OBJECTIVES.md) and a separate model configuration. `configs/gaussian_baseline.yaml` contains **synthetic example** returns, volatility, correlation, candidate weights, and discount rate. Its 99% success target is provisional; future policy work must compare at least 97.5%, 99%, and 99.5% with reviewed assumptions.

## Deterministic foundation (V0)

All case cash flows occur on **January 1**. Contributions are positive; operating payments are negative. With an illustrative annual effective flat rate `r > -1`, a payment of magnitude `C` due in year `y` has January 1 valuation-date PV `C / (1+r)^(y − valuation_year)`. A payment due **today** has exponent zero and stays in the schedule until paid. `value_liabilities` reports each payment and the sum using `Decimal`.

Funded ratio = protected assets / PV of remaining mandatory payments on the same date and curve. It is **undefined** when no liabilities remain. This ratio alone does not measure funding certainty.

### January 1, 2033 reconciliation

Let `W` be wealth immediately **before** the first operating payment; `P = $50,000`; `L` be the January 1, 2033 PV of the nine 2034–2042 payments. Then:

| Before payment | After payment |
| --- | --- |
| Ten obligations; reserve proxy `P + L` | Nine obligations; reserve proxy `L` |
| Wealth `W` | Accounting wealth `W − P` |
| Potential surplus `max(0, W − P − L)` | Potential surplus `max(0, W − P − L)` |

Both views use the **same valuation instant** and must reconcile. If `W < P`, negative after-payment accounting wealth describes an unpaid shortfall, **not** available borrowing. Potential surplus is never a negative facility amount and is not yet a facility contribution: a financial-flexibility policy is still needed. The code reuses one liability valuation function for both views.

## Gaussian baseline (V1)

For each year **2027 through 2032**, in this exact order:

1. Apply that January 1 contribution from the canonical client timeline.
2. Rebalance current asset values to the configured fixed target weights.
3. Draw one correlated annual **simple** return per asset class and apply it.
4. Record holdings and move to the next January 1.

Thus $300,000 invested at the beginning of 2027 receives six returns; the $150,000 added at the beginning of 2028 receives five. After the 2032 return, each path is valued on January 1, 2033 **before** its first operating payment. Each path calls the deterministic reconciliation. WInS cash and P&L have no input path.

For class `i`, `R[i,y] = mu[i] + sigma[i] * Z[i,y]`; the `Z` values are fresh annual correlated normal draws. After rebalancing, class value becomes `(wealth after cash flow * target weight[i]) * (1 + R[i,y])`. V1 uses NumPy float64 for paths and converts terminal wealth to `Decimal` at the liability boundary. Candidate weights must sum **exactly** to one in Decimal arithmetic so rebalancing does not create or lose capital.

The correlation matrix must be finite, square, symmetric, unit-diagonal, and positive semidefinite. A perfectly correlated, singular matrix is valid. Eigenvalues down to −1e-10 from numerical roundoff are clipped to zero; materially negative eigenvalues fail. A Gaussian simple return below −100% on a **held** class stops the run rather than silently truncating or resampling an impossible long-only outcome. A zero-weight class cannot create a negative holding.

## Results and meaning

V1 reports 2033 wealth and potential-surplus means, medians, and quantiles; the flat-rate reserve proxy; the fraction of paths with `W >= P + L`; and the fraction with positive potential surplus. The Gaussian experiment writes summary.json and paths.npz, including annual holdings, return draws, and terminal outcomes. The summary includes seed, path count, asset weights, method, and assumption status; hashes and environment tracking are omitted. Models, pipelines, and outputs remain experimental and unvalidated. Quantiles use NumPy's linear interpolation.

The field named *operating funding success rate* means **2033 PV reserve-proxy coverage frequency conditional on configured assumptions**. It is **not** the probability of actually paying every 2033–2042 obligation. V1 does not model investment of the reserve after 2033, liquidity, later reinvestment rates, or execution. A 2031 sponsor range and final facility distribution are also future work.

## Validation and model-risk register

| Risk | Response before policy use |
| --- | --- |
| Expected-return and volatility uncertainty | Review sourced assumptions, use multiple sets, and run sensitivity analysis. |
| Correlation instability and regime change | Challenge dependence estimates and test adverse joint moves. |
| Gaussian tails and returns below −100% | Treat V1 as a baseline; compare heavy-tail methods and explicit stress cases later. Never silently clip returns. |
| Limited history and parameter uncertainty | Report sample limits, Monte Carlo convergence, and alternative assumptions. |
| PV coverage mistaken for ten-payment success | Specify a real reserve asset/discount basis and validate later payment funding. |
| False precision or overfitting | Keep explicit assumptions and seeds, report decision-relevant precision, and require simpler baselines to earn complexity. |

Dedicated regression tests and validation tooling are currently deferred. The model retains input and numerical checks; those checks do **not** validate the pipeline, outputs, or market assumptions. Monte Carlo estimates outcomes **conditional on assumptions**; it does not predict the future. Backtests will not prove future returns.

## What comes next

Before recommending policy, complete the financial review: sourced asset-class inputs, reserve basis, threshold sensitivity, and convergence. Later methods remain separate and unimplemented: **V2** Student-t/heavy-tail exploration; **V3** historical block bootstrap; **V4** deterministic stress scenarios; **V5** parameter uncertainty; **V6** dynamic policy search. Only then compare static, time-based, funded-status, and combined ratchet policies. The possible downside facility objective is not approved yet.
