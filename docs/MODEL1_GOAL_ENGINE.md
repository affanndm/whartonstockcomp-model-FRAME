# Model 1: Goal Engine

## Purpose

Determine how much asset-class growth risk Laura can responsibly take while meeting the mandatory operating commitment with high certainty.

## Plain-English explanation

The engine first understands when money arrives and when it must leave. It values the remaining operating bills, then eventually tests how candidate policies fare across favorable and adverse markets. The operating floor gets priority; only responsible surplus can support the facility.

## Formal / technical definition

V0 uses dated beginning-of-year cash flows. For annual effective flat rate `r > -1`, a payment due on January 1 in year `y` has magnitude present value `50,000 / (1+r)^(y − valuation_year)` when valued on January 1 of an earlier year. A payment due on the valuation date has exponent zero and is included until paid. `PV_remaining` sums unpaid mandatory payments. `funded_ratio = protected_assets / PV_remaining`; it is undefined when `PV_remaining = 0`.

**2033 reconciliation.** Let `W` be portfolio value immediately before the January 1, 2033 payment, `P = $50,000`, and `L` be the January 1, 2033 PV of the nine 2034–2042 payments. The pre-payment liability and analytical reserve proxy are `P + L`. The pre-payment potential surplus is `max(0, W − P − L)`. After paying `P`, accounting wealth is `W − P`, the remaining liability proxy is `L`, and post-payment potential surplus is `max(0, W − P − L)`. Both surpluses reconcile. If `W < P`, negative post-payment accounting wealth exposes an unfunded shortfall; it does not assume borrowing. This potential surplus is **not** a facility-contribution recommendation and does not include a financial-flexibility buffer.

**V1 simulation clock.** At the beginning of each year 2027–2032, apply that year's canonical client contribution, rebalance all asset-class holdings to the configured fixed weights, draw one correlated annual **simple** return per asset class, and update the asset values. After the 2032 return, the portfolio reaches January 1, 2033 **before** the first operating payment. V1 then calls the same deterministic 2033 reconciliation used by the CLI; it does not apply the 2033 payment inside the annual return loop. Thus the $300,000 2027 contribution earns six annual returns and the $150,000 2028 contribution earns five. No WInS balance or P&L is an input.

For asset class `i`, `R[i,y] = μ[i] + σ[i] Z[i,y]`, where each year's `Z` is a fresh correlated multivariate standard-normal draw with the configured correlation matrix. Annual asset value after the return equals `(total wealth after cash flow × target weight[i]) × (1 + R[i,y])`. V1 rejects a Gaussian simple return below −100% **for a class holding capital**, rather than creating a negative long-only holding or silently clipping/resampling a tail draw. A zero-weight class cannot create a negative holding. A symmetric, unit-diagonal, positive-semidefinite correlation matrix is required. Eigenvalues down to −1e-10 from floating-point roundoff are clipped to zero; larger violations fail. A singular valid matrix (such as perfect correlation) is allowed.

Candidate weights must sum exactly to one in Decimal arithmetic for V1, so a small accepted portfolio-weight tolerance cannot quietly lose or create wealth during annual rebalancing. The target weights are re-applied to current wealth after each beginning-of-year contribution. Returns and path accounting use NumPy float64; deterministic liability PV and 2033 reconciliation use Decimal.

For each path, **2033 PV coverage** is `W >= P + L`; potential surplus is the reconciliation's post-payment surplus. Reported "operating funding success rate" is the fraction of paths with this 2033 PV coverage. It is **not** the probability that all 2033–2042 payments are actually made. The simulation does not model subsequent reserve investment, reinvestment rates, liquidity, or payment execution. Quantiles use NumPy's linear interpolation; path detail remains in memory and is not committed automatically.

Later sequence: V1 multivariate Gaussian Monte Carlo baseline; V2 heavy-tail / Student-t exploration; V3 historical block bootstrap; V4 deterministic stress scenarios; V5 parameter uncertainty and multiple capital-market assumption sets; V6 dynamic policy search. Compare static allocations, time glide paths, funded-status rules, and combined one-way ratchets. A possible optimization criterion is a robust downside facility metric subject to an operating-funding probability threshold, but its final form needs human review. Monte Carlo estimates outcomes **conditional on assumptions**. It does not predict the future.

## Inputs

Verified case and explicit discount curve; for V1, a separate model config with path count, seed, 2027–2033 clock, named asset classes, arithmetic expected returns, annual volatilities, correlation matrix, candidate weights, annual beginning-of-year rebalancing, and a provisional funding threshold. `configs/goal_model.yaml` contains **synthetic example** inputs only. Its 99% research target remains provisional and should be sensitivity-tested at 97.5% and 99.5% before policy use. Sourced capital-market assumptions and a reserve-asset/curve policy remain unapproved.

## Outputs

Now: dated liability PV breakdown, funded ratio, 2033 pre/post-payment reconciliation, and V1 conditional 2033 distributions. V1 reports 2033 wealth and potential-surplus mean, median, requested quantiles, a flat-rate reserve proxy, PV coverage frequency, and probability of positive potential surplus. It records seed, path count, asset weights, case/configuration hashes, configuration identifier, NumPy version, method, assumption status, and limitations. Raw paths and annual holdings are available in memory. Later: validated long-term payment funding probability, reserve policy, facility-contribution distribution, funded-ratio path, 2031 sponsor range and confidence, stress results, and sensitivity results.

## Assumptions

The flat rate is user supplied and illustrative, with annual effective compounding and integer January-to-January periods. V1's checked-in returns, volatilities, correlation, 60/40 candidate weights, and 4% liability rate are **synthetic demonstration values**, not estimates or an approved allocation. The flat PV is an analytical reserve proxy, not a Treasury curve, safety margin, or approved reserve policy. The fixed-weight rebalance rule is V1 research mechanics, not FRAME's final dynamic policy.

## Failure modes / limitations

PV can look adequate while later losses or timing still threaten payments. Gaussian tails may understate extremes, and simple Gaussian returns are unbounded below; V1 stops if a held asset class draws below −100%. Expected returns, volatility, correlation, regimes, and sample history are uncertain. The 2033 PV coverage frequency is conditional on all configured assumptions and cannot certify ten payments. No financial-flexibility policy is applied, so potential surplus is not a facility contribution. V2 heavy-tail exploration will challenge distribution shape; historical block bootstrap and deterministic stress testing follow later as separate methods.

## How this affects an investment decision

The V1 distribution allows comparison of candidate asset-class assumptions and exposes shortfall risk. It does not authorize a risk budget or choose stocks. A client recommendation requires assumption review, alternative methods, sensitivity analysis, and an explicit reserve/flexibility policy.

## Implementation status

V0 deterministic cash flows, flat-rate PV, funded ratio, and 2033 reconciliation are implemented and regression-tested. V1 Gaussian simulation mechanics and conditional PV coverage are implemented with synthetic sample inputs. V1 has not been calibrated with approved market assumptions and is not a strategy recommendation. V2–V6 remain unimplemented.
