# Model 1: Goal Engine

## Purpose

Determine how much asset-class growth risk Laura can responsibly take while meeting the mandatory operating commitment with high certainty.

## Plain-English explanation

The engine first understands when money arrives and when it must leave. It values the remaining operating bills, then eventually tests how candidate policies fare across favorable and adverse markets. The operating floor gets priority; only responsible surplus can support the facility.

## Formal / technical definition

V0 uses dated beginning-of-year cash flows. For annual effective flat rate `r > -1`, a payment due on January 1 in year `y` has magnitude present value `50,000 / (1+r)^(y − valuation_year)` when valued on January 1 of an earlier year. A payment due on the valuation date has exponent zero and is included until paid. `PV_remaining` sums unpaid mandatory payments. `funded_ratio = protected_assets / PV_remaining`; it is undefined when `PV_remaining = 0`.

Later sequence: V1 multivariate Gaussian Monte Carlo baseline; V2 heavy-tail / Student-t exploration; V3 historical block bootstrap; V4 deterministic stress scenarios; V5 parameter uncertainty and multiple capital-market assumption sets; V6 dynamic policy search. Compare static allocations, time glide paths, funded-status rules, and combined one-way ratchets. A possible optimization criterion is a robust downside facility metric subject to an operating-funding probability threshold, but its final form needs human review. Monte Carlo estimates outcomes **conditional on assumptions**. It does not predict the future.

## Inputs

Verified case, valuation date, protected assets, explicit discount curve; later, dated asset-class data, assumptions, candidate policies, funding threshold, seed, and scenario specification. The initial 99% research target belongs in `configs/goal_model.yaml` and should be sensitivity-tested at 97.5% and 99.5%.

## Outputs

Now: dated liability PV breakdown and funded ratio. Later: funding probability, wealth distribution, reserve requirement, facility-contribution distribution, funded-ratio path, 2031 sponsor range and confidence, stress results, and sensitivity results. Every later result should identify assumptions, model version, run seed, input snapshot, and limitations.

## Assumptions

The V0 flat rate is user supplied and illustrative, with annual effective compounding and integer January-to-January periods. It is not a Treasury curve, safety margin, reserve requirement, or approved capital-market assumption. Future return distributions and correlations require sourced inputs and review.

## Failure modes / limitations

PV can look adequate while market losses or timing still threaten payments. Gaussian tails may understate extremes. Expected returns, volatility, correlation, regimes, and sample history are uncertain. Reserve funding and facility contribution cannot be derived safely from V0 alone.

## How this affects an investment decision

Eventually the engine sets the growth-risk ceiling and tests de-risking; it does not choose stocks. The current calculation only explains the liability's timing and the definition of funded status.

## Implementation status

V0 deterministic cash flows, flat-rate PV, and funded ratio are implemented and regression-tested. V1–V6 are unimplemented. No funding probability or reserve recommendation is reported.
