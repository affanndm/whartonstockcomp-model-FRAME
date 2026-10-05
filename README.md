# FRAME Model 1

**Protect what Laura must have. Grow what Laura can afford to risk.**

Model 1 tests strategic growth budgets for Laura's nominal operating obligations.
It selects no stocks and executes no trades. Its efficient frontier exposes the
optional-facility downside/upside tradeoff; no client risk preference is invented.
All policies and outputs are experimental and unapproved.

## Financial meaning

**State -> policy -> allocation -> monthly market move -> new state.**
The policy `pi` is the strategy; bootstrap, Monte Carlo and stresses test it.
Optimization varies three rounded risk parameters and an explicit funding-timing
choice, using identical market paths for every candidate.

- `L = sum CF_j D(t,T_j)`: liability present value on the case's year/month clock.
- `C`: full cost of dated STRIPS-equivalent cash flows on ACT/365.25, including bridge cash.
- `c`: fraction of **each nominal payment actually matched**.
- `F = c C`: locked Floor market value; `F/L` differs slightly from nominal `c`.
- `W = F + growth + unmatched safe assets`: projected contributions are not wealth.
- `R = max(W - required_current_Floor, 0)`: available planning risk capital.
- `x = pi(state)`: fraction of risk capital in equities; total weight `g=xR/W`.

Default funding matches as much of the entire Floor as current assets can afford;
then `R=max(W-C,0)`. The separate contribution-aware alternative reserves
`max(F,C-PV(future contribution))` today. It accepts exposure until the contractual
2028 inflow arrives. That inflow is **planning information, never an asset or
secured coverage**. Both alternatives face the same funding constraints.

The dynamic rule is
`x=clip(base_growth-time_derisk*elapsed,0,base_growth)`
times `min(R/(risk_capacity_target*C),1)`.
Less current risk capacity or less remaining time reduces appetite. Static
0%-100% policies invest those fractions of risk capital, with nearby 1%/2%/5%
controls. No rule sells a locked operating claim. Successful equity outcomes may
fund more coverage; rate mark-to-market losses never erase nominal cash flows.

The Floor uses eligible **issued** Treasury principal/interest STRIPS dates.
Published principal CUSIPs are retained; missing interest identifiers are not
invented. A conservative team $100 order increment applies to each bill
(principal STRIPS use $100; interest components legally allow finer amounts).
Payments arrive at least seven calendar days before each bill and remain
earmarked cash earning zero. Weekend/holiday receipts use the following Federal
Reserve **Bank** business day. This is research fair-value pricing, not inventory
or executable quotes. A validation-only coupon cash-flow LP also uses actual
issued bonds, $100 face rounding and zero-interest coupon carry.

Unmatched conservative capital buys a distinct sellable claim maturing before the
first 2033 bill, then holds cash. Rolling short-rate cash is a sensitivity, not
locked operating coverage. Monthly markets and quarterly decisions are separate;
deposits trigger a decision. Trade costs apply to every bought/sold dollar.
At January 1, 2033 a research-price final transfer can complete the Floor **before payment**;
actual settlement must be arranged in advance. Representative production paths
already match all payments in 2028, so their funding does not rely on that transfer.
Funding requires matched coverage `c=1`, including fees and rounded faces.
`X=max(0,W-C)` is post-reserve surplus, not an approved facility contribution.
Payment of $50,000 and removal of that immediate reserve leave surplus unchanged.

## Files and running

| File in src/frame | What to read it for |
| --- | --- |
| case.py | Canonical cash flows and the 72-month clock |
| floor.py | Dated matching, discounting, money precision and trades |
| policy.py / simulation.py | Explainable rule and visible financial recursion |
| data.py / market.py | Immutable sources, joint blocks, stable PCA factors and tails |
| optimize.py / report.py | Safety constraint, objective views, frontier and evidence |

One config.yaml, one run.py, six test files. Python 3.12+:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe run.py --refresh-data --quick
.\.venv\Scripts\python.exe run.py --full
.\.venv\Scripts\python.exe -m pytest -q
```

Ordinary runs verify cached checksums; only --refresh-data retrieves new immutable
snapshots. --seed and --config are optional. Missing data/schema changes stop the
run; there is no synthetic production fallback. A current output area contains
results.json, policy.json, summary.csv and three figures: funding-growth frontier,
surplus distribution and policy map. Incomplete validation is explicitly labelled
and retains completed batches. JSON records source dates/checksums, timestamps,
Git/code/config hashes, seeds, uncertainty roles, parameters and all diagnostics.
Raw caches and generated outputs are local and excluded from Git. Exact replay
requires the original checksummed snapshots, manifest, effective config and Python
dependency versions; refreshing sources can retrieve revised historical data.
Pushing this repository publishes the implementation, not the local audit artifacts.

## Facts, evidence and provisional choices

**Official facts in case.py:** $300,000 opening wealth on Jan 1, 2027;
$150,000 once on Jan 1, 2028; ten beginning-of-year fixed nominal $50,000
payments in 2033-2042. Returns end in December 2032. No facility minimum or
numerical funding probability is given. WInS virtual $300,000 receives no future
deposit and its P/L never enters Model 1. Model 2 cannot expand this risk budget.

**Researched observations:**
[French monthly US factors](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
give approximate simple market total return (Mkt-RF+RF)/100. The January 2025
FIZ-to-CIZ release rebuilt history using different compounding/dividend timing.
Current CIZ history is compared with the frozen December 2024 FIZ archive on
identical dates, including paired policy sensitivity; differences include revisions.
No incompatible splice is made.
[Federal Reserve GSW](https://www.federalreserve.gov/data/nominal-yield-curve.htm)
supplies fitted continuously compounded nominal zero rates, not par rates.
Monthly observations use the final available daily curve, with no imputation.
1980 onward uses complete 1-15-year nodes; current valuation uses 1-30.
Log discount factors interpolate transparently, D(0)=1; the 0-1-year segment
uses the one-year zero rate because GSW excludes bills. No extrapolation.
[Damodaran implied ERP](https://pages.stern.nyu.edu/~adamodar/New_Home_Page/home.htm)
is one forward-looking anchor.
[Treasury auction records](https://fiscaldata.treasury.gov/datasets/treasury-securities-auctions-data/)
identify issued securities and cash-flow dates; they supply no secondary prices.

**Team choices:** provisional funding hurdle 99%, sensitivity 97.5/99/99.5%;
nominal equity arithmetic anchors = the current monthly effective 10-year
Treasury zero yield + ERP of 2/4.14/6%; volatility scales 1.15/1/0.9. Actual
shock price moments convert arithmetic anchors into log drift. Geometric growth,
arithmetic return and risk premium are reported separately. Bootstrap serial
dependence means IID annualization is an anchor, not an exact annual forecast.
Full paths and 2031 continuations use the same current-rate return rule;
investment blocks start in January 2027, with 2031 at a fresh block boundary.
Quarterly decisions, 10bp per traded dollar, monthly/quarterly/semiannual and
0/10/25bp sensitivities, and 3/6/12-month blocks remain provisional. An empirical
one-day fair-price sensitivity measures quote/settlement exposure separately;
it is not a dealer spread or a hidden reserve buffer.

## Validation and interpretation

The latest observed curve is **not** declared to be the Jan 2027 curve.
Joint short-horizon shocks first generate that unknown starting state, with a
fractional last lead month; only then is Laura's $300,000 invested.

Primary joint blocks retain consecutive equity/curve observations. Rates use
historical bounded-logit curve changes; this smooth transformation has no
hard-clipping boundary mass. The parametric challenger fits a stable three-factor
VAR to PCA curve levels and jointly draws equity/factor innovations from a
conditional Student-t. Unstable VAR or materially invalid covariance stops the
run. Covariance, tail fits, PCA reconstruction/stability, yields, changes,
persistence, slopes, curvature and inversions have explicit diagnostics.
Finite-tail conditioning makes log-price moments finite and is itself challenged.
Rate support is provisional and challenged; no broken curve is silently repaired.

100 rounded candidates share training paths. Finalists freeze before independent
validation. Six coherent core worlds inform facility objectives; block lengths,
tail parameters, sample eras, support changes and joint residual resamples
challenge mandatory funding separately. Deterministic stresses have no assigned
probabilities and are rejection tests/disclosures, never facility objective worlds.
The old 78-world set was one-factor sensitivity batches, **not** an all-extremes
Cartesian product; its defect was mixing execution/starting proxies into the
same facility minimum.

Require a one-sided exact simulation lower bound on funding, adjusted over all
frozen policies and safety worlds. This measures Monte Carlo noise, not true
model certainty. Compare worst-core CVaR10, worst-core Q10, central CVaR10,
robust median with explicit downside guardrails, a separate worst-of-all-statistical-
worlds view, and strict estimated Pareto
dominance in funding/downside/central capacity. No safety-return weighted score.
Independent batches assess CVaR/quantile precision and frontier stability;
$500 practical rounding is not proof of statistical equivalence.

Historical fixed-policy replays use all feasible monthly six-year starts and
separately report non-overlapping windows. Prefix-estimated selections require
ten prior years and exclude future observations. Historical matching uses a
prespecified quarterly Treasury cash-flow convention, never today's catalogue.
Starts before the direct STRIPS program began in February 1985 are theoretical;
the post-program subset is reported separately. These are pseudo-out-of-sample
tests using today's revised database, not perfect
real-time vintage replications. Overlapping windows are highly dependent.
Conditional 2031 continuations use actual modeled wealth, locked coverage and
curve; weak/central/strong states compare several communication intervals and
commitment shortfall risks. Alpha 0.6/0.7/0.8 and all sponsor commitments are
illustrative and unapproved.

## Current economic finding

These findings describe the October 4, 2026 full analysis with an October 3
information cutoff. They are conditional model evidence, not live market guidance.

The old 0% result was a facility-tail preference, not better operating funding:
its worst-world CVaR advantage over 1% was only $53. A fixed lower starting-curve
world controlled the score; 4% nominal geometric equity in that world offered
little premium over Treasury carry. The 78 worlds were not a Cartesian product.

The corrected 20,000-path holdout has a broad 5%-10% **surplus** allocation
plateau. Its 5% rule beats zero on CVaR in all six core worlds; three independent
batches retain that advantage. Its average total-wealth equity weight is about
1.4%. Exact 5% versus 10% tail rankings are too close to justify precision.
Higher surplus exposure trades downside for central capacity: 40% raises central
median from about $198k at zero to $215k, while worst-core CVaR falls from $146k
to $136k. These are unapproved frontier examples, not one client-independent winner.
Holding the observed starting curve fixed makes zero versus 5% nearly a tail tie:
opening-rate uncertainty materially drives the small-allocation diversification result.

Funding lower bounds pass 97.5%, 99% and 99.5% in all 42 stochastic environments;
30 deterministic scenarios also pass. This does not cover every historical
initial state: five dependent 2020-start replays fail by $1.0k-$10.5k when even
the zero-growth strategy cannot fund operations. All 30 prefix-calibrated annual
selections fund operations. The FIZ/archive sensitivity changes representative
CVaR by at most $121. Costs and decision frequency do not determine the small-growth
finding; semiannual decisions are a viable lower-turnover alternative.

## Remaining limits

Dealer STRIPS availability/prices, interest CUSIPs, custody, investor taxes and
actual execution need implementation review. Historic auction inventories and
true publication vintages are unavailable here. Future rate/ERP/dependence
estimates are uncertain, including smooth rate support and tail conditioning.
The client must approve funding timing, funding hurdle, optional-facility downside
preference, flexibility and communications. A non-dominated frontier need not
have one client-independent winner.

Unbounded rate walks were rejected after -17.08% yields; those rankings were
invalidated. HMM/regime models, neural policies and macro stacks lack demonstrated
decision benefit sufficient to justify their estimation risk. No global optimum
or real-world 99% guarantee is claimed.
