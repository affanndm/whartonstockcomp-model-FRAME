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
Observed parent `min_strip_amt` must support each selected principal rung;
missing metadata never certifies an interest-component order denomination.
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

For exact numerical replay, use the recorded Python version and install
`requirements.lock`, then `pip install --no-deps --no-build-isolation -e .`.
FULL runs record tests, lint, format and a wheel build before economic analysis.
The private `model1-evidence.zip` includes exact source, raw snapshots, processed
data, configs, environment, results and file hashes. Provider snapshots remain
excluded from public Git; redistribution rights are not assumed. After human
review, `python run.py --freeze-record outputs/<run>` creates one
`MODEL1_FREEZE.json`; it approves neither client preferences nor security trades.
For an archive replay, extract it and copy `data/` and `requirements.lock` into
`source/`, beside `run.py`. Install that lock and the `source/` package, then run
`source/run.py --full` without refreshing data. The archive keeps original
effective-config hashes; regenerated absolute cache paths can differ.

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
arithmetic return and risk premium are reported separately. Bootstrap drift uses
the exact twelve-month **block-law** price moment, including serial dependence
and sampling-edge weights. Fixed return anchors therefore match annual compound
moments; changing-rate anchors remain conditional annualizations.
Rate pass-through beta 0/0.5/1 is tested on identical shocks, with a small separate
ERP/volatility attribution set. No beta is declared objectively correct.
Full paths and 2031 continuations use the same current-rate return rule;
investment blocks start in January 2027, with 2031 at a fresh block boundary.
Quarterly decisions, 10bp per traded dollar, monthly/quarterly/semiannual and
0/10/25bp sensitivities, and 3/6/12-month blocks remain provisional. An empirical
one-day fair-price sensitivity measures quote/settlement exposure separately;
it is not a dealer spread or a hidden reserve buffer.

## Validation and interpretation

The latest observed curve is **not** declared to be the Jan 2027 curve.
Actual daily GSW same-horizon joint changes generate that unknown opening state;
only then is Laura's $300,000 invested. The bank-observation count, calendar
span, pricing close and first execution date are recorded. No fractional-month
scaling or independently sampled maturities remain. Unsupported whole curves
are not clipped: their mass is reported and conservatively allowed as funding
failures with zero optional capacity in the lower-bound results.

Primary joint blocks retain consecutive equity/curve observations. Rates use
historical bounded-logit curve changes; this smooth transformation has no
hard-clipping boundary mass. The parametric challenger fits a stable three-factor
VAR to PCA of smoothly bounded **forward-rate** levels and jointly draws equity/factor innovations from a
conditional Student-t. Unstable VAR or materially invalid covariance stops the
run. Covariance, tail fits, PCA reconstruction/stability, yields, changes,
persistence, slopes, curvature and inversions have explicit diagnostics.
Annual zero yields are reconstructed as cumulative forward averages. Bounding
zero nodes independently was rejected after an integration stress produced an
implausible forward curve; constraining forwards addresses the actual defect.
Finite-tail conditioning makes log-price moments finite and is itself challenged.
Rate support is provisional and challenged; no broken curve is silently repaired.
Prefix-fitted 1/12-month forecasts face unseen Treasury curves. A prespecified
coverage gate demotes a systematically miscalibrated parametric model; it is not
retuned to win. Full innovation-bootstrap histories refit PCA, center, VAR
persistence/intercept and joint dependence for the finalist sensitivity set;
invalid refits and rejection frequency are reported.

Rounded candidates share training paths. Finalists freeze before independent
validation. Coherent empirical worlds inform facility objectives; a demoted
parametric lens remains a safety challenger. Block lengths,
tail parameters, sample eras, support changes and full parameter refits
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
Paired path bootstraps report Q10/CVaR/median differences and uncertainty. A
conservative simultaneous witness is required for **clear** dominance; an
unresolved point-estimate ranking retains both alternatives. Funding equivalence
is structural only when locked full-Floor execution is identical. A first-class
opening diagnostic separates secured holdings, projected contributions,
deterministic PV gaps and stochastic chance-constraint feasibility. The engine
can report **NO FEASIBLE POLICY** without gambling for missing capital.
Independent batches assess paired rankings and frontier stability;
$500 practical rounding is not proof of statistical equivalence.

Historical fixed-policy replays use all feasible monthly six-year starts and
separately report non-overlapping windows. Prefix-estimated selections require
ten prior years and exclude future observations, at quarterly starting dates.
Prespecified historical ERP scenarios use 2/4/6%, without today's Damodaran
observation. Historical matching uses a
prespecified quarterly Treasury cash-flow convention, never today's catalogue.
Starts before the direct STRIPS program began in February 1985 are theoretical;
the post-program subset is reported separately. These are pseudo-out-of-sample
tests using today's revised database, not perfect
real-time vintage replications. Overlapping windows are highly dependent.
Conditional 2031 continuations use actual modeled wealth, locked coverage and
curve; weak/central/strong states include parameter refits and rate-pass-through
uncertainty, and compare several communication intervals and
commitment shortfall risks. Alpha 0.6/0.7/0.8 and all sponsor commitments are
illustrative and unapproved.

## Current economic finding

<!-- MODEL1_RESULT_START -->
This conclusion is generated from the **2026-10-06 FULL validation**, information cutoff **2026-10-05**, base commit `b5367542fc4e21ec3bceb48879c76b3df0b87810` (dirty=True). Calculation-code SHA256: `13ad442af42116955b329e7b8820228e892b0ca9377824bdff753a4894686e8d`. [Results](outputs/20261006T044128647191Z/results.json) SHA256: `3bc553ac800cd375012d650a9c4259ca2484a608a94adea7bdf1170e66ee6f26`.

Research verdict: **READY TO FREEZE**. Opening feasibility: **FEASIBLE**. Parametric rate role: **challenger** after the prespecified holdout. The paired intervals and uncertainty-aware frontier are authoritative; an estimated winner is not a unique client optimum. Optional facility preferences remain unapproved.

The conservative objective reference is `static_01`; worst-core CVaR10 **$140,563**, Q10 **$161,506**, central median **$197,719**. Its label is a fraction of surplus/risk capital, never total wealth. See the results for the 0/5/10 paired intervals, all provisional funding hurdles, unresolved dominance, rate mapping/refits, historical failures and sponsor ranges.
<!-- MODEL1_RESULT_END -->

## Remaining limits

January 2027 dealer STRIPS quotes, inventory and custody are future execution
checks, not Model-1 freeze requirements. Interest CUSIPs and investor/account
tax status remain unestablished; no tax rate, owner or tax engine is invented.
No supplied official case text establishes a tax exclusion here. Historic auction inventories and
true publication vintages are unavailable here. Future rate/ERP/dependence
estimates are uncertain, including smooth rate support and tail conditioning.
The client must approve funding timing, funding hurdle, optional-facility downside
preference, flexibility and communications. A non-dominated frontier need not
have one client-independent winner.

Unbounded rate walks were rejected after -17.08% yields; those rankings were
invalidated. HMM/regime models, neural policies and macro stacks lack demonstrated
decision benefit sufficient to justify their estimation risk. No global optimum
or real-world 99% guarantee is claimed.
