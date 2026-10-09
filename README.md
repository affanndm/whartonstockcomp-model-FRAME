# FRAME: strategic risk and security research

**Protect what Laura must have. Grow what Laura can afford to risk.**

Model 1 tests strategic growth budgets for Laura's nominal operating obligations.
It selects no stocks and executes no trades. Its efficient frontier exposes the
optional-facility downside/upside tradeoff; no client risk preference is invented.
The research freeze records Model 1's evidence; client policy choices and
security trades require human approval. Model 2 implements the risk contract.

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
| security.py | Filed-by-cutoff SEC accounting, data coverage and QARP decomposition |
| valuation.py | Relative valuation, reverse equity DCF and human research templates |
| portfolio.py | Growth-sleeve weights, ETF look-through and hard Model-1 boundaries |

One config.yaml, run.py for Model 1, run_security.py for Model 2. Python 3.12+:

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
review, `python run.py --freeze-record (Resolve-Path outputs/<run>).Path` creates one
`MODEL1_FREEZE.json`; it approves neither client preferences nor security trades.
Git attributes preserve the reviewed calculation-file line endings across
checkouts so exact-byte hashes remain reproducible.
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
This conclusion is generated from the **2026-10-07 FULL validation**, information cutoff **2026-10-05**, base commit `08149586a73263a6f75fb77297aaaea665def6b3` (dirty=False). Calculation-code SHA256: `061f1ccabaeb19c8a80ff29acd1f7d14594236ba3fac9f36dc59b42b61de0d1a`. [Results](outputs/20261007T004523268689Z/results.json) SHA256: `21ebe158577236646aa8c1e554a222953c6019c4db865fecf4fdaa4a3c5b715f`.

Research status: **FORMALLY FROZEN** after verified evidence and the authorized freeze command. Client policy choices remain unapproved. [Freeze record](MODEL1_FREEZE.json). Opening feasibility: **FEASIBLE**. Parametric rate role: **challenger** after the prespecified holdout. The paired intervals and uncertainty-aware frontier are authoritative; an estimated winner is not a unique client optimum. Optional facility preferences remain unapproved.

The conservative objective reference is `static_01`; worst-core CVaR10 **$140,563**, Q10 **$161,506**, central median **$197,719**. Its label is a fraction of surplus/risk capital, never total wealth. See the results for the 0/5/10 paired intervals, all provisional funding hurdles, unresolved dominance, rate mapping/refits, historical failures and sponsor ranges.
<!-- MODEL1_RESULT_END -->

The clean research freeze retains 52 safety-feasible, uncertainty-aware policy alternatives;
maximum targets span 0-100% of surplus/risk capital, never total wealth. The 1%
conservative reference is not a unique client allocation. All three provisional
funding hurdles (97.5%, 99%, 99.5%) retain the alternatives.

Opening curves: 11,574/11,592 empirical vectors accepted (99.8447%); 18 excluded
(0.1553%) for zero/forward support, none for the economic-shape screen. Their mass
stays conservative failure/zero surplus. A same-path review retains the leading
eight CVaR policies, with one adjacent near-tie swap (rank correlation 0.999915).
[Opening-mass review](outputs/model1_opening_mass_review.json) reports the scope;
no filter was weakened.

Evidence bundle SHA256: `914a96d68fa5a3a8b67f72b1b7d7b0683703376d1a41f192e788b2a8bdecc072`.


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


## Model 2: which investments implement the growth budget?

Model 1 determines **how much risk**, whereas Model 2 researches **which investments**;
portfolio analysis checks **how they combine**. WInS supplies implementation
and decision evidence. Realized WInS P/L cannot change the strategic budget.
The only connection is [the frozen contract](outputs/model1_interface.json),
verified against [MODEL1_FREEZE.json](MODEL1_FREEZE.json). Model 2 does not import
Model 1 optimization state. Model-1 calculation sources remain read-only after
freeze except for genuine defects or new official case facts.

```powershell
.\.venv\Scripts\python.exe run_security.py --refresh-sec
.\.venv\Scripts\python.exe run_security.py                 # verified cached replay
.\.venv\Scripts\python.exe run_security.py --prices C:\trusted\prices.csv
.\.venv\Scripts\python.exe run_security.py --state C:\trusted\current_state.json
```

`security` in config.yaml contains provisional research choices. The default
60-company SEC source-order batch is **not a whole-market screen**. Supply a
unique `ticker` column in data/research_universe.csv or change the acquisition
limit deliberately. SEC exchange membership is **NOT WInS-CERTIFIED**. The
empty data/eligible_securities.csv contract requires ticker, eligible,
effective_from/effective_to, source, document_sha256, document_path, authority
(`official_wins`) and published_at. The referenced official document bytes must
verify. Missing official eligibility prevents execution certification; research
continues. No execution API exists.

### Sources and accounting availability

The [SEC companyfacts/submissions APIs](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)
provide structured filings without an API key. Set SEC_USER_AGENT to an actual
organization/contact email; an existing local Git contact is the fallback.
Sequential requests stay at four/second with bounded retries, below the
[SEC aggregate limit](https://www.sec.gov/about/developer-resources).
Content-addressed raw bytes, SHA256, source/retrieval dates, CIK, accession,
filing date, fiscal period, units and transformations remain in data/security.
Raw provider data and detailed generated evidence remain excluded from public
Git; the freeze record, small risk contract and opening-mass review are public.

Facts must have been **filed by the information cutoff**, not merely concern
an earlier fiscal year. Restatements take effect only on their filing date.
TTM uses four contiguous fiscal quarters or an aligned full year; cumulative
quarters retain both filing accessions. Conflicts, unsupported tags/units,
accounting-tag changes without comparable evidence and missing periods remain
missing. USD US-GAAP operating companies need four annual revenue periods;
banks/insurers and other specialized cases require a separate framework.
Current SIC metadata is explicitly not historical sector-vintage evidence.
The ROIC metric is a pretax end-capital proxy, not tax-adjusted economic ROIC.
FCF is reported CFO less capex, with reinvestment/dilution requiring research.
Debt requires total debt or explicit non-overlapping short/long components;
unreported short borrowing is not zero. Unverified ADR/share-class conversions
and material corporate actions after the filed share snapshot withhold pricing.

Prices follow one small CSV/parquet or configured Tiingo abstraction. Never
commit a credential: Tiingo uses TIINGO_API_KEY in the environment and a header.
Trusted input columns are `ticker,date,close,adjusted_close,currency,available_at,source`;
optional `volume` enables dollar-volume diagnostics. Raw USD close prices issuer
shares; adjusted_close must include splits **and cash dividends**. Availability,
staleness, duplicates and gaps are checked; missing observations are not filled.
Current-vintage adjustment revisions do not establish historical publication
vintages. No public-page price fallback is used. The private price contract is
created automatically when missing; provider observations are never tracked
in Git. For a one-off real-data evaluation,
`python run_security.py --evaluate-kibot` uses the vendor's explicitly published
[guest daily API](https://www.kibot.com/api/api-overview.html). It downloads raw
and fully split/dividend-adjusted histories together, archives their bytes and
records ticker mappings, support corrections and retrieval availability.
Guest access is evaluation-only. Kibot prices are the last regular-session
transaction rather than official auction closes. Its
[license](https://www.kibot.com/license.html) limits data and derived information
to internal use; keep detailed outputs private and arrange appropriate rights
before ongoing production or competition redistribution. This alternative
does not require a secret and does not silently replace a configured provider.

### QARP and research funnel

Provisional weights are Quality 30%, Valuation 25%, Growth 20%, Resilience 15%,
Momentum 10%. Features cover return on capital, FCF margin/conversion, accruals;
FCF/earnings/EBIT yields; three-year/recent revenue and operating growth;
leverage, interest coverage, cash/margin consistency; and benchmark-relative
12-1 total-return momentum. Financial firms do not receive industrial multiples.
Fixed directions, 5/95 winsorization and midrank percentiles make scores
interpretable. At least eight distinct valid same-SIC-sector issuers enable
sector-relative normalization; share classes count once and global fallback is
flagged. Missing,
non-applicable and bad-data measures are separate from real zeros.

Ranking requires 70% weighted feature coverage **and** 50% coverage in every
group. Available within-group features receive equal weights; coverage and raw,
normalized and contribution columns expose the redistribution. Ranked names
feed up to 50 quantitative candidates and 20 human research candidates.
Prespecified +/-5 percentage-point group perturbations report rank correlation,
top-20/top-10 overlap and instability; coverage-sensitive membership is reported
separately from rank correlation. No backtest-return tuning occurs. Partial scores
cannot become an overall rank. A score does not approve a stock.

Relative valuation accompanies **reverse equity DCF**: CFO-minus-capex is a
cash-flow-to-equity proxy, discounted at cost of equity, with no assumed new
borrowing. It asks what growth/margin today's equity value requires. Sensitivity
tables vary discount rate, terminal growth, growth and margin; unbracketed roots
are disclosed. It does not call an exact price intrinsic-value fact. Every
finalist gets an unreviewed memo with evidence, market implication, team
expectation, variant perception, bear case, risks, kill conditions and portfolio
interaction. Team expectations and conclusions remain empty until researched.

### Portfolio and decision evidence

VTI/VOO/ITOT are a small core comparison set, not approved investments. The
provisional range is 60-80% ETF core and 20-40% active **within the growth
sleeve**; 100% core is a risk fallback. Six to ten documented, approved active
names receive capped equal weights. No uncertain-stock-return optimizer fills
missing positions. Name 8%, sector/theme 35%, active 40%, ETF overlap 25% and
look-through HHI 0.12 are provisional policy caps, tested before acceptance.
Complete dated issuer holdings/expense inputs use data/etf_holdings.csv and
etf_metadata.csv; rounded/incomplete weights are never silently normalized.
Holdings older than 45 days and joint prices older than seven days fail explicit
provisional freshness guards. Configured risk tolerance cannot exceed the frozen
contract tolerance.
ETF holdings require an issuer_id (SEC CIK where applicable); active issuer IDs
come from their SEC mapping. Share classes aggregate to one economic issuer.
Issuer-sector and active-sector/theme labels must be consistent for that issuer. Current issuer research without certified historical publication dates
is retained as separate research evidence, excluded from cutoff portfolios.

Joint aligned total returns produce volatility, covariance/correlation, beta,
drawdown, downside volatility and variance contributions. Frozen absolute risk
references and same-window benchmark risk both constrain implementation. A
riskier proposal reduces active exposure or is rejected; Model 1 capacity never
rises. A daily constant-weight history is a risk proxy, not a trading backtest.
Optional `--state` needs actual wealth, full_floor_cost, locked_floor, month and
proposed_growth_dollars (plus optional frozen policy_name). Dollar sizing rejects
exposure above the frozen policy. Full-current matching is conservative: an
unverified caller-supplied smaller planning reserve cannot grant extra risk.

Team input data/research_decisions.csv preserves approvals **and rejections**:
thesis, valuation, role, risks, portfolio effect, weight, kill condition, reviewer,
evidence, later review and lesson. Approved names need complete research and
current shortlist membership; no automatic WInS action follows. Historical factor
validation runs only with certified dated membership, filed-by-cutoff features,
price availability and complete later outcomes including delistings. Chronological
IC, quintile/universe/sector comparisons and turnover are diagnostic. Current
universe backtests and random train/test splits are disallowed. ML is deferred
until valid PIT history/labels and incremental usefulness exist.

Private outputs in outputs/security/latest are security_screen.csv,
research_shortlist.csv, valuation_summary.json, portfolio_candidates.json,
model2_results.json, decision_log.csv, rejection_log.csv and decision_report.md.
The decision report contains the top 30, diversified shortlist, prioritized
company questions, price-implied expectations, dated issuer ETF comparison,
6/8/10-name risk experiments, vetoes and Trading Note evidence outlines.
Results bind sources, config, exact code and output hashes; prior completed
result records and raw inputs remain archived privately. These are evidence
for human research and student writing, never investment approvals or trades.

The first real-data evaluation now completes using SEC filings and paired
Kibot histories, including SPY and VTI/VOO/ITOT. Known split/dividend checks and
an independent issuer-price comparison accompany the screen. SNDK's reused
old ticker and when-issued history are excluded; DELL's unsupported predecessor
history is removed without filling gaps. Verified revenue-tag bridges require
two identical annual comparisons in the same filings and cannot leak before
the proof was filed. Quantitative ranks, accounting flags and sensitivity
findings are available locally; inspect decision_report.md for the current run.

Model 1 remains frozen. Portfolio risk passes do not certify incomplete ETF
look-through, unreviewed theses, client allocation or WInS eligibility.
Rank-following and explicitly documented diversified rosters are tested without
optimizing expected returns. Complete the company research questions, record
approved/rejected theses with kill conditions, and certify dated ETF exposures
before any implementation decision. Historical factor backtests and ML remain
deferred because historical membership and publication vintages are incomplete.
