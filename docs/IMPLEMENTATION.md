# Future implementation: securities, portfolio, data, and WInS

These layers are **planned**, not operational. Build each when it improves a real client or investment decision and after Model 1 supplies an approved strategic risk budget. The only current portfolio primitive is validated weights; the only current data primitive is a provenance schema. No security score, backtest, portfolio optimizer, or order sender exists.

## Model 2: Security Research Engine

Model 2 asks which securities are attractive **within** Model 1's authorized growth allocation. Its primary philosophy is **QARP: Quality at a Reasonable Price**. A strong business can still be a poor purchase at an unreasonable price.

Planned flow: eligible WInS universe → data validation → point-in-time features → robust normalization → transparent score → shortlist → **human fundamental research** → valuation/reverse DCF → portfolio fit → **human approval**. Candidate dimensions are Quality, Valuation, Sustainable Growth, Resilience, and modest Momentum/market confirmation. A conceptual 30/25/20/15/10 weighting is **not approved or optimized**. Sector-aware comparisons and missing-data treatments must be documented and checked for small samples and bias. Reverse DCF asks what growth and margins the current price already implies.

Chronological backtests must use only securities and filings available at each decision time. Watch for look-ahead bias, survivorship bias, leakage, sector effects, factor decay, and repeated weight tuning to historical noise. Use walk-forward and out-of-sample evaluation, not a random time split. An interpretable score is the primary model; Elastic Net may be a simple challenger baseline, and a boosted tree is optional only if it adds robust value. **ML is a challenger, never trade authority.** Show model disagreement rather than hiding it.

Output should eventually be a dated shortlist with security identifiers, raw/normalized features, provenance, missingness, transparent score, valuation assumptions, research status, and limitations. No score can approve a trade.

## Data policy

Every external observation should carry source name and URL/API identifier, retrieval timestamp, effective/as-of date, publication or release timestamp where relevant, **availability timestamp**, security/entity identifier, and transformation version/notes. These dates have different meanings: a company's fiscal period can end long before a filing becomes public. A historical feature is eligible only when `available_at <= decision_at`.

Store raw provider snapshots unchanged; derive reproducible interim and processed data. Never silently forward-fill, repair, or drop missing values. Record corporate actions, identifier changes, vendor revisions, and source licenses. No provider or imputation policy is selected yet. `frame.provenance.DataProvenance` defines the minimal current metadata; add storage directories and adapters only when real data arrives. **Look-ahead bias is a critical defect.**

## Portfolio construction and risk feedback

Future inputs are the approved strategic budget and researched candidates. A likely ETF/core plus active-stock sleeve may be evaluated, but **no split or position limit is set**. Begin with transparent rules for position size, single-name and aggregate concentration, sector/theme overlap, covariance/correlation, volatility, drawdown, and possibly risk contribution. A compelling security can still be a poor portfolio addition.

Model 2 and portfolio construction may send **risk statistics** back for a Model 1 sanity check: estimated volatility and covariance, concentration, drawdown characteristics, and core/active weights, with dates and uncertainty. They must **not** send last week's WInS return, current WInS P&L, recent stock gains as long-term expected returns, or a short-term forecast as guaranteed return. If implementation exceeds Model 1's assumed risk, first reduce or diversify the implementation; changing the client budget requires explicit review. Historical risk estimates can break in new regimes, and overlapping ETFs can conceal concentration.

## WInS and human decisions

WInS is an implementation laboratory and Trading Note evidence source, not a six-week optimizer or a source of long-term expected returns. It starts with **$300,000 virtual cash** and never receives Laura's 2028 contribution. No WInS return is added to her 2027–2042 projection. Check current official WInS rules and eligible securities before building a tracker. Never store credentials or submit trades autonomously.

Proposed order → quantitative and data-quality review → fundamental review → valuation → portfolio fit → team discussion → approve/reject → record → **manual execution if approved** → later review. Monitor positions, allocation, concentration, thesis breaks, and rebalancing. Process lessons may refine the IPS; realized WInS P&L does not become long-term projection data.

`decisions/decision_log.csv` intentionally has headers only. Its fields are `decision_id`, `timestamp`, `security`, `action`, `proposed_weight`, `strategic_sleeve`, `quantitative_evidence`, `fundamental_thesis`, `valuation_thesis`, `variant_perception`, `major_risks`, `portfolio_effect`, `thesis_break_conditions`, `team_decision`, `later_review`, and `lesson`. Record rejected securities and strategies too. Keep the original thesis after outcomes are known; link larger dated memos when real research begins. A CSV supports the process but cannot replace human governance.
