"""Point-in-time SEC facts, honest data coverage, and explainable QARP screening.

Companyfacts contains observations from many filings. Filing availability,
period boundaries and units are checked BEFORE any financial transformation.
Current SEC ticker mappings are research universes, never WInS certificates or
survivorship-free historical membership. Provider data remain private caches.
"""

import io
import json
import os
import re
import subprocess
import time
from dataclasses import asdict, dataclass, replace
from datetime import UTC, date, datetime
from hashlib import sha256
from http.cookiejar import CookieJar
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import HTTPCookieProcessor, Request, build_opener, urlopen
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

SEC_TICKERS = "https://www.sec.gov/files/company_tickers_exchange.json"
FLOW_TAGS = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
    ),
    "operating_income": ("OperatingIncomeLoss",),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    "cfo": ("NetCashProvidedByUsedInOperatingActivities",),
    "capex": ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"),
    "gross_profit": ("GrossProfit",),
    "interest": ("InterestExpenseNonOperating", "InterestAndDebtExpense", "InterestExpense"),
}
STOCK_TAGS = {
    "assets": ("Assets",),
    "equity": (
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ),
    "cash": ("CashAndCashEquivalentsAtCarryingValue",),
    "debt_total": ("LongTermDebtAndShortTermBorrowings", "DebtAndCapitalLeaseObligations"),
    "long_term_debt_total": (
        "LongTermDebt",
        "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
    ),
    "debt_current_total": ("DebtCurrent",),
    "debt_short_term": ("ShortTermBorrowings", "ShortTermDebtCurrent"),
    "debt_current": ("LongTermDebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent"),
    "debt_noncurrent": ("LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligationsNoncurrent"),
    "shares": ("EntityCommonStockSharesOutstanding", "CommonStockSharesOutstanding"),
}
GROUPS = {
    "quality": {"roic_proxy": 1, "fcf_margin": 1, "cash_conversion": 1, "accrual_quality": 1},
    "valuation": {"fcf_yield": 1, "earnings_yield": 1, "ebit_to_ev": 1},
    "growth": {"revenue_cagr3": 1, "revenue_growth": 1, "operating_growth": 1},
    "resilience": {"debt_to_fcf": -1, "interest_coverage": 1, "fcf_consistency": 1, "margin_stability": 1},
    "momentum": {"relative_momentum_12_1": 1},
}


@dataclass(frozen=True)
class Fact:
    """One observation and its actual filing availability, never just period end."""

    value: float
    start: date | None
    end: date
    filed: date
    accession: str
    concept: str
    unit: str
    form: str
    comparison_group: str | None = None
    mapping_available_at: date | None = None
    mapping_accessions: tuple[str, ...] = ()

    @property
    def comparable_tag(self) -> str:
        """A verified bridge changes comparison, never the original XBRL concept."""
        return self.comparison_group or self.concept


@dataclass(frozen=True)
class Measure:
    """Missing and non-applicable measures remain distinct from economic zeros."""

    value: float | None
    status: str
    reason: str = ""
    evidence: tuple[Fact, ...] = ()


def missing(reason: str, status: str = "unavailable") -> Measure:
    """Represent uncertainty explicitly rather than substituting zero."""
    return Measure(None, status, reason)


def snapshot(root: Path, key: str, body: bytes, source: str, metadata: dict | None = None) -> dict:
    """Content-addressed bytes with a durable manifest; never overwrite raw files."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", key):
        raise ValueError("invalid source key")
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    digest = sha256(body).hexdigest()
    path = raw / f"{key}-{digest}.json"
    if path.exists() and sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("immutable security snapshot corrupted")
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(body)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"sources": {}}
    record = {
        "source": source,
        "retrieved_at": datetime.now(UTC).isoformat(),
        "sha256": digest,
        "file": path.relative_to(root).as_posix(),
        **(metadata or {}),
    }
    old = manifest["sources"].get(key)
    record["previous_snapshots"] = old.get("previous_snapshots", []) if old else []
    if old and old["sha256"] != digest:
        record["previous_snapshots"] += [{k: v for k, v in old.items() if k != "previous_snapshots"}]
    manifest["sources"][key] = record
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return record


def cached_json(root: Path, key: str) -> dict:
    """Trust only manifest-bound bytes within the raw cache."""
    manifest = json.loads((root / "manifest.json").read_text())
    record = manifest["sources"][key]
    path = (root / record["file"]).resolve()
    if not path.is_relative_to((root / "raw").resolve()):
        raise ValueError("security cache path escapes raw directory")
    body = path.read_bytes()
    if sha256(body).hexdigest() != record["sha256"]:
        raise ValueError("security source checksum mismatch")
    return json.loads(body)


def sec_user_agent() -> str:
    """Use configured identity or the existing local Git contact; never invent it."""
    configured = os.environ.get("SEC_USER_AGENT", "")
    if configured:
        return configured
    try:
        email = subprocess.check_output(["git", "config", "user.email"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        email = ""
    if "@" not in email:
        raise ValueError("set SEC_USER_AGENT to your organization and contact email")
    return "FRAME academic research/0.2 " + email


def fetch_json(root: Path, key: str, url: str, *, sec: bool = True, headers: dict | None = None) -> dict:
    """Polite sequential retrieval with bounded retry; credentials never enter logs."""
    request_headers = {"Accept": "application/json", **(headers or {})}
    if sec:
        request_headers["User-Agent"] = sec_user_agent()
        time.sleep(0.25)  # <=4 requests/sec, below SEC's 10/sec aggregate limit.
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=request_headers), timeout=40) as response:
                body = response.read()
            payload = json.loads(body)
            snapshot(
                root,
                key,
                body,
                url,
                {"cik": payload.get("cik"), "transformation": "raw JSON; no imputation"}
                if isinstance(payload, dict)
                else None,
            )
            return payload
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise ValueError(f"provider request failed with HTTP {error.code} for {key}") from None
            time.sleep(min(2 ** (attempt + 1), 8))
    raise ValueError("provider retries exhausted")


def sec_universe(payload: dict) -> pd.DataFrame:
    """Public exchange associations are NOT WInS-certified or historical members."""
    table = pd.DataFrame(payload["data"], columns=payload["fields"])
    if not {"cik", "name", "ticker", "exchange"}.issubset(table):
        raise ValueError("SEC ticker schema changed")
    table = table[table.exchange.isin(["Nasdaq", "NYSE", "NYSE American"])].copy()
    table["ticker"] = table.ticker.str.upper()
    table["multiple_share_classes"] = table.duplicated("cik", keep=False)
    table["eligibility"] = "NOT WInS-CERTIFIED"
    return table.drop_duplicates("ticker")


def official_eligibility(path: Path, as_of: date) -> pd.DataFrame:
    """Explicit official document/date metadata is required for execution mapping."""
    table = pd.read_csv(path, dtype={"ticker": str})
    needed = {
        "ticker",
        "eligible",
        "effective_from",
        "effective_to",
        "source",
        "document_sha256",
        "document_path",
        "authority",
        "published_at",
    }
    if not needed.issubset(table):
        raise ValueError("official eligibility CSV requires " + ",".join(sorted(needed)))
    if table.ticker.duplicated().any() or table[list(needed)].isna().any().any():
        raise ValueError("missing or duplicated official eligibility metadata")
    if not table.document_sha256.str.fullmatch(r"[0-9a-fA-F]{64}").all():
        raise ValueError("official document SHA256 required")
    if not (table.authority == "official_wins").all():
        raise ValueError("exchange membership is not official WInS authority")
    if (pd.to_datetime(table.published_at).dt.date > as_of).any():
        raise ValueError("future eligibility publication cannot authorize execution")
    for row in table.itertuples():
        document = Path(row.document_path)
        if not document.is_absolute():
            document = path.parent / document
        if not document.is_file() or sha256(document.read_bytes()).hexdigest() != row.document_sha256.lower():
            raise ValueError("official eligibility document bytes/hash unavailable or inconsistent")
    valid = (pd.to_datetime(table.effective_from).dt.date <= as_of) & (
        pd.to_datetime(table.effective_to).dt.date >= as_of
    )
    truth = table.eligible.astype(str).str.lower()
    if not truth.isin(["true", "false", "1", "0"]).all():
        raise ValueError("eligibility must be explicitly true or false")
    return table[valid & truth.isin(["true", "1"])].assign(ticker=lambda x: x.ticker.str.upper())


def facts_available(payload: dict, tags: tuple[str, ...], unit: str, as_of: date) -> list[Fact]:
    """Latest available observation per exact economic period, with conflict guards.

    Restatements supersede earlier facts ONLY after their own filing date.
    Alias priority is fixed before screening; no duplicate concepts are added.
    A disagreement within the chosen tag/latest filing is marked missing.
    """
    observations: dict[tuple[date | None, date], list[tuple[int, Fact]]] = {}
    for priority, tag in enumerate(tags):
        taxonomy = "dei" if tag == "EntityCommonStockSharesOutstanding" else "us-gaap"
        entries = payload.get("facts", {}).get(taxonomy, {}).get(tag, {}).get("units", {}).get(unit, [])
        for row in entries:
            if not all(k in row for k in ("filed", "end", "val", "accn", "form")):
                continue
            filed, end = date.fromisoformat(row["filed"]), date.fromisoformat(row["end"])
            if (
                filed > as_of
                or end > as_of
                or row["form"].removesuffix("/A") not in ("10-K", "10-Q", "20-F", "40-F", "6-K")
            ):
                continue
            start = date.fromisoformat(row["start"]) if "start" in row else None
            value = float(row["val"])
            if not np.isfinite(value) or (start is not None and start > end):
                continue
            fact = Fact(value, start, end, filed, row["accn"], tag, unit, row["form"])
            observations.setdefault((start, end), []).append((priority, fact))
    result = []
    for items in observations.values():
        # Prefer a defined canonical alias whenever it exists for this period.
        priority = min(p for p, _ in items)
        same = [f for p, f in items if p == priority]
        filed = max(f.filed for f in same)
        same = [f for f in same if f.filed == filed]
        if np.allclose([f.value for f in same], same[0].value, rtol=1e-8, atol=1e-8):
            result.append(sorted(same, key=lambda f: f.accession)[-1])
    return sorted(result, key=lambda f: (f.end, f.start or date.min))


def quarter_series(facts: list[Fact]) -> dict[tuple[date, date], Measure]:
    """Direct quarters or conservative YTD differences on a company's fiscal clock.

    Annual-minus-nine-month creates Q4; six-minus-three creates Q2. Units and
    fiscal start must match. Derived facts retain BOTH filing accessions. Missing
    or conflicting periods never become synthetic quarters.
    """

    def duration(f: Fact) -> int:
        """Inclusive fiscal days distinguish quarters from cumulative facts."""
        return (f.end - f.start).days + 1 if f.start else 0

    result = {
        (f.start, f.end): Measure(f.value, "observed", evidence=(f,))
        for f in facts
        if 65 <= duration(f) <= 115
    }
    for long in facts:
        if not 140 <= duration(long) <= 385:
            continue
        shorter = [f for f in facts if f.start == long.start and 65 <= (long.end - f.end).days <= 115]
        if not shorter:
            continue
        short = max(shorter, key=lambda f: f.end)
        start = short.end + pd.Timedelta(days=1)
        start = start.date() if isinstance(start, pd.Timestamp) else start
        key = (start, long.end)
        if long.comparable_tag != short.comparable_tag or long.unit != short.unit:
            result[key] = missing("cumulative facts changed accounting concept/unit", "bad_data")
            continue
        candidate = long.value - short.value
        if key in result:
            if not np.isclose(result[key].value, candidate, rtol=0.005, atol=1):
                result[key] = missing("direct quarter conflicts with cumulative difference", "bad_data")
        else:
            result[key] = Measure(
                candidate, "derived", "same-fiscal-start cumulative difference", (long, short)
            )
    return result


def ttm(facts: list[Fact], end: date | None = None) -> Measure:
    """Four contiguous available fiscal quarters, or one exactly aligned annual fact."""
    if not facts:
        return missing("no available filing for concept")
    end = end or max(f.end for f in facts)
    quarters = quarter_series(facts)
    selected, cursor = [], end
    for _ in range(4):
        choices = [
            (key, value) for key, value in quarters.items() if key[1] == cursor and value.value is not None
        ]
        if not choices:
            break
        key, value = max(choices, key=lambda item: item[0][0])
        selected.append(value)
        cursor = key[0] - pd.Timedelta(days=1)
        cursor = cursor.date() if isinstance(cursor, pd.Timestamp) else cursor
    if len(selected) == 4 and 330 <= (end - cursor).days <= 385:
        if len({f.comparable_tag for v in selected for f in v.evidence}) > 1:
            return missing("TTM crosses an unverified accounting-tag change", "bad_data")
        return Measure(
            sum(v.value for v in selected),
            "derived",
            "four contiguous fiscal quarters",
            tuple(f for v in selected for f in v.evidence),
        )
    annual = [f for f in facts if f.start and f.end == end and 330 <= (f.end - f.start).days + 1 <= 385]
    if annual:
        if not np.allclose([f.value for f in annual], annual[0].value, rtol=1e-8, atol=1e-8):
            return missing("conflicting annual periods at same fiscal end", "bad_data")
        f = max(annual, key=lambda f: f.filed)
        return Measure(f.value, "observed", "aligned annual filing", (f,))
    return missing("no contiguous TTM at required period end")


def annual_series(facts: list[Fact]) -> list[Fact]:
    """One unambiguous full year per fiscal end; transition periods stay excluded."""
    grouped: dict[date, list[Fact]] = {}
    for f in facts:
        if f.start and 330 <= (f.end - f.start).days + 1 <= 385:
            grouped.setdefault(f.end, []).append(f)
    return sorted(
        [
            max(rows, key=lambda f: f.filed)
            for rows in grouped.values()
            if np.allclose([f.value for f in rows], rows[0].value, rtol=1e-8, atol=1e-8)
        ],
        key=lambda f: f.end,
    )


def point_value(facts: list[Fact], end: date, max_lag: int = 10) -> Measure:
    """Balance-sheet snapshots must align; share observations have a separate lag."""
    candidates = [f for f in facts if f.start is None and 0 <= (end - f.end).days <= max_lag]
    if not candidates:
        return missing("no aligned instantaneous observation")
    f = max(candidates, key=lambda f: (f.end, f.filed))
    return Measure(f.value, "observed", evidence=(f,))


def ratio(numerator: Measure, denominator: Measure, *, positive_numerator: bool = False) -> Measure:
    """An invalid economic denominator is non-applicable, not a measured zero."""
    if numerator.value is None or denominator.value is None:
        return missing("required numerator/denominator unavailable")
    if denominator.value <= 0 or (positive_numerator and numerator.value <= 0):
        return missing("ratio economically inappropriate for nonpositive base", "non_applicable")
    return Measure(
        numerator.value / denominator.value, "derived", evidence=numerator.evidence + denominator.evidence
    )


def sector_from_sic(sic: str | int | None) -> tuple[str, bool]:
    """Coarse SEC-SIC sectors, transparently distinct from licensed GICS taxonomy."""
    if sic is None or str(sic) in ("", "nan"):
        return "Unknown", False
    code = int(sic)
    if 6000 <= code < 6800:
        return "Financial", False
    for low, high, name in (
        (100, 2000, "Resources"),
        (2000, 2800, "Consumer/Materials"),
        (2800, 2900, "Health/Chemicals"),
        (2900, 3500, "Materials/Energy"),
        (3500, 4000, "Technology/Industrials"),
        (4000, 5000, "Transport/Utilities"),
        (5000, 6000, "Retail/Distribution"),
        (7000, 9000, "Services"),
    ):
        if low <= code < high:
            return name, True
    return "Specialized/Unknown", False


def revenue_facts(payload: dict, as_of: date) -> list[Fact]:
    """Bridge only two standard revenue aliases with two filed annual reconciliations.

    The comparisons must be positive, identical and from the same accessions.
    Any overlapping disagreement rejects the bridge. Its availability date is
    retained on every transformed fact, preventing a later reconciliation from
    becoming evidence in an earlier historical decision.
    """
    tags = FLOW_TAGS["revenue"]
    result = facts_available(payload, tags, "USD", as_of)
    first, second = tags[0], "Revenues"
    a = {(f.start, f.end): f for f in facts_available(payload, (first,), "USD", as_of)}
    b = {(f.start, f.end): f for f in facts_available(payload, (second,), "USD", as_of)}
    overlap = [(a[k], b[k]) for k in a.keys() & b.keys()]
    if any(not np.isclose(x.value, y.value, rtol=1e-8, atol=1) for x, y in overlap):
        return result
    proof = [
        (x, y)
        for x, y in overlap
        if x.start
        and 330 <= (x.end - x.start).days + 1 <= 385
        and x.value > 0
        and x.accession == y.accession
        and x.filed == y.filed
    ]
    if len(proof) < 2:
        return result
    proof = sorted(proof, key=lambda pair: pair[0].end)[-2:]
    available = max(f.filed for pair in proof for f in pair)
    accessions = tuple(sorted({f.accession for pair in proof for f in pair}))
    return [
        replace(f, comparison_group=first, mapping_available_at=available, mapping_accessions=accessions)
        if f.concept in (first, second)
        else f
        for f in result
    ]


def accounting_flags(values: dict[str, Measure], metrics: dict[str, Measure]) -> list[str]:
    """Prespecified research triage warnings; no new factor or automatic investment veto."""
    flags = []

    def value(key: str) -> float | None:
        """Read a filed/derived amount without inventing an absent component."""
        return values.get(key, missing("unavailable")).value

    def metric(key: str) -> float | None:
        """Research flags leave the prespecified factor ratios unchanged."""
        return metrics.get(key, missing("unavailable")).value

    if value("equity") is not None and value("equity") < 0:
        flags.append("negative book equity; capital-return proxy is capital-structure sensitive")
    if value("operating_income") and value("net_income") is not None:
        if value("net_income") > 1.05 * value("operating_income") > 0:
            flags.append("income exceeds operating profit; reconcile non-operating gains and tax effects")
    if metric("cash_conversion") is not None and metric("cash_conversion") < 0.8:
        flags.append("CFO below 80% of positive earnings; reconcile accruals and working capital")
    if value("cfo") and value("cfo") > 0 and value("capex") is not None:
        if value("capex") / value("cfo") > 0.5:
            flags.append("capital investment consumes over 50% of CFO; sustainable reinvestment is material")
        if value("stock_compensation") is not None and value("stock_compensation") / value("cfo") > 0.2:
            flags.append("stock compensation exceeds 20% of CFO; FCF proxy does not deduct dilution cost")
    if metric("debt_to_fcf") is not None and metric("debt_to_fcf") > 4:
        flags.append("gross debt exceeds four times current FCF; refinancing/cycle review required")
    if value("revenue") and value("revenue") > 0:
        if value("fcf") is not None and value("fcf") / value("revenue") > 0.4:
            flags.append(
                "reported FCF margin exceeds 40%; audit working capital and off-statement reinvestment before extrapolation"
            )
        if value("operating_income") is not None and value("operating_income") / value("revenue") > 0.4:
            flags.append("operating margin exceeds 40%; test competitive durability and normalization")
    if value("cash_acquisitions") is not None and value("fcf") and value("fcf") > 0:
        if value("cash_acquisitions") / value("fcf") > 0.3:
            flags.append(
                "cash acquisitions exceed 30% of FCF; distinguish organic economics and purchase accounting"
            )
    if metric("revenue_growth") is not None and abs(metric("revenue_growth")) > 0.5:
        flags.append("recent revenue growth exceeds 50% in magnitude; cycle/base/transaction review required")
    return flags


def company_features(
    payload: dict, submissions: dict, as_of: date, settings: dict, market: dict | None = None
) -> dict:
    """Industrial-company QARP with a visible facts -> transforms -> ratios ledger."""
    flows = {key: facts_available(payload, tags, "USD", as_of) for key, tags in FLOW_TAGS.items()}
    flows["revenue"] = revenue_facts(payload, as_of)
    stocks = {
        key: facts_available(payload, tags, "shares" if key == "shares" else "USD", as_of)
        for key, tags in STOCK_TAGS.items()
    }
    end = max((f.end for f in flows["revenue"]), default=as_of)
    values = {key: ttm(facts, end) for key, facts in flows.items()}
    for key, tag in (
        ("stock_compensation", "ShareBasedCompensation"),
        ("cash_acquisitions", "PaymentsToAcquireBusinessesNetOfCashAcquired"),
    ):
        values[key] = ttm(facts_available(payload, (tag,), "USD", as_of), end)
    values.update(
        {
            key: point_value(facts, as_of if key == "shares" else end, 200 if key == "shares" else 10)
            for key, facts in stocks.items()
        }
    )
    sector, operating = sector_from_sic(submissions.get("sic"))
    flags = ["SEC SIC sector classification; current submissions metadata is not historical sector vintage"]
    if not operating:
        flags.append("sector-specific framework required; excluded from industrial QARP")
    if (as_of - end).days > settings["maximum_fact_age_days"]:
        flags.append("stale financial reporting")
    if values["revenue"].value is None or values["revenue"].value <= 0:
        flags.append("no reliable positive generic-framework revenue mapped")
    if values["capex"].value is not None and values["capex"].value < 0:
        values["capex"] = missing("negative reported acquisition payments", "bad_data")

    def combine(keys: tuple[str, ...], coefficients: tuple[float, ...]) -> Measure:
        measures = [values[k] for k in keys]
        if any(v.value is None for v in measures):
            return missing("required accounting components unavailable")
        return Measure(
            sum(c * v.value for c, v in zip(coefficients, measures, strict=True)),
            "derived",
            evidence=tuple(f for v in measures for f in v.evidence),
        )

    values["fcf"] = combine(("cfo", "capex"), (1, -1))
    # Current maturities are not all short-term borrowing. Commercial paper or
    # other short debt cannot silently become zero when its tag is unavailable.
    if values["debt_total"].value is not None:
        values["debt"] = values["debt_total"]
    elif values["debt_current_total"].value is not None:
        values["debt"] = combine(("debt_current_total", "debt_noncurrent"), (1, 1))
    else:
        values["long_term_debt"] = (
            values["long_term_debt_total"]
            if values["long_term_debt_total"].value is not None
            else combine(("debt_current", "debt_noncurrent"), (1, 1))
        )
        values["debt"] = combine(("long_term_debt", "debt_short_term"), (1, 1))
    if values["debt"].value is None:
        flags.append("complete interest-bearing debt unavailable; no short-term borrowing imputed")
    values["invested_capital"] = combine(("equity", "debt", "cash"), (1, 1, -1))
    values["accruals"] = combine(("cfo", "net_income"), (1, -1))
    metrics = {
        "roic_proxy": ratio(values["operating_income"], values["invested_capital"]),
        "fcf_margin": ratio(values["fcf"], values["revenue"]),
        "cash_conversion": ratio(values["cfo"], values["net_income"], positive_numerator=True),
        "accrual_quality": ratio(values["accruals"], values["assets"]),
        "debt_to_fcf": ratio(values["debt"], values["fcf"]),
        "interest_coverage": ratio(values["operating_income"], values["interest"]),
    }
    previous_end = (
        end.replace(year=end.year - 1)
        if not (end.month == 2 and end.day == 29)
        else date(end.year - 1, 2, 28)
    )
    for metric, concept in (("revenue_growth", "revenue"), ("operating_growth", "operating_income")):
        old_dates = sorted({f.end for f in flows[concept] if abs((f.end - previous_end).days) <= 10})
        old = ttm(flows[concept], old_dates[-1]) if old_dates else missing("prior fiscal TTM unavailable")
        growth = ratio(values[concept], old, positive_numerator=True)
        if len({f.comparable_tag for f in growth.evidence}) > 1:
            growth = missing("growth crosses unverified accounting-tag change", "bad_data")
        metrics[metric] = (
            Measure(growth.value - 1, "derived", evidence=growth.evidence)
            if growth.value is not None
            else growth
        )
        if metrics[metric].value is not None and abs(metrics[metric].value) > 2:
            metrics[metric] = missing("extreme base effect requires human review", "bad_data")
    annual = annual_series(flows["revenue"])
    latest = max(annual, key=lambda f: f.end) if annual else None
    old = [f for f in annual if latest and abs((latest.end - f.end).days - 1096) <= 15]
    if (
        latest
        and old
        and latest.value > 0
        and old[-1].value > 0
        and latest.comparable_tag == old[-1].comparable_tag
    ):
        metrics["revenue_cagr3"] = Measure(
            (latest.value / old[-1].value) ** (365.25 / (latest.end - old[-1].end).days) - 1,
            "derived",
            evidence=(latest, old[-1]),
        )
    else:
        metrics["revenue_cagr3"] = missing("three-year comparable fiscal revenue unavailable")
    margins, fcf_history, margin_evidence, fcf_evidence = [], [], [], []
    for f in annual[-4:]:
        op, cfo, capex = [ttm(flows[k], f.end) for k in ("operating_income", "cfo", "capex")]
        if f.value > 0 and op.value is not None:
            margins.append(op.value / f.value)
            margin_evidence.extend((f, *op.evidence))
        if cfo.value is not None and capex.value is not None and capex.value >= 0:
            fcf_history.append(cfo.value - capex.value)
            fcf_evidence.extend((*cfo.evidence, *capex.evidence))
    metrics["margin_stability"] = (
        Measure(
            -float(np.std(margins)),
            "derived",
            "negative annual operating-margin dispersion",
            tuple(margin_evidence),
        )
        if len(margins) >= 3 and len({f.comparable_tag for f in annual[-4:]}) == 1
        else missing("three annual margins required")
    )
    metrics["fcf_consistency"] = (
        Measure(
            float(np.mean(np.asarray(fcf_history) > 0)),
            "derived",
            "fraction of positive annual FCF observations",
            tuple(fcf_evidence),
        )
        if len(fcf_history) >= 3
        else missing("three annual FCF observations required")
    )
    if len(annual) < 4:
        flags.append("insufficient four-year revenue history")
    if market and market.get("market_cap") is not None:
        cap = Measure(market["market_cap"], "derived", "unadjusted close times filed share snapshot")
        values["market_cap"] = cap
        if values["debt"].value is not None and values["cash"].value is not None:
            values["ev"] = Measure(
                cap.value + values["debt"].value - values["cash"].value,
                "derived",
                "equity + reported debt - reported cash; minority/preferred interests unmodeled",
            )
        else:
            values["ev"] = missing("enterprise value accounting components unavailable")
        metrics.update(
            fcf_yield=ratio(values["fcf"], cap, positive_numerator=True),
            earnings_yield=ratio(values["net_income"], cap, positive_numerator=True),
            ebit_to_ev=ratio(values["operating_income"], values["ev"], positive_numerator=True),
        )
    else:
        for name in GROUPS["valuation"]:
            metrics[name] = missing("trusted current price/share-class valuation unavailable")
    metrics["relative_momentum_12_1"] = (
        Measure(market["relative_momentum_12_1"], "derived", "total-return 12-1 less benchmark 12-1")
        if market and market.get("relative_momentum_12_1") is not None
        else missing("thirteen months of aligned adjusted prices required")
    )
    if not operating:
        # Preserve filed facts for specialist research, but do not display
        # industrial-company ratios as meaningful measures for banks/insurers.
        metrics = {
            key: missing("industrial QARP is non-applicable to this sector", "non_applicable")
            for group in GROUPS.values()
            for key in group
        }
    flags.extend(accounting_flags(values, metrics) if operating else [])
    if any(f.mapping_available_at for f in flows["revenue"]):
        flags.append(
            "revenue tags reconciled by two same-filing annual comparisons; bridge evidence retained"
        )
    if any(f.concept == "PaymentsToAcquireProductiveAssets" for f in values["capex"].evidence):
        flags.append("capital investment includes reported software/intangibles, not only PP&E")
    evidence = [f for v in (*values.values(), *metrics.values()) for f in v.evidence]
    return {
        "cik": str(payload["cik"]).zfill(10),
        "company": payload.get("entityName", submissions.get("name")),
        "sector": sector,
        "sic": str(submissions.get("sic", "")),
        "industry": submissions.get("sicDescription", "unavailable"),
        "period_end": end.isoformat(),
        "as_of": as_of.isoformat(),
        "latest_filing_used": max(
            (max(f.filed, f.mapping_available_at or f.filed).isoformat() for f in evidence), default=None
        ),
        "universe_qualified": operating
        and (as_of - end).days <= settings["maximum_fact_age_days"]
        and len(annual) >= 4
        and values["revenue"].value is not None
        and values["revenue"].value > 0,
        "flags": flags,
        "metrics": metrics,
        "accounting": values,
        "transformations": [
            "FCF=CFO-reported capex; cash flows to EQUITY, not automatically enterprise FCFF",
            "ROIC proxy=pretax operating income/end-period equity+debt-cash; not tax-adjusted ROIC",
            "cash conversion only for positive income; negative valuation bases non-applicable",
            "debt requires total debt or non-overlapping long/short components; absent short debt is not zero; operating leases require separate research",
        ],
    }


def read_prices(path: Path, as_of: date) -> tuple[pd.DataFrame, dict]:
    """Trusted input contract: raw close for valuation, total-return index for risk.

    adjusted_close must include splits AND cash dividends. Source availability
    dates control ranking. Current-vintage corporate-action revisions remain a
    limitation unless the input explicitly has historical publication vintages.
    """
    body = path.read_bytes()
    table = (
        pd.read_parquet(io.BytesIO(body))
        if path.suffix == ".parquet"
        else pd.read_csv(io.BytesIO(body), dtype={"ticker": str})
    )
    needed = {"ticker", "date", "close", "adjusted_close", "currency", "available_at", "source"}
    if not needed.issubset(table):
        raise ValueError("price input requires " + ",".join(sorted(needed)))
    table["date"] = pd.to_datetime(table.date)
    table["available_at"] = pd.to_datetime(table.available_at, utc=True)
    if not table.ticker.str.fullmatch(r"[A-Z0-9][A-Z0-9.-]*").all():
        raise ValueError("price tickers must be explicit uppercase provider-mapped symbols")
    if table.date.dt.tz is not None or not (table.date == table.date.dt.normalize()).all():
        raise ValueError("daily price observation dates must be date-only, without intraday timestamps")
    for column in ("close", "adjusted_close"):
        table[column] = pd.to_numeric(table[column], errors="raise").astype(float)
    if "volume" in table:
        table["volume"] = pd.to_numeric(table.volume, errors="raise").astype(float)
        if not np.isfinite(table.volume).all() or (table.volume < 0).any():
            raise ValueError("provided trading volume must be finite and nonnegative")
    if table[list(needed)].isna().any().any() or table.duplicated(["ticker", "date"]).any():
        raise ValueError("missing or duplicate security price observations")
    if (
        not (table.currency == "USD").all()
        or not np.isfinite(table[["close", "adjusted_close"]]).all().all()
        or (table[["close", "adjusted_close"]] <= 0).any().any()
    ):
        raise ValueError("price input needs finite positive USD observations")
    if (table.available_at.dt.date < table.date.dt.date).any():
        raise ValueError("price availability precedes its observation")
    close_times = pd.to_datetime(table.date).dt.tz_localize(ZoneInfo("America/New_York")) + pd.Timedelta(
        hours=16
    )
    if (table.available_at < close_times.dt.tz_convert("UTC")).any():
        raise ValueError("an intraday observation cannot be labelled an available daily closing price")
    cutoff = pd.Timestamp(as_of) + pd.Timedelta(days=1)
    table = table[(table.date.dt.date <= as_of) & (table.available_at < cutoff.tz_localize("UTC"))]
    return table.sort_values(["ticker", "date"]), {
        "source": str(path),
        "sha256": sha256(body).hexdigest(),
        "retrieved_at": datetime.now(UTC).isoformat(),
        "transformation": "USD; raw close + dividend/split adjusted series; no fill",
    }


def price_audit(prices: pd.DataFrame, tickers: list[str], benchmark: str, as_of: date) -> dict:
    """Audit actual observations against the benchmark; never forward-fill a gap.

    Optional corporate-action columns validate raw/adjusted field semantics.
    Without them the supplier's declared methodology remains an explicit
    unverified input assumption. Large adjusted returns are research warnings,
    rather than an automatic rejection of genuine business news.
    """
    if prices.empty:
        return {"benchmark": benchmark, "securities": {}, "no_forward_fill": True}
    reference = prices[prices.ticker == benchmark]
    if not prices.empty and reference.empty:
        raise ValueError("required benchmark price history unavailable: " + benchmark)
    window = pd.Timestamp(as_of) - pd.DateOffset(months=13)
    results = {}
    for ticker in dict.fromkeys([*tickers, benchmark]):
        series = prices[prices.ticker == ticker].sort_values("date")
        blocking, flags, checks = [], [], []
        if series.empty:
            blocking.append("price unavailable")
        else:
            if (as_of - series.date.iloc[-1].date()).days > 7:
                blocking.append("closing price stale beyond seven days")
            recent = series[series.date >= window]
            dates = reference.loc[
                (reference.date >= max(window, series.date.iloc[0]))
                & (reference.date <= series.date.iloc[-1]),
                "date",
            ]
            missing_dates = sorted(set(dates) - set(recent.date))
            if missing_dates:
                blocking.append(
                    f"{len(missing_dates)} benchmark trading dates missing in the momentum window"
                )
            if (series.adjusted_close.pct_change(fill_method=None).abs() > 0.4).any():
                flags.append("adjusted daily move exceeds 40%; reconcile news, corporate action and source")
            if len(series) < 4 * 252:
                flags.append(
                    "less than four years of current-security trading; verify carve-out financial history and standalone comparability"
                )
            if (series.date.diff().dt.days > 15).any():
                flags.append(
                    "long historical trading gap; reconcile ticker lineage before any return calculation across it"
                )
            if {"split_factor", "dividend"}.issubset(series):
                split = pd.to_numeric(series.split_factor, errors="coerce")
                dividend = pd.to_numeric(series.dividend, errors="coerce")
                if (
                    not np.isfinite(split).all()
                    or (split <= 0).any()
                    or not np.isfinite(dividend).all()
                    or (dividend < 0).any()
                ):
                    blocking.append("invalid split/dividend metadata")
                else:
                    prior = series.close.shift(1)
                    ratio = series.adjusted_close / series.close
                    denominator = 1 - dividend * split / prior
                    expected = split / denominator
                    actual = ratio / ratio.shift(1)
                    if (denominator.iloc[1:] <= 0).any() or (
                        abs(actual / expected - 1).iloc[1:] > 0.0005
                    ).any():
                        blocking.append(
                            "raw/adjusted fields fail split-dividend reconciliation; swapped fields or missing action possible"
                        )
                    checks = [
                        {
                            "date": str(row.date.date()),
                            "split_factor": float(row.split_factor),
                            "dividend": float(row.dividend),
                        }
                        for row in series[(split != 1) | (dividend != 0)].itertuples()
                    ]
            else:
                flags.append(
                    "corporate-action event metadata not supplied; adjustment methodology not independently reconciled"
                )
            results[ticker] = {
                "observations": len(series),
                "date_coverage": [str(series.date.iloc[0].date()), str(series.date.iloc[-1].date())],
                "source_identifiers": sorted(series.source.unique()),
                "missing_benchmark_dates": [str(d.date()) for d in missing_dates],
                "corporate_action_checks": checks,
                "blocking_issues": blocking,
                "research_flags": flags,
            }
        if ticker not in results:
            results[ticker] = {"observations": 0, "blocking_issues": blocking, "research_flags": flags}
    return {"benchmark": benchmark, "securities": results, "no_forward_fill": True}


def kibot_daily(body: bytes) -> pd.DataFrame:
    """Parse the documented SIX-column daily format, rejecting text errors/HTML.

    The same shape describes two different products. Callers must explicitly
    request unadjusted=1 for valuation and unadjusted=0 for total-return risk.
    Volume comes from the raw product because adjusted volume is rescaled.
    """
    table = pd.read_csv(io.BytesIO(body), header=None)
    if table.empty or table.shape[1] != 6:
        raise ValueError("Kibot response is not six-column daily market data")
    table.columns = ["date", "open", "high", "low", "close", "volume"]
    table["date"] = pd.to_datetime(table.date, format="%m/%d/%Y", errors="raise")
    for column in table.columns[1:]:
        table[column] = pd.to_numeric(table[column], errors="raise")
    if table.date.duplicated().any() or not np.isfinite(table.iloc[:, 1:]).all().all():
        raise ValueError("duplicate or nonfinite Kibot daily observations")
    if (table[["open", "high", "low", "close"]] <= 0).any().any() or (table.volume < 0).any():
        raise ValueError("impossible Kibot price or volume")
    if (
        (table.high < table[["open", "close", "low"]].max(axis=1))
        | (table.low > table[["open", "close", "high"]].min(axis=1))
    ).any():
        raise ValueError("Kibot OHLC bounds do not reconcile")
    return table.sort_values("date")


def kibot_prices(root: Path, tickers: list[str], as_of: date, start: str = "2015-01-01") -> pd.DataFrame:
    """One-off evaluation using the vendor's explicitly published guest account.

    This is not a licensed ongoing production service. Guest corporate-action
    metadata is unavailable, so independent known-event checks remain required.
    Whole raw/adjusted histories are downloaded together; no tail stitching or
    filling. Public guest credentials never represent a private account secret.
    """
    opener = build_opener(HTTPCookieProcessor(CookieJar()))
    with opener.open("https://api.kibot.com/?action=login&user=guest&password=guest", timeout=40) as response:
        login = response.read()
        # Sessions are IP-bound. Reusing our guest session is harmless; never
        # inherit an unrelated authenticated account on a shared network.
        if not (
            login.startswith(b"200 OK")
            or (login.startswith(b"407 Already logged in") and b"as 'guest'" in login)
        ):
            raise ValueError("Kibot public evaluation login failed")
    frames = []
    # Exclude today's potentially unfinished session regardless of as-of date.
    last_session = min(as_of, datetime.now(ZoneInfo("America/New_York")).date() - pd.Timedelta(days=1))
    for ticker in dict.fromkeys(tickers):
        if not re.fullmatch(r"[A-Z0-9][A-Z0-9.-]*", ticker):
            raise ValueError("invalid Kibot ticker")
        symbol = {"BRK-B": "BRK.B", "BRK-A": "BRK.A"}.get(ticker, ticker)
        tables, records = [], []
        for mode in (1, 0):
            params = {
                "action": "history",
                "symbol": symbol,
                "interval": "daily",
                "startdate": date.fromisoformat(start).strftime("%m/%d/%Y"),
                "enddate": last_session.strftime("%m/%d/%Y"),
                "unadjusted": mode,
            }
            url = "https://api.kibot.com/?" + urlencode(params)
            manifest = (
                json.loads((root / "manifest.json").read_text())
                if (root / "manifest.json").exists()
                else {"sources": {}}
            )
            key = f"kibot_{ticker}_{'raw' if mode else 'adjusted'}"
            previous = manifest["sources"].get(key)
            if previous and previous["source"] == url:
                path = (root / previous["file"]).resolve()
                if not path.is_relative_to((root / "raw").resolve()):
                    raise ValueError("Kibot cache path escapes immutable raw directory")
                body = path.read_bytes()
                if sha256(body).hexdigest() != previous["sha256"]:
                    raise ValueError("Kibot cached source checksum mismatch")
            else:
                with opener.open(url, timeout=40) as response:
                    body = response.read()
            table = kibot_daily(body)
            record = (
                previous
                if previous and previous["source"] == url
                else snapshot(
                    root,
                    f"kibot_{ticker}_{'raw' if mode else 'adjusted'}",
                    body,
                    url,
                    {
                        "format": "CSV without header",
                        "provider_symbol": symbol,
                        "currency": "USD",
                        "price_basis": "raw last regular-session trade"
                        if mode
                        else "split AND cash-dividend adjusted last regular-session trade",
                        "access_basis": "published guest API; one-off evaluation only",
                        "date_coverage": [str(table.date.min().date()), str(table.date.max().date())],
                    },
                )
            )
            tables.append(table)
            records.append(record)
            time.sleep(0.10)  # Sequential, far below the vendor's documented limits.
        raw, adjusted = tables
        # Some vendor adjusted histories include predecessor tracking stock
        # before the current raw security exists (observed for DELL). Remove
        # ONLY leading unsupported history, recording it; gaps inside the
        # overlapping support remain a hard error. Never fill or splice prices.
        first = max(raw.date.min(), adjusted.date.min())
        if ticker == "SNDK":
            # Nasdaq ECA2025-38 identifies a NEW SNDK regular-way security on
            # 2025-02-24. The vendor also returns the old pre-2016 namesake and
            # SNDKV when-issued bars. Neither belongs to this price contract.
            first = max(first, pd.Timestamp("2025-02-24"))
        excluded = sum(int((table.date < first).sum()) for table in tables)
        raw = raw[raw.date >= first].reset_index(drop=True)
        adjusted = adjusted[adjusted.date >= first].reset_index(drop=True)
        if not raw.date.equals(adjusted.date):
            raise ValueError("Kibot raw/adjusted dates differ for " + ticker)
        frame = raw[["date", "close", "volume"]].copy()
        frame["adjusted_close"] = adjusted.close.to_numpy()
        frame["date"] = frame.date.dt.strftime("%Y-%m-%d")
        frame["available_at"] = max(r["retrieved_at"] for r in records)
        if excluded:
            snapshot(
                root,
                "kibot_mapping_" + ticker,
                json.dumps(
                    {
                        "ticker": ticker,
                        "earliest_joint_observation": str(first.date()),
                        "excluded_leading_unpaired_rows": excluded,
                        "reason": "new SNDK regular-way security; old ticker and when-issued bars excluded"
                        if ticker == "SNDK"
                        else "no raw current-security observation; predecessor history not used",
                        "security_lineage_source": "https://classic.nasdaqtrader.com/TraderNews.aspx?id=ECA2025-38"
                        if ticker == "SNDK"
                        else "raw vendor current-security start boundary",
                        "raw_sha256": records[0]["sha256"],
                        "adjusted_sha256": records[1]["sha256"],
                    }
                ).encode(),
                "audited vendor support intersection; no fill",
            )
        frames.append(
            frame.assign(
                ticker=ticker,
                currency="USD",
                source="Kibot daily API; last regular-session trade; guest evaluation",
            )
        )
        print(f"Price evaluation {ticker}: {len(frame)} sessions; raw + fully adjusted", flush=True)
    return pd.concat(frames, ignore_index=True)


def known_price_event(
    prices: pd.DataFrame, ticker: str, event_date: str, split: float = 1.0, dividend: float = 0.0
) -> dict:
    """Independent event spot-check; unspecified events are never assumed absent.

    Dividends are dollars per post-split share on the ex-date. Cent-rounded
    historical prices need a 0.1% ratio tolerance, not machine precision.
    """
    series = prices[prices.ticker == ticker].sort_values("date").set_index("date")
    day = pd.Timestamp(event_date)
    if day not in series.index or not (series.index < day).any():
        raise ValueError("known event has no adjacent observed prices")
    before = series.loc[series.index < day].iloc[-1]
    after = series.loc[day]
    expected = split / (1 - dividend * split / before.close)
    actual = (after.adjusted_close / after.close) / (before.adjusted_close / before.close)
    error = float(actual / expected - 1)
    return {
        "ticker": ticker,
        "date": event_date,
        "split_factor": split,
        "cash_dividend": dividend,
        "relative_ratio_error": error,
        "passed": abs(error) <= 0.001,
        "coverage": "spot-check only; not a complete corporate-action audit",
    }


def tiingo_prices(root: Path, tickers: list[str], as_of: date, start: str = "2015-01-01") -> pd.DataFrame:
    """Configured provider API; use a header token, never a URL containing secrets."""
    token = os.environ.get("TIINGO_API_KEY")
    if not token:
        raise ValueError("trusted prices missing: supply security_prices.csv or TIINGO_API_KEY")
    frames = []
    for ticker in tickers:
        if not re.fullmatch(r"[A-Z0-9.-]+", ticker):
            raise ValueError("invalid provider ticker")
        url = f"https://api.tiingo.com/tiingo/daily/{ticker.replace('.', '-')}/prices?" + urlencode(
            {"startDate": start, "endDate": as_of.isoformat()}
        )
        rows = fetch_json(
            root, "prices_" + ticker, url, sec=False, headers={"Authorization": "Token " + token}
        )
        frame = pd.DataFrame(rows)
        if not {"date", "close", "adjClose"}.issubset(frame):
            raise ValueError("Tiingo adjusted-price schema changed")
        frame = frame.rename(columns={"adjClose": "adjusted_close"})
        frame["date"] = pd.to_datetime(frame.date, utc=True).dt.date
        # A current-vintage download is not proof that those adjusted bytes
        # existed on each historical trading date. Preserve actual availability.
        frame["available_at"] = datetime.now(UTC).isoformat()
        frame = frame.rename(columns={"divCash": "dividend", "splitFactor": "split_factor"})
        frames.append(frame.assign(ticker=ticker, currency="USD", source="Tiingo end-of-day API"))
    return pd.concat(frames, ignore_index=True)


def market_features(
    prices: pd.DataFrame, ticker: str, benchmark: str, as_of: date, shares: Measure, settings: dict
) -> dict:
    """No forward price, stale valuation or adjusted-price share-count mismatch."""
    series = prices[(prices.ticker == ticker) & (prices.date.dt.date <= as_of)].set_index("date")
    if series.empty:
        return {"flags": ["price unavailable"]}
    if (as_of - series.index[-1].date()).days > settings["maximum_price_age_days"]:
        return {"flags": ["price stale"]}
    result = {
        "market_cap": series.close.iloc[-1] * shares.value
        if shares.value is not None
        and shares.value > 0
        and shares.evidence
        and all(f.form.removesuffix("/A") in ("10-K", "10-Q") for f in shares.evidence)
        else None,
        "close": float(series.close.iloc[-1]),
        "price_date": str(series.index[-1].date()),
        "flags": [],
    }
    if result["market_cap"] is None:
        result["flags"].append(
            "filed domestic common-share snapshot required; foreign/ADR share-class conversion unverified"
        )
    else:
        share_date = max(f.end for f in shares.evidence)
        past = series.loc[: pd.Timestamp(share_date)]
        if past.empty or (share_date - past.index[-1].date()).days > 7:
            result["market_cap"] = None
            result["flags"].append(
                "share-snapshot price history unavailable for corporate-action reconciliation"
            )
        else:
            old_adjustment = past.adjusted_close.iloc[-1] / past.close.iloc[-1]
            new_adjustment = series.adjusted_close.iloc[-1] / series.close.iloc[-1]
            # This is a conservative detector, not an invented split ratio.
            # Large dividends can also trigger review; never auto-rescale shares.
            if abs(new_adjustment / old_adjustment - 1) > 0.10:
                result["market_cap"] = None
                result["flags"].append(
                    "material corporate action since filed share snapshot; reconcile current shares"
                )
    reference = prices[prices.ticker == benchmark].set_index("date")
    start, end = pd.Timestamp(as_of) - pd.DateOffset(months=12), pd.Timestamp(as_of) - pd.DateOffset(months=1)

    def momentum(frame: pd.DataFrame) -> float | None:
        a, b = frame.loc[:start], frame.loc[:end]
        if (
            len(frame) < settings["minimum_price_observations"]
            or a.empty
            or b.empty
            or (start - a.index[-1]).days > 7
            or (end - b.index[-1]).days > 7
        ):
            return None
        return float(b.adjusted_close.iloc[-1] / a.adjusted_close.iloc[-1] - 1)

    a, b = momentum(series), momentum(reference)
    result["relative_momentum_12_1"] = a - b if a is not None and b is not None else None
    result["median_daily_dollar_volume_60"] = (
        float((series.close * series.volume).tail(60).median()) if "volume" in series else None
    )
    if "volume" not in series:
        result["flags"].append("liquidity volume unavailable; no executable liquidity conclusion")
    return result


def validate_weights(weights: dict) -> None:
    """QARP is a prespecified convex combination, not optimized expected returns."""
    if (
        set(weights) != set(GROUPS)
        or not np.isfinite(list(weights.values())).all()
        or any(v < 0 for v in weights.values())
        or not np.isclose(sum(weights.values()), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("five finite nonnegative QARP weights must sum to one")


def normalize(values: pd.Series, direction: int) -> pd.Series:
    """Winsorized midrank percentiles are stable under outliers, zeros and ties."""
    valid = values.dropna()
    result = pd.Series(np.nan, index=values.index, dtype=float)
    if valid.empty:
        return result
    bounded = valid.clip(*valid.quantile([0.05, 0.95]).tolist()) * direction
    result.loc[valid.index] = (bounded.rank(method="average") - 0.5) / len(valid)
    return result


def issuer_normalize(values: pd.Series, issuers: pd.Series, direction: int) -> pd.Series:
    """One economic issuer contributes once; a second share class is not a peer.

    Availability remains security-specific: a missing class value is never
    filled from another class. Conflicting issuer ratios require reconciliation.
    """
    grouped = pd.DataFrame({"value": values, "issuer": issuers}).groupby("issuer", sort=False).value
    if (grouped.nunique() > 1).any():
        raise ValueError("conflicting same-issuer feature values; reconcile share-class economics")
    reference = grouped.first().dropna()
    return issuers.map(normalize(reference, direction)).where(values.notna())


def score_companies(companies: list[dict], settings: dict, weights: dict | None = None) -> pd.DataFrame:
    """Every contribution decomposes to a direction-corrected peer percentile."""
    weights = weights or settings["weights"]
    validate_weights(weights)
    rows = []
    for c in companies:
        row = {
            k: c.get(k)
            for k in (
                "ticker",
                "company",
                "cik",
                "sector",
                "industry",
                "sic",
                "as_of",
                "period_end",
                "latest_filing_used",
                "universe_qualified",
            )
        }
        row["flags"] = json.dumps(c["flags"])
        for key, metric in c["metrics"].items():
            row["raw_" + key] = metric.value
            row["status_" + key] = metric.status
        rows.append(row)
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    eligible = table.universe_qualified.astype(bool)
    issuers = pd.Series(
        [
            "cik:" + str(int(cik)).zfill(10)
            if pd.notna(cik) and str(cik).removesuffix(".0").isdigit()
            else "ticker:" + ticker
            for cik, ticker in zip(table.cik, table.ticker, strict=True)
        ],
        index=table.index,
    )
    table["peer_unit"] = "distinct SEC CIK; ticker fallback only when CIK unavailable"
    for group, features in GROUPS.items():
        normalized = []
        for feature, direction in features.items():
            raw = pd.to_numeric(table["raw_" + feature], errors="coerce").where(eligible)
            column = issuer_normalize(raw, issuers, direction)
            basis = pd.Series("global fallback: fewer than required sector peers", index=table.index)
            for sector, indices in table.groupby("sector").groups.items():
                if (
                    issuers.loc[indices][raw.loc[indices].notna()].nunique()
                    >= settings["minimum_sector_peers"]
                ):
                    column.loc[indices] = issuer_normalize(raw.loc[indices], issuers.loc[indices], direction)
                    basis.loc[indices] = "within SEC SIC sector: " + sector
            table["normalized_" + feature] = column
            table["normalization_" + feature] = basis
            normalized.append(column)
        values = pd.concat(normalized, axis=1)
        table[group + "_coverage"] = values.notna().mean(axis=1)
        table[group + "_score"] = values.mean(axis=1) * 100
        table[group + "_contribution"] = table[group + "_score"] * weights[group]
    coverages = [table[g + "_coverage"] * weights[g] for g in GROUPS]
    table["data_coverage"] = sum(coverages)
    # A mathematical 70% can be stored as 0.6999999999999999. Numerical
    # tolerance must not turn an exactly compliant company into a data veto.
    sufficient = eligible & (table.data_coverage >= settings["minimum_feature_coverage"] - 1e-12)
    sufficient &= pd.concat(
        [table[g + "_coverage"] >= settings["minimum_group_coverage"] - 1e-12 for g in GROUPS], axis=1
    ).all(axis=1)
    table["rank_eligible"] = sufficient
    table["overall_score"] = sum(table[g + "_contribution"] for g in GROUPS).where(sufficient)
    table["rank"] = table.overall_score.rank(ascending=False, method="min")
    return table.sort_values(["rank", "ticker"], na_position="last")


def weight_robustness(companies: list[dict], settings: dict) -> dict:
    """Prespecified +/-5pp perturbations, never backtest-tuned group weights."""
    base = score_companies(companies, settings).set_index("ticker")
    n = min(20, int(base.rank_eligible.sum()))
    if n < 2:
        return {"status": "insufficient ranked securities; no invented robustness conclusion"}
    top = set(base.nsmallest(n, "rank").index)
    output = {}
    for group in ("quality", "valuation", "growth", "resilience"):
        for delta in (-0.05, 0.05):
            w = settings["weights"].copy()
            old = w[group]
            w[group] += delta
            for key in w:
                if key != group:
                    w[key] *= (1 - w[group]) / (1 - old)
            alternative = score_companies(companies, settings, w).set_index("ticker")
            common = base.overall_score.notna() & alternative.overall_score.notna()
            base_eligible = set(base.index[base.rank_eligible])
            alternative_eligible = set(alternative.index[alternative.rank_eligible])
            output[f"{group}{delta:+.2f}"] = {
                "weights": w,
                "top20_overlap": len(top & set(alternative.nsmallest(n, "rank").index)) / n,
                "rank_correlation": float(
                    base.loc[common, "rank"].corr(alternative.loc[common, "rank"], method="spearman")
                ),
                "top_count": n,
                "ranked_count": len(alternative_eligible),
                "common_ranked_count": int(common.sum()),
                "coverage_gate_removals": sorted(base_eligible - alternative_eligible),
                "coverage_gate_additions": sorted(alternative_eligible - base_eligible),
                "top10_overlap": len(
                    set(base.nsmallest(min(10, n), "rank").index)
                    & set(alternative.nsmallest(min(10, n), "rank").index)
                )
                / min(10, n),
            }
    return {
        "status": "conditional cross-sectional sensitivity, not return evidence",
        "variants": output,
        "fragility_flag": any(
            v["top20_overlap"] < 0.70 or v["top10_overlap"] < 0.60 or v["rank_correlation"] < 0.80
            for v in output.values()
        ),
        "coverage_sensitive_names": sorted(
            set().union(
                *(
                    set(v["coverage_gate_removals"]) | set(v["coverage_gate_additions"])
                    for v in output.values()
                )
            )
        ),
    }


def measure_json(measure: Measure) -> dict:
    """Retain filing, accession, effective period, unit and transformation evidence."""
    return {
        "value": measure.value,
        "status": measure.status,
        "reason": measure.reason,
        "facts": [
            {
                **asdict(f),
                "start": str(f.start) if f.start else None,
                "end": str(f.end),
                "filed": str(f.filed),
                "mapping_available_at": str(f.mapping_available_at) if f.mapping_available_at else None,
            }
            for f in measure.evidence
        ],
    }


def historical_factor_validation(
    features: pd.DataFrame, prices: pd.DataFrame, *, point_in_time_membership: bool = False
) -> dict:
    """Chronological diagnostic only when survivorship and label timing are certified.

    The caller supplies historical feature snapshots and dated membership.
    Missing forward outcomes (including delistings) abort rather than silently
    excluding failed firms. No model is fit on future labels.
    """
    if not point_in_time_membership:
        return {"status": "not run", "reason": "dated historical universe membership not certified"}
    needed = {"ticker", "as_of", "latest_filing_used", "overall_score", "sector", "member_from", "member_to"}
    if not needed.issubset(features):
        raise ValueError("historical PIT feature/membership fields missing")
    records, prior = [], set()
    for ranking_date, group in features.groupby("as_of", sort=True):
        t = pd.Timestamp(ranking_date)
        if (
            (pd.to_datetime(group.latest_filing_used) > t).any()
            or (pd.to_datetime(group.member_from) > t).any()
            or (pd.to_datetime(group.member_to) < t).any()
        ):
            raise ValueError("future filing or invalid historical membership")
        outcomes = []
        for row in group.itertuples():
            p = prices[prices.ticker == row.ticker].sort_values("date")
            available = p[
                pd.to_datetime(p.available_at, utc=True) <= (t + pd.Timedelta(days=1)).tz_localize("UTC")
            ]
            if available.empty or pd.Timestamp(available.date.iloc[-1]) > t:
                raise ValueError("ranking price unavailable by ranking date")
            future = p[(p.date > t) & (p.date <= t + pd.DateOffset(months=12))]
            if len(future) < 200 or (t + pd.DateOffset(months=12) - future.date.iloc[-1]).days > 7:
                raise ValueError("missing forward outcome; delistings must not disappear")
            outcomes.append(float(future.adjusted_close.iloc[-1] / future.adjusted_close.iloc[0] - 1))
        if len(group) < 5:
            raise ValueError("at least five securities per historical cross-section required")
        g = group.assign(forward_return=outcomes)
        top = g.nlargest(max(1, len(g) // 5), "overall_score")
        residual = g.forward_return - g.groupby("sector").forward_return.transform("mean")
        chosen = set(top.ticker)
        records.append(
            {
                "ranking_date": str(t.date()),
                "future_returns_begin": "first price AFTER ranking date",
                "rank_ic": float(g.overall_score.corr(g.forward_return, method="spearman")),
                "top_quintile_return": float(top.forward_return.mean()),
                "universe_return": float(g.forward_return.mean()),
                "sector_adjusted_top_return": float(residual.loc[top.index].mean()),
                "hit_rate": float((top.forward_return > g.forward_return.mean()).mean()),
                "turnover": 1 - len(chosen & prior) / len(chosen) if prior else None,
            }
        )
        prior = chosen
    return {"status": "walk-forward diagnostics; no factor-weight optimization", "records": records}
