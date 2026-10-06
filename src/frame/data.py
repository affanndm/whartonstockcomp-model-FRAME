"""Explicit downloads, immutable raw snapshots, strict monthly market alignment."""

import json
import re
from datetime import UTC, date, datetime
from hashlib import sha256
from html import unescape
from io import BytesIO, StringIO
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

SOURCES = {
    "french": (
        "Kenneth French monthly US Fama/French factors",
        "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip",
        ".zip",
    ),
    "gsw": (
        "Federal Reserve GSW nominal fitted Treasury curve",
        "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv",
        ".csv",
    ),
    "erp": (
        "Damodaran implied equity risk premium cross-check",
        "https://pages.stern.nyu.edu/~adamodar/New_Home_Page/home.htm",
        ".html",
    ),
    "french_fiz": (
        "Kenneth French December 2024 frozen FIZ archive",
        "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp_202412/F-F_Research_Data_Factors_CSV.zip",
        ".zip",
    ),
    "treasury_securities": (
        "US Treasury issued nominal coupon securities, research matching catalogue",
        "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query?"
        + urlencode(
            {
                "filter": "issue_date:lte:2026-10-03,maturity_date:gte:2027-01-01,security_type:in:(Note,Bond),inflation_index_security:eq:No,floating_rate:eq:No,callable:eq:No",
                "fields": "cusip,corpus_cusip,issue_date,original_issue_date,maturity_date,int_rate,strippable,min_strip_amt,announcemt_date,first_int_payment_date,int_payment_frequency",
                "sort": "issue_date",
                "page[size]": 10000,
            }
        ),
        ".json",
    ),
}
YIELD_COLUMNS = [f"SVENY{year:02d}" for year in range(1, 16)]
CURRENT_YIELD_COLUMNS = [f"SVENY{year:02d}" for year in range(1, 31)]


def fetch_sources(root: Path, keys: tuple[str, ...] | None = None, *, as_of: date | None = None) -> dict:
    """Download only on request; content-addressed files never change in place."""
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8")) if manifest_path.exists() else {"sources": {}}
    for key, (name, url, extension) in SOURCES.items():
        if keys is not None and key not in keys:
            continue
        if key == "treasury_securities":
            # Keep a future refresh tied to its explicit information cutoff;
            # the original immutable snapshot still records its original URL.
            url = url.replace("2026-10-03", (as_of or datetime.now(UTC).date()).isoformat())
        print(f"Retrieving {name}...", flush=True)
        request = Request(
            url, headers={"User-Agent": "Mozilla/5.0 (FRAME academic research)", "Accept": "*/*"}
        )
        with urlopen(request, timeout=45) as response:
            body = response.read()
        digest = sha256(body).hexdigest()
        relative = f"raw/{key}-{digest}{extension}"
        target = root / relative
        if target.exists():
            if sha256(target.read_bytes()).hexdigest() != digest:
                raise ValueError(f"immutable raw cache corrupted: {target}")
        else:
            with target.open("xb") as stream:
                stream.write(body)
        record = {
            "name": name,
            "url": url,
            "retrieved_at": datetime.now(UTC).isoformat(),
            "sha256": digest,
            "file": relative,
        }
        old = manifest["sources"].get(key, {})
        record["previous_snapshots"] = old.get("previous_snapshots", [])
        if old and old["sha256"] != digest:
            record["previous_snapshots"] = [
                *record["previous_snapshots"],
                {k: v for k, v in old.items() if k != "previous_snapshots"},
            ]
        manifest["sources"][key] = record
        # Retain successful downloads if a later provider fails.
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")
    return manifest


def source_bytes(root: Path, manifest: dict, key: str) -> bytes:
    """Verify each input before parsing; a cache is not a trusted data provider."""
    entry = manifest["sources"][key]
    path = (root / entry["file"]).resolve()
    if not path.is_relative_to((root / "raw").resolve()):
        raise ValueError("raw source path escapes the data directory")
    body = path.read_bytes()
    if sha256(body).hexdigest() != entry["sha256"]:
        raise ValueError(f"raw checksum mismatch for {key}")
    return body


def treasury_securities(root: Path, as_of: date) -> pd.DataFrame:
    """Issued nominal, noncallable coupon securities; never use auction yield as today's price.

    Reopenings are deduplicated after applying the issue-date cutoff. The
    source's live outstanding balance is intentionally unused: it is not a
    historical publication vintage. All 620 raw auction rows remain unchanged.
    """
    manifest = json.loads((root / "manifest.json").read_text("utf-8"))
    payload = json.loads(source_bytes(root, manifest, "treasury_securities"))
    if payload["meta"]["total-pages"] != 1 or int(payload["meta"]["total-count"]) != len(payload["data"]):
        raise ValueError("Treasury catalogue incomplete; pagination required")
    table = pd.DataFrame(payload["data"])
    needed = {
        "cusip",
        "corpus_cusip",
        "issue_date",
        "original_issue_date",
        "maturity_date",
        "int_rate",
        "strippable",
        "min_strip_amt",
        "first_int_payment_date",
        "int_payment_frequency",
    }
    if not needed.issubset(table):
        raise ValueError("Treasury catalogue schema changed")
    for column in ("issue_date", "maturity_date", "first_int_payment_date"):
        table[column] = pd.to_datetime(table[column], errors="raise")
    table = table.loc[table.issue_date <= pd.Timestamp(as_of)].copy()
    table["int_rate"] = pd.to_numeric(table.int_rate, errors="raise") / 100
    # Older auction rows explicitly omit stripping increments. Preserve missing
    # metadata; those rows cannot establish an implementable principal order.
    table["min_strip_amt"] = pd.to_numeric(table.min_strip_amt.replace("null", np.nan), errors="raise")
    if (
        table.empty
        or not (table.int_payment_frequency == "Semi-Annual").all()
        or not np.isfinite(table["int_rate"]).all()
    ):
        raise ValueError("invalid coupon Treasury cash-flow conventions")
    return table.sort_values("issue_date").drop_duplicates("cusip", keep="last")


def methodology_comparison(root: Path, current: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Measure FIZ-vs-current-CIZ differences on the SAME months, not a date-break t-test.

    French rebuilt history under CIZ. A pre/post January 2025 return comparison
    would conflate economic market changes with file methodology. The frozen
    December 2024 archive supplies an honest measurable vintage sensitivity,
    although it cannot isolate methodology from subsequent CRSP revisions.
    """
    manifest = json.loads((root / "manifest.json").read_text("utf-8"))
    archive = parse_french(source_bytes(root, manifest, "french_fiz"))
    dates = current.index.intersection(archive.index)
    a = current.loc[dates, "equity_return"].to_numpy()
    b = archive.loc[dates, "equity_return"].to_numpy()
    delta = a - b
    if len(dates) < 120:
        raise ValueError("insufficient common FIZ/CIZ archive coverage")
    return {
        "range": [str(dates.min().date()), str(dates.max().date())],
        "months": len(dates),
        "mean_monthly_difference_bps": float(delta.mean() * 10000),
        "monthly_rmse_bps": float(np.sqrt(np.mean(delta**2)) * 10000),
        "maximum_absolute_monthly_difference_bps": float(abs(delta).max() * 10000),
        "annual_geometric_return_difference": float(
            np.expm1(12 * np.log1p(a).mean()) - np.expm1(12 * np.log1p(b).mean())
        ),
        "worst_differences": [
            {"month": str(dates[i].date()), "difference_bps": float(delta[i] * 10000)}
            for i in np.argsort(abs(delta))[-5:][::-1]
        ],
        "meaning": "combined methodology and revision sensitivity; no silent splicing and no invented release vintages",
    }, current.loc[dates].assign(equity_return=b)


def settlement_curve_changes(root: Path, as_of: date, lookback_years: int = 5) -> tuple[np.ndarray, dict]:
    """Observed one-business-observation curve changes for a quote/settlement budget.

    Exclude gaps longer than four calendar days explicitly; never manufacture
    missing daily curves. This estimates price movement risk, NOT dealer spreads.
    Sixteen nodes cover today's longest actual matching cash-flow maturity.
    """
    manifest = json.loads((root / "manifest.json").read_text("utf-8"))
    daily = parse_gsw(source_bytes(root, manifest, "gsw"))
    end = pd.Timestamp(as_of)
    selected = daily.loc[end - pd.DateOffset(years=lookback_years) : end].iloc[:, :16]
    if selected.isna().any().any() or len(selected) < 200:
        raise ValueError("insufficient complete daily curves for settlement budget")
    differences = selected.diff().iloc[1:]
    valid_gap = selected.index.to_series().diff().iloc[1:].dt.days <= 4
    return differences.loc[valid_gap].to_numpy(), {
        "range": [str(selected.index.min().date()), str(selected.index.max().date())],
        "observations": int(valid_gap.sum()),
        "excluded_long_gaps": int((~valid_gap).sum()),
        "meaning": "one observed business-day quote movement; five-year research sensitivity, not an executable spread",
    }


def opening_curve_changes(root: Path, as_of: date, target: date) -> tuple[np.ndarray, dict]:
    """Empirical JOINT daily changes over the actual pre-investment horizon.

    The January 1 pricing state uses the last Reserve Bank business close on
    or before that date. Execution on the following bank day is a separate
    implementation convention; no pre-deposit investment return is earned.
    Historical windows have the same number of bank observations and a calendar
    span within seven days of the requested span. Missing rows are never filled.
    Windows overlap: they are a distributional sample, not independent trials.
    """
    from frame.floor import treasury_payment_date

    manifest = json.loads((root / "manifest.json").read_text("utf-8"))
    daily = parse_gsw(source_bytes(root, manifest, "gsw")).loc["1980-01-01" : str(as_of), YIELD_COLUMNS]
    if daily.empty or daily.iloc[-1].isna().any():
        raise ValueError("daily GSW opening-state history unavailable")
    observed = daily.index[-1]
    endpoint = pd.Timestamp(target)
    while treasury_payment_date(endpoint) != endpoint:
        endpoint -= pd.Timedelta(days=1)
    if endpoint <= observed:
        raise ValueError("opening pricing date must follow the observed curve")
    bank_dates = [
        d for d in pd.bdate_range(observed + pd.Timedelta(days=1), endpoint) if treasury_payment_date(d) == d
    ]
    horizon = len(bank_dates)
    span = (endpoint - observed).days
    values = daily.to_numpy()
    changes = values[horizon:] - values[:-horizon]
    elapsed = (daily.index[horizon:] - daily.index[:-horizon]).days.to_numpy()
    # Reject incomplete windows instead of deleting a missing row and pretending
    # the next observed curve was exactly one business day later.
    finite = np.isfinite(values).all(axis=1).astype(int)
    cumulative = np.r_[0, np.cumsum(finite)]
    complete = cumulative[horizon + 1 :] - cumulative[: -(horizon + 1)] == horizon + 1
    keep = complete & (abs(elapsed - span) <= 7)
    changes = changes[keep]
    if len(changes) < 200:
        raise ValueError("insufficient complete same-horizon daily Treasury windows")
    processed = root / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    path = processed / "opening_changes.csv"
    pd.DataFrame(changes, columns=YIELD_COLUMNS).to_csv(path, index=False, float_format="%.17g")
    return changes, {
        "observed_date": str(observed.date()),
        "pricing_close_date": str(endpoint.date()),
        "first_bank_execution_date": str(treasury_payment_date(pd.Timestamp(target)).date()),
        "calendar_days": span,
        "bank_observations": horizon,
        "historical_windows": len(changes),
        "excluded_windows": int((~keep).sum()),
        "historical_range": [str(daily.index[0].date()), str(daily.index[-1].date())],
        "processed_file": str(path.resolve()),
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "method": "whole cross-maturity daily change vectors; no fractional-month scaling, clipping or future rows",
    }


def parse_french(body: bytes) -> pd.DataFrame:
    """Market total simple return = monthly Mkt-RF + RF, percentages / 100."""
    with ZipFile(BytesIO(body)) as archive:
        names = archive.namelist()
        if len(names) != 1 or not names[0].lower().endswith(".csv"):
            raise ValueError("unexpected French archive schema")
        text = archive.read(names[0]).decode("utf-8-sig")
    lines = text.splitlines()
    header = next((i for i, line in enumerate(lines) if line.strip() == ",Mkt-RF,SMB,HML,RF"), None)
    if header is None:
        raise ValueError("French monthly header changed")
    rows = []
    for line in lines[header + 1 :]:
        if not re.match(r"^\d{6},", line):
            break  # Explicitly stop before the annual section, never mix frequencies.
        parts = line.split(",")
        if len(parts) != 5:
            raise ValueError("French monthly column count changed")
        values = np.array([float(value) for value in parts[1:]])
        if not np.isfinite(values).all() or np.any(values <= -99.99):
            raise ValueError("French missing-value sentinel or nonfinite observation")
        rows.append(
            (pd.to_datetime(parts[0], format="%Y%m") + pd.offsets.MonthEnd(0), (values[0] + values[3]) / 100)
        )
    if not rows:
        raise ValueError("no French monthly observations")
    result = pd.DataFrame(rows, columns=["date", "equity_return"]).set_index("date")
    if result.index.has_duplicates or np.any(result.equity_return <= -1):
        raise ValueError("invalid French monthly dates or total returns")
    return result.sort_index()


def parse_gsw(body: bytes) -> pd.DataFrame:
    """Read actual zero yields; do not substitute par yields or fill missing nodes."""
    text = body.decode("utf-8-sig")
    lines = text.splitlines()
    header = next((i for i, line in enumerate(lines) if line.startswith("Date,")), None)
    if header is None:
        raise ValueError("GSW Date header changed")
    result = pd.read_csv(StringIO("\n".join(lines[header:])), na_values=["NA", "ND"])
    if not {"Date", *CURRENT_YIELD_COLUMNS}.issubset(result.columns):
        raise ValueError("required GSW zero-coupon columns missing")
    result["Date"] = pd.to_datetime(result.Date, format="%Y-%m-%d", errors="raise")
    if result.Date.duplicated().any():
        raise ValueError("duplicate GSW curve dates")
    result = result.set_index("Date")[CURRENT_YIELD_COLUMNS].apply(pd.to_numeric, errors="raise") / 100
    # A wholly missing row explicitly denotes a day without an estimate.
    # Partial rows remain missing and will fail if selected for the model sample.
    return result.loc[~result.isna().all(axis=1)].sort_index()


def parse_erp(body: bytes, as_of: date) -> dict:
    """Extract the dated headline evidence; never treat it as an approved forecast."""
    text = unescape(re.sub(r"<[^>]+>", " ", body.decode("utf-8")))
    text = re.sub(r"\s+", " ", text)
    # Inline HTML formatting splits "4.14" into "4. 14" after tag removal.
    # Accept whitespace within a decimal, but never infer a missing number.
    pattern = r"Implied ERP on (\w+ \d{1,2}, \d{4})\s*=\s*(\d+\s*\.\s*\d+)\s*%"
    match = re.search(pattern, text)
    if not match:
        raise ValueError("Damodaran dated ERP headline schema changed")
    observed = datetime.strptime(match[1], "%B %d, %Y").date()
    if observed > as_of:
        raise ValueError("ERP headline lies after configured information cutoff")
    benchmark = re.search(r"US treasury rate of\s*([\d.]+)%", text[match.end() :])
    if not benchmark:
        raise ValueError("Damodaran Treasury benchmark schema changed")
    return {
        "observation_date": observed.isoformat(),
        "implied_erp": float(re.sub(r"\s", "", match[2])) / 100,
        "treasury_benchmark": float(benchmark[1]) / 100,
        "method": "trailing 12 months with adjusted payout; one forward-looking cross-check",
    }


def load_data(
    root: Path, as_of: date, history_start: str, *, refresh: bool = False
) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Align completed months, taking each month's last available business-day curve.

    Current-vintage historical files are revised and do not supply historical
    release timestamps. Replays can avoid observation-date look-ahead, but
    cannot establish vintage-correct investable backtests. This limitation is
    carried into every report, rather than inventing publication timestamps.
    """
    path = root / "manifest.json"
    if refresh:
        manifest = fetch_sources(root, as_of=as_of)
    elif path.exists():
        manifest = json.loads(path.read_text("utf-8"))
    else:
        raise FileNotFoundError("data cache absent; run python run.py --refresh-data")
    french = parse_french(source_bytes(root, manifest, "french"))
    gsw = parse_gsw(source_bytes(root, manifest, "gsw"))
    cutoff = pd.Timestamp(as_of)
    french = french.loc[french.index <= cutoff]
    gsw = gsw.loc[gsw.index <= cutoff]
    if french.empty or gsw.empty:
        raise ValueError("no observations available by information cutoff")
    current = gsw.iloc[-1].to_numpy(dtype=float)
    if not np.isfinite(current).all():
        raise ValueError("latest fitted curve lacks required maturities")
    selected = gsw.groupby(gsw.index.to_period("M")).tail(1)
    monthly = selected[YIELD_COLUMNS].copy()
    monthly["curve_observation_date"] = selected.index
    monthly.index = selected.index + pd.offsets.MonthEnd(0)
    monthly = monthly.loc[monthly.index <= cutoff]
    start = pd.Timestamp(history_start)
    end = min(french.index.max(), monthly.index.max())
    required = pd.date_range(start + pd.offsets.MonthEnd(0), end, freq="ME")
    panel = monthly.reindex(required).join(french, how="left")
    if (
        panel.empty
        or panel.isna().any().any()
        or not np.isfinite(panel[YIELD_COLUMNS + ["equity_return"]]).all().all()
    ):
        missing = panel.index[panel.isna().any(axis=1)].strftime("%Y-%m-%d").tolist()
        raise ValueError(f"incomplete joint monthly panel; no imputation allowed: {missing[:12]}")
    panel.index.name = "date"
    details = {
        "sources": manifest["sources"],
        "information_cutoff": as_of.isoformat(),
        "french_range": [str(french.index.min().date()), str(french.index.max().date())],
        "gsw_range": [str(gsw.index.min().date()), str(gsw.index.max().date())],
        "joint_range": [str(panel.index.min().date()), str(panel.index.max().date())],
        "joint_observations": len(panel),
        "current_curve_date": str(gsw.index.max().date()),
        "erp": parse_erp(source_bytes(root, manifest, "erp"), as_of),
        "methodology": [
            "French current-vintage CIZ history; January 2025 release changed from FIZ, daily compounding and ex-date dividend reinvestment",
            "RF source changed June 2024 from Ibbotson to ICE BofA",
            "GSW continuously compounded fitted off-the-run zero yields; revised staff research, not a statistical release",
            "History begins 1980: consistent Svensson specification; earlier Nelson-Siegel history is outside calibration",
            "Historical 1..15-year nodes cover all simulated liabilities; missing longer nodes are unused, not filled; current valuation uses 1..30",
            "Month-end final available curve; no interpolation over missing months",
            "Historical availability/release vintages unavailable: replay is not an investable point-in-time backtest",
        ],
    }
    # Validate all sources before publishing a processed panel. It remains a
    # reproducible derivative; only source snapshots are immutable.
    processed = root / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    panel.to_csv(processed / "monthly.csv", float_format="%.17g")
    details["processed_monthly_sha256"] = sha256((processed / "monthly.csv").read_bytes()).hexdigest()
    return panel, current, details
