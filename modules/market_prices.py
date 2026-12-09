"""
market_prices.py - mandi (APMC) market prices, live and bundled.

Three sources, used in this order:

    LIVE (key-less) - the "Mandi Price API" (mandi-api.onrender.com). Free,
             needs no sign-up, and refreshed daily from AGMARKNET. It covers
             five states: Maharashtra, Uttar Pradesh, Punjab, Madhya Pradesh
             and Karnataka. This is the default live source.
    LIVE (keyed)    - data.gov.in's AGMARKNET resource. Used only as a fallback
             when a DATA_GOV_API_KEY is set and the key-less source has no
             answer.
    BUNDLED - the file "data/raw/Mandi price dataset.csv" that ships with the
             project, cleaned into data/mandi_prices.csv. Used when no live
             source is reachable, so the page always shows something.

We do NOT invent or simulate prices: every figure shown carries its market,
price date, unit and source, and live rows are labelled with the time they
were fetched.

data/price_sync_log.csv records every import of the bundled file, so it is
always clear how fresh the offline numbers are.
"""

import csv
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

import config

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PRICES_FILE = DATA_DIR / "mandi_prices.csv"
SYNC_LOG_FILE = DATA_DIR / "price_sync_log.csv"

SOURCE_NAME = "AGMARKNET / data.gov.in (APMC daily arrivals)"
KEYLESS_SOURCE_NAME = "Mandi Price API (AGMARKNET data)"
LIVE_SOURCE_NAME = "data.gov.in (AGMARKNET daily arrivals)"
UNIT = "Rs./Quintal"

REQUEST_TIMEOUT = 8
LIVE_CACHE_SECONDS = 600

MANDI_API_STATES = ["Maharashtra", "Uttar Pradesh", "Punjab", "Madhya Pradesh", "Karnataka"]
MANDI_API_TIMEOUT = 20

SYNC_LOG_COLUMNS = [
    "sync_id", "sync_time_utc", "source", "dataset_file",
    "rows_total", "latest_arrival_date",
    "states_covered", "districts_covered", "markets_covered",
    "commodities_covered", "unit", "status", "notes",
]

CROP_TO_COMMODITY = {
    "Rice": "Rice",
    "Wheat": "Wheat",
    "Maize": "Maize",
    "Cotton": "Cotton",
    "Soybean": "Soyabean",
    "Bajra": "Bajra(Pearl Millet/Cumbu)",
    "Mustard": "Mustard",
    "Sesame": "Sesamum(Sesame,Gingelly,Til)",
    "Castor": "Castor Seed",
    "Barley": "Barley(Jau)",
    "Pea": "Peas(Dry)",
    "Potato": "Potato",
    "Tomato": "Tomato",
    "Brinjal": "Brinjal",
    "Chilli": "Green Chilli",
    "Okra": "Bhindi(Ladies Finger)",
    "Ragi": "Ragi(Finger Millet)",
    "Foxtailmillet": "Foxtail Millet(Navane)",
    "Cowpea": "Cowpea(Lobia/Karamani)",
    "Horsegram": "Kulthi(Horse Gram)",
    "Sunflower": "Sunflower/Sunflower Seed",
    "Safflower": "Safflower",
    "Linseed": "Linseed",
    "Niger": "Niger Seed(Ramtil)",
    "Cabbage": "Cabbage",
    "Cauliflower": "Cauliflower",
    "Carrot": "Carrot",
    "Radish": "Raddish",
    "Garlic": "Garlic",
    "Ginger": "Ginger(Green)",
    "Turmeric": "Turmeric",
    "Bottlegourd": "Bottle gourd",
    "Spinach": "Spinach",
    "Sweetpotato": "Sweet Potato",
    "Tapioca": "Tapioca",
    "Guava": "Guava",
    "Arecanut": "Arecanut(Betelnut/Supari)",
    "Blackpepper": "Black pepper",
}

_cache = {"data": None}


def _load() -> pd.DataFrame | None:
    """Read the price file once and keep it in memory."""
    if _cache["data"] is None:
        if not PRICES_FILE.exists():
            return None
        _cache["data"] = pd.read_csv(PRICES_FILE)
    return _cache["data"]


def is_ready() -> bool:
    """True when the cleaned price file exists."""
    return PRICES_FILE.exists()


def list_commodities() -> list:
    data = _load()
    if data is None:
        return []
    return sorted(data["Commodity"].dropna().unique())


def list_states() -> list:
    data = _load()
    if data is None:
        return []
    return sorted(data["State"].dropna().unique())


def _row_to_dict(row) -> dict:
    """Convert one dataset row into the shape the page needs."""
    return {
        "state": row["State"],
        "district": row["District"],
        "market": row["Market"],
        "commodity": row["Commodity"],
        "variety": row["Variety"],
        "grade": row["Grade"],
        "arrival_date": row["Arrival_Date_ISO"],
        "min_price": float(row["Min_Price"]),
        "max_price": float(row["Max_Price"]),
        "modal_price": float(row["Modal_Price"]),
        "unit": row.get("Unit", UNIT),
        "source": row.get("Source", SOURCE_NAME),
    }


def search(commodity: str = "", state: str = "", limit: int = 100) -> list:
    """
    Filter the dataset by commodity and/or state.

    The commodity match is loose (it looks inside the name) because a farmer
    thinks "rice", while the dataset may say "Paddy(Common)". The state match
    is exact because the dropdown provides real values.
    """
    data = _load()
    if data is None:
        return []

    filtered = data

    commodity = (commodity or "").strip()
    if commodity:
        filtered = filtered[
            filtered["Commodity"].str.contains(commodity, case=False, regex=False, na=False)
        ]

    state = (state or "").strip()
    if state:
        filtered = filtered[filtered["State"] == state]

    filtered = filtered.sort_values(
        ["Arrival_Date_ISO", "Modal_Price"], ascending=[False, False]
    )

    return [_row_to_dict(row) for _, row in filtered.head(limit).iterrows()]


def summary_for_commodity(commodity: str) -> dict | None:
    """
    Return a short, honest price summary for one commodity, or None when the
    dataset has no rows for it.

    We report the MEDIAN modal price rather than the average, because a few
    unusual markets would pull an average around. The market with the most
    rows is shown as the representative one.
    """
    data = _load()
    if data is None:
        return None

    rows = data[data["Commodity"] == commodity]
    if rows.empty:
        return None

    counts = rows["Market"].value_counts()
    representative = rows[rows["Market"] == counts.index[0]].iloc[0]

    return {
        "commodity": commodity,
        "median_modal_price": round(float(rows["Modal_Price"].median()), 2),
        "lowest_modal_price": round(float(rows["Modal_Price"].min()), 2),
        "highest_modal_price": round(float(rows["Modal_Price"].max()), 2),
        "sample_count": int(len(rows)),
        "market": representative["Market"],
        "district": representative["District"],
        "state": representative["State"],
        "variety": representative["Variety"],
        "grade": representative["Grade"],
        "arrival_date": representative["Arrival_Date_ISO"],
        "unit": representative.get("Unit", UNIT),
        "source": representative.get("Source", SOURCE_NAME),
    }


def summary_for_crop(crop: str) -> dict | None:
    """Price summary for a profitability crop, using the crop name mapping."""
    commodity = CROP_TO_COMMODITY.get(crop)
    if not commodity:
        return None
    return summary_for_commodity(commodity)


def price_reference(commodity: str) -> dict | None:
    """
    A short recorded-price summary used by the profitability ranking.

    The commodity is matched loosely (it looks inside the name) so a model
    crop such as "tur" finds "Red gram/Arhar/Tur(whole)". Returns None when the
    dataset has no rows for it, so the caller can say honestly that no market
    price was found instead of guessing one.
    """
    data = _load()
    if data is None:
        return None

    query = (commodity or "").strip()
    if not query:
        return None

    rows = data[data["Commodity"].str.contains(query, case=False, regex=False, na=False)]
    if rows.empty:
        return None

    counts = rows["Market"].value_counts()
    representative = rows[rows["Market"] == counts.index[0]].iloc[0]

    return {
        "commodity": representative["Commodity"],
        "median_price": round(float(rows["Modal_Price"].median()), 2),
        "sample_count": int(len(rows)),
        "market": representative["Market"],
        "district": representative["District"],
        "state": representative["State"],
        "arrival_date": representative["Arrival_Date_ISO"],
        "unit": representative.get("Unit", UNIT),
        "source": representative.get("Source", SOURCE_NAME),
    }


def live_price_reference(commodity: str, state: str = "", limit: int = 30) -> dict | None:
    """
    Today's live price for one commodity, boiled down to a single figure.

    We take the MEDIAN of the live modal prices (same idea as the recorded
    summary) so one unusual market cannot pull the number around. Returns None
    when the live source has nothing - offline, commodity not covered, or an
    unknown name - so the caller keeps the recorded snapshot instead.
    """
    result = live_prices(commodity=commodity, state=state, limit=limit)
    if not result.get("ok"):
        return None

    rows = [row for row in result.get("rows", []) if row.get("modal_price")]
    if not rows:
        return None

    prices = sorted(row["modal_price"] for row in rows)
    middle = len(prices) // 2
    median = prices[middle] if len(prices) % 2 else (prices[middle - 1] + prices[middle]) / 2

    return {
        "commodity": commodity,
        "median_price": round(median, 2),
        "lowest_price": round(prices[0], 2),
        "highest_price": round(prices[-1], 2),
        "sample_count": len(rows),
        "states": sorted({row["state"] for row in rows if row.get("state")}),
        "arrival_date": max(
            (row["arrival_date"] for row in rows if row.get("arrival_date")), default=""
        ),
        "unit": UNIT,
        "source": result.get("source"),
        "fetched_at_utc": result.get("fetched_at_utc"),
        "note": result.get("note"),
    }


def live_price_references(commodities: list, state: str = "", limit: int = 30) -> dict:
    """
    Live price summaries for several commodities at once.

    The lookups run in parallel (a few threads) because the free live host can
    be slow when it first wakes up, and the crop page must not wait for four
    timeouts one after another. Returns {commodity: summary-or-None}.
    """
    unique = [name for name in dict.fromkeys(commodities) if name]
    if not unique:
        return {}

    with ThreadPoolExecutor(max_workers=min(4, len(unique))) as pool:
        summaries = list(pool.map(lambda name: live_price_reference(name, state, limit), unique))

    return dict(zip(unique, summaries))


_live_cache = {}


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def is_data_gov_ready() -> bool:
    """True when a data.gov.in key is set (used only as a fallback source)."""
    return config.data_gov_configured()


def _to_float(value) -> float:
    """Price fields arrive as text; turn them into numbers safely."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _row(record: dict, source: str) -> dict:
    """One price record, in the shape the page needs (same for both sources)."""
    return {
        "state": (record.get("state") or "").strip(),
        "district": (record.get("district") or "").strip(),
        "market": (record.get("market") or "").strip(),
        "commodity": (record.get("commodity") or "").strip(),
        "variety": (record.get("variety") or "").strip(),
        "grade": (record.get("grade") or "").strip(),
        "arrival_date": (record.get("arrival_date") or "").strip(),
        "min_price": _to_float(record.get("min_price")),
        "max_price": _to_float(record.get("max_price")),
        "modal_price": _to_float(record.get("modal_price")),
        "unit": UNIT,
        "source": source,
    }


def _latest_per_market(rows: list) -> list:
    """
    Keep only the most recent row for each market, variety and grade.

    The live feeds list a market again on every arrival date, so the same
    market can appear many times across weeks. The rows arrive already sorted
    newest-first, so the first time a market is seen we keep it and drop the
    older repeats. This way each market shows a single, freshest price.
    """
    seen = set()
    latest = []
    for row in rows:
        key = (row["market"], row["commodity"], row["variety"], row["grade"])
        if key in seen:
            continue
        seen.add(key)
        latest.append(row)
    return latest


def _result(rows: list, total, source: str, note=None) -> dict:
    """A successful live reply. "note" carries any extra explanation."""
    return {
        "ok": True,
        "error": None,
        "error_kind": None,
        "rows": rows,
        "total": total,
        "fetched_at_utc": _now_utc(),
        "source": source,
        "note": note,
        "live": True,
    }


def _failure(kind: str, message: str, source: str) -> dict:
    return {
        "ok": False,
        "error": message,
        "error_kind": kind,
        "rows": [],
        "fetched_at_utc": _now_utc(),
        "source": source,
        "note": None,
        "live": True,
    }


def _commodity_name(crop: str) -> str:
    """
    Translate a farmer's crop name into the name the price sources use.

    AGMARKNET spells a few crops differently ("Soyabean", "Bajra(Pearl
    Millet/Cumbu)"), so we reuse the mapping already kept for the profitability
    page. Anything not in the map is passed through unchanged.
    """
    crop = (crop or "").strip()
    return CROP_TO_COMMODITY.get(crop, crop)


def _fetch_mandi_api(commodity: str, state: str, limit: int) -> dict:
    """Ask the free Mandi Price API for one commodity's latest prices."""
    if state and state not in MANDI_API_STATES:
        return _result(
            [], 0, KEYLESS_SOURCE_NAME,
            "Live prices are only available for " + ", ".join(MANDI_API_STATES)
            + ". Your state (" + state + ") is not covered yet.",
        )

    params = {"limit": limit}
    if commodity:
        params["commodity"] = commodity
    if state:
        params["state"] = state

    try:
        response = requests.get(config.MANDI_API_URL + "/v1/prices", params=params,
                                timeout=MANDI_API_TIMEOUT)
    except requests.exceptions.Timeout:
        return _failure("timeout",
                        "The price service did not reply in time. You may be offline.",
                        KEYLESS_SOURCE_NAME)
    except requests.exceptions.RequestException as error:
        return _failure("request-failed",
                        f"Could not reach the price service ({error.__class__.__name__}).",
                        KEYLESS_SOURCE_NAME)

    if response.status_code == 404:
        return _result([], 0, KEYLESS_SOURCE_NAME)
    if response.status_code != 200:
        return _failure(f"http-{response.status_code}",
                        f"The price service returned status {response.status_code}.",
                        KEYLESS_SOURCE_NAME)

    try:
        payload = response.json()
    except ValueError:
        return _failure("bad-json", "The price service sent an unreadable reply.",
                        KEYLESS_SOURCE_NAME)

    rows = [_row(record, KEYLESS_SOURCE_NAME) for record in payload.get("data", [])]
    rows.sort(key=lambda row: (row["arrival_date"], row["modal_price"]), reverse=True)
    rows = _latest_per_market(rows)
    total = (payload.get("meta") or {}).get("count")
    return _result(rows[:limit], total, KEYLESS_SOURCE_NAME)


def _fetch_data_gov(commodity: str, state: str, district: str, limit: int) -> dict:
    """Ask data.gov.in's AGMARKNET resource. Needs DATA_GOV_API_KEY."""
    params = {
        "api-key": config.DATA_GOV_API_KEY,
        "format": "json",
        "limit": limit,
        "offset": 0,
    }
    if commodity:
        params["filters[commodity]"] = commodity
    if state:
        params["filters[state.keyword]"] = state
    if district:
        params["filters[district]"] = district

    try:
        response = requests.get(config.DATA_GOV_URL, params=params, timeout=REQUEST_TIMEOUT)
    except requests.exceptions.Timeout:
        return _failure("timeout",
                        "The price service did not reply in time. You may be offline.",
                        LIVE_SOURCE_NAME)
    except requests.exceptions.RequestException as error:
        return _failure("request-failed",
                        f"Could not reach the price service ({error.__class__.__name__}).",
                        LIVE_SOURCE_NAME)

    if response.status_code in (401, 403):
        return _failure("bad-key",
                        "The data.gov.in API key was rejected. Check DATA_GOV_API_KEY in your .env file.",
                        LIVE_SOURCE_NAME)
    if response.status_code != 200:
        return _failure(f"http-{response.status_code}",
                        f"The price service returned status {response.status_code}.",
                        LIVE_SOURCE_NAME)

    try:
        payload = response.json()
    except ValueError:
        return _failure("bad-json", "The price service sent an unreadable reply.",
                        LIVE_SOURCE_NAME)

    rows = [_row(record, LIVE_SOURCE_NAME) for record in payload.get("records", [])]
    rows.sort(key=lambda row: (row["arrival_date"], row["modal_price"]), reverse=True)
    rows = _latest_per_market(rows)
    return _result(rows, payload.get("total"), LIVE_SOURCE_NAME)


def live_prices(commodity: str = "", state: str = "", district: str = "",
                limit: int = 50) -> dict:
    """
    Today's mandi prices for one commodity, from the best source available.

    The key-less Mandi Price API is tried first; if it cannot answer and a
    data.gov.in key is set, that is tried as a fallback. Replies are cached for
    a few minutes so a page load does not hammer the service.

    Always returns a dictionary:
        ok             - True when a source answered
        error          - plain-language reason when ok is False (else None)
        rows           - price rows (empty when ok is False)
        source         - which service the rows came from
        fetched_at_utc - when we asked
        note           - extra explanation for the page, if any

    Nothing raises: a timeout or a bad reply comes back as ok=False with an
    explanation, so the page can fall back to the bundled dataset honestly.
    """
    commodity = _commodity_name(commodity)
    state = (state or "").strip()

    cache_key = (commodity.lower(), state.lower(), (district or "").lower(), limit)
    cached = _live_cache.get(cache_key)
    now = time.time()
    if cached and now - cached["at"] < LIVE_CACHE_SECONDS:
        return cached["result"]

    result = _fetch_mandi_api(commodity, state, limit)

    if not result["ok"] and is_data_gov_ready():
        fallback = _fetch_data_gov(commodity, state, district, limit)
        if fallback["ok"]:
            result = fallback

    _live_cache[cache_key] = {"at": now, "result": result}
    return result


def last_sync() -> dict | None:
    """The most recent line of data/price_sync_log.csv, or None if never run."""
    if not SYNC_LOG_FILE.exists():
        return None
    with open(SYNC_LOG_FILE, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return rows[-1] if rows else None


def log_sync(
    dataset_file: str,
    rows_total: int,
    latest_arrival_date: str,
    states: int,
    districts: int,
    markets: int,
    commodities: int,
    status: str = "ok",
    notes: str = "",
) -> dict:
    """
    Append one line to data/price_sync_log.csv describing an import.

    Called by training/prepare_data.py after it rebuilds the price file, so
    the website can always state when the prices were loaded and from where.
    """
    DATA_DIR.mkdir(exist_ok=True)

    existing = []
    if SYNC_LOG_FILE.exists():
        with open(SYNC_LOG_FILE, newline="", encoding="utf-8") as handle:
            existing = list(csv.DictReader(handle))

    entry = {
        "sync_id": f"sync-{len(existing) + 1:04d}",
        "sync_time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "source": SOURCE_NAME,
        "dataset_file": dataset_file,
        "rows_total": rows_total,
        "latest_arrival_date": latest_arrival_date,
        "states_covered": states,
        "districts_covered": districts,
        "markets_covered": markets,
        "commodities_covered": commodities,
        "unit": UNIT,
        "status": status,
        "notes": notes,
    }

    with open(SYNC_LOG_FILE, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SYNC_LOG_COLUMNS)
        writer.writeheader()
        writer.writerows(existing + [entry])

    return entry
