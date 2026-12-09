"""
profitability.py - a simple cost / revenue / profit calculator.

Units are kept consistent everywhere:
    area          acres
    yield         quintals per acre
    price         rupees per quintal
    costs         rupees, TOTAL for the whole farm area entered

So:

    revenue = yield per acre x price per quintal x area in acres
    profit  = revenue - total cost

The farmer types the costs, because we have no verified cost data for most
crops. Where verified data does exist we show it as a reference and label it
with its source, year and unit - we never invent cultivation costs.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ECONOMICS_FILE = ROOT / "data" / "crop_economics.csv"
REFERENCE_FILE = ROOT / "data" / "crop_profitability_reference.csv"

REFERENCE_SOURCE = (
    "Indicative planning figures compiled for this project "
    "(typical yield and input cost per acre) - not official statistics."
)

DEFAULT_CROPS = ["Rice", "Wheat", "Maize", "Cotton", "Soybean", "Bajra"]

HECTARE_TO_ACRE = 2.47105

COST_FIELDS = [
    ("seed_cost", "Seed"),
    ("fertilizer_cost", "Fertilizer"),
    ("pesticide_cost", "Pesticide / plant protection"),
    ("labour_cost", "Labour"),
    ("irrigation_cost", "Irrigation"),
    ("machinery_cost", "Machinery / tillage"),
    ("harvesting_cost", "Harvesting"),
    ("transport_cost", "Transport to market"),
    ("other_cost", "Other costs"),
]

GOVERNMENT_ROWS = {
    "cost_a2_fl_per_hectare": "1.3",
    "cost_of_production_a2_fl_per_quintal": "2.3",
    "total_cost_per_hectare": "13",
    "operational_cost_per_hectare": "11",
    "fixed_cost_per_hectare": "12",
    "human_labour_per_hectare": "11.1.4",
    "machine_labour_per_hectare": "11.3.3",
    "seed_per_hectare": "11.4",
    "fertilizer_manure_per_hectare": "11.5.3",
    "insecticides_per_hectare": "11.6",
    "irrigation_per_hectare": "11.7",
}
GOVERNMENT_YIELD_ROW = "Derived Yield (Qtl./Hectare)"

_cache = {"economics": None, "reference": None}


def _load_economics() -> pd.DataFrame | None:
    if _cache["economics"] is None:
        if not ECONOMICS_FILE.exists():
            return None
        _cache["economics"] = pd.read_csv(ECONOMICS_FILE)
    return _cache["economics"]


def _load_reference() -> pd.DataFrame | None:
    """Typical yield and input cost per acre, for the profit ranking."""
    if _cache["reference"] is None:
        if not REFERENCE_FILE.exists():
            return None
        _cache["reference"] = pd.read_csv(REFERENCE_FILE)
    return _cache["reference"]


def _crop_options() -> list:
    """Every crop the profitability dropdown offers, from the reference table."""
    data = _load_reference()
    if data is None or data.empty:
        return list(DEFAULT_CROPS)
    names = []
    for value in data["display_name"]:
        name = str(value).strip()
        if name and name.lower() != "nan" and name not in names:
            names.append(name)
    return sorted(names, key=str.lower)


def _crop_key_for(name: str):
    """The reference table's crop key for a display name, or None."""
    data = _load_reference()
    if data is None or data.empty:
        return None
    match = data[
        data["display_name"].astype(str).str.lower() == (name or "").strip().lower()
    ]
    if match.empty:
        return None
    return str(match.iloc[0]["crop"])


SUPPORTED_CROPS = _crop_options()


def _reference_row(crop: str):
    """The reference row for one model crop name, or None when absent."""
    data = _load_reference()
    if data is None:
        return None
    match = data[data["crop"].str.lower() == (crop or "").strip().lower()]
    if match.empty:
        return None
    return match.iloc[0]


def _build_item(crop: str, row, price_info, is_live: bool) -> dict:
    """
    One profit row for a crop, from its reference figure and a price summary.

    "price_info" is either the recorded summary (market_prices.price_reference)
    or the live one (market_prices.live_price_reference); both carry the same
    "median_price", "source" and "arrival_date" keys. When it is None the crop
    has no price at all and the row is kept with blank numbers, sorted last.
    """
    expected_yield = float(row["yield_quintal_per_acre"])
    cost = float(row["cost_per_acre_rs"])

    item = {
        "crop": crop,
        "name": row["display_name"],
        "yield_quintal_per_acre": expected_yield,
        "cost_per_acre": round(cost, 2),
        "price_per_quintal": None,
        "revenue_per_acre": None,
        "profit_per_acre": None,
        "price_source": None,
        "price_date": None,
        "price_is_live": False,
        "has_price": price_info is not None,
    }

    if price_info:
        revenue = expected_yield * price_info["median_price"]
        item["price_per_quintal"] = price_info["median_price"]
        item["revenue_per_acre"] = round(revenue, 2)
        item["profit_per_acre"] = round(revenue - cost, 2)
        item["price_source"] = price_info["source"]
        item["price_date"] = price_info["arrival_date"]
        item["price_is_live"] = is_live

    return item


def rank_by_profit(crops: list) -> list:
    """
    Rank recommended crops by expected net profit per acre.

    For each crop:
        revenue per acre = typical yield (quintals/acre) x median mandi price
        profit per acre  = revenue per acre - typical input cost per acre

    The price is the recorded median modal price for that commodity from the
    bundled AGMARKNET dataset. Crops with no recorded price are kept in the
    list but sorted last, because their profit cannot be estimated honestly.

    The yield and cost figures are indicative planning assumptions
    (data/crop_profitability_reference.csv), not official statistics; the page
    prints REFERENCE_SOURCE next to the table so this is never hidden.
    """
    from modules import market_prices

    ranked = []
    for crop in crops:
        row = _reference_row(crop)
        if row is None:
            continue

        price_info = None
        commodity = row["commodity"]
        if isinstance(commodity, str) and commodity.strip():
            price_info = market_prices.price_reference(commodity.strip())

        ranked.append(_build_item(crop, row, price_info, is_live=False))

    ranked.sort(
        key=lambda item: (
            item["profit_per_acre"]
            if item["profit_per_acre"] is not None
            else float("-inf")
        ),
        reverse=True,
    )
    return ranked


def live_price_rows(crops: list, state: str = "") -> list:
    """
    For each crop, today's LIVE mandi price (for one state) and the profit
    it implies.

    Used by the crop page: after the table has been drawn with recorded
    prices, the browser asks for this and swaps in live numbers. The state is
    the farmer's own state, so a farmer in a covered state sees their local
    live price, while a state the live source does not cover simply keeps the
    recorded figure that is already on the page. Only crops that a live source
    can price are returned. The lookups run in parallel
    (market_prices.live_price_references), so a slow host does not stack up.
    """
    from modules import market_prices

    prepared = []
    commodities = []
    for crop in crops:
        row = _reference_row(crop)
        if row is None:
            continue
        commodity = row["commodity"]
        if not (isinstance(commodity, str) and commodity.strip()):
            continue
        prepared.append((crop, row, commodity.strip()))
        commodities.append(commodity.strip())

    live_map = market_prices.live_price_references(commodities, state=state)

    rows = []
    for crop, row, commodity in prepared:
        live = live_map.get(commodity)
        if not live:
            continue
        item = _build_item(crop, row, live, is_live=True)
        item["fetched_at_utc"] = live.get("fetched_at_utc")
        item["sample_count"] = live.get("sample_count")
        item["states"] = live.get("states")
        item["lowest_price"] = live.get("lowest_price")
        item["highest_price"] = live.get("highest_price")
        rows.append(item)

    return rows


def reference_costs(crop: str) -> dict | None:
    """
    Return verified government cost figures for a crop, or None when the
    dataset has nothing for it.

    The file we were given covers BAJRA only (2021-22). For every other crop
    this function returns None on purpose, so the page can say honestly
    "no verified cost data - please enter your own" instead of guessing.
    """
    data = _load_economics()
    if data is None or data.empty:
        return None

    wanted = crop.strip().upper()
    rows = data[data["crop"].str.upper() == wanted]
    if rows.empty:
        key = _crop_key_for(crop)
        if key:
            rows = data[data["crop"].str.upper() == key.upper()]
    if rows.empty:
        return None

    crop_year = str(rows["crop_year"].iloc[0])
    states = {}

    for state in rows["state"].dropna().unique():
        state_rows = rows[rows["state"] == state]
        figures = {}

        for key, sl_no in GOVERNMENT_ROWS.items():
            match = state_rows[state_rows["sl_no"].astype(str) == sl_no]
            if not match.empty:
                figures[key] = round(float(match["value"].iloc[0]), 2)

        yield_row = state_rows[state_rows["item"].astype(str) == GOVERNMENT_YIELD_ROW]
        if not yield_row.empty:
            figures["derived_yield_quintal_per_hectare"] = round(
                float(yield_row["value"].iloc[0]), 2
            )

        if figures:
            states[state] = figures

    if not states:
        return None

    return {
        "crop": crop.strip().upper(),
        "crop_year": crop_year,
        "source": "Directorate of Economics & Statistics, DA&FW - "
        "cost of cultivation estimates (published report)",
        "unit": "Rupees per HECTARE",
        "note": "Verified government figures. They are per hectare, and "
        f"1 hectare = {HECTARE_TO_ACRE} acres.",
        "hectare_to_acre": HECTARE_TO_ACRE,
        "states": states,
    }


CROPS_WITH_GOVERNMENT_DATA = [
    crop for crop in SUPPORTED_CROPS if reference_costs(crop)
]


def _read_number(form: dict, field: str, label: str, errors: list, minimum: float = 0.0):
    """
    Read one numeric field from the form.

    Returns None when the value is missing or not usable, and appends a clear
    message to "errors" so the page can show exactly what to fix.
    """
    raw = str(form.get(field, "")).strip().replace(",", "")
    if raw == "":
        errors.append(f"{label} is required.")
        return None
    try:
        value = float(raw)
    except ValueError:
        errors.append(f"{label} must be a number (got '{raw}').")
        return None
    if value < minimum:
        errors.append(f"{label} cannot be less than {minimum}.")
        return None
    return value


def calculate(form: dict) -> dict:
    """
    Work out total cost, expected revenue and expected profit.

    Returns {"ok": True, ...} with all the numbers, or {"ok": False, "error": ...}
    when the input is not usable. The result is labelled as a USER-INPUT
    ESTIMATE because the farmer supplied the yield and the costs.
    """
    errors = []
    crop = str(form.get("crop", "")).strip()

    if crop not in SUPPORTED_CROPS:
        errors.append("Please choose a crop from the list.")

    area = _read_number(form, "area_acres", "Farm area (acres)", errors, minimum=0.01)
    yield_per_acre = _read_number(
        form, "yield_per_acre", "Expected yield (quintals per acre)", errors, minimum=0.01
    )
    price = _read_number(
        form, "price_per_quintal", "Market price (Rs. per quintal)", errors, minimum=0.01
    )

    costs = {}
    for field, label in COST_FIELDS:
        raw = str(form.get(field, "")).strip().replace(",", "")
        if raw == "":
            costs[field] = 0.0
            continue
        try:
            value = float(raw)
        except ValueError:
            errors.append(f"{label} cost must be a number (got '{raw}').")
            continue
        if value < 0:
            errors.append(f"{label} cost cannot be negative.")
            continue
        costs[field] = value

    if errors:
        return {"ok": False, "error": " ".join(errors), "field_errors": errors}

    total_cost = round(sum(costs.values()), 2)
    revenue = round(yield_per_acre * price * area, 2)
    profit = round(revenue - total_cost, 2)
    total_quintals = yield_per_acre * area

    cost_items = [
        {"name": label, "amount": round(costs[field], 2)}
        for field, label in COST_FIELDS
        if costs[field] > 0
    ]

    break_even_price = round(total_cost / total_quintals, 2) if total_quintals else None

    return {
        "ok": True,
        "error": None,
        "label": "User-input estimate",
        "crop": crop,
        "area_acres": area,
        "yield_per_acre": yield_per_acre,
        "price_per_quintal": price,
        "total_quintals": round(total_quintals, 2),
        "cost_items": cost_items,
        "total_cost": total_cost,
        "cost_per_acre": round(total_cost / area, 2),
        "revenue": revenue,
        "revenue_per_acre": round(revenue / area, 2),
        "profit": profit,
        "profit_per_acre": round(profit / area, 2),
        "break_even_price": break_even_price,
        "is_profitable": profit > 0,
    }
