"""
prepare_data.py - turn the three raw datasets into clean CSV files the
website can read quickly.

Run once (and again whenever you replace a dataset):

    python training/prepare_data.py

What it produces, inside the data/ folder:

    data/crop_recommendation.csv   the xlsx training table, cleaned
    data/mandi_prices.csv          market prices, tidy columns + real dates
    data/crop_economics.csv        government cost table, reshaped to long form
    data/price_sync_log.csv        one line per time we synced market prices
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from modules import market_prices

DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

RAW_XLSX = ROOT / "data" / "raw" / "Crop recommendation dataset" / "expanded_agriculture_dataset_20_locations_per_state (3).xlsx"
RAW_MANDI = ROOT / "data" / "raw" / "Mandi price dataset.csv"
RAW_ECONOMICS = ROOT / "data" / "raw" / "Crop economics.csv"


def prepare_crop_recommendation() -> int:
    """
    Read the Excel training table and save it as CSV.

    The model needs numbers in the N, P, K, temperature, humidity, pH,
    rainfall and elevation columns, so those are converted with
    to_numeric(). Rows that cannot be converted become empty and are
    dropped, and that count is reported instead of being hidden.
    """
    print(f"Reading {RAW_XLSX.name} ...")
    df = pd.read_excel(RAW_XLSX)
    print(f"  rows in: {len(df)}  columns: {len(df.columns)}")

    numeric_columns = [
        "Elevation_m", "N", "P", "K",
        "Temperature_C", "Humidity_%", "pH", "Rainfall_mm",
    ]
    for column in numeric_columns:
        before = df[column].isna().sum()
        df[column] = pd.to_numeric(df[column], errors="coerce")
        after = df[column].isna().sum()
        if after > before:
            print(f"  {column}: {after - before} value(s) could not be read as numbers")

    before = len(df)
    df = df.dropna(subset=numeric_columns + ["Crop", "State"])
    print(f"  dropped {before - len(df)} incomplete row(s)")

    df = df.drop_duplicates()
    print(f"  duplicates removed: {before - len(df) - 0}")

    for column in df.columns:
        if df[column].dtype == object:
            df[column] = df[column].astype(str).str.strip()

    out = DATA_DIR / "crop_recommendation.csv"
    df.to_csv(out, index=False)
    print(f"  saved {len(df)} rows -> {out}")
    print(f"  crops: {df['Crop'].nunique()}   states: {df['State'].nunique()}")
    return len(df)


def prepare_mandi_prices() -> dict:
    """
    Clean the APMC price file:
      * rename the awkward "Min_x0020_Price" columns,
      * turn Arrival_Date (dd/mm/yyyy text) into a real date column,
      * add a plain-text date column for display,
      * add the unit and source so the website can label prices honestly.
    """
    print(f"Reading {RAW_MANDI.name} ...")
    df = pd.read_csv(RAW_MANDI)

    df.columns = [
        "State", "District", "Market", "Commodity", "Variety", "Grade",
        "Arrival_Date", "Min_Price", "Max_Price", "Modal_Price",
    ]

    df["Arrival_Date_ISO"] = pd.to_datetime(
        df["Arrival_Date"], format="%d/%m/%Y", errors="coerce"
    )
    bad_dates = df["Arrival_Date_ISO"].isna().sum()
    if bad_dates:
        print(f"  {bad_dates} row(s) had an unreadable date and were dropped")
        df = df.dropna(subset=["Arrival_Date_ISO"])

    for column in ["State", "District", "Market", "Commodity", "Variety", "Grade"]:
        df[column] = df[column].astype(str).str.strip()

    df["Arrival_Date_ISO"] = df["Arrival_Date_ISO"].dt.strftime("%Y-%m-%d")

    df["Unit"] = "Rs./Quintal"
    df["Source"] = "AGMARKNET / data.gov.in (APMC daily arrivals)"

    before = len(df)
    df = df.drop_duplicates()
    print(f"  duplicates removed: {before - len(df)}")

    out = DATA_DIR / "mandi_prices.csv"
    df.to_csv(out, index=False)

    info = {
        "rows": len(df),
        "states": int(df["State"].nunique()),
        "districts": int(df["District"].nunique()),
        "markets": int(df["Market"].nunique()),
        "commodities": int(df["Commodity"].nunique()),
        "latest_date": df["Arrival_Date_ISO"].max(),
    }
    print(f"  saved {len(df)} rows -> {out}")
    print(f"  {info['states']} states, {info['markets']} markets, {info['commodities']} commodities")
    print(f"  price date: {info['latest_date']}")
    return info


def prepare_crop_economics() -> dict:
    """
    The government file is a wide report: one column per state and
    section headings that only appear on the first row of the section.
    It is reshaped into one row per (item, state) so the website can
    look a single value up with a filter.
    """
    print(f"Reading {RAW_ECONOMICS.name} ...")
    raw = pd.read_csv(RAW_ECONOMICS, header=None, dtype=str)

    meta_row = raw.iloc[2].tolist()
    crop = "Unknown"
    year = "Unknown"
    for cell in meta_row:
        if isinstance(cell, str):
            if cell.upper().startswith("CROP:"):
                crop = cell.split(":", 1)[1].strip()
            elif cell.upper().startswith("YEAR:"):
                year = cell.split(":", 1)[1].strip()
    print(f"  crop: {crop}   year: {year}")

    header = raw.iloc[3].tolist()
    states = [str(name).strip() for name in header[3:]]

    records = []
    current_item = ""
    current_section = ""

    for _, row in raw.iloc[4:].iterrows():
        sl_no = "" if pd.isna(row[0]) else str(row[0]).strip()
        item = "" if pd.isna(row[1]) else str(row[1]).strip()
        sub_item = "" if pd.isna(row[2]) else str(row[2]).strip()

        if item:
            current_item = " ".join(item.split())
            current_section = current_item

        if not sl_no:
            continue

        for index, state in enumerate(states):
            cell = row[3 + index]
            if pd.isna(cell) or str(cell).strip() == "":
                continue
            try:
                value = float(str(cell).replace(",", "").strip())
            except ValueError:
                continue

            records.append(
                {
                    "crop": crop,
                    "crop_year": year,
                    "section": current_section,
                    "sl_no": sl_no,
                    "item": current_item,
                    "sub_item": sub_item,
                    "state": state,
                    "value": value,
                }
            )

    df = pd.DataFrame(records)
    out = DATA_DIR / "crop_economics.csv"
    df.to_csv(out, index=False)

    info = {"crop": crop, "year": year, "rows": len(df), "states": states}
    print(f"  saved {len(df)} rows -> {out}")
    print(f"  sections: {df['section'].nunique()}   states: {len(states)}")
    return info


def create_price_sync_log(mandi_info: dict) -> None:
    """
    Append one line to data/price_sync_log.csv describing this import.

    The log answers the question "how fresh are the prices the website is
    showing, and where did they come from?" - which matters because we must
    never present an old price as if it were today's. The writer itself lives
    in modules/market_prices.py so the website and this script cannot drift
    apart.
    """
    entry = market_prices.log_sync(
        dataset_file=RAW_MANDI.name,
        rows_total=mandi_info["rows"],
        latest_arrival_date=mandi_info["latest_date"],
        states=mandi_info["states"],
        districts=mandi_info["districts"],
        markets=mandi_info["markets"],
        commodities=mandi_info["commodities"],
        status="ok",
        notes="Offline import from the bundled APMC snapshot file",
    )
    print(f"  logged {entry['sync_id']} at {entry['sync_time_utc']}")
    print(f"  -> {market_prices.SYNC_LOG_FILE}")


def main() -> int:
    print("=" * 68)
    print("Preparing datasets for Smart Agriculture Assistant")
    print("=" * 68)

    if not RAW_XLSX.exists():
        print(f"ERROR: dataset not found: {RAW_XLSX}")
        return 1
    if not RAW_MANDI.exists():
        print(f"ERROR: dataset not found: {RAW_MANDI}")
        return 1
    if not RAW_ECONOMICS.exists():
        print(f"ERROR: dataset not found: {RAW_ECONOMICS}")
        return 1

    print("\n[1/4] Crop recommendation dataset")
    prepare_crop_recommendation()

    print("\n[2/4] Mandi price dataset")
    mandi_info = prepare_mandi_prices()

    print("\n[3/4] Crop economics dataset")
    prepare_crop_economics()

    print("\n[4/4] Price sync log")
    create_price_sync_log(mandi_info)

    print("\nDone. Files are in:", DATA_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
