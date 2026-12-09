"""
realign_crop_geography.py - make the raw training table realistic: keep each
crop's own agronomy (N, P, K, temperature, humidity, pH, rainfall) but move the
row to a state where that crop is really grown, with a realistic season and soil.

Run it with:   python training/realign_crop_geography.py

Order of the whole pipeline:

    python training/expand_crop_dataset.py      add the extra crops/rotations
    python training/realign_crop_geography.py   <-- this script
    python training/prepare_data.py
    python training/train_crop_model.py
    python training/export_offline_assets.py

Why this exists
---------------
The synthetic table had every crop in almost every state and in all three
seasons. State, Season, Soil_Type and Soil_Texture therefore carried no real
information, so the model correctly learned to ignore them - changing only the
state or the season in the website did not change the recommendation.

This script fixes the data instead of the model: each crop keeps its own soil
test and climate numbers, but its State / Season / Soil_Type / Soil_Texture /
Elevation are set to values that actually belong to that crop (wheat -> Rabi in
the northern plains, coconut -> Kerala/Tamil Nadu coastal, mustard -> Rajasthan
and the north, and so on). Now those inputs mean something, so the website
recommends a different, sensible crop when the farmer changes them.

The state -> crop mapping is taken from expand_crop_dataset.STATE_CROPS, so the
two scripts cannot drift apart. Running this script twice gives the same result
(it is deterministic), so it is safe to re-run.

A safety copy of the file is written once, next to it, before the first change:
    expanded_agriculture_dataset_20_locations_per_state (3).xlsx.backup
"""

import random
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import expand_crop_dataset as expand

RAW_XLSX = expand.RAW_XLSX
BACKUP_XLSX = RAW_XLSX.with_suffix(RAW_XLSX.suffix + ".backup")
COLUMNS = expand.COLUMNS

RANDOM_SEED = 20261203

BASE_PROFILES = {
    "rice":         {"seasons": ["Kharif", "Rabi"],
                     "soils": ["Alluvial", "Red", "Laterite", "Loamy"],
                     "textures": ["Clay Loam", "Clayey", "Loamy", "Silty Loam"]},
    "wheat":        {"seasons": ["Rabi"],
                     "soils": ["Alluvial", "Loamy", "Black (Regur)"],
                     "textures": ["Loamy", "Clay Loam", "Sandy Loam"]},
    "maize":        {"seasons": ["Kharif", "Rabi"],
                     "soils": ["Alluvial", "Red", "Loamy", "Black (Regur)"],
                     "textures": ["Loamy", "Sandy Loam", "Clay Loam"]},
    "sorghum":      {"seasons": ["Kharif", "Rabi"],
                     "soils": ["Black (Regur)", "Red", "Arid/Desert", "Loamy"],
                     "textures": ["Clay Loam", "Loamy", "Sandy Loam"]},
    "sugarcane":    {"seasons": ["Kharif", "Rabi"],
                     "soils": ["Alluvial", "Loamy", "Black (Regur)"],
                     "textures": ["Loamy", "Clay Loam", "Silty Loam"]},
    "cotton":       {"seasons": ["Kharif"],
                     "soils": ["Black (Regur)", "Red", "Alluvial"],
                     "textures": ["Clayey", "Clay Loam", "Loamy"]},
    "groundnut":    {"seasons": ["Kharif", "Rabi", "Zaid (Summer)"],
                     "soils": ["Red", "Arid/Desert", "Loamy", "Alluvial"],
                     "textures": ["Sandy Loam", "Loamy", "Sandy"]},
    "soybean":      {"seasons": ["Kharif"],
                     "soils": ["Black (Regur)", "Loamy", "Red"],
                     "textures": ["Clay Loam", "Loamy"]},
    "tur":          {"seasons": ["Kharif"],
                     "soils": ["Black (Regur)", "Red", "Loamy"],
                     "textures": ["Clay Loam", "Loamy", "Sandy Loam"]},
    "pigeonpeas":   {"seasons": ["Kharif"],
                     "soils": ["Black (Regur)", "Red", "Loamy"],
                     "textures": ["Clay Loam", "Loamy", "Sandy Loam"]},
    "chickpea":     {"seasons": ["Rabi"],
                     "soils": ["Black (Regur)", "Loamy", "Alluvial"],
                     "textures": ["Clay Loam", "Loamy", "Sandy Loam"]},
    "lentil":       {"seasons": ["Rabi"],
                     "soils": ["Alluvial", "Loamy", "Black (Regur)"],
                     "textures": ["Loamy", "Clay Loam", "Silty Loam"]},
    "blackgram":    {"seasons": ["Kharif", "Rabi"],
                     "soils": ["Black (Regur)", "Red", "Alluvial", "Loamy"],
                     "textures": ["Loamy", "Clay Loam", "Sandy Loam"]},
    "mungbean":     {"seasons": ["Kharif", "Zaid (Summer)"],
                     "soils": ["Red", "Alluvial", "Loamy", "Black (Regur)"],
                     "textures": ["Sandy Loam", "Loamy"]},
    "mothbeans":    {"seasons": ["Kharif"],
                     "soils": ["Arid/Desert", "Red", "Loamy"],
                     "textures": ["Sandy Loam", "Sandy", "Loamy"]},
    "kidneybeans":  {"seasons": ["Rabi", "Kharif"],
                     "soils": ["Mountain", "Loamy", "Alluvial"],
                     "textures": ["Loamy", "Silty Loam", "Sandy Loam"]},
    "onion":        {"seasons": ["Rabi", "Kharif"],
                     "soils": ["Alluvial", "Black (Regur)", "Red", "Loamy"],
                     "textures": ["Loamy", "Clay Loam", "Sandy Loam"]},
    "banana":       {"seasons": ["Kharif", "Rabi"],
                     "soils": ["Alluvial", "Loamy", "Red", "Laterite"],
                     "textures": ["Loamy", "Silty Loam", "Clay Loam"]},
    "mango":        {"seasons": ["Kharif"],
                     "soils": ["Alluvial", "Red", "Laterite", "Loamy"],
                     "textures": ["Loamy", "Sandy Loam"]},
    "coconut":      {"seasons": ["Kharif", "Rabi"],
                     "soils": ["Laterite", "Alluvial", "Red"],
                     "textures": ["Sandy Loam", "Loamy", "Sandy"]},
    "papaya":       {"seasons": ["Kharif", "Rabi"],
                     "soils": ["Alluvial", "Loamy", "Red"],
                     "textures": ["Loamy", "Sandy Loam"]},
    "orange":       {"seasons": ["Rabi"],
                     "soils": ["Red", "Loamy", "Black (Regur)"],
                     "textures": ["Loamy", "Sandy Loam", "Clay Loam"]},
    "grapes":       {"seasons": ["Rabi", "Zaid (Summer)"],
                     "soils": ["Black (Regur)", "Loamy", "Red"],
                     "textures": ["Loamy", "Sandy Loam", "Clay Loam"]},
    "pomegranate":  {"seasons": ["Kharif", "Rabi"],
                     "soils": ["Black (Regur)", "Arid/Desert", "Loamy", "Red"],
                     "textures": ["Loamy", "Sandy Loam", "Clay Loam"]},
    "jute":         {"seasons": ["Kharif"],
                     "soils": ["Alluvial", "Loamy", "Red"],
                     "textures": ["Loamy", "Silty Loam", "Clay Loam"]},
    "coffee":       {"seasons": ["Kharif"],
                     "soils": ["Laterite", "Red", "Forest"],
                     "textures": ["Loamy", "Sandy Loam", "Clay Loam"]},
    "watermelon":   {"seasons": ["Zaid (Summer)"],
                     "soils": ["Alluvial", "Arid/Desert", "Loamy", "Red"],
                     "textures": ["Sandy Loam", "Sandy", "Loamy"]},
    "muskmelon":    {"seasons": ["Zaid (Summer)"],
                     "soils": ["Alluvial", "Arid/Desert", "Loamy", "Red"],
                     "textures": ["Sandy Loam", "Sandy", "Loamy"]},
    "apple":        {"seasons": ["Kharif"],
                     "soils": ["Mountain", "Loamy", "Alluvial"],
                     "textures": ["Loamy", "Sandy Loam", "Silty Loam"]},
}


STATE_SOILS = {
    "Andhra Pradesh":   (["Alluvial", "Red", "Black (Regur)", "Laterite"],
                         ["Clay Loam", "Sandy Loam", "Loamy"]),
    "Assam":            (["Alluvial", "Laterite", "Red"],
                         ["Loamy", "Sandy Loam", "Silty Loam"]),
    "Bihar":            (["Alluvial", "Loamy"],
                         ["Loamy", "Sandy Loam", "Silty Loam", "Clay Loam"]),
    "Chhattisgarh":     (["Red", "Laterite", "Alluvial"],
                         ["Loamy", "Sandy Loam", "Clay Loam"]),
    "Gujarat":          (["Black (Regur)", "Alluvial", "Arid/Desert", "Red"],
                         ["Clayey", "Clay Loam", "Sandy Loam", "Sandy"]),
    "Haryana":          (["Alluvial", "Arid/Desert", "Loamy"],
                         ["Sandy Loam", "Loamy", "Clay Loam"]),
    "Himachal Pradesh": (["Mountain", "Loamy", "Alluvial"],
                         ["Loamy", "Sandy Loam", "Silty Loam"]),
    "Jharkhand":        (["Red", "Laterite", "Alluvial"],
                         ["Loamy", "Sandy Loam", "Clay Loam"]),
    "Karnataka":        (["Red", "Black (Regur)", "Laterite", "Alluvial"],
                         ["Clay Loam", "Sandy Loam", "Loamy"]),
    "Kerala":           (["Laterite", "Alluvial", "Red"],
                         ["Sandy Loam", "Loamy", "Clay Loam"]),
    "Madhya Pradesh":   (["Black (Regur)", "Red", "Alluvial", "Loamy"],
                         ["Clay Loam", "Loamy", "Sandy Loam"]),
    "Maharashtra":      (["Black (Regur)", "Red", "Laterite", "Alluvial"],
                         ["Clayey", "Clay Loam", "Loamy"]),
    "Odisha":           (["Red", "Laterite", "Alluvial"],
                         ["Loamy", "Sandy Loam", "Clay Loam"]),
    "Punjab":           (["Alluvial", "Loamy", "Arid/Desert"],
                         ["Sandy Loam", "Loamy", "Clay Loam"]),
    "Rajasthan":        (["Arid/Desert", "Alluvial", "Red"],
                         ["Sandy", "Sandy Loam", "Loamy"]),
    "Tamil Nadu":       (["Red", "Laterite", "Alluvial", "Black (Regur)"],
                         ["Clay Loam", "Sandy Loam", "Loamy"]),
    "Telangana":        (["Red", "Black (Regur)", "Laterite"],
                         ["Clay Loam", "Loamy", "Sandy Loam"]),
    "Uttar Pradesh":    (["Alluvial", "Loamy"],
                         ["Loamy", "Sandy Loam", "Silty Loam", "Clay Loam"]),
    "Uttarakhand":      (["Mountain", "Loamy", "Alluvial"],
                         ["Loamy", "Sandy Loam", "Silty Loam"]),
    "West Bengal":      (["Alluvial", "Laterite", "Red"],
                         ["Loamy", "Silty Loam", "Clay Loam"]),
}

ALL_SOIL_TYPES = ["Alluvial", "Red", "Laterite", "Loamy", "Black (Regur)",
                  "Arid/Desert", "Mountain", "Forest"]
ALL_TEXTURES = ["Sandy", "Sandy Loam", "Loamy", "Silty Loam", "Clay Loam", "Clayey"]


def build_crop_to_states() -> dict:
    """Invert STATE_CROPS into crop -> [states where it is grown]."""
    mapping: dict = {}
    for state, crops in expand.STATE_CROPS.items():
        for crop in crops:
            mapping.setdefault(crop, []).append(state)

    if "pigeonpeas" not in mapping:
        mapping["pigeonpeas"] = list(mapping.get("tur", []))
    return mapping


def profile_for(crop: str):
    """Seasons, soils and textures for one crop."""
    if crop in expand.NEW_CROPS:
        profile = expand.NEW_CROPS[crop]
    else:
        profile = BASE_PROFILES[crop]
    return profile["seasons"], profile["soils"], profile["textures"]


def spread(values: list, count: int, rng: random.Random) -> list:
    """A list of length `count` that cycles through `values` evenly, shuffled,
    so every value is used fairly often but the order is not predictable."""
    repeats = (count + len(values) - 1) // len(values)
    out = (values * repeats)[:count]
    rng.shuffle(out)
    return out


def main() -> int:
    if not RAW_XLSX.exists():
        print(f"ERROR: dataset not found: {RAW_XLSX}")
        return 1

    df = pd.read_excel(RAW_XLSX)
    print(f"Loaded {len(df)} rows, {df['Crop'].nunique()} crops")

    crop_to_states = build_crop_to_states()

    unknown_states = sorted(set(df["Crop"]) - set(crop_to_states))
    unknown_profiles = sorted(set(df["Crop"]) - set(expand.NEW_CROPS) - set(BASE_PROFILES))
    if unknown_states or unknown_profiles:
        print(f"ERROR: no state mapping for {unknown_states}")
        print(f"ERROR: no profile for {unknown_profiles}")
        return 1

    state_locations: dict = {}
    for state, group in df.drop_duplicates("Location").groupby("State"):
        state_locations[state] = list(zip(group["Location"], group["Elevation_m"]))

    rng = random.Random(RANDOM_SEED)
    out = df.copy()

    for crop, group in df.groupby("Crop", sort=False):
        states = crop_to_states[crop]
        seasons, soils, textures = profile_for(crop)
        index = group.index

        chosen_states = spread(states, len(index), rng)
        chosen_seasons = spread(seasons, len(index), rng)

        locations, elevations = [], []
        chosen_soils, chosen_textures = [], []
        for state in chosen_states:
            location, elevation = state_locations[state][rng.randrange(len(state_locations[state]))]
            locations.append(location)
            elevations.append(elevation)

            state_soils, state_textures = STATE_SOILS.get(
                state, (ALL_SOIL_TYPES, ALL_TEXTURES)
            )
            soil_pool = [s for s in soils if s in state_soils] or state_soils
            texture_pool = [t for t in textures if t in state_textures] or state_textures
            chosen_soils.append(soil_pool[rng.randrange(len(soil_pool))])
            chosen_textures.append(texture_pool[rng.randrange(len(texture_pool))])

        chosen_irrigation = [expand.irrigation_for(crop, rng) for _ in index]

        out.loc[index, "State"] = chosen_states
        out.loc[index, "Location"] = locations
        out.loc[index, "Season"] = chosen_seasons
        out.loc[index, "Soil_Type"] = chosen_soils
        out.loc[index, "Soil_Texture"] = chosen_textures
        out.loc[index, "Elevation_m"] = elevations
        out.loc[index, "Irrigation"] = chosen_irrigation

    out = out[COLUMNS]

    if not BACKUP_XLSX.exists():
        shutil.copy2(RAW_XLSX, BACKUP_XLSX)
        print(f"Safety copy kept at {BACKUP_XLSX.name}")

    out.to_excel(RAW_XLSX, index=False)

    print(f"\nSaved {len(out)} rows -> {RAW_XLSX.name}")
    print(f"  crops: {out['Crop'].nunique()}   states: {out['State'].nunique()}   "
          f"seasons: {sorted(out['Season'].unique())}")
    print("\nEvery crop now grows only in its real states. Sample:")
    for crop in ["rice", "wheat", "coconut", "mustard", "bajra", "coffee", "jute"]:
        rows = out[out["Crop"] == crop]
        print(f"  {crop:10} {rows['State'].nunique()} states, "
              f"{rows['Season'].nunique()} season(s), {rows['Soil_Type'].nunique()} soil(s)")

    print("\nNow rebuild the pipeline:")
    print("  python training/prepare_data.py")
    print("  python training/train_crop_model.py")
    print("  python training/export_offline_assets.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
