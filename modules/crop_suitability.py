"""
crop_suitability.py - the agronomic "does this crop really fit here?" check.

Why this module exists
----------------------
The crop model is a statistical learner. Give it an unusual combination of
values and it will still answer, because it always has to pick something. That
means it can name a crop that is agronomically impossible for the farm (for
example coconut in Punjab in the Rabi season). This module adds the missing
common sense.

It reads the SAME training table the model was trained on and, for every crop,
records the conditions that crop is really grown in:

    * the states it is grown in
    * the season(s) it is sown in
    * the soil type(s) and texture(s) it is grown on
    * the middle 90% band of rainfall, pH and temperature seen in training

The recommendation page then asks this module whether the farmer's inputs fit
each candidate crop, down-ranks the crops that do not fit, and prints the
reason. Nothing here is invented: every rule comes from the dataset.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "crop_recommendation.csv"

BAND_LOW, BAND_HIGH = 0.05, 0.95
TOLERANCE = 0.10

PENALTIES = {
    "state": 0.45,
    "season": 0.35,
    "soil_type": 0.20,
    "rainfall": 0.20,
    "ph": 0.20,
    "temperature": 0.15,
    "soil_texture": 0.10,
}

GOOD_FIT = 0.75
FAIR_FIT = 0.45

FIT_WEIGHT = {"good": 1.0, "fair": 0.65, "poor": 0.30, "unknown": 1.0}

_cache = {"rules": None}


def _band(series) -> tuple:
    """The (low, high) middle-90% band of one numeric column, widened a little."""
    low = float(series.quantile(BAND_LOW))
    high = float(series.quantile(BAND_HIGH))
    width = max(high - low, 1e-6)
    return low - width * TOLERANCE, high + width * TOLERANCE


def _build_rules() -> dict:
    """One rule dictionary per crop, learned from the training table."""
    if not DATA_FILE.exists():
        return {}

    data = pd.read_csv(DATA_FILE)
    rules = {}
    for crop, rows in data.groupby("Crop"):
        rules[str(crop)] = {
            "states": set(rows["State"].dropna().astype(str)),
            "seasons": set(rows["Season"].dropna().astype(str)),
            "soil_types": set(rows["Soil_Type"].dropna().astype(str)),
            "soil_textures": set(rows["Soil_Texture"].dropna().astype(str)),
            "rainfall": _band(rows["Rainfall_mm"]),
            "ph": _band(rows["pH"]),
            "temperature": _band(rows["Temperature_C"]),
        }
    return rules


def _rules() -> dict:
    if _cache["rules"] is None:
        _cache["rules"] = _build_rules()
    return _cache["rules"]


def evaluate(crop: str, inputs: dict) -> dict:
    """
    Compare one crop with the farm's conditions.

    Returns a small dictionary:
        fit    - "good", "fair", "poor" or "unknown"
        score  - 0.0 (no fit) .. 1.0 (perfect fit)
        reasons - short sentences for each mismatch, shown to the farmer
    """
    rule = _rules().get(str(crop))
    if not rule:
        return {"fit": "unknown", "score": 1.0, "reasons": []}

    score = 1.0
    reasons = []

    def check(condition: bool, key: str, reason: str):
        nonlocal score
        if not condition:
            score -= PENALTIES.get(key, 0.1)
            reasons.append(reason)

    state = str(inputs.get("State", ""))
    check(
        state in rule["states"], "state",
        f"not normally grown in {state}" if state else "state not given",
    )

    season = str(inputs.get("Season", ""))
    check(
        season in rule["seasons"], "season",
        f"usually a {'/'.join(sorted(rule['seasons']))} crop, not {season}"
        if season else "season not given",
    )

    soil = str(inputs.get("Soil_Type", ""))
    check(
        soil in rule["soil_types"], "soil_type",
        f"not a typical soil for it (prefers {', '.join(sorted(rule['soil_types']))})",
    )

    texture = str(inputs.get("Soil_Texture", ""))
    check(
        texture in rule["soil_textures"], "soil_texture",
        f"unusual soil texture for it (prefers {', '.join(sorted(rule['soil_textures']))})",
    )

    for key, column, unit in (
        ("rainfall", "Rainfall_mm", " mm"),
        ("ph", "pH", ""),
        ("temperature", "Temperature_C", " degrees"),
    ):
        value = inputs.get(column)
        if value is None or value == "":
            continue
        low, high = rule[key]
        if not (low <= float(value) <= high):
            reasons.append(
                f"{column.replace('_', ' ').replace('%', '')} of {value}{unit} is outside "
                f"its usual range ({low:.0f} to {high:.0f}{unit})"
            )
            score -= PENALTIES.get(key, 0.1)

    score = round(max(0.0, score), 3)
    if score >= GOOD_FIT:
        fit = "good"
    elif score >= FAIR_FIT:
        fit = "fair"
    else:
        fit = "poor"
    return {"fit": fit, "score": score, "reasons": reasons}


def export_rules() -> dict:
    """
    The whole rule table in a form the browser can read (sets become lists).
    Written to static/offline/meta.json by export_offline_assets.py so the
    offline page can apply exactly the same agronomic check as the server.
    """
    out = {}
    for crop, rule in _rules().items():
        out[crop] = {
            "states": sorted(rule["states"]),
            "seasons": sorted(rule["seasons"]),
            "soil_types": sorted(rule["soil_types"]),
            "soil_textures": sorted(rule["soil_textures"]),
            "rainfall": [round(rule["rainfall"][0], 2), round(rule["rainfall"][1], 2)],
            "ph": [round(rule["ph"][0], 2), round(rule["ph"][1], 2)],
            "temperature": [round(rule["temperature"][0], 2), round(rule["temperature"][1], 2)],
        }
    return out


def rank_crops(candidates: list, inputs: dict) -> list:
    """
    Re-rank the model's candidates so crops that fit the farm come first.

    `candidates` is a list of {"crop", "confidence"} (already calibrated). Each
    crop's model confidence is multiplied by its agronomic fit weight, so a
    crop that does not fit the state, season or soil drops below the crops that
    do. The model's own confidence is kept in the result as "model_confidence"
    so the page can still show the honest model number.

    A crop with a "poor" fit is deliberately NOT removed: if every candidate
    fits poorly the page must still be able to give an answer.
    """
    ranked = []
    for item in candidates:
        crop = str(item["crop"])
        judgement = evaluate(crop, inputs)
        ranked.append({
            "crop": crop,
            "confidence": item["confidence"],
            "model_confidence": item["confidence"],
            "fit": judgement["fit"],
            "fit_score": judgement["score"],
            "fit_reasons": judgement["reasons"],
            "fit_weight": FIT_WEIGHT.get(judgement["fit"], 1.0),
            "adjusted": item["confidence"] * FIT_WEIGHT.get(judgement["fit"], 1.0),
        })

    ranked.sort(key=lambda item: (item["adjusted"], item["confidence"]), reverse=True)
    return ranked
