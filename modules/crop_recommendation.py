"""
crop_recommendation.py - suggest a crop from soil, climate and location.

The heavy work (training) happens in training/train_crop_model.py. This file
only loads the saved pipeline and asks it for a prediction, so the website
always uses exactly the same preprocessing as the training script.
"""

import math
from pathlib import Path

import joblib
import pandas as pd

from modules import crop_suitability

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "crop_recommendation.csv"
MODEL_FILE = ROOT / "models" / "crop_model.joblib"
METRICS_FILE = ROOT / "models" / "crop_model_metrics.json"

NUMERIC_FEATURES = [
    "N", "P", "K", "Temperature_C", "Humidity_%", "pH", "Rainfall_mm", "Elevation_m",
]
CATEGORICAL_FEATURES = [
    "State", "Soil_Type", "Soil_Texture", "Season", "Irrigation",
]

CONTEXT_FEATURES = ["Previous_Crop", "Crop_Rotation_History"]

PRETTY_NAMES = {
    "N": "Nitrogen (N)",
    "P": "Phosphorus (P)",
    "K": "Potassium (K)",
    "Temperature_C": "Temperature",
    "Humidity_%": "Humidity",
    "pH": "Soil pH",
    "Rainfall_mm": "Rainfall",
    "Elevation_m": "Elevation",
}
UNITS = {
    "N": "kg/ha", "P": "kg/ha", "K": "kg/ha",
    "Temperature_C": " \u00b0C", "Humidity_%": "%", "pH": "",
    "Rainfall_mm": " mm", "Elevation_m": " m",
}

INPUT_LIMITS = {
    "N": (0, 1000), "P": (0, 300), "K": (0, 1000),
    "Temperature_C": (0, 50), "Humidity_%": (0, 100),
    "pH": (3.0, 10.0), "Rainfall_mm": (0, 1600), "Elevation_m": (0, 4000),
}

_cache = {"data": None, "model": None, "metrics": None}


def _load_data() -> pd.DataFrame | None:
    """The training table, used for the dropdown choices and the explanations."""
    if _cache["data"] is None:
        if not DATA_FILE.exists():
            return None
        _cache["data"] = pd.read_csv(DATA_FILE)
    return _cache["data"]


def _load_model():
    """Load the trained pipeline from disk (once)."""
    if _cache["model"] is None:
        if not MODEL_FILE.exists():
            return None
        _cache["model"] = joblib.load(MODEL_FILE)
    return _cache["model"]


def _load_metrics() -> dict:
    """The measured test scores produced by the training script."""
    if _cache["metrics"] is None:
        if not METRICS_FILE.exists():
            return {}
        import json

        with open(METRICS_FILE, encoding="utf-8") as handle:
            _cache["metrics"] = json.load(handle)
    return _cache["metrics"]


def _apply_temperature(probabilities, temperature: float) -> list:
    """
    Reshape the model's probabilities so the confidence number is honest.

    The training script measured one "temperature" for the whole model and
    saved it. Dividing the log-probabilities by that temperature and
    re-normalising makes the shown % match how often the model is actually
    right, without changing WHICH crop wins. If the temperature is missing we
    leave the numbers exactly as the model produced them.
    """
    if not temperature or temperature <= 0:
        return [float(p) for p in probabilities]
    scaled = [math.log(max(float(p), 1e-12)) / temperature for p in probabilities]
    biggest = max(scaled)
    exp = [math.exp(value - biggest) for value in scaled]
    total = sum(exp)
    return [value / total for value in exp]



METHOD_NOTE = (
    "Each input was swapped, one at a time, for its typical value in the "
    "training data. The bar shows how many percentage points that input added "
    "to (green) or took away from (red) this crop's confidence."
)


def _label(column: str) -> str:
    """A friendly name for a feature, used in the explanation sentences."""
    return PRETTY_NAMES.get(column, column.replace("_", " "))


def _format_value(column: str, value) -> str:
    """A feature value with its unit, e.g. '120 kg/ha' or 'Kharif'."""
    if column in NUMERIC_FEATURES:
        return f"{float(value):g}{UNITS.get(column, '')}"
    return str(value)


def _reference_values() -> dict:
    """The dataset-typical value of every feature (median / most common)."""
    data = _load_data()
    if data is None:
        return {}
    reference = {}
    for column in NUMERIC_FEATURES:
        reference[column] = float(data[column].median())
    for column in CATEGORICAL_FEATURES:
        reference[column] = data[column].mode().iloc[0]
    return reference


def _summary(items: list, crop: str) -> str:
    """One plain sentence naming the inputs that drove the recommendation."""
    pushing = [item["label"] for item in items if item["supports"]]
    against = [item["label"] for item in items if not item["supports"]]
    parts = []
    if pushing:
        parts.append(f"{' and '.join(pushing[:2])} nudged the answer towards {crop}")
    if against:
        parts.append(f"{' and '.join(against[:2])} pulled against it")
    if not parts:
        return ""
    return "; ".join(parts) + "."


def _explain(model, row: pd.DataFrame, crop: str, top_n: int = 4) -> dict:
    """
    Explain one prediction: which inputs moved it, in which direction, and by
    how much (a single-feature swap test).

    A swap test is used instead of a black-box method so every number shown
    can be reproduced by hand - each factor is just the crop's confidence with
    that one input set to its typical value.
    """
    classes = list(model.classes_)
    reference = _reference_values()
    blank = {"items": [], "summary": "", "method": METHOD_NOTE}
    if crop not in classes or not reference:
        return blank

    index = classes.index(crop)
    base = float(model.predict_proba(row)[0][index])

    effects = []
    for column in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
        changed = row.copy()
        changed.at[0, column] = reference[column]
        probability = float(model.predict_proba(changed)[0][index])
        effects.append((column, base - probability))

    effects = [(column, effect) for column, effect in effects if abs(effect) >= 0.005]
    effects.sort(key=lambda item: abs(item[1]), reverse=True)
    effects = effects[:top_n]
    if not effects:
        return blank

    biggest = max(abs(effect) for _, effect in effects)
    items = []
    for column, effect in effects:
        items.append({
            "feature": column,
            "label": _label(column),
            "value": _format_value(column, row.iloc[0][column]),
            "reference": _format_value(column, reference[column]),
            "supports": effect > 0,
            "impact_abs": round(abs(effect) * 100, 1),
            "bar_pct": round(abs(effect) / biggest * 100, 1) if biggest else 0.0,
        })
    return {"items": items, "summary": _summary(items, crop), "method": METHOD_NOTE}


def is_ready() -> bool:
    """True only when both the dataset and the trained model are present."""
    return DATA_FILE.exists() and MODEL_FILE.exists()


def get_options() -> dict:
    """
    Build every dropdown on the Crop Recommendation page from the dataset,
    so the form can never offer a value the model has never seen.
    """
    data = _load_data()
    if data is None:
        return {
            "ready": False,
            "states": [], "soil_types": [], "soil_textures": [], "seasons": [],
            "irrigation_options": [], "previous_crops": [], "crop_rotations": [],
            "crops": [], "ranges": {}, "metrics": {},
        }

    def sorted_unique(column: str) -> list:
        if column not in data.columns:
            return []
        return sorted(value for value in data[column].dropna().unique())

    ranges = {}
    for column in NUMERIC_FEATURES:
        low, high = INPUT_LIMITS[column]
        ranges[column] = {
            "min": low,
            "max": high,
            "median": round(float(data[column].median()), 1),
        }

    return {
        "ready": True,
        "states": sorted_unique("State"),
        "soil_types": sorted_unique("Soil_Type"),
        "soil_textures": sorted_unique("Soil_Texture"),
        "seasons": sorted_unique("Season"),
        "irrigation_options": sorted_unique("Irrigation"),
        "previous_crops": sorted_unique("Previous_Crop"),
        "crop_rotations": sorted_unique("Crop_Rotation_History"),
        "crops": sorted_unique("Crop"),
        "ranges": ranges,
        "metrics": _load_metrics(),
    }


def rainfall_for_state(state: str) -> dict | None:
    """
    The typical seasonal rainfall for one state, taken from the training CSV.

    Why we do not use the weather API for this: the API can only report how
    much rain fell in the LAST HOUR, while the model was trained on seasonal
    rainfall that averages about 113 mm. Those are different quantities, so
    copying one into the other would be inventing data. Instead we use the
    state's own average from the dataset we trained on.
    """
    data = _load_data()
    if data is None or not state or "State" not in data.columns:
        return None

    rows = data[data["State"] == state]
    if rows.empty:
        return None

    return {
        "state": state,
        "mean_mm": round(float(rows["Rainfall_mm"].mean()), 1),
        "min_mm": round(float(rows["Rainfall_mm"].min()), 1),
        "max_mm": round(float(rows["Rainfall_mm"].max()), 1),
        "rows": int(len(rows)),
    }


def _validate(form: dict) -> tuple:
    """
    Check the submitted form and return (clean_values, errors).
    Every message says what is wrong AND what the allowed range is.
    """
    errors = []
    values = {}

    for column in NUMERIC_FEATURES:
        raw = str(form.get(column, "")).strip()
        if raw == "":
            errors.append(f"{PRETTY_NAMES[column]} is required.")
            continue
        try:
            number = float(raw)
        except ValueError:
            errors.append(f"{PRETTY_NAMES[column]} must be a number (got '{raw}').")
            continue
        low, high = INPUT_LIMITS[column]
        if not (low <= number <= high):
            errors.append(
                f"{PRETTY_NAMES[column]} must be between {low} and {high}{UNITS[column]}."
            )
            continue
        values[column] = number

    for column in CATEGORICAL_FEATURES:
        raw = str(form.get(column, "")).strip()
        if raw == "":
            errors.append(f"{column.replace('_', ' ')} is required.")
        values[column] = raw

    return values, errors


def _build_warning(best: dict) -> str | None:
    """
    A plain-language warning when the answer is weak, or None when it is solid.

    Two different things can make an answer weak: the model being unsure, or
    the crop not matching the farm's agronomic conditions. We mention both.
    """
    notes = []

    if best["confidence"] < 0.40:
        notes.append(
            "The model is not very confident about this suggestion. Treat it as a weak "
            "hint only and double-check the soil and weather values you entered."
        )

    if best["fit"] == "poor":
        notes.append(
            "This crop also does not match your agronomic conditions well: "
            + "; ".join(best["fit_reasons"]) + "."
        )
    elif best["fit"] == "fair":
        notes.append(
            "This crop only partly matches your conditions: "
            + "; ".join(best["fit_reasons"]) + "."
        )

    return " ".join(notes) if notes else None


def recommend(form: dict) -> dict:
    """
    Validate the form, run the model and return everything the page needs.

    The returned dictionary always has an "ok" flag. When ok is False the
    "error" text explains what the farmer has to fix - we never show a
    made-up crop.
    """
    if not is_ready():
        return {
            "ok": False,
            "error": "The crop recommendation model is not available yet. "
            "Run 'python training/prepare_data.py' and "
            "'python training/train_crop_model.py', then restart the app.",
        }

    values, errors = _validate(form)
    if errors:
        return {"ok": False, "error": " ".join(errors), "field_errors": errors}

    model = _load_model()
    if model is None:
        return {"ok": False, "error": "The saved model file could not be loaded."}

    metrics = _load_metrics()
    temperature = float(metrics.get("calibration_temperature") or 1.0)

    row = pd.DataFrame([{column: values[column] for column in NUMERIC_FEATURES + CATEGORICAL_FEATURES}])

    try:
        raw_probabilities = model.predict_proba(row)[0]
    except Exception as error:
        return {"ok": False, "error": f"Prediction failed: {error}"}

    probabilities = _apply_temperature(raw_probabilities, temperature)

    classes = list(model.classes_)
    candidates = [
        {"crop": crop, "confidence": float(score)}
        for crop, score in zip(classes, probabilities)
    ]

    ranked = crop_suitability.rank_crops(candidates, values)

    best = ranked[0]
    alternatives = ranked[1:4]

    return {
        "ok": True,
        "error": None,
        "warning": _build_warning(best),
        "inputs": values,
        "recommended": {
            "crop": best["crop"],
            "confidence": best["confidence"],
            "fit": best["fit"],
        },
        "suitability": {
            "fit": best["fit"],
            "score": best["fit_score"],
            "reasons": best["fit_reasons"],
        },
        "alternatives": [
            {
                "crop": item["crop"],
                "confidence": item["confidence"],
                "fit": item["fit"],
                "fit_reasons": item["fit_reasons"],
            }
            for item in alternatives
        ],
        "explanations": _explain(model, row, best["crop"]),
        "model": {
            "name": metrics.get("selected_model", "unknown"),
            "test_accuracy": metrics.get("test_accuracy"),
            "test_macro_f1": metrics.get("test_macro_f1"),
            "rows_trained_on": metrics.get("dataset_rows"),
            "trained_at_utc": metrics.get("trained_at_utc"),
            "classes": len(classes),
            "calibration_temperature": round(temperature, 4),
        },
    }
