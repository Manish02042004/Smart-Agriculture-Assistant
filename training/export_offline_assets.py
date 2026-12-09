"""
export_offline_assets.py - build the files the website needs to work with no
server at all (i.e. straight from the browser cache).

Run it with:   python training/export_offline_assets.py

Why this exists
---------------
Normally the crop and disease models run in Python on the server. To let the
whole website keep working offline on any device, the browser has to do the
same work in JavaScript. This script turns the trained models into plain files
that JavaScript can read:

    static/offline/crop_model.json   the crop model, as decision trees
    static/offline/meta.json         the class list, form ranges and small facts

The crop model is exported as trees rather than ONNX because the library that
writes ONNX (skl2onnx) cannot convert this particular model type. Writing the
trees out ourselves gives EXACTLY the same answer - the check at the end of
this script proves it.
"""

import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_FILE = ROOT / "models" / "crop_model.joblib"
METRICS_FILE = ROOT / "models" / "crop_model_metrics.json"
DATA_FILE = ROOT / "data" / "crop_recommendation.csv"
OUT_DIR = ROOT / "static" / "offline"

DISEASE_MODEL_FILE = ROOT / "models" / "disease_mobilenetv2.pt"
DISEASE_ONNX_FILE = OUT_DIR / "disease_mobilenetv2.onnx"
DISEASE_META_FILE = OUT_DIR / "disease_meta.json"

MARKET_FILE = ROOT / "data" / "mandi_prices.csv"
SYNC_LOG_FILE = ROOT / "data" / "price_sync_log.csv"
MARKET_JSON = OUT_DIR / "mandi_prices.json"

WEATHER_CACHE_FILE = ROOT / "data" / "weather_cache.json"
WEATHER_JSON = OUT_DIR / "weather_cache.json"

ECONOMICS_JSON = OUT_DIR / "economics.json"

NUMERIC_FEATURES = [
    "N", "P", "K", "Temperature_C", "Humidity_%", "pH", "Rainfall_mm", "Elevation_m",
]
CATEGORICAL_FEATURES = [
    "State", "Soil_Type", "Soil_Texture", "Season", "Irrigation",
]

INPUT_LIMITS = {
    "N": (0, 1000), "P": (0, 300), "K": (0, 1000),
    "Temperature_C": (0, 50), "Humidity_%": (0, 100),
    "pH": (3.0, 10.0), "Rainfall_mm": (0, 1600), "Elevation_m": (0, 4000),
}


def export_tree(tree_predictor) -> dict:
    """One HistGradientBoosting tree -> short arrays JavaScript can walk."""
    nodes = tree_predictor.nodes
    return {
        "f": nodes["feature_idx"].astype(int).tolist(),
        "t": [round(float(v), 6) for v in nodes["num_threshold"]],
        "l": nodes["left"].astype(int).tolist(),
        "r": nodes["right"].astype(int).tolist(),
        "v": [round(float(v), 6) for v in nodes["value"]],
        "leaf": nodes["is_leaf"].astype(int).tolist(),
        "ml": nodes["missing_go_to_left"].astype(int).tolist(),
    }


def preprocess_like_js(row: dict, scaler, onehot) -> np.ndarray:
    """
    Reproduce, in plain Python, exactly what the JavaScript will do:
    scale the numbers, one-hot the categories, join them in column order.
    Used only to prove the browser version matches sklearn.
    """
    values = []
    for i, name in enumerate(NUMERIC_FEATURES):
        values.append((float(row[name]) - float(scaler.mean_[i])) / float(scaler.scale_[i]))
    for i, name in enumerate(CATEGORICAL_FEATURES):
        categories = list(onehot.categories_[i])
        hot = [0.0] * len(categories)
        if row[name] in categories:
            hot[categories.index(row[name])] = 1.0
        values.extend(hot)
    return np.array(values, dtype=float)


def predict_like_js(vector: np.ndarray, trees, baseline) -> np.ndarray:
    """Walk every tree the same way JavaScript will, then softmax."""
    raw = np.array(baseline, dtype=float)
    for iteration in trees:
        for k, tree in enumerate(iteration):
            node = 0
            while not tree["leaf"][node]:
                x = vector[tree["f"][node]]
                if np.isnan(x):
                    node = tree["l"][node] if tree["ml"][node] else tree["r"][node]
                elif x <= tree["t"][node]:
                    node = tree["l"][node]
                else:
                    node = tree["r"][node]
            raw[k] += tree["v"][node]
    e = np.exp(raw - raw.max())
    return e / e.sum()


def predict_linear_like_js(vector: np.ndarray, coef, intercept) -> np.ndarray:
    """
    A linear model (logistic regression) needs no tree walking: the score for
    each crop is just weights . inputs + intercept, followed by softmax. This
    mirrors exactly what the browser will do.
    """
    weights = np.array(coef, dtype=float)
    raw = weights @ vector + np.array(intercept, dtype=float)
    e = np.exp(raw - raw.max())
    return e / e.sum()


def export_disease() -> bool:
    """
    Export the plant-disease model (MobileNetV2, PyTorch) to ONNX so the
    browser can run it with ONNX Runtime Web. ONNX is used here (rather than
    the tree trick used for the crop model) because it is the only practical
    way to run a convolutional network in JavaScript. The check at the end
    proves the ONNX file gives the same numbers as PyTorch.
    """
    if not DISEASE_MODEL_FILE.exists():
        print(f"\nSkipping disease model ({DISEASE_MODEL_FILE.name} not found).")
        return True

    import torch
    import onnxruntime as ort
    from torch import nn
    from torchvision import models

    sys.path.insert(0, str(ROOT))
    from modules import disease_detection as dd

    checkpoint = torch.load(DISEASE_MODEL_FILE, map_location="cpu", weights_only=False)
    classes = checkpoint["classes"]

    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    print(f"\nExporting disease model ({len(classes)} classes) to ONNX ...")
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model, dummy, str(DISEASE_ONNX_FILE),
        input_names=["input"], output_names=["logits"], opset_version=17,
        dynamic_axes={"input": {0: "batch"}}, dynamo=False,
    )
    size_mb = round(DISEASE_ONNX_FILE.stat().st_size / 1e6, 2)
    print(f"Wrote {DISEASE_ONNX_FILE}  ({size_mb} MB)")

    meta = {
        "labels": classes,
        "image_size": [224, 224],
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "confidence_threshold": dd.CONFIDENCE_THRESHOLD,
        "tta_views": [list(view) for view in dd.TTA_VIEWS],
        "margin_threshold": dd.MARGIN_THRESHOLD,
        "agreement_threshold": dd.AGREEMENT_THRESHOLD,
        "info": dd.DISEASE_INFO,
    }
    with open(DISEASE_META_FILE, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
    print(f"Wrote {DISEASE_META_FILE}")

    session = ort.InferenceSession(str(DISEASE_ONNX_FILE), providers=["CPUExecutionProvider"])
    onnx_out = session.run(None, {"input": dummy.numpy()})[0]
    with torch.no_grad():
        torch_out = model(dummy).numpy()
    diff = float(np.abs(onnx_out - torch_out).max())
    print(f"  ONNX vs PyTorch max diff: {diff:.6f}  -> {'OK' if diff < 1e-3 else 'MISMATCH'}")
    return diff < 1e-3


def export_market() -> bool:
    """
    Copy the cleaned mandi price file out for the browser.

    Rows are written as short arrays (not objects) to keep the file small,
    with a "cols" list naming the positions. The page can then search and
    filter the prices with no server at all.
    """
    if not MARKET_FILE.exists():
        print(f"\nSkipping market prices ({MARKET_FILE.name} not found).")
        return True

    data = pd.read_csv(MARKET_FILE)

    rows = []
    for _, row in data.iterrows():
        rows.append([
            str(row["State"]), str(row["District"]), str(row["Market"]),
            str(row["Commodity"]), str(row["Variety"]), str(row["Grade"]),
            str(row["Arrival_Date_ISO"]),
            round(float(row["Min_Price"]), 2),
            round(float(row["Max_Price"]), 2),
            round(float(row["Modal_Price"]), 2),
        ])

    last_sync = None
    if SYNC_LOG_FILE.exists():
        with open(SYNC_LOG_FILE, newline="", encoding="utf-8") as handle:
            lines = list(csv.DictReader(handle))
        if lines:
            last_sync = lines[-1]

    payload = {
        "unit": "Rs./Quintal",
        "source": "AGMARKNET / data.gov.in (APMC daily arrivals)",
        "last_sync": last_sync,
        "states": sorted(data["State"].dropna().unique().tolist()),
        "commodities": sorted(data["Commodity"].dropna().unique().tolist()),
        "cols": ["state", "district", "market", "commodity", "variety",
                 "grade", "date", "min", "max", "modal"],
        "rows": rows,
    }
    with open(MARKET_JSON, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, separators=(",", ":"))
    size_mb = round(MARKET_JSON.stat().st_size / 1e6, 2)
    print(f"Wrote {MARKET_JSON}  ({len(rows)} rows, {size_mb} MB)")
    return True


def export_weather() -> bool:
    """
    Copy the app's own saved weather readings out for the browser.

    Live weather always needs the internet, so offline the page shows the last
    readings this app saved (data/weather_cache.json), clearly labelled as
    cached. If there is no cache yet we still write an empty file so the page
    has something valid to load.
    """
    cache = {}
    if WEATHER_CACHE_FILE.exists():
        try:
            with open(WEATHER_CACHE_FILE, encoding="utf-8") as handle:
                cache = json.load(handle)
        except (json.JSONDecodeError, OSError):
            cache = {}
    with open(WEATHER_JSON, "w", encoding="utf-8") as handle:
        json.dump(cache, handle, indent=2)
    print(f"Wrote {WEATHER_JSON}  ({len(cache)} saved reading(s))")
    return True


def export_economics() -> bool:
    """
    Write the profitability constants and the government reference costs for
    the browser. The numbers come straight from modules/profitability.py, so
    the offline page can never disagree with the server.
    """
    sys.path.insert(0, str(ROOT))
    from modules import profitability as pf

    reference = {}
    for crop in pf.SUPPORTED_CROPS:
        found = pf.reference_costs(crop)
        if found:
            reference[crop] = found

    payload = {
        "supported_crops": pf.SUPPORTED_CROPS,
        "crops_with_government_data": pf.CROPS_WITH_GOVERNMENT_DATA,
        "cost_fields": [{"key": key, "label": label} for key, label in pf.COST_FIELDS],
        "hectare_to_acre": pf.HECTARE_TO_ACRE,
        "reference": reference,
    }
    with open(ECONOMICS_JSON, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Wrote {ECONOMICS_JSON}")
    return True


def main() -> int:
    if not MODEL_FILE.exists():
        print(f"ERROR: {MODEL_FILE} not found. Train the crop model first.")
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pipe = joblib.load(MODEL_FILE)
    prep = pipe.named_steps["prep"]
    scaler = prep.named_transformers_["num"].named_steps["scale"]
    onehot = prep.named_transformers_["cat"].named_steps["onehot"]
    fitted = pipe.named_steps["model"]

    model = {
        "task": "crop_recommendation",
        "classes": [str(c) for c in pipe.classes_],
        "numeric": NUMERIC_FEATURES,
        "categorical": CATEGORICAL_FEATURES,
        "mean": [float(m) for m in scaler.mean_],
        "scale": [float(s) for s in scaler.scale_],
        "onehot": [list(map(str, cats)) for cats in onehot.categories_],
    }

    if hasattr(fitted, "_predictors"):
        print(f"Exporting {fitted.n_iter_} iterations x {fitted.n_trees_per_iteration_} classes "
              f"= {fitted.n_iter_ * fitted.n_trees_per_iteration_} trees")
        trees = [
            [export_tree(t) for t in per_class]
            for per_class in fitted._predictors
        ]
        model["kind"] = "trees"
        model["baseline"] = [float(v) for v in fitted._baseline_prediction.ravel()]
        model["trees"] = trees
    elif hasattr(fitted, "coef_"):
        print(f"Exporting linear model ({fitted.coef_.shape[0]} classes x "
              f"{fitted.coef_.shape[1]} weights)")
        model["kind"] = "linear"
        model["coef"] = [[round(float(v), 8) for v in row] for row in fitted.coef_]
        model["intercept"] = [round(float(v), 8) for v in fitted.intercept_]
    else:
        print(f"ERROR: cannot export this model type for offline use: "
              f"{type(fitted).__name__}")
        return 1

    temperature = 1.0
    if METRICS_FILE.exists():
        with open(METRICS_FILE, encoding="utf-8") as handle:
            temperature = float(json.load(handle).get("calibration_temperature") or 1.0)
    model["temperature"] = temperature
    print(f"Calibration temperature for offline use: {temperature}")

    model_path = OUT_DIR / "crop_model.json"
    with open(model_path, "w", encoding="utf-8") as handle:
        json.dump(model, handle, separators=(",", ":"))
    size_mb = round(model_path.stat().st_size / 1e6, 2)
    print(f"Wrote {model_path}  ({size_mb} MB)")

    facts = {
        "n": {c: {"min": INPUT_LIMITS[c][0], "max": INPUT_LIMITS[c][1]} for c in NUMERIC_FEATURES},
        "options": {},
        "classes": [str(c) for c in pipe.classes_],
    }
    if DATA_FILE.exists():
        data = pd.read_csv(DATA_FILE)
        facts["options"] = {
            "State": sorted(data["State"].dropna().unique().tolist()),
            "Soil_Type": sorted(data["Soil_Type"].dropna().unique().tolist()),
            "Soil_Texture": sorted(data["Soil_Texture"].dropna().unique().tolist()),
            "Season": sorted(data["Season"].dropna().unique().tolist()),
            "Irrigation": sorted(data["Irrigation"].dropna().unique().tolist()),
        }
        facts["rainfall_by_state"] = {
            state: round(float(rows["Rainfall_mm"].mean()), 1)
            for state, rows in data.groupby("State")
        }
        facts["reference"] = {
            **{c: round(float(data[c].median()), 4) for c in NUMERIC_FEATURES},
            **{c: str(data[c].mode().iloc[0]) for c in CATEGORICAL_FEATURES},
        }

    sys.path.insert(0, str(ROOT))
    from modules import crop_suitability as cs

    facts["suitability"] = {
        "rules": cs.export_rules(),
        "penalties": cs.PENALTIES,
        "good_fit": cs.GOOD_FIT,
        "fair_fit": cs.FAIR_FIT,
        "fit_weight": cs.FIT_WEIGHT,
    }

    meta_path = OUT_DIR / "meta.json"
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(facts, handle, indent=2)
    print(f"Wrote {meta_path}")

    print("\nChecking the browser version against the Python model:")
    data = pd.read_csv(DATA_FILE)
    ok = True
    for i in range(3):
        row = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES].iloc[i].to_dict()
        vector = preprocess_like_js(row, scaler, onehot)
        if model["kind"] == "trees":
            mine = predict_like_js(vector, model["trees"], model["baseline"])
        else:
            mine = predict_linear_like_js(vector, model["coef"], model["intercept"])
        sklearn_proba = pipe.predict_proba(pd.DataFrame([row]))[0]
        diff = float(np.abs(mine - sklearn_proba).max())
        match = int(mine.argmax()) == int(sklearn_proba.argmax())
        ok = ok and diff < 1e-6 and match
        print(f"  row {i}: max diff {diff:.8f}   same crop: {match}")

    print("\nOK - the browser model matches." if ok else "\nMISMATCH - do not ship this.")

    disease_ok = export_disease()
    market_ok = export_market()
    weather_ok = export_weather()
    economics_ok = export_economics()

    return 0 if (ok and disease_ok and market_ok and weather_ok and economics_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
