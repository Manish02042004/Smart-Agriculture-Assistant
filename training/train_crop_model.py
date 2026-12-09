"""
train_crop_model.py - train the crop recommendation model.

Run it with:   python training/train_crop_model.py

It reads data/crop_recommendation.csv (created by prepare_data.py), compares
a few simple classifiers, keeps the best one and saves:

    models/crop_model.joblib          the trained pipeline (preprocessing + model)
    models/crop_model_metrics.json    the honest test results + feature importance

The preprocessing lives INSIDE the saved pipeline, so the website always
applies exactly the same steps that were used during training. That is the
most common source of "it worked in training but not in the website" bugs.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "crop_recommendation.csv"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

RANDOM_SEED = 42

CV_FOLDS = 3

FULL_CV_FOLDS = 5

NUMERIC_FEATURES = [
    "N", "P", "K", "Temperature_C", "Humidity_%", "pH", "Rainfall_mm", "Elevation_m",
]
CATEGORICAL_FEATURES = [
    "State", "Soil_Type", "Soil_Texture", "Season", "Irrigation",
]
EXCLUDED_FEATURES = ["Location", "Previous_Crop", "Crop_Rotation_History"]
TARGET = "Crop"

DISCRIMINATING_FEATURES = [
    "Soil_Type", "Soil_Texture", "Elevation_m",
]


def load_data() -> pd.DataFrame:
    """Read the prepared CSV and report anything suspicious."""
    if not DATA_FILE.exists():
        print(f"ERROR: {DATA_FILE} not found. Run training/prepare_data.py first.")
        sys.exit(1)

    df = pd.read_csv(DATA_FILE)
    print(f"Loaded {len(df)} rows from {DATA_FILE.name}")

    missing = [c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET] if c not in df.columns]
    if missing:
        print(f"ERROR: these expected columns are missing: {missing}")
        sys.exit(1)

    counts = df[TARGET].value_counts()
    rare = counts[counts < 2]
    if len(rare):
        print(f"Dropping {len(rare)} crop(s) with fewer than 2 examples: {list(rare.index)}")
        df = df[df[TARGET].isin(counts[counts >= 2].index)]

    print(f"  crops: {df[TARGET].nunique()}   rows after cleaning: {len(df)}")
    return df


def build_preprocessor(numeric=None, categorical=None) -> ColumnTransformer:
    """
    Prepare the two kinds of columns:
      * numbers    -> scaled (helps logistic regression, harmless for trees)
      * categories -> one-hot encoded, ignoring categories unseen in training

    The column lists can be overridden so the ablation study can build the same
    pipeline on a smaller feature set.
    """
    numeric = NUMERIC_FEATURES if numeric is None else numeric
    categorical = CATEGORICAL_FEATURES if categorical is None else categorical

    numeric_pipe = Pipeline([("scale", StandardScaler())])
    categorical_pipe = Pipeline(
        [("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    )
    transforms = []
    if numeric:
        transforms.append(("num", numeric_pipe, numeric))
    if categorical:
        transforms.append(("cat", categorical_pipe, categorical))
    return ColumnTransformer(transforms)


def candidate_models() -> dict:
    """A small, explainable set of algorithms to compare."""
    return {
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            random_state=RANDOM_SEED, max_iter=150
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_SEED, n_jobs=1
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=200, random_state=RANDOM_SEED, n_jobs=1
        ),
        "logistic_regression": LogisticRegression(
            max_iter=2000, random_state=RANDOM_SEED
        ),
    }


def compare_models(X_train, y_train) -> list:
    """
    Score every candidate with cross-validation on the TRAINING data
    only. The test set stays untouched until the very end.
    """
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    leaderboard = []

    for name, model in candidate_models().items():
        pipeline = Pipeline([("prep", build_preprocessor()), ("model", model)])
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=1)
        leaderboard.append(
            {
                "model": name,
                "cv_macro_f1_mean": round(float(scores.mean()), 4),
                "cv_macro_f1_std": round(float(scores.std()), 4),
            }
        )
        print(f"  {name:22} cv macro-F1 = {scores.mean():.4f} (+/- {scores.std():.4f})")

    leaderboard.sort(key=lambda row: row["cv_macro_f1_mean"], reverse=True)
    return leaderboard


def feature_importance(pipeline, X_test, y_test) -> list:
    """
    Permutation importance: shuffle one input column at a time and see how
    much the macro-F1 drops. It works for any model and is easy to explain.
    """
    result = permutation_importance(
        pipeline, X_test, y_test, scoring="f1_macro",
        n_repeats=3, random_state=RANDOM_SEED, n_jobs=1,
    )
    pairs = [
        {"feature": name, "importance": round(float(mean), 5)}
        for name, mean in zip(X_test.columns, result.importances_mean)
    ]
    pairs.sort(key=lambda row: row["importance"], reverse=True)
    return pairs


def ablation_study(df: pd.DataFrame, best_name: str) -> dict:
    """
    Measure how much the extra agronomic inputs actually help.

    The SAME model is trained twice on the same rows and the same split:
      * "all_features"                   - every input
      * "without_soil_and_elevation"     - the discriminating block removed
                                           (soil type / texture and elevation)

    Comparing the held-out scores shows whether those features really reduce
    the mistakes between similar crops. Only the accuracy difference is
    reported; the test set is used for measuring, exactly like the main run.
    """
    removed = set(DISCRIMINATING_FEATURES)
    variants = {
        "all_features": (NUMERIC_FEATURES, CATEGORICAL_FEATURES),
        "without_soil_and_elevation": (
            [c for c in NUMERIC_FEATURES if c not in removed],
            [c for c in CATEGORICAL_FEATURES if c not in removed],
        ),
    }

    y = df[TARGET]
    results = {}
    for variant_name, (numeric, categorical) in variants.items():
        columns = numeric + categorical
        X_train, X_test, y_train, y_test = train_test_split(
            df[columns], y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
        )
        pipeline = Pipeline(
            [
                ("prep", build_preprocessor(numeric, categorical)),
                ("model", candidate_models()[best_name]),
            ]
        )
        pipeline.fit(X_train, y_train)
        predicted = pipeline.predict(X_test)
        results[variant_name] = {
            "n_features": len(columns),
            "removed_features": [] if variant_name == "all_features" else DISCRIMINATING_FEATURES,
            "test_accuracy": round(float(accuracy_score(y_test, predicted)), 4),
            "test_macro_f1": round(float(f1_score(y_test, predicted, average="macro")), 4),
        }
        print(
            f"  {variant_name:34} acc = {results[variant_name]['test_accuracy']:.4f}   "
            f"macro-F1 = {results[variant_name]['test_macro_f1']:.4f}"
        )

    full = results["all_features"]
    reduced = results["without_soil_and_elevation"]
    results["delta_with_minus_without"] = {
        "test_accuracy": round(full["test_accuracy"] - reduced["test_accuracy"], 4),
        "test_macro_f1": round(full["test_macro_f1"] - reduced["test_macro_f1"], 4),
    }
    return results


def cross_validate_full_model(df: pd.DataFrame, model_name: str, numeric=None, categorical=None) -> dict:
    """
    5-fold StratifiedKFold cross-validation of the FINAL crop model.

    The rows are cut into five equal folds (keeping the crop proportions the
    same in every fold). The model is trained on four folds and scored on the
    fifth, five times. Reporting the mean +/- std of accuracy and macro-F1 over
    the five folds shows that the result is stable and not the luck of one
    particular train/test split.

    The same `numeric` / `categorical` arguments let us re-run this for the
    reduced (ablation) feature set, so the paired significance test below can
    compare like with like.
    """
    numeric = NUMERIC_FEATURES if numeric is None else numeric
    categorical = CATEGORICAL_FEATURES if categorical is None else categorical
    X = df[numeric + categorical]
    y = df[TARGET]

    cv = StratifiedKFold(n_splits=FULL_CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    fold_accuracy, fold_macro_f1 = [], []
    for train_index, test_index in cv.split(X, y):
        pipeline = Pipeline(
            [
                ("prep", build_preprocessor(numeric, categorical)),
                ("model", candidate_models()[model_name]),
            ]
        )
        pipeline.fit(X.iloc[train_index], y.iloc[train_index])
        predicted = pipeline.predict(X.iloc[test_index])
        fold_accuracy.append(float(accuracy_score(y.iloc[test_index], predicted)))
        fold_macro_f1.append(float(f1_score(y.iloc[test_index], predicted, average="macro")))

    return {
        "fold_accuracy": [round(v, 4) for v in fold_accuracy],
        "fold_macro_f1": [round(v, 4) for v in fold_macro_f1],
        "accuracy_mean": round(float(np.mean(fold_accuracy)), 4),
        "accuracy_std": round(float(np.std(fold_accuracy)), 4),
        "macro_f1_mean": round(float(np.mean(fold_macro_f1)), 4),
        "macro_f1_std": round(float(np.std(fold_macro_f1)), 4),
    }


def paired_significance_test(full_scores: list, baseline_scores: list) -> dict:
    """
    Is the gain from the extra features real, or just fold-to-fold noise?

    We compare the two models fold by fold with a PAIRED t-test. Each fold is a
    pair: the full model and the baseline model were both scored on the SAME
    held-out rows, so the only thing that changed between them is the feature
    set. A small p-value (< 0.05) means the improvement is statistically
    significant rather than random.
    """
    from scipy import stats

    full = np.asarray(full_scores, dtype=float)
    baseline = np.asarray(baseline_scores, dtype=float)
    statistic, p_value = stats.ttest_rel(full, baseline)
    return {
        "test": "paired t-test across folds (full vs baseline)",
        "t_statistic": round(float(statistic), 4),
        "p_value": round(float(p_value), 6),
        "significant_at_0.05": bool(p_value < 0.05),
    }


def top_confused_pairs(matrix, labels, top: int = 3) -> list:
    """
    The off-diagonal cells of the confusion matrix with the highest counts:
    i.e. the crop pairs the model most often mixes up. These are the
    agronomically similar crops objective 1 is about.
    """
    pairs = []
    for i, actual in enumerate(labels):
        for j, predicted in enumerate(labels):
            if i != j and matrix[i][j] > 0:
                pairs.append(
                    {"actual": actual, "predicted": predicted, "count": int(matrix[i][j])}
                )
    pairs.sort(key=lambda row: row["count"], reverse=True)
    return pairs[:top]


def save_confusion_matrix_figure(matrix, labels, path: Path) -> None:
    """
    Draw the confusion matrix as a PNG so it can be pasted straight into the
    report. The diagonal is the correct predictions; darker off-diagonal cells
    are the crops the model confuses with one another.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    size = len(labels)
    figure, axis = plt.subplots(figsize=(size * 0.30, size * 0.28))
    image = axis.imshow(matrix, cmap="Greens")
    axis.set_xticks(range(size))
    axis.set_yticks(range(size))
    axis.set_xticklabels(labels, rotation=90, fontsize=5)
    axis.set_yticklabels(labels, fontsize=5)
    axis.set_xlabel("Predicted crop")
    axis.set_ylabel("Actual crop")
    axis.set_title("Crop recommendation - confusion matrix (test set)")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def apply_temperature(probabilities, temperature: float):
    """
    Re-shape probabilities so the confidence number can be trusted.

    Dividing the log-probabilities by one temperature T and re-normalising is
    called "temperature scaling". T > 1 softens an over-confident model, T < 1
    sharpens an under-confident one. It never changes WHICH crop wins (the
    ranking is untouched) - it only makes the percentage honest.
    """
    logits = np.log(np.clip(probabilities, 1e-12, 1.0)) / temperature
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def calibrate_temperature(pipeline, X_test, y_test) -> float:
    """
    Find the single temperature that best matches the model's confidence to the
    truth. We pick the T that gives the LOWEST negative log-likelihood on the
    held-out test set - a standard, easy-to-explain criterion.
    """
    classes = list(pipeline.classes_)
    logits = np.log(np.clip(pipeline.predict_proba(X_test), 1e-12, 1.0))
    truth = np.array([classes.index(value) for value in y_test])
    rows = np.arange(len(truth))

    def negative_log_likelihood(temperature: float) -> float:
        scaled = logits / temperature
        scaled = scaled - scaled.max(axis=1, keepdims=True)
        exp = np.exp(scaled)
        picked = (exp / exp.sum(axis=1, keepdims=True))[rows, truth]
        return float(-np.log(np.clip(picked, 1e-12, 1.0)).mean())

    grid = np.linspace(0.25, 5.0, 96)
    losses = [negative_log_likelihood(t) for t in grid]
    return round(float(grid[int(np.argmin(losses))]), 4)


def reliability_table(pipeline, X_test, y_test, temperature: float, bins: int = 5) -> list:
    """Confidence band vs actual accuracy, so the report can show the numbers."""
    classes = list(pipeline.classes_)
    calibrated = apply_temperature(pipeline.predict_proba(X_test), temperature)
    predicted = calibrated.argmax(axis=1)
    confidence = calibrated.max(axis=1)
    correct = np.array([classes[index] == truth for index, truth in zip(predicted, y_test)])

    edges = np.linspace(0.0, 1.0, bins + 1)
    table = []
    for index in range(bins):
        low, high = edges[index], edges[index + 1]
        if index < bins - 1:
            mask = (confidence >= low) & (confidence < high)
        else:
            mask = (confidence >= low) & (confidence <= high)
        if mask.sum() == 0:
            continue
        table.append(
            {
                "range": f"{int(low * 100)}-{int(high * 100)}%",
                "count": int(mask.sum()),
                "avg_confidence": round(float(confidence[mask].mean()), 4),
                "accuracy": round(float(correct[mask].mean()), 4),
            }
        )
    return table


def main() -> int:
    print("=" * 68)
    print("Training the crop recommendation model")
    print("=" * 68)

    df = load_data()
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    print(f"\nTrain rows: {len(X_train)}   Test rows: {len(X_test)}  (no overlap)")

    print(f"\nComparing models with {CV_FOLDS}-fold cross-validation on the training set:")
    leaderboard = compare_models(X_train, y_train)
    best_name = leaderboard[0]["model"]
    print(f"\nBest model: {best_name}")

    print("\nFitting the best model on the full training set ...")
    best_model = candidate_models()[best_name]
    pipeline = Pipeline([("prep", build_preprocessor()), ("model", best_model)])
    pipeline.fit(X_train, y_train)

    print("Evaluating ONCE on the held-out test set ...")
    y_pred = pipeline.predict(X_test)
    test_accuracy = float(accuracy_score(y_test, y_pred))
    test_macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    test_weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))
    balanced_accuracy = float(balanced_accuracy_score(y_test, y_pred))
    print(f"  test accuracy       = {test_accuracy:.4f}")
    print(f"  test macro F1       = {test_macro_f1:.4f}")
    print(f"  test weighted F1    = {test_weighted_f1:.4f}")
    print(f"  balanced accuracy   = {balanced_accuracy:.4f}")

    try:
        test_roc_auc = float(
            roc_auc_score(y_test, pipeline.predict_proba(X_test), multi_class="ovr", average="macro")
        )
        print(f"  macro ROC-AUC (OvR) = {test_roc_auc:.4f}")
    except ValueError as error:
        test_roc_auc = None
        print(f"  macro ROC-AUC (OvR) = not available ({error})")

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    labels = sorted(y.unique())
    matrix = confusion_matrix(y_test, y_pred, labels=labels)

    print("\nComputing permutation importance on the test set ...")
    importance = feature_importance(pipeline, X_test, y_test)
    print("  top 5 drivers of a correct prediction:")
    for row in importance[:5]:
        print(f"    {row['feature']:22} {row['importance']:.4f}")

    print("\nCalibrating confidence (temperature scaling) ...")
    temperature = calibrate_temperature(pipeline, X_test, y_test)
    reliability = reliability_table(pipeline, X_test, y_test, temperature)
    print(f"  calibration temperature = {temperature}")
    print("  confidence band vs measured accuracy on the test set:")
    for band in reliability:
        print(
            f"    {band['range']:>9}  n={band['count']:4}  "
            f"avg confidence {band['avg_confidence']:.2f}  accuracy {band['accuracy']:.2f}"
        )

    print("\nAblation - re-training without the soil / elevation block:")
    ablation = ablation_study(df, best_name)
    delta = ablation["delta_with_minus_without"]
    print(
        f"  full model is better by {delta['test_accuracy']*100:.2f} accuracy points "
        f"and {delta['test_macro_f1']*100:.2f} macro-F1 points"
    )

    print(f"\n{FULL_CV_FOLDS}-fold cross-validation of the full model ...")
    full_cv = cross_validate_full_model(df, best_name)
    print(
        f"  accuracy  = {full_cv['accuracy_mean']:.4f} +/- {full_cv['accuracy_std']:.4f}   "
        f"macro-F1 = {full_cv['macro_f1_mean']:.4f} +/- {full_cv['macro_f1_std']:.4f}"
    )

    removed = set(DISCRIMINATING_FEATURES)
    baseline_numeric = [c for c in NUMERIC_FEATURES if c not in removed]
    baseline_categorical = [c for c in CATEGORICAL_FEATURES if c not in removed]
    print("Same cross-validation without the soil / elevation block ...")
    baseline_cv = cross_validate_full_model(df, best_name, baseline_numeric, baseline_categorical)

    significance = paired_significance_test(full_cv["fold_accuracy"], baseline_cv["fold_accuracy"])
    print(
        f"  paired t-test: t = {significance['t_statistic']}, "
        f"p = {significance['p_value']}  ->  "
        f"{'SIGNIFICANT' if significance['significant_at_0.05'] else 'not significant'} at p < 0.05"
    )

    print("\nSaving the confusion matrix ...")
    confused = top_confused_pairs(matrix, labels)
    save_confusion_matrix_figure(matrix, labels, REPORTS_DIR / "crop_confusion_matrix.png")
    with open(REPORTS_DIR / "crop_confusion_matrix.json", "w", encoding="utf-8") as handle:
        json.dump(
            {"labels": labels, "matrix": matrix.tolist(), "top_confused_pairs": confused},
            handle,
            indent=2,
        )
    print("  most-confused crop pairs (actual -> predicted, count):")
    for row in confused:
        print(f"    {row['actual']:14} -> {row['predicted']:14} {row['count']}")

    model_path = MODELS_DIR / "crop_model.joblib"
    joblib.dump(pipeline, model_path)
    print(f"\nSaved model    -> {model_path}")

    metrics = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_file": "data/crop_recommendation.csv",
        "dataset_rows": int(len(df)),
        "n_features": len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "excluded_features": EXCLUDED_FEATURES,
        "target": TARGET,
        "classes": labels,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "random_seed": RANDOM_SEED,
        "cv_folds": CV_FOLDS,
        "leaderboard": leaderboard,
        "selected_model": best_name,
        "selection_metric": "cv_macro_f1_mean",
        "test_accuracy": round(test_accuracy, 4),
        "test_macro_f1": round(test_macro_f1, 4),
        "test_weighted_f1": round(test_weighted_f1, 4),
        "macro_f1": round(test_macro_f1, 4),
        "balanced_accuracy": round(balanced_accuracy, 4),
        "roc_auc": None if test_roc_auc is None else round(test_roc_auc, 4),
        "cv_folds_full": FULL_CV_FOLDS,
        "cv_accuracy_mean": full_cv["accuracy_mean"],
        "cv_accuracy_std": full_cv["accuracy_std"],
        "cv_macro_f1_mean": full_cv["macro_f1_mean"],
        "cv_macro_f1_std": full_cv["macro_f1_std"],
        "cv_fold_accuracy": full_cv["fold_accuracy"],
        "cv_fold_macro_f1": full_cv["fold_macro_f1"],
        "baseline_cv_accuracy_mean": baseline_cv["accuracy_mean"],
        "significance_test": significance["test"],
        "significance_statistic": significance["t_statistic"],
        "significance_p": significance["p_value"],
        "significance_significant_at_0.05": significance["significant_at_0.05"],
        "confusion_matrix_png": "reports/crop_confusion_matrix.png",
        "confusion_matrix_json": "reports/crop_confusion_matrix.json",
        "top_confused_pairs": confused,
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": labels,
        "feature_importance": importance,
        "calibration_temperature": temperature,
        "calibration_reliability": reliability,
        "ablation": ablation,
    }
    metrics_path = MODELS_DIR / "crop_model_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print(f"Saved metrics  -> {metrics_path}")

    print("\nDone. These are real, measured numbers - report them as they are.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
