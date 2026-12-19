"""Train on the existing weekly CSV with python -m app.ml.train."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .report import training_report

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "data/raw/apparel_machine_maintenance.csv"
MODELS = ROOT / "models"
MODEL_PATH = MODELS / "predictive_maintenance_model.joblib"
SEED = 42
TARGET = "failure_next_7_days"
NUMERIC = [
    "machine_age_years", "running_hours", "daily_operating_hours",
    "temperature_celsius", "vibration_mm_s", "motor_current_amps",
    "days_since_last_maintenance", "previous_failure_count",
]
FEATURES = ["machine_type", *NUMERIC]


def temporal_split(data):
    dates = data["observation_date"]
    if dates.isna().any():
        raise ValueError("Every observation needs a date.")
    unique = dates.sort_values().unique()
    a, b = len(unique) * 70 // 100, len(unique) * 85 // 100
    if not 0 < a < b < len(unique):
        raise ValueError("Too few dates for three chronological splits.")
    # At Sunday close the previous Sunday's seven-day outcome is known.
    for cut in (a, b):
        if unique[cut] - unique[cut - 1] < pd.Timedelta(days=7):
            raise ValueError("A seven-day outcome extends beyond the next split's cutoff.")
    return {
        "train": data[dates < unique[a]],
        "validation": data[(dates >= unique[a]) & (dates < unique[b])],
        "test": data[dates >= unique[b]],
    }


def split_summary(frame):
    dates, y = frame["observation_date"], frame[TARGET]
    if set(y) != {0, 1}:
        raise ValueError("Both classes are required to evaluate each split.")
    return {
        "start": str(dates.min().date()), "end": str(dates.max().date()),
        "dates": dates.nunique(), "rows": len(frame),
        "non_failures": int((y == 0).sum()), "failures": int(y.sum()),
        "failure_rate": float(y.mean()),
    }


def build_pipeline(classifier):
    preprocess = ColumnTransformer([
        ("type", OneHotEncoder(handle_unknown="ignore"), ["machine_type"]),
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
    ])
    return Pipeline([("preprocess", preprocess), ("classifier", classifier)])


def evaluate(pipeline, frame):
    y = frame[TARGET]
    probabilities = pipeline.predict_proba(frame[FEATURES])
    # Same tie behavior as predict() for these binary classifiers.
    predicted = pipeline.classes_[probabilities.argmax(axis=1)]
    scores = probabilities[:, 1]
    return {
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted),
        "f1": f1_score(y, predicted),
        "pr_auc": average_precision_score(y, scores),
        "roc_auc": roc_auc_score(y, scores),
        "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
    }


def check_saved_model(sample):
    loaded = joblib.load(MODEL_PATH)
    probability = float(loaded.predict_proba(sample)[0, 1])
    label = int(loaded.predict(sample)[0])
    if not 0 <= probability <= 1 or label not in (0, 1) or label != int(probability > 0.5):
        raise ValueError("Invalid class or probability from saved pipeline.")
    return {"features": sample.to_dict("records")[0], "probability": probability, "class": label}


def main():
    data = pd.read_csv(CSV, parse_dates=["observation_date"])
    splits = temporal_split(data)
    train = splits["train"]
    candidates = [
        DummyClassifier(strategy="prior", random_state=SEED),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED),
        RandomForestClassifier(
            n_estimators=300, min_samples_leaf=10, class_weight="balanced",
            random_state=SEED, n_jobs=2,
        ),
    ]
    pipelines, validation = {}, {}
    for classifier in candidates:
        name = type(classifier).__name__
        pipeline = build_pipeline(classifier)
        pipeline.fit(train[FEATURES], train[TARGET])
        pipelines[name] = pipeline
        validation[name] = evaluate(pipeline, splits["validation"])

    winner = max(validation, key=lambda name: validation[name]["pr_auc"])
    selected = pipelines[winner]
    metrics = {
        "random_state": SEED,
        "splits": {name: split_summary(frame) for name, frame in splits.items()},
        "selection_metric": "validation pr_auc (average precision)",
        "threshold": 0.5,
        "confusion_matrix_order": [["TN", "FP"], ["FN", "TP"]],
        "validation": validation,
        "best_model": winner,
        "test": evaluate(selected, splits["test"]),
    }
    MODELS.mkdir(exist_ok=True)
    joblib.dump(selected, MODEL_PATH, compress=3)
    metrics["sample_prediction"] = check_saved_model(splits["validation"][FEATURES].head(1))
    schema = {
        "target": TARGET, "feature_columns": FEATURES,
        "categorical": ["machine_type"], "numeric": NUMERIC,
        "transformed_columns": selected.named_steps["preprocess"].get_feature_names_out().tolist(),
    }
    for filename, content in [("training_metrics.json", metrics), ("feature_columns.json", schema)]:
        (MODELS / filename).write_text(json.dumps(content, indent=2, allow_nan=False) + "\n",
                                       encoding="utf-8")
    report = training_report(metrics)
    (ROOT / "docs/model_training_report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
