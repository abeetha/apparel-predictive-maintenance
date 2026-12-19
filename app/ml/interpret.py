"""Measure validation ranking loss from shuffling each raw input."""

import json
import os

import joblib
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score

from .train import CSV, FEATURES, MODEL_PATH, MODELS, ROOT, SEED, TARGET, temporal_split

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
from matplotlib.figure import Figure

REPEATS = 20
LABELS = {
    "machine_type": "Machine type",
    "machine_age_years": "Machine age",
    "running_hours": "Running hours",
    "daily_operating_hours": "Daily operating hours",
    "temperature_celsius": "Temperature",
    "vibration_mm_s": "Vibration",
    "motor_current_amps": "Motor current",
    "days_since_last_maintenance": "Days since service",
    "previous_failure_count": "Previous failures",
}


def plot(rows):
    fig = Figure(figsize=(8, 3.8), layout="constrained")
    ax = fig.subplots()
    bars = ax.barh([r["label"] for r in rows], [r["mean_drop"] for r in rows],
                   color="#087969", height=0.56)
    ax.bar_label(bars, fmt="%.4f", padding=6)
    ax.invert_yaxis()
    ax.margins(x=0.22)
    ax.set_title("Seven-day failure ranking  /  Validation data", loc="left", pad=14,
                 fontweight="bold", color="#172f45")
    ax.set_xlabel("Mean decrease in average precision after shuffling")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    fig.savefig(ROOT / "docs/feature_importance.png", dpi=160)


def main():
    validation = temporal_split(pd.read_csv(CSV, parse_dates=["observation_date"]))["validation"]
    x, y = validation[FEATURES], validation[TARGET]
    pipeline = joblib.load(MODEL_PATH)
    baseline = average_precision_score(y, pipeline.predict_proba(x)[:, 1])
    result = permutation_importance(pipeline, x, y, scoring="average_precision",
                                    n_repeats=REPEATS, random_state=SEED)
    # Signs of fitted coefficients give direction, unlike permutation importance.
    coefficients = dict(zip(pipeline.named_steps["preprocess"].get_feature_names_out(),
                            pipeline.named_steps["classifier"].coef_[0]))
    rows = []
    for i in result.importances_mean.argsort()[::-1]:
        feature = FEATURES[i]
        rows.append({
            "feature": feature,
            "label": LABELS[feature],
            "mean_drop": float(result.importances_mean[i]),
            "std": float(result.importances_std[i]),
            "standardized_coefficient": coefficients.get("numeric__" + feature),
        })
    report = {"split": "validation", "rows": len(x), "baseline_ap": float(baseline),
              "repeats": REPEATS, "seed": SEED, "features": rows}
    output = json.dumps(report, indent=2, allow_nan=False)
    (MODELS / "feature_importance.json").write_text(output + "\n", encoding="utf-8")
    plot(rows[:5])
    print(output)


if __name__ == "__main__":
    main()
