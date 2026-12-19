"""Summarize the saved synthetic CSV and plot two descriptive comparisons."""

import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

DOCS = ROOT / "docs"
TARGET = "failure_next_7_days"


def distribution(series):
    counts = series.value_counts().sort_index()
    return pd.DataFrame({"rows": counts, "percent": (counts * 100 / len(series)).round(2)})


def plot_rates(data):
    days = pd.cut(data.days_since_last_maintenance, [-1, 20, 41, 62, 83, 104],
                  labels=["0–20", "21–41", "42–62", "63–83", "84–104"])
    by_days = data.groupby(days, observed=True)[TARGET].mean()
    by_type = data.groupby("machine_type")[TARGET].mean().sort_values()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    fig.suptitle("Synthetic machine observations  /  Failure within seven days",
                 fontsize=16, fontweight="bold", color="#17324b")
    for ax, rates, title, color in [
        (axes[0], by_type, "By machine type", "#14766e"),
        (axes[1], by_days, "By days since last maintenance", "#365f99"),
    ]:
        labels = [str(label).removesuffix(" Machine") for label in rates.index]
        bars = ax.barh(labels, rates.values, height=0.6, color=color)
        ax.bar_label(bars, labels=[f"{rate:.2%}" for rate in rates], padding=5)
        ax.set_xlim(0, max(by_days.max(), by_type.max()) * 1.3)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(title, loc="left", pad=13, color="#17324b")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e3e9ee")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.invert_yaxis()
    fig.savefig(DOCS / "failure_rates.png", dpi=150)
    plt.close(fig)


def main():
    data = pd.read_csv(ROOT / "data/raw/apparel_machine_maintenance.csv",
                       parse_dates=["observation_date"])
    if data.shape != (10000, 12) or set(data[TARGET]) != {0, 1}:
        raise ValueError("Expected 10,000 rows, 12 columns and both binary classes.")
    if data.duplicated(["machine_id", "observation_date"]).any():
        raise ValueError("Repeated machine and observation date.")
    columns = pd.DataFrame({"dtype": data.dtypes.astype(str), "missing": data.isna().sum()})
    stats = data.select_dtypes("number").drop(columns=TARGET).describe().T.round(2)
    lines = [
        "# Synthetic apparel maintenance data",
        f"{len(data):,} rows × {data.shape[1]} columns across {data.machine_id.nunique()} machines "
        f"and {data.observation_date.nunique()} weekly snapshots. "
        f"Dates range from {data.observation_date.min().date()} to {data.observation_date.max().date()}.",
        "## Failure in the next seven days",
        "Each percentage uses machine-weeks as the denominator. Class 1 indicates failure.",
    ]
    for heading, table in [
        ("", distribution(data[TARGET])),
        ("Machine mix", distribution(data.machine_type)),
        ("Column types and missing values", columns),
        ("Numeric features", stats),
    ]:
        if heading:
            lines.append("## " + heading)
        lines.append("```text\n" + table.to_string() + "\n```")
    lines.extend([
        "## Observed rates",
        "The charts show the share of rows with a failure in each group. "
        "These patterns reflect simulation assumptions and do not establish maintenance effects.",
        "![Synthetic seven-day failure rates by type and service interval](failure_rates.png)",
    ])
    DOCS.mkdir(exist_ok=True)
    plot_rates(data)
    report = "\n\n".join(lines) + "\n"
    (DOCS / "eda.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
