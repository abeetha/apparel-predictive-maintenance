"""Render the P1 report from the same metrics saved to JSON."""


def training_report(metrics):
    winner = metrics["best_model"]
    lines = [
        "# Seven-day failure prediction | P1 training report",
        "",
        f"**{winner}** had the highest validation PR-AUC. "
        "Selection used average precision because failures are rare and the goal is to rank machines for inspection.",
        "",
        "## Chronological split",
        "",
        "| Split | First snapshot | Last snapshot | Dates | Rows | No failure | Failure | Rate |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, s in metrics["splits"].items():
        lines.append(
            f"| {name} | {s['start']} | {s['end']} | {s['dates']} | {s['rows']:,} "
            f"| {s['non_failures']:,} | {s['failures']} | {s['failure_rate']:.2%} |"
        )
    lines.extend([
        "",
        "Sunday snapshots stay together. Each seven-day outcome closes by the next Sunday snapshot. "
        "The model uses machine type and eight numeric features. It excludes the ID, date and target.",
        "",
        "Each pipeline learns one-hot categories, numeric medians and standardization from training data only. "
        "The dummy predicts the training prior. Logistic regression and the 300-tree random forest "
        "use balanced class weights. The forest requires at least 10 samples per leaf. The seed is 42.",
        "",
        "## Evaluation",
        "",
        "Class 1 means failure. PR-AUC uses non-interpolated average precision. Class predictions use "
        "a 0.5 threshold. Precision is recorded as zero when no positives are predicted. "
        "The confusion matrix uses actual classes as rows and predictions as columns, ordered 0 then 1.",
        "",
        "| Split | Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | [[TN, FP], [FN, TP]] |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    results = [("Validation", name, scores) for name, scores in metrics["validation"].items()]
    results.append(("Test", winner, metrics["test"]))
    for split, name, scores in results:
        values = " | ".join(f"{scores[k]:.4f}" for k in ("precision", "recall", "f1", "pr_auc", "roc_auc"))
        lines.append(f"| {split} | {name} | {values} | {scores['confusion_matrix']} |")

    (_, fp), (fn, tp) = metrics["test"]["confusion_matrix"]
    sample = metrics["sample_prediction"]
    lines.extend([
        "",
        f"The selected pipeline was evaluated once on the final test period without refitting or tuning. "
        f"It flagged {tp + fp} machine-weeks, caught {tp} of {tp + fn} failures, "
        f"missed {fn} and raised {fp} false alarms.",
        "",
        "## Reload check",
        "",
        f"The saved pipeline returned class {sample['class']} with a failure score of "
        f"{sample['probability']:.6f} for the first validation record "
        f"({sample['features']['machine_type']}). The full input is in "
        "[training_metrics.json](../models/training_metrics.json).",
        "",
        "## Limitations",
        "",
        "Each holdout covers just six weeks of the same synthetic fleet. Few failures make metrics "
        "sensitive to individual events. Results do not measure performance on new machines or real factories. "
        "Class weighting can distort probabilities. These scores are uncalibrated and unsuitable for safety decisions.",
        "",
    ])
    return "\n".join(lines)
