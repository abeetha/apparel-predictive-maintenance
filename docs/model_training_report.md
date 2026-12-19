# Seven-day failure prediction | P1 training report

**LogisticRegression** had the highest validation PR-AUC. Selection used average precision because failures are rare and the goal is to rank machines for inspection.

## Chronological split

| Split | First snapshot | Last snapshot | Dates | Rows | No failure | Failure | Rate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| train | 2025-01-05 | 2025-07-13 | 28 | 7,000 | 6,778 | 222 | 3.17% |
| validation | 2025-07-20 | 2025-08-24 | 6 | 1,500 | 1,453 | 47 | 3.13% |
| test | 2025-08-31 | 2025-10-05 | 6 | 1,500 | 1,455 | 45 | 3.00% |

Sunday snapshots stay together. Each seven-day outcome closes by the next Sunday snapshot. The model uses machine type and eight numeric features. It excludes the ID, date and target.

Each pipeline learns one-hot categories, numeric medians and standardization from training data only. The dummy predicts the training prior. Logistic regression and the 300-tree random forest use balanced class weights. The forest requires at least 10 samples per leaf. The seed is 42.

## Evaluation

Class 1 means failure. PR-AUC uses non-interpolated average precision. Class predictions use a 0.5 threshold. Precision is recorded as zero when no positives are predicted. The confusion matrix uses actual classes as rows and predictions as columns, ordered 0 then 1.

| Split | Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | [[TN, FP], [FN, TP]] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Validation | DummyClassifier | 0.0000 | 0.0000 | 0.0000 | 0.0313 | 0.5000 | [[1453, 0], [47, 0]] |
| Validation | LogisticRegression | 0.0633 | 0.6383 | 0.1152 | 0.1670 | 0.7612 | [[1009, 444], [17, 30]] |
| Validation | RandomForestClassifier | 0.1076 | 0.3617 | 0.1659 | 0.0961 | 0.6976 | [[1312, 141], [30, 17]] |
| Test | LogisticRegression | 0.0692 | 0.7333 | 0.1264 | 0.1601 | 0.7851 | [[1011, 444], [12, 33]] |

The selected pipeline was evaluated once on the final test period without refitting or tuning. It flagged 477 machine-weeks, caught 33 of 45 failures, missed 12 and raised 444 false alarms.

## Reload check

The saved pipeline returned class 0 with a failure score of 0.097147 for the first validation record (Flatlock Machine). The full input is in [training_metrics.json](../models/training_metrics.json).

## Limitations

Each holdout covers just six weeks of the same synthetic fleet. Few failures make metrics sensitive to individual events. Results do not measure performance on new machines or real factories. Class weighting can distort probabilities. These scores are uncalibrated and unsuitable for safety decisions.
