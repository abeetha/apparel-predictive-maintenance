# Apparel Predictive Maintenance

**Linewatch** is a local machine learning demo for seven-day failure prediction in apparel manufacturing. It uses synthetic data throughout.

A sewing machine breakdown can leave downstream operators waiting. If a maintenance team can inspect only a few machines this week, which ones deserve attention first? This project explores that question by ranking machine conditions and showing how many false alarms a classification threshold produces.

**Key result** · On six later weeks of simulated data, logistic regression detected **33 of 45 failures**. It also produced **444 false alarms**. The ranking shows useful signal in this simulation, but the alert volume makes the default threshold difficult to use for planning.

[Five-minute walkthrough](docs/interview_demo_guide.md) · [25 interview questions](docs/interview_questions.md) · [CV summary](docs/cv_project_description.md) · [Evaluation report](docs/model_training_report.md)

## Dashboard

The form scores one machine at a time. The same Flatlock example appears below with two sets of readings. Select either screenshot to enlarge it.

| Default readings | Higher temperature and vibration |
| --- | --- |
| [![Class 0 with score 0.0971](docs/dashboard-normal.jpg)](docs/dashboard-normal.jpg) | [![Class 1 with score 0.8076](docs/dashboard.jpg)](docs/dashboard.jpg) |
| 40.2 °C and 1.78 mm/s · **Class 0, score 0.0971** | 66 °C and 4.20 mm/s · **Class 1, score 0.8076** |

The other seven inputs stay fixed. Scores above 0.50 produce class 1. The model is uncalibrated, so **0.8076 does not mean an 80.76% chance of failure**.

## Project objectives

- Estimate whether a failure will occur during the seven days after a weekly snapshot.
- Compare three classifiers on later dates and measure the trade-off between missed failures and false alarms.
- Explain which measurements contribute most to the ranking and let a user try different inputs through a local API and dashboard.

## System architecture

![Nine steps from the synthetic CSV through model selection to the dashboard prediction](docs/architecture.svg)

**Offline** · Python 3.12, pandas and NumPy prepare the data. Before splitting, the code parses dates and defines the feature list. All learned preprocessing is fitted inside each scikit-learn pipeline on training rows only. Joblib saves the winning pipeline. Matplotlib renders the interpretation chart.

**At prediction time** · The [Streamlit client](frontend/dashboard.py) uses Requests to send nine measurements to [FastAPI](app/api/main.py) running under Uvicorn. Pydantic validates the request. FastAPI runs the saved pipeline and returns JSON. The dashboard also reads saved metrics and permutation importance through the API. Starting either service requires no training.

## Quick start on Windows

Open PowerShell in the repository root. If this checkout already has its configured `.venv` and saved pipeline, skip directly to **Start both services**.

### Fresh checkout

Install Python 3.12 with the Windows Python launcher, or substitute the path to a Python 3.12 executable for `py -3.12`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Model availability** · Git excludes `*.joblib`. For the exact demo, place the trusted original pipeline at `models/predictive_maintenance_model.joblib` beside the matching [training metrics](models/training_metrics.json) and [feature importance](models/feature_importance.json). Load only trusted Joblib files.

<details>
<summary>Alternative for a fresh clone without the binary</summary>

Use the included synthetic CSV to reproduce the pipeline in a separate fresh checkout. These commands write a new model and replace evaluation and interpretation reports in that checkout. Skip them on an existing demo installation.

```powershell
.\.venv\Scripts\python.exe -m app.ml.train
.\.venv\Scripts\python.exe -m app.ml.interpret
```

</details>

### Start both services

Run each command from the repository root in its own PowerShell terminal.

**Terminal 1 · FastAPI**

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 · Streamlit**

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend\dashboard.py --server.port 8501
```

Open [Linewatch](http://127.0.0.1:8501) and click **Predict Failure Risk**. The default example should match the first screenshot. Check [API health](http://127.0.0.1:8000/health) if the dashboard cannot connect. Both services run on localhost. Stop each with Ctrl+C.

## Dataset and feature engineering

The [synthetic CSV](data/raw/apparel_machine_maintenance.csv) contains 10,000 weekly observations of 250 machines. Each of five machine types contributes 50 machines and 2,000 rows. The 40 Sunday snapshots span January 5 through October 5, 2025.

Of those machine-weeks, **314 (3.14%)** had a simulated failure in the following seven days and **9,686 (96.86%)** did not. These are counts of weekly outcomes. One machine can fail in multiple weeks.

![Share of machine-weeks followed by failure, by type and time since service](docs/failure_rates.png)

The [exploration report](docs/eda.md) includes column types, missing values, class counts, machine mix and descriptive statistics.

The [generator](scripts/generate_dataset.py) builds cumulative running hours from prior usage and six workdays per week. It tracks the days since service and failures observed through each snapshot. It draws the next week's outcome only after recording these inputs. Repairs and new failures update later rows. The model uses these historical features directly, without future readings.

<details>
<summary>Data dictionary and simulator assumptions</summary>

### Data dictionary

Each row represents one simulated machine at the close of a Sunday. The outcome window runs from the following Monday through Sunday, inclusive. For example, the January 5 snapshot has an outcome window of January 6–12.

| Column | Meaning and units |
| --- | --- |
| `machine_id` | Stable synthetic asset identifier. Use for tracking history. |
| `observation_date` | Snapshot date in YYYY-MM-DD format. Use for chronological splitting. |
| `machine_type` | Equipment category from the table below. |
| `machine_age_years` | Time in service, in years. |
| `running_hours` | Cumulative operating hours through the snapshot. |
| `daily_operating_hours` | Average operating hours per workday over the preceding six workdays. |
| `temperature_celsius` | Simulated motor temperature under load, in °C. |
| `vibration_mm_s` | Simulated vibration velocity in mm/s. |
| `motor_current_amps` | Simulated motor current under load, in amperes. |
| `days_since_last_maintenance` | Calendar days since the last routine service or repair. |
| `previous_failure_count` | Failures recorded through the snapshot, including simulated prior history. |
| `failure_next_7_days` | Binary target. 1 means a failure in the next seven days, 0 means none. |

### Generation assumptions

[The generator](scripts/generate_dataset.py) uses NumPy seed **42** and no company data. The following bounds are illustrative simulation choices. They are unsuitable as equipment specifications, safety limits or alarm thresholds.

| Machine type | Hours/workday | Temperature (°C) | Vibration (mm/s) | Current (A) |
| --- | ---: | ---: | ---: | ---: |
| Single Needle Sewing Machine | 4–14 | 30–70 | 0.455–4.16 | 0.72–3.24 |
| Overlock Machine | 5–16 | 34–74 | 0.665–6.08 | 1.04–4.68 |
| Flatlock Machine | 4–15 | 32–72 | 0.595–5.44 | 0.92–4.14 |
| Buttonhole Machine | 2–10 | 28–68 | 0.385–3.52 | 0.64–2.88 |
| Cutting Machine | 3–12 | 36–76 | 0.77–7.04 | 2.20–9.90 |

Bounds apply before rounding readings to two decimals. The simulator gives cutting equipment a larger motor load, allows longer shifts for continuous sewing operations and assumes more intermittent buttonhole work.

1. Machines start at 0.5–12 years old. Prior usage assumes 300 workdays per year. Starting failure counts follow a Poisson distribution with a mean of 0.8 failures per year of age.
2. Each machine has a typical workload with weekly variation. Running hours grow with use. Accumulated use, time since service and a persistent random condition influence noisy sensor readings.
3. A logistic formula combines load, age, service history, past failures, sensor readings relative to each machine type and random variation. A random draw determines the outcome, so similar snapshots can have different labels.
4. Routine service becomes due against a simulated threshold drawn weekly between 42 and 98 days. Failures trigger repair. Service reduces simulated wear, and the failure counter and service history update only for later snapshots.

The [exploration script](scripts/explore_dataset.py) reads the CSV and writes descriptive statistics and plots. The generation and exploration scripts are optional for the demo.

</details>

## Temporal split and preprocessing

The [training code](app/ml/train.py) sorts distinct Sundays and keeps every machine observed on the same date together. A label covers the following Monday through Sunday. That outcome is known by the next Sunday close.

| Split | Snapshot dates in 2025 | Weeks | Records | Failures | Rate |
| --- | --- | ---: | ---: | ---: | ---: |
| Training · 70% | Jan 5 – Jul 13 | 28 | 7,000 | 222 | 3.17% |
| Validation · 15% | Jul 20 – Aug 24 | 6 | 1,500 | 47 | 3.13% |
| Final test · 15% | Aug 31 – Oct 5 | 6 | 1,500 | 45 | 3.00% |

- **Inputs** · Machine type and eight numeric readings. The model excludes asset ID, observation date and target.
- **Categorical** · One-hot encoding creates five indicator columns. The encoder ignores unknown categories, while the API restricts requests to the five known types.
- **Numeric** · Median imputation followed by standardization. The CSV contains no missing values. The imputer is a fallback.
- **Leakage control** · Each candidate fits its own transformations on the 7,000 training rows. The same fitted steps transform validation, test and API inputs. See the [nine raw and thirteen transformed features](models/feature_columns.json).

## Model comparison and selection

Failures were rare, so the selection criterion was **validation average precision**. This measures how well the model ranks failures across score thresholds. PR-AUC below uses scikit-learn's non-interpolated average precision. Precision, recall and F1 use the default 0.50 threshold.

| Validation model | Precision | Recall | F1 | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dummy classifier · training class prior | 0.0000 | 0.0000 | 0.0000 | 0.0313 | 0.5000 |
| **Logistic regression · balanced** | 0.0633 | **0.6383** | 0.1152 | **0.1670** | **0.7612** |
| Random forest · balanced, 300 trees | **0.1076** | 0.3617 | **0.1659** | 0.0961 | 0.6976 |

The forest had the best precision and F1 at 0.50. Logistic regression had the highest average precision and recall. The project prioritizes ranking machines for review, so logistic regression won. The selected pipeline was evaluated once on the final period without refitting or threshold tuning.

### Final test results

| Precision | Recall | F1 | PR-AUC | ROC-AUC |
| ---: | ---: | ---: | ---: | ---: |
| 6.92% | 73.33% | 0.1264 | 0.1601 | 0.7851 |

| Actual outcome | No alert | Alert |
| --- | ---: | ---: |
| No failure | 1,011 | 444 |
| Failure | 12 | 33 |

Only 33 of 477 alerts corresponded to a simulated failure. A practical next experiment would measure how many failures appear in the top few scores each week for a fixed inspection budget. The [training report](docs/model_training_report.md) includes all confusion matrices.

## Feature importance

![Validation permutation importance of the top five features](docs/feature_importance.png)

The [interpretation module](app/ml/interpret.py) reuses the P1 date split and saved pipeline. It shuffles one raw column at a time on the 1,500 validation rows from July 20 through August 24, 2025. Each column is shuffled 20 times with seed 42. The mean drop from the original average precision of 0.16696 measures how much the model relies on that input for ranking. No final test rows are scored in this step.

| Input | Mean drop | Standard deviation across shuffles |
| --- | ---: | ---: |
| Temperature | 0.08375 | 0.02316 |
| Vibration | 0.08143 | 0.01545 |
| Machine type | 0.06890 | 0.02466 |
| Running hours | 0.05660 | 0.01997 |
| Motor current | 0.03816 | 0.01781 |

Temperature and vibration have similar importance. Their precise order may vary across samples. The fitted numeric coefficients show that higher temperatures, vibration, cumulative hours and current each increase the score when other inputs stay fixed. Longer intervals since service also raise the score but had a smaller effect on the validation ranking. Machine type shifts the baseline through one-hot encoding.

These are fleet-wide associations. They cannot identify a fault or establish why one machine failed. Related inputs can share information, and shuffling can pair a machine with implausible readings. Only 47 validation observations contained a failure.

[All nine importance estimates](models/feature_importance.json)

## API reference

[Interactive API documentation](http://127.0.0.1:8000/docs) includes an example request. The table below describes the routes relative to `http://127.0.0.1:8000`.

| Method and path | Response |
| --- | --- |
| `GET /health` | Service status and model availability |
| `GET /model-info` | Model name, supported machine types, inputs, sample, horizon, threshold, calibration flag, saved test metrics and validation importance |
| `POST /predict` | Class, uncalibrated failure score, message and model name |

Send a JSON object using the field names and units in the data dictionary. All nine fields are required. Choose one of the five supported machine types. Counts must be nonnegative integers and daily hours must be between 0 and 24. Invalid payloads return HTTP 422. The API does not enforce the simulator's machine-specific ranges, so extreme readings may produce unreliable scores.

```powershell
$body = @{
    machine_type = 'Flatlock Machine'
    machine_age_years = 6.04
    running_hours = 14147.87
    daily_operating_hours = 4.93
    temperature_celsius = 40.2
    vibration_mm_s = 1.78
    motor_current_amps = 1.11
    days_since_last_maintenance = 6
    previous_failure_count = 4
} | ConvertTo-Json
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/predict' -Method Post -ContentType 'application/json' -Body $body
```

The verified response for this request was

```json
{
  "predicted_class": 0,
  "failure_score": 0.09714741236259335,
  "prediction_message": "No failure predicted within seven days.",
  "model_name": "LogisticRegression"
}
```

## Limitations

- The generator uses a logistic formula with random variation. This may favor logistic regression in this simulation. The results cannot establish which classifier would win on factory data.
- Both holdouts cover just six weeks of the same 250 machines. Generalization to new equipment, sites and production schedules remains unknown.
- The simulation simplifies service timing, assumes complete readings and omits sensor outages and repair downtime.
- The uncalibrated score and the false-alarm count limit operational use. Real deployment would require representative data, calibration checks and independent validation against an agreed inspection budget. This educational prototype must not guide safety decisions.
