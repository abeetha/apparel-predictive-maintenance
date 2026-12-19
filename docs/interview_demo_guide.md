# Linewatch | Five-minute interview demo

**Opening question** · If a maintenance team can inspect a few machines this week, how could it decide where to look first?

Have the [dashboard](http://127.0.0.1:8501), [architecture diagram](architecture.svg) and [evaluation report](model_training_report.md) open before starting the timer. Keep the two screenshots below available in case the live demo is interrupted.

## Before the interview

Use the existing Windows installation. Open two PowerShell terminals. If both services are already running, go straight to the dashboard. For a new computer, follow the [README setup](../README.md#quick-start-on-windows) first.

**Terminal 1 · Start FastAPI**

```powershell
Set-Location "$HOME\Documents\AI-ML-Projects\Apparel-Predictive-Maintenance"
.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

Open [health](http://127.0.0.1:8000/health). Expect `status` to be `ok` and `model_loaded` to be `true`. The [API documentation](http://127.0.0.1:8000/docs) is useful if the interviewer asks about the request schema.

**Terminal 2 · Start Streamlit**

```powershell
Set-Location "$HOME\Documents\AI-ML-Projects\Apparel-Predictive-Maintenance"
.\.venv\Scripts\python.exe -m streamlit run frontend\dashboard.py --server.port 8501
```

Open [Linewatch](http://127.0.0.1:8501) and look for **API connected**. Reload to restore the default fields. Use a wide browser window so the form and result appear side by side. Stop each service with Ctrl+C after the demo if you started it.

## Two examples to rehearse

The “normal” example means the lower-scoring sample in this demo. The higher-risk example changes just two readings. Neither is a verified diagnosis.

| Dashboard field | [Default example](dashboard-normal.jpg) | [Higher-risk example](dashboard.jpg) |
| --- | ---: | ---: |
| Machine type | Flatlock Machine | Flatlock Machine |
| Machine age (years) | 6.04 | 6.04 |
| Total running hours | 14,147.87 | 14,147.87 |
| Daily operating hours | 4.93 | 4.93 |
| Days since service | 6 | 6 |
| **Temperature (°C)** | **40.20** | **66.00** |
| **Vibration (mm/s)** | **1.78** | **4.20** |
| Motor current (A) | 1.11 | 1.11 |
| Previous failures | 4 | 4 |
| **Returned class** | **0** | **1** |
| **Displayed score** | **0.0971** | **0.8076** |

## Five-minute script

### 0:00–0:35 · Explain the decision

**Show** the dashboard title, seven-day outlook and synthetic-data label.

> A machine stoppage can leave the next station waiting. I wanted to see whether weekly readings could help a planner prioritize inspections. I built a prototype that scores one machine at a time for failure in the next seven days. I used simulated histories for 250 machines across five equipment types. I can demonstrate the engineering and measure behavior in that simulation. I haven't measured downtime savings in a factory.

### 0:35–1:20 · Walk through the pipeline

**Show** the [diagram](architecture.svg). Trace the offline steps, then the local prediction path.

> I generated 40 weekly snapshots per machine, giving 10,000 rows. For each Sunday, I recorded what was known then and simulated the following week's outcome. I kept whole dates together. The first 28 weeks trained each pipeline, six weeks selected the model and the last six measured its performance. The encoder, medians and scaling parameters came from training rows only. I saved those transformations with the classifier so the API processes the form exactly as training did.

### 1:20–2:00 · Submit the default machine

**Do** return to the dashboard, check the default Flatlock fields and click **Predict Failure Risk** once. Point to the class, score and last submitted readings.

> Streamlit sends nine inputs to FastAPI. The API validates them, runs the saved pipeline and returns JSON. Here the score is 0.0971, below the 0.50 cutoff, so the dashboard shows class zero. That means the model did not flag this machine for the coming week. It doesn't guarantee the machine will keep running.

### 2:00–2:45 · Change two readings

**Do** set temperature to **66** and vibration to **4.20**. Leave everything else alone. Click **Predict Failure Risk** again. Check the updated condition summary before pointing to the result.

> Now the score is 0.8076 and the class changes to one. This machine would rank above the first example. I used balanced class weights, and I haven't calibrated the scores to measured failure rates. So I wouldn't describe this as an 81 percent chance of failure. Changing two fields also means this comparison alone can't tell us how much each one contributed.

### 2:45–3:30 · Explain the feature importance chart

**Show** the two longest bars and the machine type bar. Pause so the interviewer can read the chart.

> I shuffled one input at a time across the validation records and measured how much average precision fell. I repeated that 20 times. Temperature and vibration were close, with drops of about 0.084 and 0.081. Machine type ranked third. This chart describes the whole validation set. It cannot explain the exact score of one machine or diagnose the cause of a breakdown. I checked the fitted coefficients separately to understand which direction the score moves.

### 3:30–4:35 · Defend the model choice

**Show** the performance section. Use the [comparison table](model_training_report.md#evaluation) if asked why the forest lost.

> Only about three percent of machine-weeks had a failure. A model that never raises an alert could look good on accuracy. I chose average precision because the goal was to put likely failures near the top of a list. On validation data, the dummy scored 0.0313, the forest 0.0961 and logistic regression 0.1670. The forest had better F1 at the default threshold, so the choice depends on the goal.
>
> On the final six weeks, logistic regression caught 33 of 45 failures. That's 73.33 percent recall. But those 33 correct alerts came from 477 alerts overall. That's only 6.92 percent precision. Asking a team to investigate all 444 false alarms would create a substantial workload.

### 4:35–5:00 · Close with a concrete next experiment

**Show** the false-alarm count and finish on the business question.

> I'd ask how many inspections the team can complete per week. I'd then measure how many failures appear among that many top-ranked machines on validation data. Before operational use, I'd need representative factory records, calibrated scores and a new independent evaluation. The current evidence covers synthetic data only.

## If the demo is interrupted

- **API disconnected** · Check the first terminal and the health URL. Start the API if it stopped, then use **Retry connection**.
- **Missing pipeline** · Check for `models/predictive_maintenance_model.joblib`. Git excludes it. Use the saved screenshots and report during the interview instead of trying to train live.
- **Unexpected score** · Compare the submitted readings with the table. Editing a field alone does not update the displayed prediction. Submit the form to score the changed inputs.

[Practice the 25 technical questions](interview_questions.md) · [Return to the project](../README.md)
