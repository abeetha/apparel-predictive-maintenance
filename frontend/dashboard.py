"""Streamlit client. All model data and predictions come from the local API."""

import os
from base64 import b64encode
from html import escape
from pathlib import Path

import requests
import streamlit as st

API = os.getenv("MAINTENANCE_API_URL", "http://127.0.0.1:8000").rstrip("/")
HERE = Path(__file__).resolve().parent
st.set_page_config(page_title="Linewatch | Predictive maintenance", layout="wide")
st.html(HERE / "style.css")


def api_request(path, payload=None):
    try:
        response = requests.request("GET" if payload is None else "POST",
                                    API + path, json=payload, timeout=8)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        if exc.response is not None and exc.response.status_code == 422:
            st.error("Check the machine type and measurements, then submit again.")
        else:
            st.error("Cannot reach the prediction service. Start FastAPI and retry.")
            if st.button("Retry connection"):
                st.rerun()
        st.stop()


def artwork(svg, css_class):
    data = b64encode(svg.encode()).decode()
    return f'<img alt="" class="{css_class}" src="data:image/svg+xml;base64,{data}">'


def heading(title, path):
    icon = artwork(f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none"
      stroke="#087968" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
      <path d="{path}"/></svg>""", "icon")
    return f'<div class="section-title">{icon}{title}</div>'


def machine_form(info):
    sample = info["sample"]
    types = info["machine_types"]
    with st.form("machine"):
        st.html(heading("Machine information", "M3 6H9M13 6H21M3 12H14M18 12H21M3 18H6M10 18H21M9 4V8H13V4ZM14 10V14H18V10ZM6 16V20H10V16Z"))
        values = {"machine_type": st.selectbox("Machine type", types, types.index(sample["machine_type"]))}
        fields = [
            ("machine_age_years", "Machine age (years)", 0.5),
            ("running_hours", "Total running hours", 100.0),
            ("daily_operating_hours", "Daily operating hours", 0.5),
            ("days_since_last_maintenance", "Days since service", 1),
            ("temperature_celsius", "Temperature (°C)", 1.0),
            ("vibration_mm_s", "Vibration (mm/s)", 0.1),
            ("motor_current_amps", "Motor current (A)", 0.1),
            ("previous_failure_count", "Previous failures", 1),
        ]
        for index in range(0, len(fields), 2):
            for col, (key, label, step) in zip(st.columns(2), fields[index:index + 2]):
                values[key] = col.number_input(
                    label, value=sample[key], step=step, min_value=type(step)(0),
                    max_value=24.0 if key == "daily_operating_hours" else None,
                )
        submit = st.form_submit_button("Predict Failure Risk", type="primary", width="stretch")
    if submit:
        st.session_state.pop("assessment", None)
        st.session_state.assessment = (values, api_request("/predict", values))


def forecast():
    assessment = st.session_state.get("assessment")
    sketch = artwork((HERE / "machine.svg").read_text(encoding="utf-8"), "sketch")
    if assessment:
        x, result = assessment
        label = result["predicted_class"]
        title = "Failure predicted" if label else "No failure predicted"
        details = f"""<span class="badge {'flag' if label else ''}">Class {label}</span>
                      <b>{result['failure_score']:.4f}</b> Failure score"""
        summary = f"""<div class="readings">
          <div><strong>{x['temperature_celsius']:g} °C</strong>Temperature</div>
          <div><strong>{x['vibration_mm_s']:g} mm/s</strong>Vibration</div>
          <div><strong>{x['motor_current_amps']:g} A</strong>Current</div>
          <div><strong>{x['days_since_last_maintenance']} days</strong>Since service</div>
          </div><div class="note">Last submission · {escape(x['machine_type'])}</div>"""
    else:
        title = "Ready to predict"
        details = "Review the sample readings or enter your own."
        summary = '<div class="readings">Submit the form to see the class, score and condition summary.</div>'
    st.html(f"""<div class="forecast" role="status">{sketch}
      <div class="forecast-copy"><div class="eyebrow">7-day failure outlook</div>
      <div class="status">{title}</div><div class="scoreline">{details}</div>
      {summary}
      <div class="note">The score is uncalibrated. It does not measure real-world probability.</div>
      </div></div>""")


def importance_chart(importance):
    rows = importance["features"][:5]
    maximum = rows[0]["mean_drop"]
    bars = ""
    for row in rows:
        value = row["mean_drop"]
        bars += f"""<div class="bar-row"><span>{escape(row['label'])}</span>
            <div class="track"><div class="fill" style="width:{100*value/maximum:.2f}%"></div></div>
            <b>{value:.4f}</b></div>"""
    title = heading("Feature importance", "M4 3V21H21M8 6H20M8 11H16M8 16H12")
    st.html(f"""<div class="panel">{title}
      <div class="subtext">Top five inputs by drop in validation average precision</div>
      {bars}<div class="footnote">Each input was shuffled {importance['repeats']} times across
      {importance['rows']:,} validation records. Longer bars show greater influence on the overall ranking.</div></div>""")


def performance(scores):
    title = heading("Model performance", "M2 12H7L10 4L14 20L17 12H22")
    metrics = [("Precision", "precision", ".2%"), ("Recall", "recall", ".2%"),
               ("F1 score", "f1", ".4f"), ("PR-AUC", "pr_auc", ".4f"), ("ROC-AUC", "roc_auc", ".4f")]
    cells = "".join(f'<div class="metric">{label}<b>{scores[key]:{fmt}}</b></div>'
                    for label, key, fmt in metrics)
    (tn, fp), (fn, tp) = scores["confusion_matrix"]
    st.html(f"""<div class="panel">{title}<div class="subtext">Logistic regression ·
      {tn+fp+fn+tp:,} synthetic test records · 0.50 classification threshold</div>
      <div class="metrics">{cells}</div><div class="footnote">The model flagged {tp} of {tp+fn}
      failures and raised {fp} false alarms. For interview use only. Do not base safety decisions on these results.</div></div>""")


info = api_request("/model-info")
logo = artwork("""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 34 34"><rect width="34" height="34" rx="9" fill="#087968"/>
    <path d="M5 18H10L14 9L19 25L23 16H29" stroke="white" stroke-width="2.5" fill="none"
    stroke-linejoin="round" stroke-linecap="round"/></svg>""", "logo")
st.html(f"""<div class="topline">
    <div class="brand">{logo}Linewatch<small>Apparel manufacturing</small></div>
    <div class="chips">Educational prototype · Synthetic data<span class="online">API connected</span></div></div>
    <div class="title-row"><div class="headline" role="heading" aria-level="1">Predictive maintenance</div></div>
    <div class="subtext">Use a machine’s operating readings to assess its failure risk over the next seven days.</div>""")
left, right = st.columns([0.47, 0.53], gap="medium")
with left:
    machine_form(info)
with right:
    forecast()
    importance_chart(info["importance"])
performance(info["performance"])
