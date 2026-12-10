"""Streamlit fleet dashboard.

Replays the test period (Oct–Dec 2015) as if it were live: pick a moment in
time, the dashboard sends the last 24h of data for every machine to the
prediction API and shows the results.

Run:  streamlit run dashboard/app.py   (the API must be running; set PDM_API_URL if it is not on localhost:8000)
"""

from __future__ import annotations

import json
from datetime import time

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from pdm.client import ApiClient, build_request
from pdm.config import (
    CLASSES,
    COMPONENTS,
    FIGURES_DIR,
    HORIZON_H,
    METRICS_PATH,
    SENSORS,
    TEST_END,
    TEST_START,
)
from pdm.data import load_all

st.set_page_config(page_title="Fleet health", layout="wide")

RISK_COLORS = {"high": "#d62728", "medium": "#ff7f0e", "low": "#2ca02c"}


# --- Data -------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading raw data ...")
def get_data():
    return load_all()


@st.cache_data(show_spinner="Scoring the fleet ...")
def score_fleet(at: pd.Timestamp, base_url: str) -> pd.DataFrame:
    data = get_data()
    payloads = [build_request(data, m, at) for m in data.machines["machineID"]]
    preds = ApiClient(base_url).predict_batch(payloads)
    rows = []
    for p in preds:
        rows.append({
            "machineID": p["machineID"],
            "failure_probability": p["failure_probability"],
            "predicted_class": p["predicted_class"],
            "most_likely_component": p["explained_class"],
            "alert": p["alert"],
            **{f"p_{c}": p["probabilities"][c] for c in CLASSES},
            "_raw": json.dumps(p),
        })
    return pd.DataFrame(rows)


def actual_failures(data, at: pd.Timestamp) -> pd.DataFrame:
    """Ground truth for the replay: failures in (at, at + 24h]."""
    f = data.failures
    window = f[(f["datetime"] > at) & (f["datetime"] <= at + pd.Timedelta(hours=HORIZON_H))]
    return window.groupby("machineID")["failure"].first().rename("actual_next_24h")


def risk_level(p: float, threshold: float) -> str:
    if p >= threshold:
        return "high"
    return "medium" if p >= 0.5 * threshold else "low"


# --- Sidebar ------------------------------------------------------------------------

client = ApiClient()
st.sidebar.title("Fleet health")
st.sidebar.caption("Predicts which component will fail in the next 24 hours.")

try:
    health = client.health()
except requests.RequestException:
    st.error(f"Cannot reach the prediction API at {client.base_url}. Start it with `make api` "
             "or `docker compose up`, or set PDM_API_URL.")
    st.stop()
if not health["model_loaded"]:
    st.error("The API is running but no model is loaded. Train and register a model first (`make train`).")
    st.stop()
st.sidebar.success(f"API online · model v{health['model_version']}")

data = get_data()
first_day = (TEST_START + pd.Timedelta(days=1)).date()
last_day = (TEST_END - pd.Timedelta(days=1)).date()
day = st.sidebar.date_input("Replay date (test period)", value=pd.Timestamp("2015-10-17").date(),
                            min_value=first_day, max_value=last_day)
hour = st.sidebar.selectbox("Hour", [time(h) for h in range(0, 24, 3)], index=0,
                            format_func=lambda t: t.strftime("%H:%M"))
at = pd.Timestamp.combine(day, hour)
st.sidebar.write(f"Predicting failures in **{at:%Y-%m-%d %H:%M} → +{HORIZON_H}h**")

page = st.sidebar.radio("View", ["Fleet", "Machine", "Model"])

info = client.model_info()
threshold = info["alert_threshold"]


# --- Fleet view ---------------------------------------------------------------------

def fleet_view():
    st.header("Fleet overview")
    fleet = score_fleet(at, client.base_url)
    truth = actual_failures(data, at)
    fleet = fleet.join(truth, on="machineID").fillna({"actual_next_24h": "none"})
    fleet["risk"] = [risk_level(p, threshold) for p in fleet["failure_probability"]]
    fleet = fleet.sort_values("failure_probability", ascending=False).reset_index(drop=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Machines", len(fleet))
    c2.metric("Alerts", int(fleet["alert"].sum()))
    c3.metric("Actual failures next 24h", int((fleet["actual_next_24h"] != "none").sum()))
    caught = ((fleet["actual_next_24h"] != "none") & fleet["alert"]).sum()
    c4.metric("Caught by an alert", int(caught))

    fig = px.bar(
        fleet.head(30), x=fleet.head(30)["machineID"].astype(str), y="failure_probability",
        color="risk", color_discrete_map=RISK_COLORS, hover_data=["most_likely_component", "actual_next_24h"],
        labels={"x": "machine", "failure_probability": "P(failure in 24h)"},
        title="30 machines with the highest risk",
    )
    fig.add_hline(y=threshold, line_dash="dash", annotation_text="alert threshold")
    # Machine IDs are labels, not numbers: keep the bars in risk order.
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=fleet.head(30)["machineID"].astype(str))
    fig.update_layout(height=360, margin=dict(t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)

    table = fleet[["machineID", "risk", "failure_probability", "predicted_class",
                   "most_likely_component", "actual_next_24h"]]

    def color_risk(val):
        return f"background-color: {RISK_COLORS[val]}; color: white" if val in RISK_COLORS else ""

    st.dataframe(
        table.style.map(color_risk, subset=["risk"]).format({"failure_probability": "{:.3f}"}),
        use_container_width=True, hide_index=True, height=420,
    )
    st.caption("`actual_next_24h` is the ground truth from the historical data, shown because this is a replay.")


# --- Machine view -------------------------------------------------------------------

def machine_view():
    st.header("Machine detail")
    machine_id = st.selectbox("Machine", data.machines["machineID"].tolist(), index=0)
    span = st.radio("Sensor history", ["24h", "7d"], horizontal=True)
    hours = 24 if span == "24h" else 24 * 7

    pred = client.predict(build_request(data, machine_id, at))
    meta = data.machines.set_index("machineID").loc[machine_id]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model / age", f"{meta['model']} / {meta['age']}y")
    c2.metric("P(failure in 24h)", f"{pred['failure_probability']:.3f}")
    c3.metric("Prediction", pred["predicted_class"])
    c4.metric("Alert", "YES" if pred["alert"] else "no")

    left, right = st.columns([3, 2])
    with left:
        tel = data.telemetry[
            (data.telemetry["machineID"] == machine_id)
            & (data.telemetry["datetime"] > at - pd.Timedelta(hours=hours))
            & (data.telemetry["datetime"] <= at)
        ]
        means = data.telemetry[SENSORS].mean()
        tabs = st.tabs(SENSORS)
        for tab, sensor in zip(tabs, SENSORS):
            with tab:
                fig = go.Figure(go.Scatter(x=tel["datetime"], y=tel[sensor], mode="lines", name=sensor))
                fig.add_hline(y=means[sensor], line_dash="dot", annotation_text="fleet mean")
                fig.update_layout(height=280, margin=dict(t=20, b=10), yaxis_title=sensor)
                st.plotly_chart(fig, use_container_width=True)

        errs = data.errors[
            (data.errors["machineID"] == machine_id)
            & (data.errors["datetime"] > at - pd.Timedelta(hours=hours))
            & (data.errors["datetime"] <= at)
        ]
        st.subheader(f"Errors (last {span})")
        if errs.empty:
            st.write("No errors.")
        else:
            st.dataframe(errs[["datetime", "errorID"]], hide_index=True, use_container_width=True)

    with right:
        probs = pd.DataFrame({"class": list(pred["probabilities"]), "probability": list(pred["probabilities"].values())})
        fig = px.bar(probs, x="class", y="probability", title="Predicted probabilities", range_y=[0, 1])
        fig.update_layout(height=280, margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

        maint = data.maint[(data.maint["machineID"] == machine_id) & (data.maint["datetime"] <= at)]
        last = maint.groupby("comp")["datetime"].max().reindex(COMPONENTS)
        st.subheader("Days since replacement")
        st.dataframe(
            pd.DataFrame({"component": COMPONENTS, "days": ((at - last).dt.total_seconds() / 86400).round(1).values}),
            hide_index=True, use_container_width=True,
        )

        st.subheader(f"Top reasons for {pred['explained_class']}")
        reasons = pd.DataFrame(pred["top_reasons"])
        fig = px.bar(reasons[::-1], x="shap", y="feature", orientation="h",
                     hover_data=["value"], labels={"shap": "SHAP (log-odds)"})
        fig.update_layout(height=260, margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)


# --- Model view ---------------------------------------------------------------------

def model_view():
    st.header("Model performance (test set, Oct–Dec 2015)")
    st.write(f"`{info['name']}` version **{info['version']}** (alias `{info['alias']}`), "
             f"alert threshold on P(any failure) = **{threshold:.3f}**")

    m = info["test_metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Macro F1", f"{m.get('macro_f1', float('nan')):.3f}")
    c2.metric("Macro F1 (components)", f"{m.get('macro_f1_components', float('nan')):.3f}")
    c3.metric("Alert precision", f"{m.get('alert_precision', float('nan')):.3f}")
    c4.metric("Alert recall", f"{m.get('alert_recall', float('nan')):.3f}")

    per_class = pd.DataFrame([
        {"class": c, **{k: m.get(f"{c}_{k}") for k in ("precision", "recall", "f1", "pr_auc")}}
        for c in CLASSES
    ])
    st.dataframe(per_class.round(3), hide_index=True, use_container_width=True)

    if METRICS_PATH.exists():
        report = json.loads(METRICS_PATH.read_text())
        base = report["test"]["baseline"]
        st.caption(f"Logistic regression baseline: macro F1 {base['macro_f1']:.3f}, "
                   f"alert precision {base['alert']['precision']:.3f} / recall {base['alert']['recall']:.3f}")

    left, right = st.columns(2)
    for col, name in ((left, "confusion_matrix_test.png"), (right, "pr_curves_test.png")):
        path = FIGURES_DIR / name
        if path.exists():
            col.image(str(path), use_column_width=True)


{"Fleet": fleet_view, "Machine": machine_view, "Model": model_view}[page]()
