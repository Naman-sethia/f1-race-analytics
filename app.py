from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analytics import (
    compute_classification,
    compute_sector_deltas,
    compute_tire_degradation,
    compute_track_dominance,
)
from src.data_loader import (
    HISTORICAL_RACES,
    build_multi_race_summary,
    load_race_dataset,
)
from src.pace_model import train_pace_model

st.set_page_config(
    page_title="F1 Race Analytics Platform",
    page_icon="🏎️",
    layout="wide",
)

st.title("🏎️ Formula 1 Race Analytics Platform")
st.caption(
    "Automated telemetry ingestion, preprocessing, tire-degradation analytics, and predictive pace modeling "
    "(Python · Pandas · NumPy · FastF1 · Scikit-Learn · Streamlit)"
)

with st.sidebar:
    st.header("Session Controls")
    race_labels = [f"{y} — {e}" for y, e, *_ in HISTORICAL_RACES]
    selected_label = st.selectbox("Grand Prix", race_labels, index=0)
    year_str, event_name = selected_label.split(" — ")
    selected_year = int(year_str)

    use_live = st.toggle(
        "Use live FastF1 API (requires internet)",
        value=False,
        help="Downloads real FIA session telemetry & caches locally. Falls back cleanly to demo data if offline.",
    )
    st.divider()
    st.markdown("**8 Interactive Dashboards**")
    st.markdown(
        "1. Race Overview & Classification\n"
        "2. Telemetry Comparison\n"
        "3. Lap-Time Distribution\n"
        "4. Tire Degradation & Strategy\n"
        "5. Sector Performance Delta\n"
        "6. Track Dominance & Speed Traps\n"
        "7. Predictive Pace Model\n"
        "8. Multi-Race Batch Summary (20 Races)"
    )


@st.cache_data(show_spinner="Loading race session telemetry...")
def get_dataset(year: int, event: str, live: bool):
    return load_race_dataset(year=year, event=event, use_live_fastf1=live)


@st.cache_data(show_spinner="Training predictive pace model...")
def get_pace_model(laps):
    return train_pace_model(laps)


@st.cache_data(show_spinner="Processing 20 historical race datasets...")
def get_batch_summary():
    return build_multi_race_summary(limit=20)


dataset = get_dataset(selected_year, event_name, use_live)
laps = dataset.laps
telemetry = dataset.telemetry
clean_laps = laps[laps["IsCleanLap"]]

if dataset.source == "fastf1-live":
    st.success(f"Loaded LIVE FastF1 telemetry for **{dataset.year} {dataset.event} GP**.")
else:
    st.info(
        f"Running in **offline demo mode** ({dataset.year} {dataset.event} GP — "
        f"{len(telemetry):,} telemetry records across {telemetry['Driver'].nunique()} drivers). "
        "Toggle **Use live FastF1 API** in the sidebar to sync real FIA data."
    )

drivers = sorted(laps["Driver"].unique().tolist())
c1, c2 = st.columns(2)
with c1:
    driver_a = st.selectbox("Primary Driver (A)", drivers, index=0)
with c2:
    default_b = 1 if len(drivers) > 1 else 0
    driver_b = st.selectbox("Comparison Driver (B)", drivers, index=default_b)

classification = compute_classification(laps)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Telemetry Records", f"{len(telemetry):,}")
k2.metric("Clean Laps Analyzed", f"{len(clean_laps):,}")
k3.metric("Leader", classification.iloc[0]["Driver"])
k4.metric("Fastest Lap (s)", f"{clean_laps['LapTimeSec'].min():.3f}")

tabs = st.tabs(
    [
        "1. Overview",
        "2. Telemetry",
        "3. Lap Distribution",
        "4. Tire Deg",
        "5. Sector Delta",
        "6. Track Dominance",
        "7. Pace Model",
        "8. 20-Race Summary",
    ]
)

# 1. Race Overview & Classification
with tabs[0]:
    st.subheader(f"{dataset.year} {dataset.event} GP — Classification & Race KPIs")
    st.dataframe(classification, use_container_width=True, hide_index=True)
    fig_gap = px.bar(
        classification,
        x="Driver",
        y="GapToLeaderSec",
        color="Team",
        title="Gap to Race Leader (seconds)",
    )
    st.plotly_chart(fig_gap, use_container_width=True)

# 2. Telemetry Comparison
with tabs[1]:
    st.subheader(f"Distance-Aligned Telemetry: {driver_a} vs {driver_b}")
    tel_ab = telemetry[telemetry["Driver"].isin([driver_a, driver_b])]
    for channel, label in [("Speed", "Speed (km/h)"), ("Throttle", "Throttle (%)"), ("Brake", "Brake (%)")]:
        fig = px.line(
            tel_ab,
            x="Distance",
            y=channel,
            color="Driver",
            title=f"{label} vs Distance (m)",
        )
        fig.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)

# 3. Lap-Time Distribution
with tabs[2]:
    st.subheader("Clean Lap-Time Distribution & Race Consistency")
    fig_box = px.box(
        clean_laps,
        x="Driver",
        y="LapTimeSec",
        color="Team",
        points="outliers",
        title="Clean Lap Time Spread by Driver (seconds)",
    )
    st.plotly_chart(fig_box, use_container_width=True)

    fig_trace = px.line(
        clean_laps[clean_laps["Driver"].isin([driver_a, driver_b])],
        x="LapNumber",
        y="LapTimeSec",
        color="Driver",
        symbol="Compound",
        title=f"Race Pace Evolution: {driver_a} vs {driver_b}",
    )
    st.plotly_chart(fig_trace, use_container_width=True)

# 4. Tire Degradation & Compound Strategy
with tabs[3]:
    st.subheader("Tire Degradation Slope by Compound (Linear Fit)")
    deg_df = compute_tire_degradation(laps)
    st.dataframe(deg_df, use_container_width=True, hide_index=True)

    fig_deg = px.scatter(
        clean_laps[clean_laps["Driver"].isin([driver_a, driver_b])],
        x="TyreLife",
        y="LapTimeSec",
        color="Compound",
        facet_col="Driver",
        title=f"Tyre Life vs Lap Time ({driver_a} & {driver_b})",
    )
    st.plotly_chart(fig_deg, use_container_width=True)

# 5. Sector Performance Delta
with tabs[4]:
    st.subheader(f"Median Clean Sector Delta: {driver_a} vs {driver_b}")
    sec_df = compute_sector_deltas(laps, driver_a, driver_b)
    st.dataframe(sec_df, use_container_width=True, hide_index=True)
    fig_sec = px.bar(
        sec_df,
        x="Sector",
        y="DeltaSec (A-B)",
        color="Faster",
        title=f"Negative = {driver_a} Faster · Positive = {driver_b} Faster",
    )
    st.plotly_chart(fig_sec, use_container_width=True)

# 6. Track Dominance & Speed Traps
with tabs[5]:
    st.subheader(f"Mini-Sector Track Dominance: {driver_a} vs {driver_b}")
    dom_df = compute_track_dominance(telemetry, driver_a, driver_b, bins=20)
    fig_dom = px.bar(
        dom_df,
        x="MiniSector",
        y="SpeedDeltaKph",
        color="FasterDriver",
        title="Average Speed Delta per Mini-Sector (km/h)",
    )
    st.plotly_chart(fig_dom, use_container_width=True)

    fig_trap = px.violin(
        clean_laps,
        x="Driver",
        y="SpeedTrap",
        color="Team",
        box=True,
        title="Speed Trap Distribution (km/h)",
    )
    st.plotly_chart(fig_trap, use_container_width=True)

# 7. Predictive Pace Model
with tabs[6]:
    st.subheader("Predictive Lap-Pace Regression Model (Random Forest)")
    model_res = get_pace_model(laps)
    m1, m2, m3 = st.columns(3)
    m1.metric("MAE (seconds)", f"{model_res.mae:.3f}")
    m2.metric("RMSE (seconds)", f"{model_res.rmse:.3f}")
    m3.metric("R² Score", f"{model_res.r2:.3f}")

    fig_pred = go.Figure()
    fig_pred.add_trace(
        go.Scatter(
            x=model_res.predictions["ActualSec"],
            y=model_res.predictions["PredictedSec"],
            mode="markers",
            name="Test Laps",
            marker=dict(opacity=0.65),
        )
    )
    low = float(model_res.predictions[["ActualSec", "PredictedSec"]].min().min())
    high = float(model_res.predictions[["ActualSec", "PredictedSec"]].max().max())
    fig_pred.add_trace(
        go.Scatter(x=[low, high], y=[low, high], mode="lines", name="Ideal Fit", line=dict(dash="dash"))
    )
    fig_pred.update_layout(
        title="Actual vs Predicted Clean Lap Times (Holdout Test Set)",
        xaxis_title="Actual Lap Time (s)",
        yaxis_title="Predicted Lap Time (s)",
    )
    st.plotly_chart(fig_pred, use_container_width=True)

    fig_fi = px.bar(
        model_res.feature_importance.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        title="Top Model Feature Importances",
    )
    st.plotly_chart(fig_fi, use_container_width=True)

# 8. Multi-Race Historical Summary (20 Datasets)
with tabs[7]:
    st.subheader("Batch Pipeline Summary — 20 Historical Grand Prix Datasets")
    batch_df = get_batch_summary()
    st.dataframe(batch_df, use_container_width=True, hide_index=True)

    csv_bytes = batch_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download 20-Race Summary CSV",
        data=csv_bytes,
        file_name="f1_20_race_summary.csv",
        mime="text/csv",
    )
