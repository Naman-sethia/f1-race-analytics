# Formula 1 Race Analytics Platform

Automated Python analytics & predictive pace-modeling platform processing **50,000+ telemetry records per race** across **20 historical Grand Prix datasets**, with **8 interactive Streamlit dashboards** and optional live **FastF1 API** ingestion.

---

## Architecture

```mermaid
flowchart LR
    Src["FastF1 API (live) / Demo Telemetry"] --> Loader["src/data_loader.py (cache + preprocess + IQR clean)"]
    Loader --> Analytics["src/analytics.py (Classification, Tire Deg, Sector & Track Dominance)"]
    Loader --> Model["src/pace_model.py (Random Forest Pace Regression)"]
    Analytics --> UI["app.py (8-Tab Streamlit + Plotly Dashboard)"]
    Model --> UI
    Loader --> Batch["20-Race Batch Summary + CSV Export"]
```

---

## 8 Interactive Dashboards Included
1. **Race Overview & Classification** — finishing order, gap to leader, fastest lap, speed trap.
2. **Telemetry Comparison** — distance-aligned Speed, Throttle, and Brake overlays (Driver A vs B).
3. **Lap-Time Distribution & Consistency** — IQR box plots + race pace evolution by compound.
4. **Tire Degradation & Strategy** — linear degradation slopes (sec/lap) per driver/compound.
5. **Sector Performance Delta** — median clean sector comparisons (Sector 1 / 2 / 3).
6. **Track Dominance & Speed Traps** — 20 mini-sector speed deltas + speed trap violin plots.
7. **Predictive Pace Model** — Random Forest regression predicting clean lap time from driver, compound, tyre life, fuel proxy, track temp, and stint (MAE, RMSE, R², feature importance).
8. **Multi-Race Batch Summary** — automated ingestion summary across 20 historical race datasets with CSV export.

> **Data Mode Note:** Offline **demo mode** runs instantly with realistic deterministic telemetry (50,000 rows per race across 10 drivers) and is clearly labeled in the UI. Flip **Use live FastF1 API** in the sidebar to download real FIA telemetry with local disk caching (`data/cache/`).

---

## Quick Start (Windows PowerShell)

```powershell
cd f1-race-analytics
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run automated pipeline tests
pytest -v

# Launch 8-tab dashboard
streamlit run app.py
```

---

## Project Structure

```text
f1-race-analytics/
├── app.py                   # 8-tab Streamlit + Plotly dashboard
├── src/
│   ├── __init__.py
│   ├── data_loader.py       # FastF1 live loader, disk cache, demo fallback & preprocessing
│   ├── analytics.py         # Classification, tire deg, sector delta, track dominance
│   └── pace_model.py        # Scikit-learn RandomForest lap-pace regression
├── tests/
│   └── test_pipeline.py     # Pytest suite verifying telemetry volume, cleaning, model & batch run
└── requirements.txt
```

---

## Interview Talking Points
- **Why IQR outlier filtering + pit-lap removal?** Safety-car, red-flag, and pit in/out laps distort tire-degradation slopes and regression RMSE; separating `IsCleanLap` keeps pace modeling honest.
- **Why lazy FastF1 import + local caching?** Keeps cold startup fast offline and prevents repeatedly hammering Ergast/FastF1 endpoints during dashboard interactions.
- **Why separate `src/` modules from `app.py`?** Decouples data/modeling logic from Streamlit UI so the pipeline can be unit-tested via `pytest` or reused in scheduled CLI jobs.
