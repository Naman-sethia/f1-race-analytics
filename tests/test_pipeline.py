from src.analytics import (
    compute_classification,
    compute_sector_deltas,
    compute_tire_degradation,
    compute_track_dominance,
)
from src.data_loader import (
    build_multi_race_summary,
    generate_demo_laps,
    generate_demo_telemetry,
    load_race_dataset,
    preprocess_laps,
)
from src.pace_model import train_pace_model


def test_demo_telemetry_volume():
    tel = generate_demo_telemetry(2024, "Bahrain", points_per_driver=5000)
    assert len(tel) == 50000
    assert tel["Driver"].nunique() == 10
    assert {"Distance", "Speed", "Throttle", "Brake", "Gear", "RPM"}.issubset(tel.columns)


def test_preprocess_filters_pit_laps():
    raw = generate_demo_laps(2024, "Bahrain")
    cleaned = preprocess_laps(raw)
    assert len(cleaned) == len(raw)
    assert cleaned["IsCleanLap"].sum() < len(cleaned)
    assert cleaned.loc[cleaned["IsPitLap"], "IsCleanLap"].sum() == 0


def test_analytics_functions():
    ds = load_race_dataset(2024, "Bahrain", use_live_fastf1=False)
    cls = compute_classification(ds.laps)
    assert cls.iloc[0]["Position"] == 1
    assert cls.iloc[0]["GapToLeaderSec"] == 0.0

    deg = compute_tire_degradation(ds.laps)
    assert not deg.empty
    assert {"Driver", "Compound", "DegPerLapSec"}.issubset(deg.columns)

    sec = compute_sector_deltas(ds.laps, "VER", "NOR")
    assert len(sec) == 3

    dom = compute_track_dominance(ds.telemetry, "VER", "NOR", bins=20)
    assert len(dom) == 20


def test_pace_model_quality():
    ds = load_race_dataset(2024, "Bahrain", use_live_fastf1=False)
    res = train_pace_model(ds.laps)
    assert res.mae < 1.0
    assert res.r2 > 0.7
    assert not res.feature_importance.empty


def test_batch_20_races():
    summary = build_multi_race_summary(limit=20)
    assert len(summary) == 20
    assert summary["RowsProcessed"].sum() > 5000
