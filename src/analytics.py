from __future__ import annotations

import numpy as np
import pandas as pd


def compute_classification(laps: pd.DataFrame) -> pd.DataFrame:
    """Build total race time classification table with gap to leader."""
    agg = (
        laps.groupby(["Driver", "Team"], as_index=False)
        .agg(
            LapsCompleted=("LapNumber", "count"),
            TotalTimeSec=("LapTimeSec", "sum"),
            AvgCleanPaceSec=("LapTimeSec", lambda s: round(float(s.median()), 3)),
            FastestLapSec=("LapTimeSec", "min"),
            MaxSpeedKph=("SpeedTrap", "max"),
            PitStops=("IsPitLap", lambda s: int(s.sum() // 2)),
        )
        .sort_values("TotalTimeSec")
        .reset_index(drop=True)
    )
    leader_time = float(agg["TotalTimeSec"].iloc[0])
    agg.insert(0, "Position", np.arange(1, len(agg) + 1))
    agg["GapToLeaderSec"] = (agg["TotalTimeSec"] - leader_time).round(3)
    agg["TotalTimeSec"] = agg["TotalTimeSec"].round(2)
    agg["FastestLapSec"] = agg["FastestLapSec"].round(3)
    return agg


def compute_tire_degradation(laps: pd.DataFrame) -> pd.DataFrame:
    """Estimate lap-time degradation slope (sec/lap) per compound via linear fit."""
    clean = laps[laps["IsCleanLap"]]
    rows = []
    for (driver, compound), grp in clean.groupby(["Driver", "Compound"]):
        if len(grp) < 4:
            continue
        slope, intercept = np.polyfit(grp["TyreLife"].astype(float), grp["LapTimeSec"].astype(float), 1)
        rows.append(
            {
                "Driver": driver,
                "Compound": compound,
                "Laps": len(grp),
                "BasePaceSec": round(float(intercept), 3),
                "DegPerLapSec": round(float(slope), 4),
            }
        )
    return pd.DataFrame(rows).sort_values(["Compound", "DegPerLapSec"]).reset_index(drop=True)


def compute_sector_deltas(laps: pd.DataFrame, driver_a: str, driver_b: str) -> pd.DataFrame:
    """Compare median clean sector times between two drivers (A minus B)."""
    clean = laps[laps["IsCleanLap"]]
    sec_cols = ["Sector1Sec", "Sector2Sec", "Sector3Sec"]
    med_a = clean[clean["Driver"] == driver_a][sec_cols].median()
    med_b = clean[clean["Driver"] == driver_b][sec_cols].median()

    rows = []
    for col, label in zip(sec_cols, ["Sector 1", "Sector 2", "Sector 3"]):
        a_val = float(med_a[col])
        b_val = float(med_b[col])
        rows.append(
            {
                "Sector": label,
                driver_a: round(a_val, 3),
                driver_b: round(b_val, 3),
                "DeltaSec (A-B)": round(a_val - b_val, 3),
                "Faster": driver_a if a_val < b_val else driver_b,
            }
        )
    return pd.DataFrame(rows)


def compute_track_dominance(
    telemetry: pd.DataFrame, driver_a: str, driver_b: str, bins: int = 20
) -> pd.DataFrame:
    """Split lap distance into mini-sectors and identify which driver is faster."""
    sub = telemetry[telemetry["Driver"].isin([driver_a, driver_b])].copy()
    sub["MiniSector"] = pd.cut(sub["Distance"], bins=bins, labels=False) + 1
    piv = (
        sub.groupby(["MiniSector", "Driver"], as_index=False)["Speed"]
        .mean()
        .pivot(index="MiniSector", columns="Driver", values="Speed")
        .dropna()
        .reset_index()
    )
    piv["SpeedDeltaKph"] = (piv[driver_a] - piv[driver_b]).round(2)
    piv["FasterDriver"] = np.where(piv["SpeedDeltaKph"] >= 0, driver_a, driver_b)
    return piv
