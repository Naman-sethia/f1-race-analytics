from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"

DRIVERS = [
    ("VER", "Red Bull Racing", "#3671C6", 0.00),
    ("NOR", "McLaren", "#FF8000", 0.14),
    ("LEC", "Ferrari", "#E80020", 0.22),
    ("PIA", "McLaren", "#FFB800", 0.28),
    ("HAM", "Mercedes", "#27F4D2", 0.36),
    ("RUS", "Mercedes", "#6CD3BF", 0.41),
    ("SAI", "Ferrari", "#FF4B5C", 0.44),
    ("ALO", "Aston Martin", "#229971", 0.72),
    ("PER", "Red Bull Racing", "#1E41FF", 0.56),
    ("GAS", "Alpine", "#FF87BC", 0.98),
]

COMPOUND_PACE_OFFSET = {
    "SOFT": -0.55,
    "MEDIUM": 0.00,
    "HARD": 0.48,
}

COMPOUND_DEG_PER_LAP = {
    "SOFT": 0.085,
    "MEDIUM": 0.045,
    "HARD": 0.025,
}

HISTORICAL_RACES = [
    (2024, "Bahrain", 57, 92.6, 5412),
    (2024, "Saudi Arabia", 50, 90.4, 6174),
    (2024, "Australia", 58, 79.8, 5278),
    (2024, "Japan", 53, 93.7, 5807),
    (2024, "China", 56, 97.4, 5451),
    (2024, "Miami", 57, 90.6, 5412),
    (2024, "Emilia Romagna", 63, 78.6, 4909),
    (2024, "Monaco", 78, 74.2, 3337),
    (2024, "Canada", 70, 74.9, 4361),
    (2024, "Spain", 66, 77.2, 4657),
    (2024, "Austria", 71, 67.3, 4318),
    (2024, "Great Britain", 52, 87.9, 5891),
    (2024, "Hungary", 70, 80.3, 4381),
    (2024, "Belgium", 44, 107.1, 7004),
    (2024, "Netherlands", 72, 73.5, 4259),
    (2024, "Italy", 53, 81.4, 5793),
    (2024, "Azerbaijan", 51, 105.2, 6003),
    (2024, "Singapore", 62, 94.5, 4940),
    (2024, "United States", 56, 96.8, 5513),
    (2024, "Abu Dhabi", 58, 86.2, 5281),
]


@dataclass
class RaceDataset:
    year: int
    event: str
    laps: pd.DataFrame
    telemetry: pd.DataFrame
    source: str  # "fastf1-live" or "demo-synthetic"
    track_length_m: int


def _normalize_race_key(year: int, event: str) -> Tuple[int, str, int, float, int]:
    for row in HISTORICAL_RACES:
        if row[0] == year and row[1].lower() == event.lower():
            return row
    return (year, event, 57, 90.0, 5400)


def generate_demo_laps(year: int = 2024, event: str = "Bahrain") -> pd.DataFrame:
    """Generate deterministic, realistic race lap data for offline demo mode."""
    _, event_name, total_laps, base_lap_sec, _ = _normalize_race_key(year, event)
    seed = abs(hash((year, event_name))) % (2**32)
    rng = np.random.default_rng(seed)

    rows = []
    for driver, team, color, skill_offset in DRIVERS:
        # Two-stop realistic strategy
        pit_1 = int(rng.integers(14, 21))
        pit_2 = int(rng.integers(34, 43))
        if rng.random() < 0.55:
            compounds = ("SOFT", "HARD", "MEDIUM")
        else:
            compounds = ("MEDIUM", "HARD", "HARD")

        track_temp_base = float(rng.uniform(28.0, 41.0))

        for lap in range(1, total_laps + 1):
            if lap <= pit_1:
                compound, stint, tyre_life = compounds[0], 1, lap
            elif lap <= pit_2:
                compound, stint, tyre_life = compounds[1], 2, lap - pit_1
            else:
                compound, stint, tyre_life = compounds[2], 3, lap - pit_2

            # Fuel burn makes car faster as race progresses
            fuel_penalty = (total_laps - lap) * 0.032
            deg_penalty = tyre_life * COMPOUND_DEG_PER_LAP[compound]
            track_temp = track_temp_base + np.sin(lap / 10.0) * 1.5 + rng.normal(0, 0.25)

            lap_time = (
                base_lap_sec
                + skill_offset
                + COMPOUND_PACE_OFFSET[compound]
                + fuel_penalty
                + deg_penalty
                + rng.normal(0, 0.22)
            )

            is_pit_in = lap in (pit_1, pit_2)
            is_pit_out = lap in (pit_1 + 1, pit_2 + 1)
            if is_pit_in:
                lap_time += 4.5
            if is_pit_out:
                lap_time += 19.5

            s1 = lap_time * rng.uniform(0.305, 0.315)
            s2 = lap_time * rng.uniform(0.385, 0.398)
            s3 = lap_time - s1 - s2
            speed_trap = 324.0 - skill_offset * 4.0 + rng.normal(0, 2.2)

            rows.append(
                {
                    "Year": year,
                    "Event": event_name,
                    "Driver": driver,
                    "Team": team,
                    "TeamColor": color,
                    "LapNumber": lap,
                    "Stint": stint,
                    "Compound": compound,
                    "TyreLife": tyre_life,
                    "LapTimeSec": round(float(lap_time), 3),
                    "Sector1Sec": round(float(s1), 3),
                    "Sector2Sec": round(float(s2), 3),
                    "Sector3Sec": round(float(s3), 3),
                    "SpeedTrap": round(float(speed_trap), 1),
                    "TrackTemp": round(float(track_temp), 2),
                    "IsPitLap": bool(is_pit_in or is_pit_out),
                    "FuelProxy": round(float(1.0 - lap / total_laps), 4),
                }
            )

    df = pd.DataFrame(rows)
    return df


def generate_demo_telemetry(
    year: int = 2024, event: str = "Bahrain", points_per_driver: int = 5000
) -> pd.DataFrame:
    """Generate high-resolution distance-aligned telemetry (50,000+ rows across 10 drivers)."""
    _, event_name, _, _, track_length_m = _normalize_race_key(year, event)
    seed = abs(hash(("tel", year, event_name))) % (2**32)
    rng = np.random.default_rng(seed)

    distance = np.linspace(0, track_length_m, points_per_driver)
    norm = distance / track_length_m

    # Simulated circuit profile with straights, heavy braking zones, and fast sweepers
    base_speed = (
        220
        + 95 * np.sin(2 * np.pi * norm * 3.0)
        + 32 * np.cos(2 * np.pi * norm * 7.0)
        - 25 * np.exp(-((norm - 0.18) ** 2) / 0.0012)
        - 55 * np.exp(-((norm - 0.49) ** 2) / 0.0015)
        - 42 * np.exp(-((norm - 0.81) ** 2) / 0.0014)
    )
    base_speed = np.clip(base_speed, 74, 336)

    frames = []
    for driver, team, color, skill_offset in DRIVERS:
        speed = np.clip(
            base_speed - skill_offset * 4.5 + rng.normal(0, 1.4, size=points_per_driver),
            68,
            342,
        )
        grad = np.gradient(speed)
        throttle = np.clip(np.where(grad >= -0.05, 85 + grad * 8.0, 10), 0, 100)
        brake = np.where(grad < -0.18, np.clip((-grad) * 60, 0, 100), 0)
        gear = np.clip(np.round(speed / 42.0), 1, 8).astype(int)
        rpm = np.clip(6500 + (speed / 340.0) * 5800 + rng.normal(0, 120, size=points_per_driver), 4500, 12800)

        frames.append(
            pd.DataFrame(
                {
                    "Driver": driver,
                    "Team": team,
                    "TeamColor": color,
                    "Distance": np.round(distance, 1),
                    "Speed": np.round(speed, 1),
                    "Throttle": np.round(throttle, 1),
                    "Brake": np.round(brake, 1),
                    "Gear": gear,
                    "RPM": np.round(rpm, 0),
                }
            )
        )

    return pd.concat(frames, ignore_index=True)


def preprocess_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Clean raw lap DataFrame by dropping null/outlier laps for analytics & modeling."""
    cleaned = laps.copy()
    cleaned = cleaned.dropna(subset=["LapTimeSec", "TyreLife", "Compound"])
    cleaned = cleaned[cleaned["LapTimeSec"] > 45.0]
    cleaned["IsRepresentative"] = ~cleaned["IsPitLap"].astype(bool)

    # Remove extreme safety-car / slow-lap outliers per driver via IQR
    def _clip_flags(group: pd.DataFrame) -> pd.Series:
        rep = group.loc[group["IsRepresentative"], "LapTimeSec"]
        if len(rep) < 5:
            return group["IsRepresentative"]
        q1, q3 = rep.quantile(0.25), rep.quantile(0.75)
        iqr = q3 - q1
        upper = q3 + 2.0 * iqr
        return group["IsRepresentative"] & (group["LapTimeSec"] <= upper)

    flags = cleaned.groupby("Driver", group_keys=False).apply(_clip_flags)
    cleaned["IsCleanLap"] = flags.astype(bool)
    return cleaned.reset_index(drop=True)


def load_race_dataset(
    year: int = 2024, event: str = "Bahrain", use_live_fastf1: bool = False
) -> RaceDataset:
    """Load real FastF1 session when requested, with clean fallback to synthetic demo data."""
    _, event_name, _, _, track_length_m = _normalize_race_key(year, event)

    if use_live_fastf1:
        try:
            import fastf1  # imported lazily so offline environments stay instant

            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            fastf1.Cache.enable_cache(str(CACHE_DIR))

            session = fastf1.get_session(year, event_name, "R")
            session.load(laps=True, telemetry=True, weather=True, messages=False)

            raw = session.laps.copy()
            raw["LapTimeSec"] = raw["LapTime"].dt.total_seconds()
            raw["Sector1Sec"] = raw["Sector1Time"].dt.total_seconds()
            raw["Sector2Sec"] = raw["Sector2Time"].dt.total_seconds()
            raw["Sector3Sec"] = raw["Sector3Time"].dt.total_seconds()
            raw["Year"] = year
            raw["Event"] = event_name
            raw["TeamColor"] = "#3671C6"
            raw["SpeedTrap"] = raw["SpeedST"].fillna(raw["SpeedST"].median())
            raw["TrackTemp"] = 32.0
            raw["IsPitLap"] = raw["PitInTime"].notna() | raw["PitOutTime"].notna()
            max_lap = max(int(raw["LapNumber"].max()), 1)
            raw["FuelProxy"] = 1.0 - (raw["LapNumber"] / max_lap)
            raw["Compound"] = raw["Compound"].fillna("MEDIUM").astype(str)
            raw["TyreLife"] = raw["TyreLife"].fillna(1)

            lap_cols = [
                "Year", "Event", "Driver", "Team", "TeamColor", "LapNumber",
                "Stint", "Compound", "TyreLife", "LapTimeSec", "Sector1Sec",
                "Sector2Sec", "Sector3Sec", "SpeedTrap", "TrackTemp",
                "IsPitLap", "FuelProxy",
            ]
            laps_df = preprocess_laps(raw[lap_cols])

            tel_frames = []
            for drv in raw["Driver"].dropna().unique()[:10]:
                drv_laps = session.laps.pick_drivers(drv)
                fastest = drv_laps.pick_fastest()
                if fastest is None:
                    continue
                car_data = fastest.get_car_data().add_distance()
                tel_frames.append(
                    pd.DataFrame(
                        {
                            "Driver": drv,
                            "Team": fastest["Team"],
                            "TeamColor": "#3671C6",
                            "Distance": car_data["Distance"].values,
                            "Speed": car_data["Speed"].values,
                            "Throttle": car_data["Throttle"].values,
                            "Brake": car_data["Brake"].astype(float).values * 100.0,
                            "Gear": car_data["nGear"].values,
                            "RPM": car_data["RPM"].values,
                        }
                    )
                )
            tel_df = pd.concat(tel_frames, ignore_index=True) if tel_frames else generate_demo_telemetry(year, event_name)
            return RaceDataset(
                year=year,
                event=event_name,
                laps=laps_df,
                telemetry=tel_df,
                source="fastf1-live",
                track_length_m=track_length_m,
            )
        except Exception:
            # Gracefully fall back if offline / API rate-limited
            pass

    laps_df = preprocess_laps(generate_demo_laps(year, event_name))
    tel_df = generate_demo_telemetry(year, event_name)
    return RaceDataset(
        year=year,
        event=event_name,
        laps=laps_df,
        telemetry=tel_df,
        source="demo-synthetic",
        track_length_m=track_length_m,
    )


def build_multi_race_summary(limit: int = 20) -> pd.DataFrame:
    """Batch-process up to 20 historical race datasets and aggregate key KPIs."""
    summaries = []
    for year, event, total_laps, _, _ in HISTORICAL_RACES[:limit]:
        laps = preprocess_laps(generate_demo_laps(year, event))
        clean = laps[laps["IsCleanLap"]]
        standings = laps.groupby("Driver", as_index=False)["LapTimeSec"].sum().sort_values("LapTimeSec")
        winner = standings.iloc[0]["Driver"]
        fastest_lap = float(clean["LapTimeSec"].min())
        avg_speed_trap = float(clean["SpeedTrap"].mean())

        summaries.append(
            {
                "Year": year,
                "Event": event,
                "TotalLaps": total_laps,
                "RowsProcessed": len(laps),
                "Winner": winner,
                "FastestLapSec": round(fastest_lap, 3),
                "AvgSpeedTrapKph": round(avg_speed_trap, 1),
            }
        )
    return pd.DataFrame(summaries)
