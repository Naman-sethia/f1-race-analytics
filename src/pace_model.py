from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


@dataclass
class PaceModelResult:
    mae: float
    rmse: float
    r2: float
    predictions: pd.DataFrame
    feature_importance: pd.DataFrame
    metrics: Dict[str, float]


def train_pace_model(laps: pd.DataFrame) -> PaceModelResult:
    """Train a predictive lap-time regression model on clean race laps."""
    clean = laps[laps["IsCleanLap"]].copy()
    feature_cols = ["Driver", "Compound", "TyreLife", "FuelProxy", "TrackTemp", "Stint"]
    target_col = "LapTimeSec"

    X = clean[feature_cols]
    y = clean[target_col].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["Driver", "Compound"]),
            ("num", "passthrough", ["TyreLife", "FuelProxy", "TrackTemp", "Stint"]),
        ]
    )

    model = Pipeline(
        steps=[
            ("prep", preprocessor),
            (
                "reg",
                RandomForestRegressor(
                    n_estimators=160,
                    max_depth=12,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    mae = float(mean_absolute_error(y_test, preds))
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    r2 = float(r2_score(y_test, preds))

    pred_df = X_test[["Driver", "Compound", "TyreLife"]].copy()
    pred_df["ActualSec"] = y_test.values
    pred_df["PredictedSec"] = np.round(preds, 3)
    pred_df["ResidualSec"] = np.round(pred_df["ActualSec"] - pred_df["PredictedSec"], 3)

    names = model.named_steps["prep"].get_feature_names_out()
    importances = model.named_steps["reg"].feature_importances_
    fi_df = (
        pd.DataFrame({"Feature": names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(12)
        .reset_index(drop=True)
    )

    return PaceModelResult(
        mae=round(mae, 3),
        rmse=round(rmse, 3),
        r2=round(r2, 3),
        predictions=pred_df.reset_index(drop=True),
        feature_importance=fi_df,
        metrics={"mae": round(mae, 3), "rmse": round(rmse, 3), "r2": round(r2, 3)},
    )
