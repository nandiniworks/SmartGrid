"""Central configuration: paths, column names and modelling constants.

Paths are resolved lazily so that tests / Docker can relocate the whole project
with the ``SMARTGRID_HOME`` environment variable.
"""
from __future__ import annotations

import os
from pathlib import Path

VERSION = "3.0.0"
PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def root() -> Path:
    return Path(os.getenv("SMARTGRID_HOME", PACKAGE_ROOT)).resolve()


def data_dir() -> Path:
    return root() / "data"


def raw_data_path() -> Path:
    return data_dir() / "raw" / "sample_energy.csv"


def processed_path() -> Path:
    return data_dir() / "processed" / "processed_energy.csv"


def models_dir() -> Path:
    return root() / "models"


def reports_dir() -> Path:
    return root() / "reports"


def images_dir() -> Path:
    return root() / "docs" / "images"


# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
TIMESTAMP = "timestamp"
TARGET = "energy_kwh"
WEATHER_COLS = ["temperature", "humidity", "wind_speed", "solar_radiation"]
EXOG_COLS = WEATHER_COLS + ["is_holiday"]
REQUIRED_COLS = [TIMESTAMP, TARGET] + WEATHER_COLS  # is_holiday is optional (defaults to 0)

# --------------------------------------------------------------------------- #
# Feature engineering
# --------------------------------------------------------------------------- #
LAGS = (1, 2, 3, 6, 12, 24, 48, 168)
ROLL_MEAN_WINDOWS = (3, 6, 24, 168)
ROLL_STD_WINDOWS = (24, 168)
ROLL_MINMAX_WINDOW = 24
EWM_SPAN = 24
HDD_BASE = 18.0  # heating degree base (deg C)
CDD_BASE = 22.0  # cooling degree base (deg C)
MIN_CONTEXT = 169  # rows needed to compute every lag / rolling feature
TAIL_ROWS = 240  # rows kept in memory during recursive forecasting

# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
SEED = 42
TEST_DAYS = 60
CV_SPLITS = 3
MODEL_NAMES = ("random_forest", "xgboost", "lightgbm")
MODEL_LABELS = {
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "seasonal_naive_168": "Seasonal naive (t-168h)",
    "naive_24": "Naive (t-24h)",
}
MAX_FORECAST_HOURS = 336
