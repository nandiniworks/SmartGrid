"""Leakage-free time-series feature engineering.

Every target-derived feature is built from ``target.shift(k)`` with k >= 1, so a
row never sees its own label.  The same function is used for training and for
recursive forecasting (where the last row's target is NaN / predicted).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as cfg


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return timestamp + target + engineered features (rows are NOT dropped)."""
    d = df.reset_index(drop=True)
    ts = pd.to_datetime(d[cfg.TIMESTAMP])
    y = d[cfg.TARGET].astype(float)
    cols: dict[str, pd.Series] = {cfg.TIMESTAMP: ts, cfg.TARGET: y}

    # exogenous drivers ------------------------------------------------------
    for c in cfg.EXOG_COLS:
        cols[c] = d[c].astype(float)
    temp = cols["temperature"]

    # calendar ---------------------------------------------------------------
    hour, dow, month, doy = ts.dt.hour, ts.dt.dayofweek, ts.dt.month, ts.dt.dayofyear
    cols["hour"] = hour
    cols["dayofweek"] = dow
    cols["month"] = month
    cols["dayofyear"] = doy
    cols["weekofyear"] = ts.dt.isocalendar().week.astype(int)
    cols["quarter"] = ts.dt.quarter
    cols["is_weekend"] = (dow >= 5).astype(int)
    cols["is_peak_evening"] = hour.between(17, 21).astype(int)
    cols["is_work_hour"] = (hour.between(8, 18) & (dow < 5) & (cols["is_holiday"] == 0)).astype(int)
    for name, val, period in (("hour", hour, 24), ("dow", dow, 7), ("month", month, 12), ("doy", doy, 365.25)):
        cols[f"{name}_sin"] = np.sin(2 * np.pi * val / period)
        cols[f"{name}_cos"] = np.cos(2 * np.pi * val / period)

    # weather-derived --------------------------------------------------------
    cols["heating_degree"] = (cfg.HDD_BASE - temp).clip(lower=0)
    cols["cooling_degree"] = (temp - cfg.CDD_BASE).clip(lower=0)
    cols["temp_mean_24"] = temp.rolling(24, min_periods=24).mean()
    cols["temp_change_3h"] = temp.diff(3)
    cols["temp_humidity"] = temp * cols["humidity"] / 100.0

    # autoregressive target features (all strictly in the past) ---------------
    for lag in cfg.LAGS:
        cols[f"lag_{lag}"] = y.shift(lag)
    ys = y.shift(1)
    for w in cfg.ROLL_MEAN_WINDOWS:
        cols[f"roll_mean_{w}"] = ys.rolling(w, min_periods=w).mean()
    for w in cfg.ROLL_STD_WINDOWS:
        cols[f"roll_std_{w}"] = ys.rolling(w, min_periods=w).std()
    w = cfg.ROLL_MINMAX_WINDOW
    cols[f"roll_min_{w}"] = ys.rolling(w, min_periods=w).min()
    cols[f"roll_max_{w}"] = ys.rolling(w, min_periods=w).max()
    cols[f"ewm_{cfg.EWM_SPAN}"] = ys.ewm(span=cfg.EWM_SPAN, min_periods=cfg.EWM_SPAN, adjust=False).mean()

    # differences / trend -----------------------------------------------------
    cols["lag_diff_1_24"] = cols["lag_1"] - cols["lag_24"]
    cols["lag_diff_24_168"] = cols["lag_24"] - cols["lag_168"]
    cols["trend_24_168"] = cols["roll_mean_24"] - cols["roll_mean_168"]

    return pd.DataFrame(cols)


def feature_columns(feat_df: pd.DataFrame) -> list[str]:
    return [c for c in feat_df.columns if c not in (cfg.TIMESTAMP, cfg.TARGET)]
