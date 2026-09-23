"""Recursive multi-step forecasting (next 24 h / 7 days).

Future *weather* is unknown, so it is approximated by a month x hour
climatology plus a decaying anomaly (recent deviation from normal).  A
``temp_offset`` lets users run "what if it is +3 C hotter" scenarios.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pandas as pd

from . import config as cfg
from .features import make_features

_ANOMALY_COLS = ["temperature", "humidity", "wind_speed"]


@contextmanager
def _single_thread(model):
    """Single-row predictions are much faster without joblib / thread overhead."""
    old = None
    try:
        old = model.get_params().get("n_jobs", None)
        if old is not None:
            model.set_params(n_jobs=1)
    except Exception:
        old = None
    try:
        yield
    finally:
        if old is not None:
            model.set_params(n_jobs=old)


def _expected_weather(ts: pd.Series, clim: pd.DataFrame, hour_clim: pd.DataFrame) -> pd.DataFrame:
    keys = pd.DataFrame({"month": ts.dt.month.to_numpy(), "hour": ts.dt.hour.to_numpy()})
    out = keys.merge(clim.reset_index(), on=["month", "hour"], how="left")
    for c in cfg.WEATHER_COLS:
        out[c] = out[c].fillna(out["hour"].map(hour_clim[c]))
    return out[cfg.WEATHER_COLS]


import json
import logging
import urllib.request
from typing import Any

_log = logging.getLogger("smartgrid.forecast")


def fetch_live_open_meteo_weather(lat: float, lon: float, horizon_hours: int = 24) -> pd.DataFrame | None:
    """Fetch real-world Numerical Weather Predictions (NWP) from Open-Meteo API.

    Returns DataFrame with [timestamp, temperature, humidity, wind_speed, solar_radiation]
    or None if offline / failed.
    """
    try:
        url = (
            f"https://api.open-meteo.com/v1/forecast?"
            f"latitude={lat}&longitude={lon}&hourly=temperature_2m,relative_humidity_2m,"
            f"wind_speed_10m,direct_normal_irradiance&forecast_days={min(14, max(1, (horizon_hours // 24) + 1))}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "SmartGrid-AI/3.0"})
        with urllib.request.urlopen(req, timeout=4) as response:
            data = json.loads(response.read().decode())
        h = data["hourly"]
        df_weather = pd.DataFrame(
            {
                cfg.TIMESTAMP: pd.to_datetime(h["time"]),
                "temperature": h["temperature_2m"],
                "humidity": h["relative_humidity_2m"],
                "wind_speed": h["wind_speed_10m"],
                "solar_radiation": h["direct_normal_irradiance"],
            }
        ).head(horizon_hours)
        _log.info("Fetched live Open-Meteo NWP weather for lat=%.2f, lon=%.2f (%d hours)", lat, lon, len(df_weather))
        return df_weather
    except Exception as exc:
        _log.warning("Could not fetch live Open-Meteo weather (%s). Falling back to climatology decay.", exc)
        return None


def build_future_exog(
    history: pd.DataFrame,
    horizon: int,
    temp_offset: float = 0.0,
    lat: float | None = None,
    lon: float | None = None,
    use_live_weather: bool = False,
) -> pd.DataFrame:
    """Approximate future weather + holiday flags for ``horizon`` hours after ``history``.

    Uses live Open-Meteo API if requested and available; otherwise uses climatology decay.
    """
    h = history.copy()
    h[cfg.TIMESTAMP] = pd.to_datetime(h[cfg.TIMESTAMP])
    fut_ts = pd.date_range(h[cfg.TIMESTAMP].iloc[-1] + pd.Timedelta(hours=1), periods=horizon, freq="h")

    live_df = None
    if use_live_weather and lat is not None and lon is not None:
        live_df = fetch_live_open_meteo_weather(lat, lon, horizon)

    fut = pd.DataFrame({cfg.TIMESTAMP: fut_ts})

    if live_df is not None and len(live_df) >= horizon:
        for c in cfg.WEATHER_COLS:
            fut[c] = live_df[c].to_numpy()[:horizon]
    else:
        h["month"], h["hour"] = h[cfg.TIMESTAMP].dt.month, h[cfg.TIMESTAMP].dt.hour
        clim = h.groupby(["month", "hour"])[cfg.WEATHER_COLS].mean()
        hour_clim = h.groupby("hour")[cfg.WEATHER_COLS].mean()
        fut[cfg.WEATHER_COLS] = _expected_weather(fut[cfg.TIMESTAMP], clim, hour_clim).to_numpy()

        recent = h.tail(24)
        exp_recent = _expected_weather(recent[cfg.TIMESTAMP], clim, hour_clim)
        decay = np.exp(-np.arange(1, horizon + 1) / 48.0)
        for c in _ANOMALY_COLS:
            anomaly = float(np.nanmean(recent[c].to_numpy() - exp_recent[c].to_numpy()))
            if np.isfinite(anomaly):
                fut[c] = fut[c] + anomaly * decay

    fut["temperature"] = fut["temperature"] + temp_offset
    fut["humidity"] = fut["humidity"].clip(0, 100)
    fut["wind_speed"] = fut["wind_speed"].clip(lower=0)
    fut["solar_radiation"] = fut["solar_radiation"].clip(lower=0)

    hol_md = set(
        zip(h.loc[h["is_holiday"] == 1, cfg.TIMESTAMP].dt.month, h.loc[h["is_holiday"] == 1, cfg.TIMESTAMP].dt.day)
    )
    fut["is_holiday"] = [
        1.0 if (m, d) in hol_md else 0.0 for m, d in zip(fut_ts.month, fut_ts.day)
    ]
    return fut


def recursive_forecast(model, features: list[str], history: pd.DataFrame, future_exog: pd.DataFrame,
                       tail_rows: int = cfg.TAIL_ROWS) -> np.ndarray:
    """Predict step by step, feeding each prediction back in as the next lag."""
    hist = history[[cfg.TIMESTAMP, cfg.TARGET] + cfg.EXOG_COLS].tail(tail_rows).reset_index(drop=True).copy()
    if len(hist) < cfg.MIN_CONTEXT:
        raise ValueError(f"Need at least {cfg.MIN_CONTEXT} hourly rows of history, got {len(hist)}.")
    hist[cfg.TIMESTAMP] = pd.to_datetime(hist[cfg.TIMESTAMP])
    hist[[cfg.TARGET] + cfg.EXOG_COLS] = hist[[cfg.TARGET] + cfg.EXOG_COLS].ffill().bfill()

    fut = future_exog[[cfg.TIMESTAMP] + cfg.EXOG_COLS].copy()
    fut[cfg.TARGET] = np.nan
    work = pd.concat([hist, fut[hist.columns]], ignore_index=True)
    n0, target_pos = len(hist), work.columns.get_loc(cfg.TARGET)
    preds = np.empty(len(fut))
    with _single_thread(model):
        for i in range(len(fut)):
            idx = n0 + i
            window = work.iloc[max(0, idx - tail_rows + 1) : idx + 1]
            row = make_features(window).iloc[[-1]][features]
            preds[i] = max(float(model.predict(row)[0]), 0.0)
            work.iat[idx, target_pos] = preds[i]
    return preds


def direct_forecast(model, features: list[str], history: pd.DataFrame, future_exog: pd.DataFrame,
                    tail_rows: int = cfg.TAIL_ROWS) -> np.ndarray:
    """Multi-step prediction using a direct multi-output regressor."""
    hist = history[[cfg.TIMESTAMP, cfg.TARGET] + cfg.EXOG_COLS].tail(tail_rows).reset_index(drop=True).copy()
    if len(hist) < cfg.MIN_CONTEXT:
        raise ValueError(f"Need at least {cfg.MIN_CONTEXT} hourly rows of history, got {len(hist)}.")
    hist[cfg.TIMESTAMP] = pd.to_datetime(hist[cfg.TIMESTAMP])
    hist[[cfg.TARGET] + cfg.EXOG_COLS] = hist[[cfg.TARGET] + cfg.EXOG_COLS].ffill().bfill()
    window_features = make_features(hist).iloc[[-1]][features]

    if hasattr(model, "predict"):
        raw_pred = model.predict(window_features)
        raw_pred = np.ravel(raw_pred)
        horizon = len(future_exog)
        if len(raw_pred) >= horizon:
            return np.clip(raw_pred[:horizon], 0.0, None)

    # Fallback to recursive if direct model isn't multi-output fitted for horizon
    return recursive_forecast(model, features, history, future_exog, tail_rows)


def forecast(
    model,
    features: list[str],
    history: pd.DataFrame,
    horizon: int = 24,
    temp_offset: float = 0.0,
    residual_q: dict | None = None,
    interval_scales: dict | None = None,
    future_exog: pd.DataFrame | None = None,
    strategy: str = "recursive",
    lat: float | None = None,
    lon: float | None = None,
    use_live_weather: bool = False,
    backtest_info: dict | None = None,
) -> pd.DataFrame:
    """Forecast ``horizon`` hours beyond the last observed target value."""
    horizon = int(np.clip(horizon, 1, cfg.MAX_FORECAST_HOURS))
    last = history[cfg.TARGET].last_valid_index()
    if last is None:
        raise ValueError("History contains no target values.")
    history = history.loc[:last].reset_index(drop=True)
    fut = future_exog if future_exog is not None else build_future_exog(
        history, horizon, temp_offset, lat=lat, lon=lon, use_live_weather=use_live_weather
    )
    horizon = len(fut)

    if strategy == "direct":
        pred = direct_forecast(model, features, history, fut)
    else:
        pred = recursive_forecast(model, features, history, fut)

    out = pd.DataFrame(
        {
            cfg.TIMESTAMP: fut[cfg.TIMESTAMP].to_numpy(),
            "horizon_h": np.arange(1, horizon + 1),
            "forecast_kwh": pred,
        }
    )

    # Calculate dynamic horizon-dependent fan-chart prediction intervals
    bt_key = "24" if horizon <= 24 else "168"
    step_q05, step_q95 = None, None
    if backtest_info and bt_key in backtest_info:
        step_q05 = backtest_info[bt_key].get("step_q05")
        step_q95 = backtest_info[bt_key].get("step_q95")

    if step_q05 and step_q95 and len(step_q05) >= horizon:
        out["lower_kwh"] = np.minimum(pred, np.clip(pred + np.array(step_q05[:horizon]), 0, None))
        out["upper_kwh"] = np.maximum(pred, pred + np.array(step_q95[:horizon]))
    elif residual_q:
        scale = 1.0
        if interval_scales:
            scale = float(interval_scales.get(bt_key, 1.0))
        # Fan out scaling linearly over horizon for realistic widening
        horizon_fan = 1.0 + 0.5 * (np.arange(horizon) / max(horizon - 1, 1))
        out["lower_kwh"] = np.minimum(pred, np.clip(pred + (residual_q["q05"] * scale * horizon_fan), 0, None))
        out["upper_kwh"] = np.maximum(pred, pred + (residual_q["q95"] * scale * horizon_fan))

    for c in cfg.WEATHER_COLS:
        out[c] = fut[c].to_numpy()
    return out
