"""Metrics and recursive multi-step back-testing."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as cfg
from .forecast import recursive_forecast


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    yt, yp = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    ok = ~(np.isnan(yt) | np.isnan(yp))
    yt, yp = yt[ok], yp[ok]
    if len(yt) == 0:
        return {"mae": np.nan, "rmse": np.nan, "mape": np.nan, "r2": np.nan}
    err = yt - yp
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mape": float(np.mean(np.abs(err) / np.maximum(np.abs(yt), 1e-6)) * 100),
        "r2": float(1 - np.sum(err**2) / ss_tot) if ss_tot > 0 else float("nan"),
    }


def residual_quantiles(y_true, y_pred) -> dict[str, float]:
    err = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    err = err[~np.isnan(err)]
    return {
        "q05": float(np.quantile(err, 0.05)),
        "q95": float(np.quantile(err, 0.95)),
        "std": float(err.std()),
    }


def backtest_recursive(model, features, clean: pd.DataFrame, start_ts, horizon: int, n_origins: int):
    """Roll a recursive ``horizon``-hour forecast from several origins in the test period.

    True future weather is used so the score isolates model error from
    weather-forecast error. Returns ``None`` if the test window is too short.
    Includes step-wise residual quantiles for horizon fan-charts.
    """
    ts = pd.to_datetime(clean[cfg.TIMESTAMP]).reset_index(drop=True)
    mask = (ts >= pd.Timestamp(start_ts)).to_numpy()
    if not mask.any():
        return None
    first, last = int(np.argmax(mask)), len(clean) - horizon
    if last <= first:
        return None
    origins = np.unique(np.linspace(first, last, n_origins).astype(int))
    yt, yp = [], []
    for o in origins:
        hist, fut = clean.iloc[:o], clean.iloc[o : o + horizon]
        yp.append(recursive_forecast(model, features, hist, fut[[cfg.TIMESTAMP] + cfg.EXOG_COLS]))
        yt.append(fut[cfg.TARGET].to_numpy())

    yt_arr = np.array(yt)  # shape (n_origins, horizon)
    yp_arr = np.array(yp)  # shape (n_origins, horizon)
    errors_by_step = yt_arr - yp_arr  # shape (n_origins, horizon)

    q05_steps = np.quantile(errors_by_step, 0.05, axis=0).tolist()
    q95_steps = np.quantile(errors_by_step, 0.95, axis=0).tolist()

    out = regression_metrics(np.concatenate(yt), np.concatenate(yp))
    out.update({
        "horizon_h": int(horizon),
        "n_origins": int(len(origins)),
        "step_q05": q05_steps,
        "step_q95": q95_steps,
    })
    return out
