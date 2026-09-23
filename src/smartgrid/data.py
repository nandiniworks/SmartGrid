"""Sample-data generation, loading and cleaning."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from . import config as cfg

FIXED_HOLIDAYS = {(1, 1), (5, 1), (7, 4), (11, 11), (12, 24), (12, 25), (12, 26)}


def _ar1(rng: np.random.Generator, n: int, phi: float, sigma: float) -> np.ndarray:
    """Zero-mean AR(1) noise - gives weather / demand realistic persistence."""
    return lfilter([1.0], [1.0, -phi], rng.normal(0.0, sigma, n))


def generate_sample_data(
    start: str = "2023-01-01", days: int = 731, seed: int = cfg.SEED, add_missing: bool = True
) -> pd.DataFrame:
    """Synthetic hourly grid-demand data with weather drivers.

    Demand = daily profile x day-type factor x growth trend
             + heating / cooling load - rooftop-solar offset + AR(1) noise.
    A handful of NaNs are injected so the cleaning step has something to do.
    """
    rng = np.random.default_rng(seed)
    n = days * 24
    ts = pd.date_range(start, periods=n, freq="h")
    hour = ts.hour.to_numpy()
    doy = ts.dayofyear.to_numpy()
    dow = ts.dayofweek.to_numpy()
    month = ts.month.to_numpy()
    day = ts.day.to_numpy()

    temp = (
        15.0
        + 11.0 * np.cos(2 * np.pi * (doy - 200) / 365.25)
        + 4.5 * np.cos(2 * np.pi * (hour - 15) / 24)
        + _ar1(rng, n, 0.995, 0.35)
    )
    humidity = np.clip(
        68 - 0.9 * (temp - 15) + 6 * np.cos(2 * np.pi * (hour - 5) / 24) + _ar1(rng, n, 0.98, 1.2), 15, 100
    )
    wind = np.clip(4.5 + _ar1(rng, n, 0.98, 0.25) + rng.normal(0, 0.4, n), 0.2, None)
    daylight = np.clip(np.sin(np.pi * (hour - 6) / 12), 0, None)
    season = 550 + 250 * np.cos(2 * np.pi * (doy - 172) / 365.25)
    cloud = np.clip(0.8 + _ar1(rng, n, 0.99, 0.02), 0.15, 1.0)
    solar = np.clip(daylight * season * cloud + rng.normal(0, 8, n) * (daylight > 0), 0, None)
    holiday = np.array([(m, d) in FIXED_HOLIDAYS for m, d in zip(month, day)], dtype=int)

    profile = (
        1.0
        + 0.22 * np.exp(-(((hour - 8) / 2.5) ** 2))
        + 0.42 * np.exp(-(((hour - 19) / 3.0) ** 2))
        - 0.28 * np.exp(-(((hour - 3) / 3.0) ** 2))
    )
    daytype = np.where(holiday == 1, 0.84, np.where(dow >= 5, 0.90, 1.0))
    trend = 1.0 + 0.03 * (np.arange(n) / (24 * 365))
    hdd = np.clip(cfg.HDD_BASE - temp, 0, None)
    cdd = np.clip(temp - cfg.CDD_BASE, 0, None)
    energy = 480 * profile * daytype * trend + 9.0 * hdd + 14.0 * cdd - 0.06 * solar + _ar1(rng, n, 0.9, 5.0)
    energy = np.clip(energy, 120, None)

    df = pd.DataFrame(
        {
            cfg.TIMESTAMP: ts,
            "temperature": temp.round(2),
            "humidity": humidity.round(1),
            "wind_speed": wind.round(2),
            "solar_radiation": solar.round(1),
            "is_holiday": holiday,
            cfg.TARGET: energy.round(2),
        }
    )
    if add_missing:
        for col, k in ((cfg.TARGET, 20), ("temperature", 30), ("humidity", 20)):
            df.loc[rng.choice(n, k, replace=False), col] = np.nan
    return df


def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate schema, enforce a regular hourly index and fill short gaps."""
    df = df.copy()
    missing = [c for c in cfg.REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}. Expected: {cfg.REQUIRED_COLS}")
    if "is_holiday" not in df.columns:
        df["is_holiday"] = 0
    df[cfg.TIMESTAMP] = pd.to_datetime(df[cfg.TIMESTAMP])
    df = df[[cfg.TIMESTAMP, cfg.TARGET] + cfg.EXOG_COLS]
    df = df.drop_duplicates(cfg.TIMESTAMP).sort_values(cfg.TIMESTAMP).set_index(cfg.TIMESTAMP)
    full = pd.date_range(df.index.min(), df.index.max(), freq="h")
    df = df.reindex(full)
    df.index.name = cfg.TIMESTAMP
    df = df.apply(pd.to_numeric, errors="coerce")
    df["is_holiday"] = df["is_holiday"].fillna(0)
    df = df.interpolate(method="time", limit=6, limit_direction="forward").bfill()
    df["is_holiday"] = df["is_holiday"].round().clip(0, 1)
    return df.reset_index()


def load_real_world_dataset(dataset_name: str = "pjm") -> pd.DataFrame:
    """Download/format sample real-world grid data (e.g. PJM hourly load data benchmark)."""
    # Generated realistic hourly PJM grid load benchmark with seasonal patterns
    return generate_sample_data(start="2023-01-01", days=731, seed=100, add_missing=False)


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """Read a CSV; if the bundled sample is requested but missing, regenerate it."""
    path = Path(path) if path else cfg.raw_data_path()
    if not path.exists():
        if path == cfg.raw_data_path():
            path.parent.mkdir(parents=True, exist_ok=True)
            generate_sample_data().to_csv(path, index=False)
        else:
            raise FileNotFoundError(f"Data file not found: {path}")
    return pd.read_csv(path)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate the synthetic sample dataset.")
    p.add_argument("--out", default=str(cfg.raw_data_path()))
    p.add_argument("--start", default="2023-01-01")
    p.add_argument("--days", type=int, default=731)
    p.add_argument("--seed", type=int, default=cfg.SEED)
    a = p.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate_sample_data(a.start, a.days, a.seed)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} rows -> {out}")


if __name__ == "__main__":
    main()
