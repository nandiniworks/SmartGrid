"""Forecast from the command line.

    python scripts/predict.py --horizon 24
    python scripts/predict.py --days 7 --temp-offset 3 --out reports/forecast.csv
"""
from __future__ import annotations

import argparse

import pandas as pd

from .data import clean_frame
from .registry import load_bundle


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Forecast future energy demand.")
    p.add_argument("--horizon", type=int, help="hours ahead (default 24)")
    p.add_argument("--days", type=int, help="days ahead (overrides --horizon)")
    p.add_argument("--temp-offset", type=float, default=0.0, help="what-if: add N deg C to forecast temperature")
    p.add_argument("--strategy", choices=["recursive", "direct"], default="recursive", help="forecasting strategy")
    p.add_argument("--use-live-weather", action="store_true", help="fetch live NWP weather from Open-Meteo API")
    p.add_argument("--lat", type=float, default=40.71, help="latitude for live weather")
    p.add_argument("--lon", type=float, default=-74.00, help="longitude for live weather")
    p.add_argument("--history", help="optional CSV of recent hourly data (same schema as the sample)")
    p.add_argument("--out", help="write forecast CSV here")
    a = p.parse_args(argv)
    horizon = a.days * 24 if a.days else (a.horizon or 24)

    bundle = load_bundle()
    hist = clean_frame(pd.read_csv(a.history)) if a.history else None
    fc = bundle.forecast(
        horizon,
        a.temp_offset,
        history=hist,
        strategy=a.strategy,
        lat=a.lat,
        lon=a.lon,
        use_live_weather=a.use_live_weather,
    )
    print(f"Model: {bundle.name} | strategy: {a.strategy} | horizon: {len(fc)}h | temp offset: {a.temp_offset:+.1f} C")
    print(fc[["timestamp", "forecast_kwh", "lower_kwh", "upper_kwh"]].round(1).to_string(index=False))
    pk = fc.loc[fc["forecast_kwh"].idxmax()]
    print(f"\nPeak: {pk['forecast_kwh']:.0f} kWh at {pk['timestamp']} | total: {fc['forecast_kwh'].sum():,.0f} kWh")
    if a.out:
        fc.to_csv(a.out, index=False)
        print(f"Saved -> {a.out}")


if __name__ == "__main__":
    main()
