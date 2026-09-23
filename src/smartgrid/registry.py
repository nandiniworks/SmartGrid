"""Persist / load everything needed for inference as one 'bundle'."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config as cfg
from .forecast import forecast as _forecast


def json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp, Path)):
        return str(o)
    raise TypeError(f"Not JSON serialisable: {type(o)}")


@dataclass
class ModelBundle:
    model: object
    features: list[str]
    meta: dict
    history: pd.DataFrame
    direct_model: object | None = None

    @property
    def name(self) -> str:
        return self.meta.get("best_model", "unknown")

    def predict_features(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[self.features])

    def forecast(
        self,
        horizon: int = 24,
        temp_offset: float = 0.0,
        history: pd.DataFrame | None = None,
        strategy: str = "recursive",
        lat: float | None = None,
        lon: float | None = None,
        use_live_weather: bool = False,
    ) -> pd.DataFrame:
        target_model = self.direct_model if (strategy == "direct" and self.direct_model is not None) else self.model
        return _forecast(
            target_model,
            self.features,
            self.history if history is None else history,
            horizon=horizon,
            temp_offset=temp_offset,
            residual_q=self.meta.get("residual_quantiles"),
            interval_scales=self.meta.get("interval_scale"),
            strategy=strategy if self.direct_model is not None else "recursive",
            lat=lat,
            lon=lon,
            use_live_weather=use_live_weather,
            backtest_info=self.meta.get("backtest"),
        )


def bundle_exists() -> bool:
    d = cfg.models_dir()
    return all((d / f).exists() for f in ("best_model.pkl", "features.pkl", "model_meta.json", "history.csv.gz"))


def model_stamp() -> float:
    """mtime of the saved model - handy as a cache key."""
    p = cfg.models_dir() / "best_model.pkl"
    return p.stat().st_mtime if p.exists() else 0.0


def save_bundle(model, features: list[str], meta: dict, history: pd.DataFrame, direct_model: object | None = None) -> Path:
    d = cfg.models_dir()
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, d / "best_model.pkl")
    if direct_model is not None:
        joblib.dump(direct_model, d / "direct_model.pkl")
    joblib.dump(list(features), d / "features.pkl")
    (d / "model_meta.json").write_text(json.dumps(meta, indent=2, default=json_default))
    history.to_csv(d / "history.csv.gz", index=False)
    return d


def load_bundle() -> ModelBundle:
    if not bundle_exists():
        raise FileNotFoundError(
            f"No trained model found in {cfg.models_dir()}. Train one first: python scripts/train.py"
        )
    d = cfg.models_dir()
    direct_m = joblib.load(d / "direct_model.pkl") if (d / "direct_model.pkl").exists() else None
    return ModelBundle(
        model=joblib.load(d / "best_model.pkl"),
        features=list(joblib.load(d / "features.pkl")),
        meta=json.loads((d / "model_meta.json").read_text()),
        history=pd.read_csv(d / "history.csv.gz", parse_dates=[cfg.TIMESTAMP]),
        direct_model=direct_m,
    )
