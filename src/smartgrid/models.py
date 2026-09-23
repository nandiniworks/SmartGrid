"""Model zoo: Random Forest, XGBoost, LightGBM (XGBoost / LightGBM are optional imports)."""
from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestRegressor

from . import config as cfg


def available_models() -> dict[str, bool]:
    """Report which model libraries can actually be imported."""
    out = {"random_forest": True}
    for name, module in (("xgboost", "xgboost"), ("lightgbm", "lightgbm")):
        try:
            __import__(module)
            out[name] = True
        except Exception:  # ImportError, or OSError for a missing libgomp
            out[name] = False
    return out


def default_params(name: str, quick: bool = False) -> dict[str, Any]:
    if name == "random_forest":
        return {
            "n_estimators": 100 if quick else 300,
            "max_depth": 20,
            "min_samples_leaf": 2,
            "max_features": 0.5,
        }
    if name == "xgboost":
        return {
            "n_estimators": 200 if quick else 600,
            "learning_rate": 0.1 if quick else 0.05,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 3,
            "reg_lambda": 1.0,
        }
    if name == "lightgbm":
        return {
            "n_estimators": 200 if quick else 600,
            "learning_rate": 0.1 if quick else 0.05,
            "num_leaves": 63,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_samples": 20,
            "reg_lambda": 1.0,
        }
    raise ValueError(f"Unknown model: {name}")


def build_model(name: str, params: dict[str, Any] | None = None, seed: int = cfg.SEED, n_jobs: int = -1):
    """Instantiate a regressor. ``params`` override the defaults."""
    p = {**default_params(name), **(params or {})}
    if name == "random_forest":
        return RandomForestRegressor(random_state=seed, n_jobs=n_jobs, **p)
    if name == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            objective="reg:squarederror", tree_method="hist", random_state=seed, n_jobs=n_jobs, **p
        )
    if name == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(**{"subsample_freq": 1, "random_state": seed, "n_jobs": n_jobs, "verbose": -1, **p})
    raise ValueError(f"Unknown model: {name}")


def build_direct_model(name: str, params: dict[str, Any] | None = None, seed: int = cfg.SEED, n_jobs: int = -1):
    """Wrap base regressor with MultiOutputRegressor for direct multi-step forecasting."""
    from sklearn.multioutput import MultiOutputRegressor

    base = build_model(name, params, seed=seed, n_jobs=n_jobs)
    return MultiOutputRegressor(base)


# --------------------------------------------------------------------------- #
# Hyper-parameter search spaces
# --------------------------------------------------------------------------- #
GRIDS: dict[str, dict[str, list]] = {
    "random_forest": {"n_estimators": [200], "max_depth": [16, 24], "min_samples_leaf": [1, 3]},
    "xgboost": {"learning_rate": [0.03, 0.08], "max_depth": [5, 7], "n_estimators": [400, 800]},
    "lightgbm": {"learning_rate": [0.03, 0.08], "num_leaves": [31, 95], "n_estimators": [400, 800]},
}


def suggest_params(name: str, trial) -> dict[str, Any]:
    """Optuna search space."""
    if name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 8, 30),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
            "max_features": trial.suggest_float("max_features", 0.3, 1.0),
        }
    if name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1000, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        }
    if name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1000, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 60),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        }
    raise ValueError(f"Unknown model: {name}")
