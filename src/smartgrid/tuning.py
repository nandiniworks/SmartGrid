"""Hyper-parameter tuning with time-series cross-validation (Optuna or GridSearchCV)."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from . import config as cfg
from .models import GRIDS, build_model, default_params, suggest_params

log = logging.getLogger("smartgrid.tuning")


@dataclass
class TuneResult:
    params: dict[str, Any]
    cv_rmse: float
    method: str
    n_trials: int
    seconds: float


def cv_rmse(name: str, params: dict[str, Any], X: pd.DataFrame, y: pd.Series, n_splits: int, seed: int, n_jobs: int) -> float:
    """Mean RMSE over expanding-window (forward-chaining) folds."""
    scores = []
    for tr, va in TimeSeriesSplit(n_splits=n_splits).split(X):
        m = build_model(name, params, seed=seed, n_jobs=n_jobs)
        m.fit(X.iloc[tr], y.iloc[tr])
        err = y.iloc[va].to_numpy() - m.predict(X.iloc[va])
        scores.append(float(np.sqrt(np.mean(err**2))))
    return float(np.mean(scores))


def _tune_optuna(name, X, y, n_trials, n_splits, seed, n_jobs):
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        return cv_rmse(name, suggest_params(name, trial), X, y, n_splits, seed, n_jobs)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return dict(study.best_params), float(study.best_value), n_trials


def _tune_grid(name, X, y, n_splits, seed, n_jobs):
    search = GridSearchCV(
        build_model(name, seed=seed, n_jobs=n_jobs),
        GRIDS[name],
        cv=TimeSeriesSplit(n_splits=n_splits),
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        refit=False,
    )
    search.fit(X, y)
    return dict(search.best_params_), float(-search.best_score_), len(search.cv_results_["params"])


def tune(
    name: str,
    X: pd.DataFrame,
    y: pd.Series,
    method: str = "optuna",
    n_trials: int = 20,
    n_splits: int = cfg.CV_SPLITS,
    seed: int = cfg.SEED,
    n_jobs: int = -1,
    quick: bool = False,
) -> TuneResult:
    """Return the best full parameter set for ``name`` and its CV RMSE.

    method: ``optuna`` | ``grid`` | ``none`` (defaults, still cross-validated).
    """
    t0 = time.time()
    if method == "optuna":
        try:
            import optuna  # noqa: F401
        except Exception:
            log.warning("optuna not installed - falling back to GridSearchCV")
            method = "grid"

    if method == "optuna":
        best, score, n = _tune_optuna(name, X, y, n_trials, n_splits, seed, n_jobs)
    elif method == "grid":
        best, score, n = _tune_grid(name, X, y, n_splits, seed, n_jobs)
    elif method == "none":
        best, n = {}, 1
        score = cv_rmse(name, default_params(name, quick), X, y, n_splits, seed, n_jobs)
    else:
        raise ValueError(f"Unknown tuner: {method}")

    params = {**default_params(name, quick), **best}
    return TuneResult(params, score, method, n, time.time() - t0)
