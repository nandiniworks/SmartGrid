"""Model explainability: permutation importance (always) and SHAP (if installed)."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import config as cfg

log = logging.getLogger("smartgrid.explain")


def permutation_importance_table(model, X: pd.DataFrame, y: pd.Series, n_repeats: int = 5,
                                 seed: int = cfg.SEED, max_rows: int = 1500) -> pd.DataFrame:
    """Increase in RMSE when a feature is shuffled (higher = more important)."""
    if len(X) > max_rows:
        idx = np.linspace(0, len(X) - 1, max_rows).astype(int)
        X, y = X.iloc[idx], y.iloc[idx]
    r = permutation_importance(
        model, X, y, scoring="neg_root_mean_squared_error", n_repeats=n_repeats, random_state=seed, n_jobs=1
    )
    return (
        pd.DataFrame({"feature": X.columns, "importance_mean": r.importances_mean, "importance_std": r.importances_std})
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def compute_shap(model, X: pd.DataFrame, model_name: str, timestamps: pd.Series | None = None):
    """TreeSHAP values on an evenly-spaced sample of ``X``. Returns None if shap is unavailable."""
    try:
        import shap
    except Exception:
        log.warning("shap not installed - skipping SHAP (permutation importance is still produced).")
        return None
    max_rows = 150 if model_name == "random_forest" else 500  # RF TreeSHAP is slow
    idx = np.linspace(0, len(X) - 1, min(max_rows, len(X))).astype(int)
    Xs = X.iloc[idx].reset_index(drop=True)
    try:
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(Xs, check_additivity=False)
        if isinstance(values, list):
            values = values[0]
        base = float(np.ravel(explainer.expected_value)[0])
    except Exception as exc:  # never let explainability break training
        log.warning("SHAP failed (%s) - skipping.", exc)
        return None
    sample = Xs.copy()
    if timestamps is not None:
        sample.insert(0, cfg.TIMESTAMP, timestamps.iloc[idx].to_numpy())
    return {"values": pd.DataFrame(np.asarray(values), columns=X.columns), "sample": sample, "base_value": base}
