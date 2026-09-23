"""Data drift and distribution monitoring for SmartGrid AI v3.

Provides Population Stability Index (PSI) and Kolmogorov-Smirnov (KS) test statistics
to detect data drift between training reference data and incoming inference data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as cfg


def calculate_psi(reference: np.ndarray, current: np.ndarray, num_bins: int = 10) -> float:
    """Calculate Population Stability Index (PSI) between reference and current distributions.

    PSI < 0.1: No significant distribution change.
    0.1 <= PSI < 0.25: Moderate distribution change / warning.
    PSI >= 0.25: Significant distribution drift.
    """
    ref = reference[~np.isnan(reference)]
    cur = current[~np.isnan(current)]

    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    percentiles = np.linspace(0, 100, num_bins + 1)
    bin_edges = np.percentile(ref, percentiles)
    bin_edges[0] -= 1e-5
    bin_edges[-1] += 1e-5
    bin_edges = np.unique(bin_edges)

    if len(bin_edges) < 2:
        return 0.0

    ref_counts, _ = np.histogram(ref, bins=bin_edges)
    cur_counts, _ = np.histogram(cur, bins=bin_edges)

    ref_pct = np.maximum(ref_counts / len(ref), 1e-4)
    cur_pct = np.maximum(cur_counts / len(cur), 1e-4)

    psi_val = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(psi_val)


def detect_data_drift(reference_df: pd.DataFrame, current_df: pd.DataFrame,
                      features: list[str] | None = None) -> dict:
    """Compute drift metrics (PSI, KS-statistic, p-value) across all feature columns."""
    if features is None:
        features = [c for c in reference_df.columns if c in current_df.columns and c not in (cfg.TIMESTAMP, cfg.TARGET)]

    results = {}
    drift_detected_count = 0

    for col in features:
        if col not in reference_df.columns or col not in current_df.columns:
            continue

        ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna().to_numpy()
        cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna().to_numpy()

        if len(ref_vals) < 5 or len(cur_vals) < 5:
            continue

        psi = calculate_psi(ref_vals, cur_vals)
        ks_stat, p_value = stats.ks_2samp(ref_vals, cur_vals)

        # Drift flagged if PSI >= 0.2 or (KS p-value < 0.01 and stat > 0.1)
        is_drifted = bool(psi >= 0.2 or (p_value < 0.01 and ks_stat > 0.1))
        if is_drifted:
            drift_detected_count += 1

        results[col] = {
            "psi": round(float(psi), 4),
            "ks_stat": round(float(ks_stat), 4),
            "p_value": round(float(p_value), 4),
            "drift_detected": is_drifted,
            "ref_mean": round(float(ref_vals.mean()), 2),
            "cur_mean": round(float(cur_vals.mean()), 2),
            "ref_std": round(float(ref_vals.std()), 2),
            "cur_std": round(float(cur_vals.std()), 2),
        }

    return {
        "summary": {
            "total_features": len(results),
            "drifted_features": drift_detected_count,
            "drift_ratio": round(drift_detected_count / max(len(results), 1), 3),
            "status": "DRIFT_DETECTED" if drift_detected_count > 0 else "STABLE",
        },
        "feature_metrics": results,
    }
