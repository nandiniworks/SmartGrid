"""One-command training pipeline.

    python scripts/train.py                     # Optuna, 20 trials / model
    python scripts/train.py --tuner grid        # GridSearchCV
    python scripts/train.py --quick             # ~1 min smoke run, no tuning
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import __version__
from . import config as cfg
from .data import clean_frame, load_data
from .evaluation import backtest_recursive, regression_metrics, residual_quantiles
from .explain import compute_shap, permutation_importance_table
from .features import feature_columns, make_features
from .forecast import forecast
from .models import available_models, build_direct_model, build_model
from .registry import json_default, save_bundle
from .tuning import tune

log = logging.getLogger("smartgrid.train")


def _lib_versions() -> dict:
    out = {"python": platform.python_version()}
    for m in ("numpy", "pandas", "sklearn", "xgboost", "lightgbm", "optuna", "shap"):
        try:
            out[m] = getattr(__import__(m), "__version__", "?")
        except Exception:
            out[m] = None
    return out


def run_training(data_path=None, models=None, tuner="optuna", trials=20, cv_splits=cfg.CV_SPLITS,
                 test_days=cfg.TEST_DAYS, quick=False, use_shap=True, seed=cfg.SEED, n_jobs=-1,
                 make_figures=True, run_backtest=True) -> dict:
    t_start = time.time()
    if quick:
        tuner, cv_splits = "none", min(cv_splits, 2)

    # 1. data + features --------------------------------------------------------
    clean = clean_frame(load_data(data_path))
    feat = make_features(clean)
    features = feature_columns(feat)
    df = feat.dropna(subset=features + [cfg.TARGET]).reset_index(drop=True)
    cfg.processed_path().parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.processed_path(), index=False)

    # 2. chronological split (never shuffle a time series) ---------------------------
    cutoff = df[cfg.TIMESTAMP].max() - pd.Timedelta(days=test_days)
    tr_mask = df[cfg.TIMESTAMP] <= cutoff
    train, test = df[tr_mask].reset_index(drop=True), df[~tr_mask].reset_index(drop=True)
    if len(train) < 24 * 30 or len(test) < 24:
        raise ValueError(f"Not enough data: {len(train)} train / {len(test)} test rows.")
    Xtr, ytr, Xte, yte = train[features], train[cfg.TARGET], test[features], test[cfg.TARGET]
    test_start = test[cfg.TIMESTAMP].iloc[0]
    log.info("Data %s -> %s | train %d rows, test %d rows (from %s)", clean[cfg.TIMESTAMP].min().date(),
             clean[cfg.TIMESTAMP].max().date(), len(train), len(test), test_start.date())

    # 3. model selection -----------------------------------------------------------
    avail = available_models()
    requested = list(models or cfg.MODEL_NAMES)
    usable = [m for m in requested if avail.get(m)]
    for m in requested:
        if m not in usable:
            log.warning("Skipping %s - library not installed (pip install -r requirements.txt)", m)
    if not usable:
        raise RuntimeError("No usable models.")

    rows, holdout, preds, params_by_model = [], {}, {}, {}
    for name in usable:
        log.info("[%s] tuning (%s)...", name, tuner)
        res = tune(name, Xtr, ytr, tuner, trials, cv_splits, seed, n_jobs, quick)
        t0 = time.time()
        model = build_model(name, res.params, seed, n_jobs)
        model.fit(Xtr, ytr)
        fit_s = time.time() - t0
        pred = model.predict(Xte)
        m = regression_metrics(yte, pred)
        log.info("[%s] cv_rmse=%.2f | test rmse=%.2f mae=%.2f r2=%.4f", name, res.cv_rmse, m["rmse"], m["mae"], m["r2"])
        rows.append({"model": name, "kind": "ML", "cv_rmse": res.cv_rmse, **m, "tune_seconds": res.seconds,
                     "fit_seconds": fit_s, "tuner": res.method, "n_trials": res.n_trials})
        holdout[name], preds[name], params_by_model[name] = model, pred, res.params

    for name, col in (("seasonal_naive_168", "lag_168"), ("naive_24", "lag_24")):
        preds[name] = Xte[col].to_numpy()
        rows.append({"model": name, "kind": "baseline", "cv_rmse": np.nan, **regression_metrics(yte, preds[name])})

    comp = pd.DataFrame(rows)
    best = comp[comp["kind"] == "ML"].sort_values("cv_rmse").iloc[0]["model"]  # chosen on CV, not on test
    comp["selected"] = comp["model"] == best
    comp = comp.sort_values(["kind", "rmse"], ascending=[False, True]).reset_index(drop=True)
    log.info("Best model (lowest time-series CV RMSE): %s", best)

    # 4. explainability + uncertainty ---------------------------------------------------
    perm = permutation_importance_table(holdout[best], Xte, yte, seed=seed)
    shap_out = compute_shap(holdout[best], Xte, best, test[cfg.TIMESTAMP]) if use_shap else None
    resid_q = residual_quantiles(yte, preds[best])

    backtest, scales = {}, {}
    if run_backtest:
        for h, n in ((24, 3 if quick else 8), (168, 2 if quick else 4)):
            log.info("Recursive %dh back-test (%d origins)...", h, n)
            bt = backtest_recursive(holdout[best], features, clean, test_start, h, n)
            if bt:
                backtest[str(h)] = bt
                scales[str(h)] = float(np.clip(bt["rmse"] / max(comp.loc[comp["selected"], "rmse"].iloc[0], 1e-9), 1.0, 4.0))

    # 5. refit the winner on ALL data for production (both 1-step recursive & direct 24h) ----
    final = build_model(best, params_by_model[best], seed, n_jobs)
    final.fit(df[features], df[cfg.TARGET])

    direct_final = None
    try:
        horizon_block = 24
        target_seqs = np.column_stack([df[cfg.TARGET].shift(-k) for k in range(horizon_block)])
        valid_mask = ~np.isnan(target_seqs).any(axis=1)
        if valid_mask.sum() > 300:
            direct_final = build_direct_model(best, params_by_model[best], seed, n_jobs)
            direct_final.fit(df[features][valid_mask], target_seqs[valid_mask])
            log.info("Fitted direct multi-step 24h model for %s", best)
    except Exception as exc:
        log.warning("Could not fit direct multi-step model (%s)", exc)

    best_row = comp[comp["selected"]].iloc[0]
    meta = {
        "version": __version__,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "best_model": best,
        "best_params": params_by_model[best],
        "selection_metric": "time-series CV RMSE (train split only)",
        "tuner": comp.loc[comp["kind"] == "ML", "tuner"].iloc[0],
        "quick_mode": quick,
        "features": features,
        "n_features": len(features),
        "target": cfg.TARGET,
        "data": {"rows": len(clean), "start": clean[cfg.TIMESTAMP].min(), "end": clean[cfg.TIMESTAMP].max(),
                 "train_rows": len(train), "test_rows": len(test), "test_start": test_start, "test_days": test_days},
        "holdout_metrics": {k: best_row[k] for k in ("mae", "rmse", "mape", "r2", "cv_rmse")},
        "residual_quantiles": resid_q,
        "backtest": backtest,
        "interval_scale": scales,
        "shap_available": shap_out is not None,
        "shap_base_value": shap_out["base_value"] if shap_out else None,
        "comparison": comp.to_dict(orient="records"),
        "libraries": _lib_versions(),
        "training_seconds": time.time() - t_start,
    }
    save_bundle(final, features, meta, clean[[cfg.TIMESTAMP, cfg.TARGET] + cfg.EXOG_COLS], direct_model=direct_final)

    # 6. reports -------------------------------------------------------------------------------
    rep = cfg.reports_dir()
    rep.mkdir(parents=True, exist_ok=True)
    comp.to_csv(rep / "model_comparison.csv", index=False)
    tp = pd.DataFrame({cfg.TIMESTAMP: test[cfg.TIMESTAMP], "actual": yte.to_numpy()})
    for name, p in preds.items():
        tp[name] = p
    tp.to_csv(rep / "test_predictions.csv", index=False)
    perm.to_csv(rep / "feature_importance.csv", index=False)
    if shap_out:
        shap_out["values"].to_csv(rep / "shap_values.csv", index=False)
        shap_out["sample"].to_csv(rep / "shap_sample.csv", index=False)
    (rep / "metrics.json").write_text(json.dumps(meta, indent=2, default=json_default))

    fc = forecast(final, features, clean, 168, residual_q=resid_q, interval_scales=scales)
    fc.to_csv(rep / "forecast_next_7d.csv", index=False)
    if make_figures:
        from .report import make_figures as _figs

        _figs(comp, tp, best, perm, clean, fc)

    log.info("Done in %.0fs. Artifacts: %s, %s", time.time() - t_start, cfg.models_dir(), rep)
    print("\n" + comp[["model", "kind", "cv_rmse", "mae", "rmse", "mape", "r2", "selected"]].round(3).to_string(index=False))
    return meta


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Train, compare and select the best SmartGrid model.")
    p.add_argument("--data", help="CSV path (default: data/raw/sample_energy.csv)")
    p.add_argument("--models", nargs="+", choices=list(cfg.MODEL_NAMES), help="subset of models")
    p.add_argument("--tuner", choices=["optuna", "grid", "none"], default="optuna")
    p.add_argument("--trials", type=int, default=20, help="Optuna trials per model")
    p.add_argument("--cv-splits", type=int, default=cfg.CV_SPLITS)
    p.add_argument("--test-days", type=int, default=cfg.TEST_DAYS)
    p.add_argument("--quick", action="store_true", help="no tuning, small models, fewer back-tests")
    p.add_argument("--no-shap", action="store_true")
    p.add_argument("--no-backtest", action="store_true")
    p.add_argument("--no-figures", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    run_training(a.data, a.models, a.tuner, a.trials, a.cv_splits, a.test_days, a.quick,
                 not a.no_shap, make_figures=not a.no_figures, run_backtest=not a.no_backtest)


if __name__ == "__main__":
    main()
