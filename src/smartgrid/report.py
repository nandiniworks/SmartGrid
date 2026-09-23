"""Static matplotlib figures (used in the README and saved in docs/images)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as cfg  # noqa: E402

BLUE, ORANGE, GREY, GREEN = "#0ea5e9", "#f97316", "#94a3b8", "#22c55e"


def _save(fig, name):
    d = cfg.images_dir()
    d.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(d / name, dpi=130)
    plt.close(fig)


def make_figures(comparison: pd.DataFrame, test_pred: pd.DataFrame, best: str, perm: pd.DataFrame,
                 history: pd.DataFrame, fc: pd.DataFrame) -> None:
    # 1. model comparison ------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    comp = comparison.sort_values("rmse", ascending=False)
    colors = [ORANGE if m == best else (BLUE if k == "ML" else GREY) for m, k in zip(comp["model"], comp["kind"])]
    labels = [cfg.MODEL_LABELS.get(m, m) for m in comp["model"]]
    for a, col in zip(ax, ("rmse", "mae")):
        a.barh(labels, comp[col], color=colors)
        a.set_title(f"Hold-out {col.upper()} (kWh) - lower is better")
        a.spines[["top", "right"]].set_visible(False)
    _save(fig, "model_comparison.png")

    # 2. actual vs predicted (last 7 days of hold-out) ------------------------------
    t = test_pred.tail(24 * 7)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(t[cfg.TIMESTAMP], t["actual"], color="black", lw=1.4, label="Actual")
    ax.plot(t[cfg.TIMESTAMP], t[best], color=ORANGE, lw=1.4, label=f"{cfg.MODEL_LABELS.get(best, best)} (1-step)")
    ax.set_title("Hold-out: actual vs predicted (last 7 days)")
    ax.set_ylabel("kWh")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "actual_vs_predicted.png")

    # 3. 7-day forecast ---------------------------------------------------------
    h = history.tail(24 * 7)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(h[cfg.TIMESTAMP], h[cfg.TARGET], color="black", lw=1.2, label="History")
    ax.plot(fc[cfg.TIMESTAMP], fc["forecast_kwh"], color=BLUE, lw=1.6, label="Forecast (next 7 days)")
    if "lower_kwh" in fc:
        ax.fill_between(fc[cfg.TIMESTAMP], fc["lower_kwh"], fc["upper_kwh"], color=BLUE, alpha=0.18, label="~90% interval")
    ax.set_title("Recursive 7-day demand forecast")
    ax.set_ylabel("kWh")
    ax.legend(frameon=False, ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "forecast_7d.png")

    # 4. feature importance -----------------------------------------------------
    top = perm.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.barh(top["feature"], top["importance_mean"], color=GREEN)
    ax.set_title("Top features (permutation importance, RMSE increase)")
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "feature_importance.png")
