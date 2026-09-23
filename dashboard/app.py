"""SmartGrid AI v3 - interactive analytics dashboard (Streamlit + Plotly)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from smartgrid import config as cfg  # noqa: E402
from smartgrid.data import clean_frame  # noqa: E402
from smartgrid.drift import detect_data_drift  # noqa: E402
from smartgrid.models import available_models  # noqa: E402
from smartgrid.registry import bundle_exists, load_bundle, model_stamp  # noqa: E402

T, Y = cfg.TIMESTAMP, cfg.TARGET
BLUE, ORANGE, GREEN, RED, GREY = "#0ea5e9", "#f97316", "#22c55e", "#ef4444", "#94a3b8"
LABEL = cfg.MODEL_LABELS
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

st.set_page_config(page_title="SmartGrid", page_icon="⚡", layout="wide")
st.markdown(
    """
<style>
.kpi{background:linear-gradient(135deg,#0f172a,#1e293b);border:1px solid #334155;border-radius:14px;
     padding:14px 18px;color:#f8fafc;margin-bottom:8px}
.kpi .l{font-size:.72rem;letter-spacing:.07em;text-transform:uppercase;color:#94a3b8}
.kpi .v{font-size:1.6rem;font-weight:700;line-height:1.25}
.kpi .s{font-size:.78rem;color:#38bdf8}
.hero h1{margin-bottom:0}.hero p{color:#64748b;margin-top:0}
</style>""",
    unsafe_allow_html=True,
)


# ------------------------------- helpers ----------------------------------- #
def plot(fig, key=None):
    """Version-tolerant st.plotly_chart (use_container_width vs width='stretch')."""
    fig.update_layout(template="plotly_white", margin=dict(l=10, r=10, t=45, b=10), legend=dict(orientation="h", y=1.12))
    try:
        st.plotly_chart(fig, use_container_width=True, key=key)
    except TypeError:
        st.plotly_chart(fig, width="stretch", key=key)


def table(df):
    try:
        st.dataframe(df, use_container_width=True, hide_index=True)
    except TypeError:
        st.dataframe(df, width="stretch", hide_index=True)


def kpi(col, label, value, sub=""):
    col.markdown(f"<div class='kpi'><div class='l'>{label}</div><div class='v'>{value}</div><div class='s'>{sub}</div></div>",
                 unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading model...")
def get_bundle(stamp: float):
    return load_bundle()


@st.cache_data(show_spinner=False)
def read_csv(path: str, stamp: float):
    return pd.read_csv(path)


def report(name: str):
    p = cfg.reports_dir() / name
    return read_csv(str(p), p.stat().st_mtime) if p.exists() else None


@st.cache_data(show_spinner="Running forecast...")
def run_forecast(_bundle, hist: pd.DataFrame, horizon: int, offset: float, strategy: str,
                 lat: float, lon: float, use_live: bool, stamp: float):
    return _bundle.forecast(horizon, offset, history=hist, strategy=strategy, lat=lat, lon=lon, use_live_weather=use_live)


# ------------------------------ untrained state ------------------------------ #
def untrained():
    st.markdown("<div class='hero'><h1>⚡ SmartGrid</h1><p>Energy-demand forecasting, drift monitoring & explainability</p></div>", unsafe_allow_html=True)
    st.warning("No trained model found yet.")
    st.code("python scripts/train.py          # full run (Optuna tuning)\npython scripts/train.py --quick  # ~1-2 min smoke run", language="bash")
    if st.button("⚡ Train a quick model now"):
        from smartgrid.train import run_training

        with st.spinner("Training (quick mode)... this takes a minute or two."):
            run_training(quick=True)
        st.cache_resource.clear()
        st.rerun()


# ----------------------------------- tabs ------------------------------------ #
def tab_overview(bundle, hist):
    m = bundle.meta
    hm = m["holdout_metrics"]
    c = st.columns(5)
    kpi(c[0], "Best model", LABEL.get(m["best_model"], m["best_model"]), f"tuner: {m['tuner']}")
    kpi(c[1], "Hold-out MAE", f"{hm['mae']:.1f} kWh", "1-step-ahead")
    kpi(c[2], "Hold-out RMSE", f"{hm['rmse']:.1f} kWh", f"CV RMSE {hm['cv_rmse']:.1f}")
    kpi(c[3], "MAPE", f"{hm['mape']:.2f}%", "1-step-ahead")
    bt = (m.get("backtest") or {}).get("24")
    kpi(c[4], "24h recursive MAPE", f"{bt['mape']:.2f}%" if bt else "n/a", "honest multi-step error")

    h = hist.dropna(subset=[Y])
    c = st.columns(4)
    kpi(c[0], "Latest demand", f"{h[Y].iloc[-1]:,.0f} kWh", str(h[T].iloc[-1]))
    kpi(c[1], "Avg (last 7d)", f"{h[Y].tail(168).mean():,.0f} kWh")
    kpi(c[2], "Peak (last 30d)", f"{h[Y].tail(720).max():,.0f} kWh")
    kpi(c[3], "History", f"{len(h):,} h", f"{h[T].min().date()} → {h[T].max().date()}")

    st.subheader("Demand history")
    res = st.radio("Resolution", ["Hourly", "Daily", "Weekly"], index=1, horizontal=True)
    s = h.set_index(T)[Y]
    if res != "Hourly":
        s = s.resample({"Daily": "D", "Weekly": "W"}[res]).mean()
    fig = go.Figure(go.Scattergl(x=s.index, y=s.values, mode="lines", line=dict(color=BLUE, width=1.2), name="kWh"))
    fig.update_xaxes(rangeslider_visible=True, rangeselector=dict(buttons=[
        dict(count=7, label="1w", step="day", stepmode="backward"),
        dict(count=1, label="1m", step="month", stepmode="backward"),
        dict(count=6, label="6m", step="month", stepmode="backward"), dict(step="all")]))
    fig.update_yaxes(title="kWh")
    plot(fig, "hist")

    a, b = st.columns(2)
    with a:
        g = h.assign(hour=h[T].dt.hour, dow=h[T].dt.dayofweek).pivot_table(index="dow", columns="hour", values=Y, aggfunc="mean")
        g.index = [DAYS[i] for i in g.index]
        fig = px.imshow(g, aspect="auto", color_continuous_scale="YlOrRd", labels=dict(x="Hour", y="", color="kWh"),
                        title="Average demand: weekday × hour")
        plot(fig, "heat")
    with b:
        d = h.dropna(subset=["temperature"]).sample(min(4000, len(h)), random_state=1)
        fig = px.scatter(d, x="temperature", y=Y, color=d[T].dt.hour, opacity=0.5, color_continuous_scale="Turbo",
                         labels={"color": "Hour", "temperature": "Temperature (°C)"}, title="Demand vs temperature (heating / cooling load)")
        plot(fig, "scatter")


def tab_forecast(bundle, hist):
    with st.sidebar:
        st.markdown("### 🔮 Forecast settings")
        strategy = st.radio("Strategy", ["recursive", "direct"], index=0, horizontal=True,
                            help="Recursive feeds predictions back in; Direct predicts multi-hour blocks directly.")
        mode = st.selectbox("Horizon", ["Next 24 hours", "Next 7 days", "Custom"])
        horizon = {"Next 24 hours": 24, "Next 7 days": 168}.get(mode) or st.slider("Hours ahead", 1, cfg.MAX_FORECAST_HOURS, 48)
        offset = st.slider("What-if: temperature offset (°C)", -10.0, 10.0, 0.0, 0.5)

        use_live = st.checkbox("🌐 Fetch Live Open-Meteo Weather", False)
        lat, lon = 40.71, -74.00
        if use_live:
            c1, c2 = st.columns(2)
            lat = c1.number_input("Lat", value=40.71, format="%.2f")
            lon = c2.number_input("Lon", value=-74.00, format="%.2f")

        band = st.checkbox("Show prediction interval (fan chart)", True)

    stamp = model_stamp()
    fc = run_forecast(bundle, hist, horizon, 0.0, strategy, lat, lon, use_live, stamp)
    sc = run_forecast(bundle, hist, horizon, offset, strategy, lat, lon, use_live, stamp) if offset else None
    main = sc if sc is not None else fc

    pk = main.loc[main["forecast_kwh"].idxmax()]
    c = st.columns(4)
    kpi(c[0], "Peak demand", f"{pk['forecast_kwh']:,.0f} kWh", str(pk[T]))
    kpi(c[1], "Total energy", f"{main['forecast_kwh'].sum():,.0f} kWh", f"next {len(main)} h ({strategy})")
    kpi(c[2], "Average", f"{main['forecast_kwh'].mean():,.0f} kWh")
    delta = f"{main['forecast_kwh'].sum() - fc['forecast_kwh'].sum():+,.0f} kWh vs baseline" if sc is not None else f"{strategy} scenario"
    kpi(c[3], "Scenario", f"{offset:+.1f} °C", delta)

    ctx = hist.dropna(subset=[Y]).tail(72 if horizon <= 48 else 24 * 14)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ctx[T], y=ctx[Y], name="History", line=dict(color="#0f172a", width=1.5)))
    if band and "lower_kwh" in main:
        fig.add_trace(go.Scatter(x=main[T], y=main["upper_kwh"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=main[T], y=main["lower_kwh"], mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor="rgba(14,165,233,0.18)", name="Fan-chart interval (~90%)"))
    if sc is not None:
        fig.add_trace(go.Scatter(x=fc[T], y=fc["forecast_kwh"], name="Baseline forecast", line=dict(color=GREY, dash="dot")))
    fig.add_trace(go.Scatter(x=main[T], y=main["forecast_kwh"], name="Forecast" if sc is None else f"Scenario ({offset:+.1f} °C)",
                             line=dict(color=ORANGE if sc is not None else BLUE, width=2.4)))
    x0 = pd.Timestamp(ctx[T].iloc[-1]).to_pydatetime()
    fig.add_shape(type="line", x0=x0, x1=x0, y0=0, y1=1, yref="paper", line=dict(color="#64748b", dash="dash"))
    fig.update_layout(title=f"{LABEL.get(bundle.name, bundle.name)} - {strategy} {len(main)}h forecast", yaxis_title="kWh", hovermode="x unified")
    plot(fig, "fc")
    st.caption("Future weather from " + ("Open-Meteo NWP API." if use_live else "climatology + recent anomaly decay. ") +
               "Intervals feature horizon-dependent fan-chart error scaling.")

    if len(main) >= 48:
        daily = main.set_index(T)["forecast_kwh"].resample("D").sum().reset_index()
        plot(px.bar(daily, x=T, y="forecast_kwh", title="Forecast energy per day (kWh)",
                    color_discrete_sequence=[BLUE]), "daily")
    with st.expander("Forecast table"):
        table(main.round({c: 2 for c in main.select_dtypes("number").columns}))
    st.download_button("⬇ Download forecast CSV", main.to_csv(index=False).encode(), "forecast.csv", "text/csv")


def tab_models(bundle):
    comp, tp = report("model_comparison.csv"), report("test_predictions.csv")
    if comp is None or tp is None:
        st.info("Run training to generate model-comparison reports.")
        return
    comp = comp.copy()
    comp["name"] = [LABEL.get(m, m) + (" ★" if s else "") for m, s in zip(comp["model"], comp["selected"])]
    st.markdown(f"**Winner: {LABEL.get(bundle.name, bundle.name)}** - chosen by lowest *time-series cross-validation* RMSE on the training split, "
                "then evaluated once on an untouched chronological hold-out.")
    show = comp[["name", "kind", "cv_rmse", "mae", "rmse", "mape", "r2", "fit_seconds", "tune_seconds"]].round(3)
    table(show)
    a, b = st.columns(2)
    for col, metric in ((a, "rmse"), (b, "mae")):
        with col:
            fig = px.bar(comp, x=metric, y="name", color="kind", orientation="h", text_auto=".1f",
                         color_discrete_map={"ML": BLUE, "baseline": "#94a3b8"}, title=f"Hold-out {metric.upper()} (kWh)")
            fig.update_yaxes(categoryorder="total descending")
            plot(fig, f"bar_{metric}")

    st.subheader("Actual vs predicted (hold-out)")
    names = [c for c in tp.columns if c not in (T, "actual")]
    pick = st.multiselect("Models", names, default=[bundle.name] if bundle.name in names else names[:1], format_func=lambda m: LABEL.get(m, m))
    days = st.slider("Days shown", 1, max(2, len(tp) // 24), 7)
    t = tp.tail(days * 24)
    fig = go.Figure(go.Scatter(x=t[T], y=t["actual"], name="Actual", line=dict(color="black", width=2)))
    for m in pick:
        fig.add_trace(go.Scatter(x=t[T], y=t[m], name=LABEL.get(m, m), line=dict(width=1.4)))
    fig.update_layout(yaxis_title="kWh", hovermode="x unified")
    plot(fig, "avp")

    c1, c2 = st.columns(2)
    res = tp["actual"] - tp[bundle.name]
    with c1:
        plot(px.histogram(res, nbins=50, title=f"Residuals - {LABEL.get(bundle.name, bundle.name)}", labels={"value": "Error (kWh)"},
                          color_discrete_sequence=[BLUE]), "res")
    with c2:
        fig = px.scatter(tp, x="actual", y=bundle.name, opacity=0.5, title="Predicted vs actual", color_discrete_sequence=[ORANGE])
        lo, hi = float(tp["actual"].min()), float(tp["actual"].max())
        fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(color="black", dash="dash"))
        plot(fig, "pva")

    bt = bundle.meta.get("backtest") or {}
    if bt:
        st.subheader("Honest multi-step accuracy (recursive back-test)")
        table(pd.DataFrame(bt).T.round(3).reset_index(drop=True))
    with st.expander("Best hyper-parameters & training info"):
        st.json({"best_params": bundle.meta["best_params"], "tuner": bundle.meta["tuner"], "libraries": bundle.meta["libraries"],
                 "training_seconds": round(bundle.meta["training_seconds"], 1)})


def tab_explain(bundle):
    perm = report("feature_importance.csv")
    sv, xs = report("shap_values.csv"), report("shap_sample.csv")
    if sv is None or xs is None:
        st.info("SHAP outputs not found (install `shap` and re-train). Showing permutation importance instead.")
        if perm is not None:
            top = perm.head(20).iloc[::-1]
            plot(px.bar(top, x="importance_mean", y="feature", orientation="h", error_x="importance_std",
                        title="Permutation importance (RMSE increase when shuffled)", color_discrete_sequence=[GREEN]), "perm")
        return
    feats = list(sv.columns)
    X = xs[feats]
    base = bundle.meta.get("shap_base_value") or 0.0
    view = st.radio("View", ["Global importance", "Beeswarm", "Dependence", "Single prediction"], horizontal=True)
    mean_abs = sv.abs().mean().sort_values(ascending=False)

    if view == "Global importance":
        top = mean_abs.head(20).iloc[::-1]
        plot(px.bar(x=top.values, y=top.index, orientation="h", labels={"x": "mean |SHAP| (kWh)", "y": ""},
                    title="Global feature importance (mean |SHAP|)", color_discrete_sequence=[BLUE]), "shap_bar")
    elif view == "Beeswarm":
        top = list(mean_abs.head(12).index[::-1])
        parts = []
        for i, f in enumerate(top):
            x = X[f].to_numpy(dtype=float)
            rng = np.random.default_rng(i)
            parts.append(pd.DataFrame({"shap": sv[f].to_numpy(), "y": i + rng.uniform(-0.3, 0.3, len(x)), "feature": f,
                                       "value": x, "norm": (x - x.min()) / (x.max() - x.min() + 1e-9)}))
        d = pd.concat(parts)
        fig = px.scatter(d, x="shap", y="y", color="norm", color_continuous_scale="RdBu_r", hover_data={"feature": True, "value": ":.2f", "y": False, "norm": False},
                         labels={"shap": "SHAP value (impact on kWh)"}, title="SHAP beeswarm (colour = feature value)")
        fig.update_yaxes(tickvals=list(range(len(top))), ticktext=top, title="")
        fig.update_layout(coloraxis_colorbar=dict(title="Value", tickvals=[0, 1], ticktext=["Low", "High"]), height=520)
        plot(fig, "swarm")
    elif view == "Dependence":
        f = st.selectbox("Feature", list(mean_abs.index))
        color_by = st.selectbox("Colour by", ["(none)"] + [c for c in mean_abs.index if c != f][:10], index=0)
        d = pd.DataFrame({"value": X[f], "shap": sv[f]})
        if color_by != "(none)":
            d[color_by] = X[color_by]
        plot(px.scatter(d, x="value", y="shap", color=None if color_by == "(none)" else color_by, color_continuous_scale="Viridis",
                        labels={"value": f, "shap": "SHAP value (kWh)"}, title=f"SHAP dependence: {f}"), "dep")
    else:
        opts = list(range(len(xs)))
        i = st.select_slider("Hold-out sample", options=opts, value=opts[len(opts) // 2],
                             format_func=lambda k: str(xs[T].iloc[k]) if T in xs else str(k))
        row = sv.iloc[i]
        top = row.abs().sort_values(ascending=False).head(10).index
        other = row.drop(top).sum()
        labels = ["Baseline (avg demand)"] + [f"{f} = {X.iloc[i][f]:.2f}" for f in top] + ["other features", "Prediction"]
        vals = [base] + [row[f] for f in top] + [other, 0]
        measure = ["absolute"] + ["relative"] * (len(top) + 1) + ["total"]
        fig = go.Figure(go.Waterfall(orientation="h", y=labels, x=vals, measure=measure,
                                     increasing=dict(marker=dict(color=RED)), decreasing=dict(marker=dict(color=GREEN)),
                                     totals=dict(marker=dict(color=BLUE))))
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(title=f"Why this prediction? ({base + row.sum():,.0f} kWh)", xaxis_title="kWh")
        plot(fig, "wf")
        st.caption("Red = pushes demand up, green = pushes demand down, relative to the average prediction.")


def tab_drift(bundle, current_hist):
    st.subheader("🌊 Real-Time Data Drift & Distribution Monitoring")
    st.markdown("Compares current inference feature distributions against the baseline model training data using "
                "**Population Stability Index (PSI)** and **Kolmogorov-Smirnov (KS)** tests.")

    ref_df = bundle.history
    report = detect_data_drift(ref_df, current_hist, features=bundle.features)
    summary = report["summary"]

    c = st.columns(4)
    kpi(c[0], "Drift Status", summary["status"], "PSI / KS threshold")
    kpi(c[1], "Total Features", str(summary["total_features"]))
    kpi(c[2], "Drifted Features", str(summary["drifted_features"]))
    kpi(c[3], "Drift Ratio", f"{summary['drift_ratio']*100:.1f}%")

    metrics_df = pd.DataFrame.from_dict(report["feature_metrics"], orient="index").reset_index()
    metrics_df = metrics_df.rename(columns={"index": "feature"}).sort_values("psi", ascending=False)

    st.markdown("#### Feature Drift Breakdown")
    table(metrics_df)

    top_feat = metrics_df.iloc[0]["feature"] if len(metrics_df) > 0 else "temperature"
    feat_choice = st.selectbox("Select feature to compare distributions", list(metrics_df["feature"]))

    r_vals = pd.to_numeric(ref_df[feat_choice], errors="coerce").dropna()
    c_vals = pd.to_numeric(current_hist[feat_choice], errors="coerce").dropna()

    fig = go.Figure()
    fig.add_trace(go.Histogram(x=r_vals, name="Training Reference", opacity=0.6, marker_color=BLUE))
    fig.add_trace(go.Histogram(x=c_vals, name="Current Inference", opacity=0.6, marker_color=ORANGE))
    fig.update_layout(barmode="overlay", title=f"Distribution Overlay: {feat_choice}", xaxis_title=feat_choice, yaxis_title="Count")
    plot(fig, "drift_dist")


def tab_about(bundle):
    st.markdown(f"""
### Pipeline
`raw CSV → clean (hourly grid, gap fill) → leakage-free features → chronological split → tune (Optuna/Grid, TimeSeriesSplit)
→ compare RF / XGBoost / LightGBM + naive baselines → select on CV RMSE → hold-out test → SHAP → refit on all data → forecast`

**Features ({bundle.meta['n_features']}):** calendar + cyclical encodings, holiday flags, heating/cooling degrees, lags (1h…168h),
rolling mean/std/min/max, EWM, and difference/trend features - all computed from strictly past values.

**Forecasting:** recursive (feedback lag) or direct (multi-output block). Weather for future hours can be fetched live from Open-Meteo or approximated via climatology.
""")
    st.write("**Installed model libraries**")
    st.json(available_models())
    st.write("**Trained with**")
    st.json(bundle.meta["libraries"])


# ------------------------------------ main ------------------------------------ #
def main():
    if not bundle_exists():
        untrained()
        return
    bundle = get_bundle(model_stamp())
    hist = bundle.history
    st.markdown("<div class='hero'><h1>⚡ SmartGrid</h1><p>Hourly energy-demand forecasting, MLOps monitoring & explainability</p></div>", unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### 📂 Data")
        up = st.file_uploader("Upload your own hourly CSV", type="csv",
                              help=f"Columns: {', '.join(cfg.REQUIRED_COLS)} (+ optional is_holiday). Needs ≥ {cfg.MIN_CONTEXT} hourly rows.")
        if up is not None:
            try:
                custom = clean_frame(pd.read_csv(up))
                if len(custom) < cfg.MIN_CONTEXT:
                    raise ValueError(f"Need at least {cfg.MIN_CONTEXT} hourly rows.")
                hist = custom
                st.success(f"Using uploaded data ({len(custom):,} rows)")
            except Exception as exc:
                st.error(f"Could not use upload: {exc}")
        st.caption(f"Model: **{LABEL.get(bundle.name, bundle.name)}** · trained {bundle.meta['trained_at'][:16].replace('T', ' ')} UTC")

    t1, t2, t3, t4, t5, t6 = st.tabs(["📊 Overview", "🔮 Forecast", "🏁 Models", "🔍 Explainability", "🌊 Data Drift", "ℹ️ About"])
    with t1:
        tab_overview(bundle, hist)
    with t2:
        tab_forecast(bundle, hist)
    with t3:
        tab_models(bundle)
    with t4:
        tab_explain(bundle)
    with t5:
        tab_drift(bundle, hist)
    with t6:
        tab_about(bundle)


main()
