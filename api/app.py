"""SmartGrid - REST API.

    GET  /            service info
    GET  /health      liveness + model loaded?
    GET  /model       metadata, metrics, hyper-parameters
    GET  /features    feature names the model expects
    POST /predict     one-step prediction from full feature row(s)
    GET|POST /forecast   recursive/direct forecast
    POST /drift       data drift analysis
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import os  # noqa: E402

import pandas as pd  # noqa: E402
from flask import Flask, jsonify, request  # noqa: E402

from smartgrid import __version__  # noqa: E402
from smartgrid import config as cfg  # noqa: E402
from smartgrid.registry import bundle_exists, load_bundle, model_stamp  # noqa: E402


from smartgrid.drift import detect_data_drift  # noqa: E402


def create_app() -> Flask:
    app = Flask(__name__)
    app.json.sort_keys = False
    cache: dict = {"stamp": None, "bundle": None}

    def get_bundle():
        if not bundle_exists():
            return None
        stamp = model_stamp()
        if cache["stamp"] != stamp:  # hot-reload after re-training across WSGI workers
            cache["bundle"], cache["stamp"] = load_bundle(), stamp
        return cache["bundle"]

    def need_model():
        b = get_bundle()
        if b is None:
            return None, (jsonify(error="No trained model. Run: python scripts/train.py"), 503)
        return b, None

    @app.get("/")
    def home():
        return jsonify(service="SmartGrid", version=__version__, status="running",
                       endpoints=["/health", "/model", "/features", "/predict", "/forecast", "/drift"])

    @app.get("/health")
    def health():
        return jsonify(status="ok", model_loaded=get_bundle() is not None)

    @app.get("/model")
    def model_info():
        b, err = need_model()
        if err:
            return err
        m = b.meta
        return jsonify(best_model=m["best_model"], trained_at=m["trained_at"], tuner=m["tuner"],
                       holdout_metrics=m["holdout_metrics"], backtest=m.get("backtest"),
                       best_params=m["best_params"], n_features=m["n_features"], data=m["data"])

    @app.get("/features")
    def features():
        b, err = need_model()
        return err or jsonify(features=b.features)

    @app.post("/predict")
    def predict():
        b, err = need_model()
        if err:
            return err
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Send a JSON object."), 400
        rows = payload.get("rows") or [payload.get("features", payload)]
        df = pd.DataFrame(rows)
        missing = [f for f in b.features if f not in df.columns]
        if missing:
            return jsonify(error="Missing features (see GET /features).", missing_features=missing), 422
        try:
            X = df[b.features].apply(pd.to_numeric, errors="raise")
        except (ValueError, TypeError):
            return jsonify(error="All feature values must be numeric."), 422
        pred = [float(p) for p in b.predict_features(X)]
        return jsonify(model=b.name, unit="kWh", predictions=pred, prediction=pred[0])

    @app.post("/drift")
    def drift():
        b, err = need_model()
        if err:
            return err
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Send a JSON payload with 'rows'."), 400
        rows = payload.get("rows")
        if not isinstance(rows, list) or len(rows) == 0:
            return jsonify(error="Payload must contain a non-empty 'rows' list."), 400
        current_df = pd.DataFrame(rows)
        ref_df = b.history
        drift_report = detect_data_drift(ref_df, current_df, features=b.features)
        return jsonify(drift_report)

    @app.route("/forecast", methods=["GET", "POST"])
    def forecast_route():
        b, err = need_model()
        if err:
            return err
        src = request.args if request.method == "GET" else (request.get_json(silent=True) or {})
        try:
            horizon = int(src.get("horizon", 24))
            offset = float(src.get("temp_offset", 0.0))
            strategy = str(src.get("strategy", "recursive")).lower()
            use_live = str(src.get("use_live_weather", "false")).lower() in ("true", "1")
            lat = float(src.get("lat", 40.71)) if src.get("lat") else None
            lon = float(src.get("lon", -74.00)) if src.get("lon") else None
        except (TypeError, ValueError):
            return jsonify(error="Invalid parameters. Check horizon, temp_offset, lat, lon."), 400

        if not 1 <= horizon <= cfg.MAX_FORECAST_HOURS:
            return jsonify(error=f"horizon must be between 1 and {cfg.MAX_FORECAST_HOURS} hours."), 400

        fc = b.forecast(
            horizon,
            offset,
            strategy=strategy,
            lat=lat,
            lon=lon,
            use_live_weather=use_live,
        )
        fc["timestamp"] = fc["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S")
        pk = fc.loc[fc["forecast_kwh"].idxmax()]
        return jsonify(
            model=b.name,
            strategy=strategy,
            horizon_hours=horizon,
            temp_offset=offset,
            use_live_weather=use_live,
            last_observation=str(b.history["timestamp"].iloc[-1]),
            summary={"peak_kwh": round(float(pk["forecast_kwh"]), 2), "peak_time": pk["timestamp"],
                     "total_kwh": round(float(fc["forecast_kwh"].sum()), 2),
                     "mean_kwh": round(float(fc["forecast_kwh"].mean()), 2)},
            forecast=fc.round(2).to_dict(orient="records"),
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)), debug=os.getenv("FLASK_DEBUG") == "1")
