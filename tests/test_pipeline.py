import os

import numpy as np
import pandas as pd
import pytest

from smartgrid import config as cfg
from smartgrid.data import clean_frame, generate_sample_data
from smartgrid.evaluation import regression_metrics
from smartgrid.features import feature_columns, make_features

T, Y = cfg.TIMESTAMP, cfg.TARGET


@pytest.fixture(scope="module")
def raw():
    return generate_sample_data(days=60, seed=1)


def test_sample_data_schema(raw):
    assert set(cfg.REQUIRED_COLS) <= set(raw.columns)
    assert len(raw) == 60 * 24 and raw[Y].isna().sum() > 0


def test_clean_frame_regular_hourly(raw):
    shuffled = raw.sample(frac=1, random_state=0).drop(index=[10, 11, 12])
    c = clean_frame(shuffled)
    assert (c[T].diff().dropna() == pd.Timedelta(hours=1)).all()
    assert c[cfg.EXOG_COLS].isna().sum().sum() == 0


def test_clean_frame_missing_columns():
    with pytest.raises(ValueError):
        clean_frame(pd.DataFrame({T: ["2024-01-01"], Y: [1.0]}))


def test_features_have_no_target_leakage(raw):
    f = make_features(clean_frame(raw))
    assert np.allclose(f["lag_1"].iloc[5:], f[Y].shift(1).iloc[5:], equal_nan=True)
    # changing the current label must not change the current features
    c = clean_frame(raw)
    c2 = c.copy()
    c2.loc[500, Y] += 1000
    a, b = make_features(c), make_features(c2)
    cols = feature_columns(a)
    pd.testing.assert_series_equal(a.loc[500, cols], b.loc[500, cols])


def test_tail_features_match_full_features(raw):
    """Recursive forecasting recomputes features on a short tail - must equal the full computation."""
    c = clean_frame(raw)
    full = make_features(c).iloc[-1]
    tail = make_features(c.tail(cfg.TAIL_ROWS)).iloc[-1]
    cols = feature_columns(make_features(c))
    np.testing.assert_allclose(full[cols].astype(float), tail[cols].astype(float), rtol=1e-6, atol=1e-6)


def test_metrics():
    m = regression_metrics([100, 200, 300], [110, 190, 300])
    assert m["mae"] == pytest.approx(6.667, abs=1e-3) and 0.9 < m["r2"] <= 1


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    home = tmp_path_factory.mktemp("home")
    mp = pytest.MonkeyPatch()
    mp.setenv("SMARTGRID_HOME", str(home))
    csv = home / "small.csv"
    generate_sample_data(days=100, seed=3).to_csv(csv, index=False)
    from smartgrid.train import run_training

    meta = run_training(csv, models=["random_forest"], quick=True, test_days=10, use_shap=False,
                        make_figures=False, run_backtest=True)
    yield meta
    mp.undo()


def test_training_beats_naive_baseline(trained):
    comp = pd.DataFrame(trained["comparison"]).set_index("model")
    assert comp.loc["random_forest", "rmse"] < comp.loc["seasonal_naive_168", "rmse"]
    assert trained["best_model"] == "random_forest"
    assert (cfg.models_dir() / "best_model.pkl").exists()


def test_forecast_shape_and_bounds(trained):
    from smartgrid.registry import load_bundle

    b = load_bundle()
    fc = b.forecast(48)
    assert len(fc) == 48 and fc["forecast_kwh"].min() >= 0
    assert (fc["lower_kwh"] <= fc["forecast_kwh"]).all() and (fc["upper_kwh"] >= fc["forecast_kwh"]).all()
    assert fc[T].is_monotonic_increasing
    assert fc[T].iloc[0] == b.history[T].iloc[-1] + pd.Timedelta(hours=1)


def test_temperature_scenario_changes_forecast(trained):
    from smartgrid.registry import load_bundle

    b = load_bundle()
    assert not np.allclose(b.forecast(24)["forecast_kwh"], b.forecast(24, temp_offset=8)["forecast_kwh"])


def test_direct_forecast_strategy(trained):
    from smartgrid.registry import load_bundle

    b = load_bundle()
    fc_dir = b.forecast(24, strategy="direct")
    assert len(fc_dir) == 24 and fc_dir["forecast_kwh"].min() >= 0


def test_data_drift_monitoring(raw):
    from smartgrid.drift import detect_data_drift

    c1 = clean_frame(raw)
    c2 = c1.copy()
    c2["temperature"] += 15.0  # simulate severe temperature shift
    report = detect_data_drift(c1, c2)
    assert "temperature" in report["feature_metrics"]
    assert report["feature_metrics"]["temperature"]["drift_detected"] is True
    assert report["summary"]["status"] == "DRIFT_DETECTED"


def test_api(trained):
    from api.app import create_app

    c = create_app().test_client()
    assert c.get("/health").json["model_loaded"] is True
    r = c.get("/forecast?horizon=12&strategy=direct")
    assert r.status_code == 200 and len(r.json["forecast"]) == 12
    assert c.get("/forecast?horizon=99999").status_code == 400
    assert c.post("/predict", json={"x": 1}).status_code == 422
    feats = c.get("/features").json["features"]
    assert c.post("/predict", json={"features": {f: 1.0 for f in feats}}).status_code == 200

    # Test /drift endpoint
    sample_rows = [{f: 1.0 for f in feats}] * 10
    d_res = c.post("/drift", json={"rows": sample_rows})
    assert d_res.status_code == 200 and "summary" in d_res.json
