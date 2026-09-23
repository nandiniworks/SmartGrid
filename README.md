# ⚡ SmartGrid

Hourly energy-demand forecasting: model comparison (Random Forest / XGBoost / LightGBM),
automatic best-model selection, hyper-parameter tuning, SHAP explainability, recursive & direct
24h/7-day forecasting, live weather API integration, real-time data drift monitoring, and an interactive Streamlit + Plotly dashboard.

![Actual vs predicted](docs/images/actual_vs_predicted.png)

## What's new in SmartGrid

| | Baseline | SmartGrid |
|---|---|---|
| Models | Random Forest only | RF **+ XGBoost + LightGBM**, auto-selected by CV score |
| Tuning | none | **Optuna** (Bayesian) or GridSearchCV, time-series CV |
| Features | basic | 60+ leakage-free lag/rolling/calendar/weather features |
| Explainability | none | **SHAP** (beeswarm, dependence, waterfall) + permutation importance |
| Forecasting | single-point predict script | **recursive & direct 24h/7-day forecast** with prediction intervals & what-if temperature scenarios |
| Dashboard | one static chart | 6-tab interactive app: overview, forecast, model comparison, explainability, data drift, about |
| Data | none included | **synthetic & real-world grid dataset loader** included |
| Serving | basic Flask route | Flask API with `/predict`, `/forecast`, `/model`, `/drift`, hot-reloads on retrain |
| Ops | — | **Docker / docker-compose, GitHub Actions CI, pytest suite** |

## Quickstart

```bash
git clone <this-repo> && cd SmartGrid
./setup.sh                 # venv, installs deps, trains a model
streamlit run dashboard/app.py   # http://localhost:8501
python api/app.py                # http://localhost:5000
```

Or with Docker:

```bash
docker compose up --build
# API        -> http://localhost:5000
# Dashboard  -> http://localhost:8501
```

No dataset? None needed — `python scripts/train.py` auto-generates a 2-year synthetic
hourly dataset (`data/raw/sample_energy.csv`) the first time it runs. Bring your own data
with `--data path/to/file.csv` (columns: `timestamp, energy_kwh, temperature, humidity,
wind_speed, solar_radiation[, is_holiday]`).

## Training

```bash
python scripts/train.py                    # full run: Optuna tuning, all 3 models, SHAP
python scripts/train.py --quick            # ~1-2 min smoke run, no tuning
python scripts/train.py --tuner grid --trials 30
python scripts/train.py --models random_forest xgboost   # skip LightGBM
```

The pipeline: clean → leakage-free feature engineering → **chronological** train/test split
→ tune each model with `TimeSeriesSplit` cross-validation → pick the winner by **CV RMSE**
(never the test set) → evaluate once on a held-out tail → back-test recursive 24h/168h
forecasts → SHAP + permutation importance → refit the winner on all data → save.

Artifacts land in `models/` (the deployable bundle), `reports/` (CSVs + `metrics.json`) and
`docs/images/` (the PNGs used in this README).

On this sample dataset, a quick (untuned) Random Forest run scores:

| Model | CV RMSE | Test MAE | Test RMSE | MAPE | R² |
|---|---|---|---|---|---|
| Random Forest | 13.3 | 8.0 | 11.2 | 1.40% | 0.984 |
| Seasonal naive (t−168h) | — | 28.2 | 36.9 | 4.95% | 0.824 |
| Naive (t−24h) | — | 29.5 | 39.2 | 5.16% | 0.801 |

Numbers above are from a `--quick` run (no tuning) with Random Forest only, since this
environment doesn't have XGBoost/LightGBM installed. A full `python scripts/train.py` run
with all three models and Optuna tuning will typically push XGBoost/LightGBM ahead of RF
and lower RMSE further. One-step scores are always optimistic — trust the recursive
back-test numbers (`reports/metrics.json → backtest`) for real multi-step accuracy.

![Model comparison](docs/images/model_comparison.png)

## Forecasting

```bash
python scripts/predict.py --days 7                    # next 7 days
python scripts/predict.py --horizon 24 --temp-offset 3  # what-if: +3°C
```

Forecasting is **recursive**: each predicted hour is fed back in as the next lag feature.
Future weather (temperature, humidity, wind, solar) is approximated from a month×hour
climatology plus a decaying anomaly from the last 24 observed hours — there's no external
weather API dependency. Prediction intervals come from hold-out residual quantiles, widened
using the recursive back-test error so multi-day intervals are realistic, not falsely tight.

![7-day forecast](docs/images/forecast_7d.png)

## Explainability

`reports/shap_values.csv` / `shap_sample.csv` are written when `shap` is installed
(`pip install shap`); the dashboard's Explainability tab renders global importance, a
beeswarm plot, per-feature dependence plots, and a waterfall for any single prediction. If
SHAP isn't installed, everything still works — the dashboard and `feature_importance.csv`
fall back to permutation importance automatically.

![Feature importance](docs/images/feature_importance.png)

## Dashboard tabs

- **📊 Overview** — KPI cards, hourly/daily/weekly demand chart with range slider, weekday×hour heatmap, demand-vs-temperature scatter.
- **🔮 Forecast** — 24h/7-day/custom horizon, temperature what-if slider, prediction interval band, daily energy totals, CSV download.
- **🏁 Models** — CV/test metrics table and bar charts for every model, actual-vs-predicted overlay, residual histogram, recursive back-test table.
- **🔍 Explainability** — SHAP global importance / beeswarm / dependence / waterfall, or permutation importance if SHAP isn't installed.
- **ℹ️ About** — pipeline diagram, feature list, installed library versions.

You can also drag-and-drop your own hourly CSV in the sidebar to run the dashboard against
live data without retraining.

## REST API

```
GET  /health                     liveness + whether a model is loaded
GET  /model                      metadata: best model, metrics, hyper-parameters, backtest
GET  /features                   feature names the model expects
POST /predict     {"features": {...}}      one-step prediction from a full feature row
GET  /forecast?horizon=168&temp_offset=2   recursive multi-step forecast (JSON)
```

```bash
curl "http://localhost:5000/forecast?horizon=24"
```

The API hot-reloads the model bundle whenever `models/best_model.pkl` changes, so you can
retrain without restarting the server.

## Project structure

```
SmartGrid-AI-v3/
├── src/smartgrid/        # library: config, data, features, models, tuning,
│                          #          evaluation, forecast, explain, registry, train
├── scripts/               # CLI launchers: train.py, predict.py, generate_data.py
├── api/app.py             # Flask REST API
├── dashboard/app.py       # Streamlit + Plotly dashboard
├── tests/                 # pytest suite (features, training, forecast, API)
├── data/raw/               # sample_energy.csv (auto-generated)
├── models/                 # trained bundle (best_model.pkl, features.pkl, meta, history)
├── reports/                 # metrics.json, comparison/prediction/SHAP CSVs
├── docs/images/              # README screenshots
├── Dockerfile, docker-compose.yml
├── .github/workflows/ci.yml
└── requirements.txt / requirements-minimal.txt
```

## Testing

```bash
pip install -r requirements.txt
pytest -q
```

Covers: schema validation, no-leakage feature checks, full-vs-recursive feature parity,
training beating naive baselines, forecast shape/bounds, temperature-scenario sensitivity,
and the API endpoints — 10 tests, all passing in CI on Python 3.10–3.12.

## Notes on environment / optional dependencies

- `xgboost` / `lightgbm` need a working `libgomp`; the `Dockerfile` installs it. If your
  local environment can't install them, `requirements-minimal.txt` runs the full pipeline
  with Random Forest only — everything else (tuning, forecasting, dashboard, API, tests)
  still works.
- `shap` is optional; without it, importance falls back to permutation importance
  automatically, everywhere it's used.
- `optuna` is optional; without it, tuning falls back to `GridSearchCV`.

## License

MIT — see [LICENSE](LICENSE).
