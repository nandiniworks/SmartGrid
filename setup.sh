#!/usr/bin/env bash
# One-click setup + training.
set -euo pipefail
cd "$(dirname "$0")"

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip -q

if pip install -r requirements.txt -q 2>/dev/null; then
  echo "Installed full requirements (XGBoost + LightGBM + SHAP + Optuna)."
else
  echo "Full install failed (often a missing libgomp for xgboost/lightgbm)."
  echo "Falling back to requirements-minimal.txt (Random Forest only)."
  pip install -r requirements-minimal.txt -q
fi

echo "Training the model (this takes a few minutes)..."
python scripts/train.py "$@"

echo
echo "Done. Next:"
echo "  streamlit run dashboard/app.py     # analytics dashboard"
echo "  python api/app.py                  # REST API on :5000"
