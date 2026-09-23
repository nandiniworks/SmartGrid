# syntax=docker/dockerfile:1
FROM python:3.11-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
RUN mkdir -p data/raw data/processed models reports docs/images

# Train a quick model at build time so the image is immediately usable;
# override by mounting a volume and re-running scripts/train.py for the full model.
RUN python scripts/train.py --quick --no-figures

EXPOSE 5000 8501

# ---- API image ----
FROM base AS api
CMD ["gunicorn", "-b", "0.0.0.0:5000", "-w", "2", "--chdir", "api", "app:app"]

# ---- Dashboard image ----
FROM base AS dashboard
CMD ["streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
