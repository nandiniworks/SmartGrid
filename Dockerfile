FROM python:3.11-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

RUN apt-get update && apt-get install -
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
RUN mkdir -p data/raw data/processed models reports docs/images


RUN python scripts/train.py 

EXPOSE 5000 8501


FROM base AS api
CMD ["gunicorn", "-b", "0.0.0.0:5000", "-w", "2", "--chdir", "api", "app:app"]


FROM base AS dashboard
CMD ["streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
