# Turbofan Engine Predictive Maintenance — MLOps Pipeline

An end-to-end machine learning system that predicts the **Remaining Useful Life (RUL)** of aircraft turbofan engines from multivariate sensor data, served as a REST API and backed by experiment tracking, CI/CD, data drift detection and live monitoring.

**Dataset:** [NASA C-MAPSS Turbofan Engine Degradation Simulation](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) (subset FD001)
**Team:** Sai Shivansh Singh & Anish Koppu

---a# Turbofan Engine Predictive Maintenance — MLOps Pipeline

An end-to-end machine learning system that predicts the **Remaining Useful Life (RUL)** of aircraft turbofan engines from multivariate sensor data, served as a REST API and backed by experiment tracking, CI/CD, data drift detection and live monitoring.

**Dataset:** [NASA C-MAPSS Turbofan Engine Degradation Simulation](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) (subset FD001)

---

## Overview

Each engine in C-MAPSS starts healthy and degrades until failure. The goal is to estimate, from the current sensor readings, **how many operating cycles an engine has left** before it fails, so maintenance can be scheduled before a breakdown instead of after it.

| | |
|---|---|
| **Task** | Regression: predict RUL in cycles |
| **Model** | XGBoost Regressor |
| **Serving** | FastAPI (web form + JSON API) |
| **Tracking** | MLflow |
| **Monitoring** | Prometheus + Grafana, Evidently AI (data drift) |
| **Packaging** | Docker, Docker Compose |
| **CI/CD** | GitHub Actions → AWS ECR |

---

## Pipeline

```
NASA C-MAPSS (FD001)
        │
        ▼
Data Ingestion ──► compute RUL per cycle, clip at 125
        │
        ▼
Data Transformation ──► drop 7 near-constant sensors
        │
        ▼
Model Training ──► XGBoost Regressor, evaluated by RMSE (cycles)
        │                         │
        │                         └──► logged to MLflow
        ▼
FastAPI service ──► /api/predict, web form, /health
        │
        ├──► Prometheus metrics ──► Grafana dashboards
        └──► /monitor/drift ──► Evidently AI drift report
```

### Data preparation
- Training RUL is computed for every cycle as `max_cycle − current_cycle` for each engine.
- RUL is **clipped at 125 cycles**, standard practice for C-MAPSS, because early-life readings carry little degradation signal.
- Seven sensors with near-zero variance on FD001 are dropped (`sensor_1, 5, 6, 10, 16, 18, 19`), leaving 3 operating settings and 14 sensors as model inputs.

### Model
XGBoost Regressor (`n_estimators=200`, `max_depth=6`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`). XGBoost needs no feature scaling, so no preprocessor is required.

### Results
Evaluated on the official FD001 test set: the last recorded cycle of each of the **100 test engines**, compared against NASA's true RUL values.

| Metric | Value |
|---|---|
| **RMSE** | **17.75 cycles** |
| MAE | 12.91 cycles |
| R² | 0.818 |

On average, the model's estimate of remaining engine life is within about 13 cycles of the true value. Results are reproducible because the model uses a fixed random seed (`random_state=42`).

---

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Home page |
| GET / POST | `/predictdata` | Web form for a single prediction |
| POST | `/api/predict` | JSON prediction endpoint |
| GET | `/health` | Health check |
| POST | `/monitor/drift` | Runs an Evidently drift check against the training data |
| GET | `/metrics` | Prometheus metrics |

**Prometheus metrics exposed:** `rul_predictions_total`, `prediction_latency_seconds`, `predicted_rul_cycles`.

---

## Monitoring

- **Data drift:** Evidently AI's `DataDriftPreset` compares incoming sensor data with the training distribution and reports which features have drifted.
- **Service metrics:** Prometheus scrapes the API's `/metrics` endpoint, and Grafana visualizes prediction volume, latency and predicted RUL.
- **Experiments:** each training run's parameters and RMSE are logged to MLflow.

---

## CI/CD

The GitHub Actions workflow (`.github/workflows/main.yaml`) runs on every push to `main`:
1. **Continuous integration:** checks out the code, sets up Python and installs dependencies.
2. **Build & push:** builds the Docker image and pushes it to **Amazon ECR**.

The push step needs `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and `AWS_REGION` set as repository secrets.

---

## Run locally

### 1. Get the data
Download C-MAPSS from NASA and place the FD001 files here:
```
Data/nasa_cmapss/CMaps/train_FD001.txt
Data/nasa_cmapss/CMaps/test_FD001.txt
Data/nasa_cmapss/CMaps/RUL_FD001.txt
```

### 2. Install and train
```bash
pip install -r requirements.txt
python run_pipeline.py
```

### 3. Start the API
```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```
Open http://localhost:8000.

### Or run everything with Docker Compose
```bash
docker compose up --build
```
| Service | URL |
|---|---|
| API | http://localhost:8000 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

---

## Project structure

```
├── app.py                     # FastAPI app, Prometheus metrics, drift endpoint
├── run_pipeline.py            # Runs the full training pipeline
├── src/
│   ├── components/
│   │   ├── data_ingestion.py      # Loads C-MAPSS, computes and clips RUL
│   │   ├── data_transformation.py # Feature selection
│   │   └── model_trainer.py       # XGBoost training + RMSE
│   ├── pipeline/                  # Train, predict and batch-predict pipelines
│   ├── monitoring/drift_detector.py  # Evidently data drift
│   └── mlops/mlflow_manager.py       # MLflow tracking
├── monitoring/                # Prometheus and Grafana config
├── templates/, static/        # Web UI
├── Dockerfile, docker-compose.yml
└── .github/workflows/main.yaml   # CI/CD to AWS ECR
```

## Overview

Each engine in C-MAPSS starts healthy and degrades until failure. The goal is to estimate, from the current sensor readings, **how many operating cycles an engine has left** before it fails, so maintenance can be scheduled before a breakdown instead of after it.

| | |
|---|---|
| **Task** | Regression: predict RUL in cycles |
| **Model** | XGBoost Regressor |
| **Serving** | FastAPI (web form + JSON API) |
| **Tracking** | MLflow |
| **Monitoring** | Prometheus + Grafana, Evidently AI (data drift) |
| **Packaging** | Docker, Docker Compose |
| **CI/CD** | GitHub Actions → AWS ECR |

---

## Pipeline

```
NASA C-MAPSS (FD001)
        │
        ▼
Data Ingestion ──► compute RUL per cycle, clip at 125
        │
        ▼
Data Transformation ──► drop 7 near-constant sensors
        │
        ▼
Model Training ──► XGBoost Regressor, evaluated by RMSE (cycles)
        │                         │
        │                         └──► logged to MLflow
        ▼
FastAPI service ──► /api/predict, web form, /health
        │
        ├──► Prometheus metrics ──► Grafana dashboards
        └──► /monitor/drift ──► Evidently AI drift report
```

### Data preparation
- Training RUL is computed for every cycle as `max_cycle − current_cycle` for each engine.
- RUL is **clipped at 125 cycles**, standard practice for C-MAPSS, because early-life readings carry little degradation signal.
- Seven sensors with near-zero variance on FD001 are dropped (`sensor_1, 5, 6, 10, 16, 18, 19`), leaving 3 operating settings and 14 sensors as model inputs.

### Model
XGBoost Regressor (`n_estimators=200`, `max_depth=6`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`). XGBoost needs no feature scaling, so no preprocessor is required.

### Results
| Metric | Value |
|---|---|
| Test RMSE | _add your value_ cycles |

---

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Home page |
| GET / POST | `/predictdata` | Web form for a single prediction |
| POST | `/api/predict` | JSON prediction endpoint |
| GET | `/health` | Health check |
| POST | `/monitor/drift` | Runs an Evidently drift check against the training data |
| GET | `/metrics` | Prometheus metrics |

**Prometheus metrics exposed:** `rul_predictions_total`, `prediction_latency_seconds`, `predicted_rul_cycles`.

---

## Monitoring

- **Data drift:** Evidently AI's `DataDriftPreset` compares incoming sensor data with the training distribution and reports which features have drifted.
- **Service metrics:** Prometheus scrapes the API's `/metrics` endpoint, and Grafana visualizes prediction volume, latency and predicted RUL.
- **Experiments:** each training run's parameters and RMSE are logged to MLflow.

---

## CI/CD

The GitHub Actions workflow (`.github/workflows/main.yaml`) runs on every push to `main`:
1. **Continuous integration:** checks out the code, sets up Python and installs dependencies.
2. **Build & push:** builds the Docker image and pushes it to **Amazon ECR**.

The push step needs `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and `AWS_REGION` set as repository secrets.

---

## Run locally

### 1. Get the data
Download C-MAPSS from NASA and place the FD001 files here:
```
Data/nasa_cmapss/CMaps/train_FD001.txt
Data/nasa_cmapss/CMaps/test_FD001.txt
Data/nasa_cmapss/CMaps/RUL_FD001.txt
```

### 2. Install and train
```bash
pip install -r requirements.txt
python run_pipeline.py
```

### 3. Start the API
```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```
Open http://localhost:8000.

### Or run everything with Docker Compose
```bash
docker compose up --build
```
| Service | URL |
|---|---|
| API | http://localhost:8000 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

---

## Project structure

```
├── app.py                     # FastAPI app, Prometheus metrics, drift endpoint
├── run_pipeline.py            # Runs the full training pipeline
├── src/
│   ├── components/
│   │   ├── data_ingestion.py      # Loads C-MAPSS, computes and clips RUL
│   │   ├── data_transformation.py # Feature selection
│   │   └── model_trainer.py       # XGBoost training + RMSE
│   ├── pipeline/                  # Train, predict and batch-predict pipelines
│   ├── monitoring/drift_detector.py  # Evidently data drift
│   └── mlops/mlflow_manager.py       # MLflow tracking
├── monitoring/                # Prometheus and Grafana config
├── templates/, static/        # Web UI
├── Dockerfile, docker-compose.yml
└── .github/workflows/main.yaml   # CI/CD to AWS ECR
```

---


Built by **Sai Shivansh Singh**.
