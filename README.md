# 🤖 ML Model Performance Tracking

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-2.12-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-14-336791?style=for-the-badge&logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-HPA-326CE5?style=for-the-badge&logo=kubernetes&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Optuna](https://img.shields.io/badge/Optuna-HPO-2088FF?style=for-the-badge)
![Tests](https://img.shields.io/badge/Tests-38%20unit%20%2B%20E2E-brightgreen?style=for-the-badge)

**A production-grade MLOps platform for tracking ML model versions, lineage, and performance.**

[Features](#-features) • [Architecture](#-architecture) • [Quick Start](#-quick-start) • [Usage](#-usage) • [Dashboard](#-dashboard) • [Kubernetes](#-kubernetes)

</div>

---

## 🎯 Overview

This project implements a **complete MLOps metadata system** using industry-standard tooling: MLflow for experiment tracking and the Model Registry, PostgreSQL as a durable metadata backend, Docker Compose for local development, and Kubernetes for production-grade deployment with autoscaling.

### MLOps Benefits
| Benefit | How We Deliver It |
|---|---|
| **Reproducibility** | Every run captures git commit, Python version, data hash, and all hyperparams |
| **Lineage tracking** | `DataLineage` and `ModelLineage` record provenance as JSON artifacts |
| **Performance monitoring** | `PerformanceAlertManager` fires Slack/Teams webhooks on metric drops |
| **Model governance** | `ModelRegistry` manages None → Staging → Production → Archived lifecycle |
| **Scalability** | Kubernetes HPA scales MLflow 2 → 10 pods on CPU/memory pressure |

---

## ✨ Features

- 🐳 **Docker Compose** — one-command local stack (MLflow + PostgreSQL + pgAdmin + Streamlit)
- ☸️ **Kubernetes** — production manifests with HPA, StatefulSet PVC, Rolling Updates
- 🧪 **MLflowTracker** — context-manager class with auto-tagging and validated logging
- 📦 **Data + Model Lineage** — SHA-256 dataset hashing, provenance JSON artifacts
- 🏛️ **Model Registry** — promote through stages, compare runs, load production model
- 🚨 **Automated Alerting** — webhook alerts (Slack/Teams) on performance drops
- 📊 **Streamlit Dashboard** — live metric trends, radar chart comparison, auto-refresh
- 🔬 **5 Experiment Types** — classification (5 models), regression (4 models), Optuna HPO (50 trials)
- 🔷 **SHAP Explainability** — feature importance plots logged as MLflow artifacts
- ✅ **38 Tests** — 35 unit + 3 E2E integration tests with `pytest-cov`

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         MLOps Platform                          │
│                                                                 │
│  experiments/          src/tracking/          infra/            │
│  ┌───────────────┐    ┌──────────────────┐  ┌───────────────┐  │
│  │ generate_data │    │  MLflowTracker   │  │  K8s Deploy   │  │
│  │ train_cls     │───▶│  DataLineage     │  │  StatefulSet  │  │
│  │ train_reg     │    │  ModelLineage    │  │  HPA (2-10)   │  │
│  │ hpo_search    │    │  ModelRegistry   │  └───────────────┘  │
│  │ compare_runs  │    └──────────────────┘         │           │
│  └───────────────┘             │                   │           │
│          │                     ▼                   │           │
│          │           ┌──────────────────┐          │           │
│          │           │  MLflow Server   │◀─────────┘           │
│          │           │  :5000           │                       │
│          │           └──────┬───────────┘                       │
│          │                  │ metadata + artifacts               │
│          │           ┌──────▼───────────┐                       │
│          │           │   PostgreSQL 14  │                       │
│          │           │   :5432          │                       │
│          │           └──────────────────┘                       │
│          │                                                       │
│          ▼           src/monitoring/                            │
│  ┌───────────────┐  ┌──────────────────┐                       │
│  │  Alert Manager│  │ Streamlit Dash   │                       │
│  │  (Webhooks)   │  │ :8501            │                       │
│  └───────────────┘  └──────────────────┘                       │
└─────────────────────────────────────────────────────────────────┘
```

### Directory Structure

```
ml-model-tracking/
├── src/
│   ├── config.py                 # Pydantic v2 Settings
│   ├── tracking/
│   │   ├── tracker.py            # MLflowTracker (context manager)
│   │   ├── lineage.py            # DataLineage, ModelLineage
│   │   └── registry.py          # ModelRegistry
│   ├── monitoring/
│   │   ├── alerting.py           # PerformanceAlertManager (webhooks)
│   │   └── dashboard.py         # Streamlit dashboard
│   └── utils/
│       ├── logging.py            # Rich-based structured logger
│       └── validators.py        # Input validation helpers
├── experiments/
│   ├── generate_data.py          # Synthetic data generator
│   ├── train_classification.py  # 5-model classification benchmark
│   ├── train_regression.py       # 4-model regression benchmark
│   ├── hyperparameter_search.py  # Optuna HPO (50 trials)
│   └── compare_runs.py           # Leaderboard + CSV export
├── tests/
│   ├── conftest.py               # Fixtures (isolated MLflow per test)
│   ├── test_tracker.py           # 9 unit tests
│   ├── test_lineage.py           # 7 unit tests
│   ├── test_alerting.py          # 9 unit tests
│   ├── test_validators.py        # 10 unit tests
│   └── integration/
│       └── test_full_pipeline.py # 3 E2E integration tests
├── infra/
│   ├── configmap.yaml
│   ├── postgres-statefulset.yaml
│   ├── mlflow-deployment.yaml
│   ├── mlflow-service.yaml
│   └── hpa.yaml
├── scripts/
│   └── init_db.sh
├── docker-compose.yml
├── Dockerfile                    # Multi-stage (mlflow + dashboard)
├── Makefile
├── requirements.txt
└── .env.example
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- Docker Desktop (for Docker Compose)
- kubectl (for Kubernetes — optional)

### 1. Clone & Configure

```bash
git clone https://github.com/mhr-212/ml-model-tracking.git
cd ml-model-tracking

# Create virtualenv and install deps
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Configure environment
cp .env.example .env
```

### 2. Start the Stack

```bash
# Build images and start all services
make up

# Or manually:
docker compose up -d
```

Services will be available at:
| Service | URL | Credentials |
|---|---|---|
| **MLflow UI** | http://localhost:5000 | — |
| **Streamlit Dashboard** | http://localhost:8501 | — |
| **pgAdmin** | http://localhost:5433 | admin@mlops.local / admin_secret |

### 3. Run Experiments

```bash
# Generate synthetic datasets
make data

# Run all benchmarks
make all-experiments

# Or individually:
python experiments/train_classification.py
python experiments/train_regression.py
python experiments/hyperparameter_search.py --n-trials 50
python experiments/compare_runs.py
```

### 4. Run Tests

```bash
make test
# Expected output: 38 passed, coverage ≥ 70%
```

---

## 📖 Usage

### Using MLflowTracker in your own code

```python
from src.tracking.tracker import MLflowTracker
from src.tracking.lineage import DataLineage, ModelLineage

# Train and log — everything is auto-managed
with MLflowTracker(
    experiment_name="my-experiment",
    run_name="random-forest-v2",
    tags={"team": "ml-platform"},
) as tracker:

    tracker.log_params({"n_estimators": 200, "max_depth": 8})

    model.fit(X_train, y_train)
    metrics = {"accuracy": 0.97, "f1_score": 0.96}
    tracker.log_metrics(metrics)

    # Record full data + model provenance
    DataLineage(df=df, dataset_name="fraud-dataset-v3").log()
    ModelLineage(
        model_name="RandomForest",
        training_config={"n_estimators": 200},
        feature_names=feature_cols,
        target_name="label",
    ).log()

    # Register to MLflow Model Registry
    tracker.log_sklearn_model(model, artifact_path="model",
                              registered_model_name="fraud-detector")
```

### Model Registry Promotion

```python
from src.tracking.registry import ModelRegistry

registry = ModelRegistry(model_name="fraud-detector")

registry.promote_to_staging(version=3)
registry.promote_to_production(version=3, archive_existing=True)

# Load production model anywhere
prod_model = registry.get_production_model()
predictions = prod_model.predict(X_new)

# Compare runs in an experiment
leaderboard = registry.compare_runs("my-experiment", metric="accuracy", top_n=5)
print(leaderboard)
```

### Performance Alerting

```python
from src.monitoring.alerting import PerformanceAlertManager

alert = PerformanceAlertManager(
    webhook_url="https://hooks.slack.com/services/YOUR/WEBHOOK/URL",
    threshold=0.05,  # alert on 5%+ drop
)

# Compare current model vs production baseline
alert.check_and_alert(
    metric_name="accuracy",
    current_value=candidate_accuracy,
    baseline_value=production_accuracy,
    run_id=current_run_id,
    model_name="fraud-detector",
)
```

---

## 📊 Dashboard

The Streamlit dashboard provides:
- **Runs Table** — sortable, filterable experiment run browser
- **Metric Trends** — time-series line chart + distribution histogram
- **Radar Comparison** — overlay up to 6 models across multiple metrics
- **Parameters** — side-by-side hyperparameter comparison

```bash
# Start dashboard standalone (no Docker required)
make dashboard
```

---

## ☸️ Kubernetes

### Deployment

```bash
# Validate manifests (dry-run — no cluster needed)
make k8s-dry-run

# Deploy to your cluster
make k8s-apply
```

### Key Features
| Manifest | Config |
|---|---|
| `mlflow-deployment.yaml` | 3 replicas, rolling update, liveness/readiness probes |
| `postgres-statefulset.yaml` | StatefulSet with 10Gi PVC, headless service |
| `hpa.yaml` | Min 2, max 10 pods — scales on CPU (70%) and Memory (80%) |
| `configmap.yaml` | Env vars injected into pods |

### EKS (AWS)
```bash
# Create EKS cluster
eksctl create cluster --name mlops-cluster --region us-east-1 --nodes 3

# Apply manifests
kubectl apply -f infra/

# Watch scaling
kubectl get hpa mlflow-hpa -n mlops --watch
```

---

## 🧪 Testing

```bash
# Full suite with coverage
pytest tests/ -v --cov=src --cov-report=term-missing

# Unit tests only (fast)
pytest tests/ --ignore=tests/integration -v

# Integration tests
pytest tests/integration/ -v
```

| Test Module | Tests | Coverage Area |
|---|---|---|
| `test_tracker.py` | 9 | Context manager, logging, tagging, model upload |
| `test_lineage.py` | 7 | SHA-256 hashing, to_dict, artifact log |
| `test_alerting.py` | 9 | Threshold detection, webhook mock, history |
| `test_validators.py` | 10 | DataFrame, metrics, params, path validation |
| `test_full_pipeline.py` | 3 | E2E: train → log → query → assert |

---

## ⚠️ Error Handling

| Layer | Strategy |
|---|---|
| **Validation** | `ValidationError` / `TypeError` raised before any MLflow call |
| **MLflow exceptions** | Caught and re-raised with contextual log message |
| **Webhook failures** | Catch `httpx.HTTPStatusError` and `httpx.RequestError`, log and continue |
| **Training failures** | Context manager sets run status to `FAILED` on any exception |
| **Missing data** | `FileNotFoundError` with helpful "run generate_data.py first" message |

---

## 🔮 Innovation

**Automated performance alerting via webhooks** — unlike standard MLflow setups that require manual UI inspection, this system proactively notifies the team via Slack/Teams when any registered metric drops below the configurable threshold relative to the production baseline.

```
Candidate accuracy: 0.89
Production baseline: 0.97
Drop: 8.2% > threshold: 5.0%
→ 🚨 Slack alert fired with run context
```

---

## 👨‍💻 Author

**Muhammad Haroon Rasheed**

[![GitHub](https://img.shields.io/badge/GitHub-mhr--212-181717?style=flat&logo=github)](https://github.com/mhr-212)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Muhammad%20Haroon%20Rasheed-0A66C2?style=flat&logo=linkedin)](https://www.linkedin.com/in/muhammad-haroon-rasheed-51ba05229/)
