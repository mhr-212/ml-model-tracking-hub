# ============================================================
# ML Model Performance Tracking — Makefile
# ============================================================
.PHONY: help install up down logs ps clean experiment dashboard test lint
.DEFAULT_GOAL := help

PYTHON      := python
PIP         := pip
COMPOSE     := docker compose
PROJECT     := ml-model-tracking

help: ## Show available commands
	@echo ""
	@echo "  ML Model Performance Tracking"
	@echo "  ─────────────────────────────────────────"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}'
	@echo ""

# ──────────────────────────────────────────────
# Environment
# ──────────────────────────────────────────────
install: ## Install Python dependencies
	$(PIP) install -r requirements.txt

install-dev: ## Install with dev/lint tools
	$(PIP) install -r requirements.txt
	pre-commit install

env: ## Copy .env.example to .env
	cp .env.example .env
	@echo "✅  .env created — update credentials before use"

# ──────────────────────────────────────────────
# Docker
# ──────────────────────────────────────────────
build: ## Build Docker images
	$(COMPOSE) build

up: ## Start all services (detached)
	$(COMPOSE) up -d
	@echo "✅  Services started"
	@echo "   MLflow UI  → http://localhost:5000"
	@echo "   pgAdmin    → http://localhost:5433"
	@echo "   Dashboard  → http://localhost:8501"

down: ## Stop all services
	$(COMPOSE) down

restart: ## Restart all services
	$(COMPOSE) restart

logs: ## Tail logs for all services
	$(COMPOSE) logs -f

ps: ## Show service status
	$(COMPOSE) ps

clean: ## Remove containers, volumes, images
	$(COMPOSE) down -v --rmi local
	@echo "🧹  Cleaned up Docker resources"

# ──────────────────────────────────────────────
# Experiments
# ──────────────────────────────────────────────
data: ## Generate synthetic datasets
	$(PYTHON) experiments/generate_data.py

experiment-cls: data ## Run classification experiment
	$(PYTHON) experiments/train_classification.py

experiment-reg: data ## Run regression experiment
	$(PYTHON) experiments/train_regression.py

experiment-hpo: data ## Run Optuna HPO experiment
	$(PYTHON) experiments/hyperparameter_search.py

compare: ## Compare runs and print leaderboard
	$(PYTHON) experiments/compare_runs.py

all-experiments: data experiment-cls experiment-reg experiment-hpo compare ## Run all experiments

# ──────────────────────────────────────────────
# Dashboard
# ──────────────────────────────────────────────
dashboard: ## Launch Streamlit dashboard
	streamlit run src/monitoring/dashboard.py --server.port 8501

# ──────────────────────────────────────────────
# Testing
# ──────────────────────────────────────────────
test: ## Run full test suite
	pytest tests/ -v --tb=short --cov=src --cov-report=term-missing

test-unit: ## Run unit tests only
	pytest tests/ -v --ignore=tests/integration --tb=short

test-integration: ## Run integration tests
	pytest tests/integration/ -v --tb=short

test-fast: ## Run tests, stop on first failure
	pytest tests/ -x -v --tb=short

# ──────────────────────────────────────────────
# Code Quality
# ──────────────────────────────────────────────
lint: ## Run ruff linter
	ruff check src/ experiments/ tests/

format: ## Auto-format with ruff
	ruff format src/ experiments/ tests/

typecheck: ## Run mypy type-checker
	mypy src/ experiments/

# ──────────────────────────────────────────────
# Kubernetes
# ──────────────────────────────────────────────
k8s-dry-run: ## Validate K8s manifests (dry-run)
	kubectl apply --dry-run=client -f infra/

k8s-apply: ## Deploy to current kubectl context
	kubectl apply -f infra/
	@echo "✅  Deployed to Kubernetes"

k8s-delete: ## Remove K8s resources
	kubectl delete -f infra/
