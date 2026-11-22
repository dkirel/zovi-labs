.PHONY: setup lint fmt test forecast-daily forecast-m5

FORECASTING := pipelines/forecasting
USE_FEATURES ?= true
KEDRO_RUN := cd $(FORECASTING) && KEDRO_DISABLE_TELEMETRY=1 uv run kedro run

setup: ## Install all workspace packages and dev tools, and install git hooks
	uv sync --all-packages
	uv run pre-commit install

lint: ## Lint and type-check
	uv run ruff check .
	uv run ruff format --check .
	uv run pyright

fmt: ## Format and auto-fix lint issues
	uv run ruff format .
	uv run ruff check --fix .

test: ## Run all tests
	uv run pytest

forecast-daily: ## Forecasting pipeline on synthetic daily data (USE_FEATURES=false for univariate)
	$(KEDRO_RUN) --params "dataset=synthetic,frequency=daily,use_features=$(USE_FEATURES)"

forecast-m5: ## Forecasting pipeline on the M5 daily subset (downloads once into data/01_raw)
	$(KEDRO_RUN) --params "dataset=m5,frequency=daily,use_features=$(USE_FEATURES)"
