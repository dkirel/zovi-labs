.PHONY: setup lint fmt test forecast-daily forecast-m5 forecast-monthly forecast-tourism

PIPELINES := pipelines
USE_FEATURES ?= true
FREQUENCY ?= daily
HIERARCHY ?= true
SKIP_PREP ?= false
# SKIP_PREP=true starts at ingestion and reuses data/01_raw/<dataset>/<frequency>/ from an earlier run
# HIERARCHY=false forecasts the flat bottom-level series only (no aggregation/reconciliation)
KEDRO_RUN := cd $(PIPELINES) && KEDRO_DISABLE_TELEMETRY=1 uv run kedro run --pipeline forecasting \
	$(if $(filter true,$(SKIP_PREP)),--from-nodes validate_inputs,)
RUN_FLAGS = hierarchy.enabled=$(HIERARCHY)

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

forecast-daily: ## Synthetic daily data (USE_FEATURES=false: univariate; SKIP_PREP=true: reuse raw data)
	$(KEDRO_RUN) --params "dataset=synthetic,frequency=daily,use_features=$(USE_FEATURES),$(RUN_FLAGS)"

forecast-m5: ## M5 subset; downloads once into data/01_raw (FREQUENCY=monthly USE_FEATURES=false: monthly)
	$(KEDRO_RUN) --params "dataset=m5,frequency=$(FREQUENCY),use_features=$(USE_FEATURES),$(RUN_FLAGS)"

forecast-monthly: ## Synthetic daily data rolled up to monthly (same USE_FEATURES/SKIP_PREP)
	$(KEDRO_RUN) --params "dataset=synthetic,frequency=monthly,use_features=$(USE_FEATURES),$(RUN_FLAGS)"

forecast-tourism: ## Tourism Large, monthly, no features; downloads once into data/01_raw
	$(KEDRO_RUN) --params "dataset=tourism,frequency=monthly,$(RUN_FLAGS)"
