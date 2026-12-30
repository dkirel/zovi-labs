.PHONY: setup lint fmt test test-live migrate forecast-daily forecast-m5 forecast-monthly forecast-tourism forecast-food-demand

PIPELINES := pipelines
AGENT ?= mna_prospector
# Each worker can take about 700 MB. PYTEST_WORKERS=0 runs the tests one at a time.
PYTEST_WORKERS ?= 2
USE_FEATURES ?= true
FREQUENCY ?= daily
HIERARCHY ?= true
SKIP_PREP ?= false
FOOD_CENTERS ?= 10
FOOD_MEALS ?= 10
FOOD_HOLDOUT ?= auto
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

test: ## Run all offline tests in parallel (PYTEST_WORKERS=2)
	uv run pytest -n $(PYTEST_WORKERS)

test-live: ## Send real requests to the models chosen in settings.yaml (AGENT=mna_prospector)
	uv run pytest agents/$(AGENT) -m live -v

migrate: ## Upgrade an agent's database schema to the latest revision (AGENT=mna_prospector)
	uv run alembic -c agents/$(AGENT)/alembic.ini upgrade head

forecast-daily: ## Synthetic daily data (USE_FEATURES=false: univariate; SKIP_PREP=true: reuse raw data)
	$(KEDRO_RUN) --params "dataset=synthetic,frequency=daily,use_features=$(USE_FEATURES),$(RUN_FLAGS)"

forecast-m5: ## M5 subset; downloads once into data/01_raw (FREQUENCY=monthly USE_FEATURES=false: monthly)
	$(KEDRO_RUN) --params "dataset=m5,frequency=$(FREQUENCY),use_features=$(USE_FEATURES),$(RUN_FLAGS)"

forecast-monthly: ## Synthetic daily data rolled up to monthly (same USE_FEATURES/SKIP_PREP)
	$(KEDRO_RUN) --params "dataset=synthetic,frequency=monthly,use_features=$(USE_FEATURES),$(RUN_FLAGS)"

forecast-tourism: ## Tourism Large, monthly, no features; downloads once into data/01_raw
	$(KEDRO_RUN) --params "dataset=tourism,frequency=monthly,$(RUN_FLAGS)"

forecast-food-demand: ## Kaggle weekly meal demand; FOOD_HOLDOUT=0 forecasts weeks 146-155
	$(KEDRO_RUN) --params "dataset=food_demand,frequency=weekly,use_features=$(USE_FEATURES),datasets.food_demand.n_centers=$(FOOD_CENTERS),datasets.food_demand.n_meals=$(FOOD_MEALS),datasets.food_demand.holdout_periods=$(FOOD_HOLDOUT),$(RUN_FLAGS)"
