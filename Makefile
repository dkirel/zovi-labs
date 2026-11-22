.PHONY: setup lint fmt test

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
