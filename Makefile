.DEFAULT_GOAL := help
.PHONY: help install test lint format run

help:  ## List the available targets
	@grep -E '^[a-z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

install:  ## Install runtime and test dependencies
	pip install -r requirements-dev.txt

# What CI runs. REQUIRE_MODEL_STACK=1 makes a broken torch install fail
# the suite instead of skipping the model tests.
test:  ## Run the test suite
	REQUIRE_MODEL_STACK=1 python -m pytest

lint:  ## Check style with ruff (lint rules and formatting)
	python -m ruff check .
	python -m ruff format --check .

format:  ## Apply ruff formatting and safe lint fixes
	python -m ruff check --fix .
	python -m ruff format .

run:  ## Start the API with auto-reload on port 8080
	uvicorn app.main:app --reload --port 8080
