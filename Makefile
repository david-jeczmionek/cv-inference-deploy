.DEFAULT_GOAL := help
.PHONY: help install test test-log lint format run benchmark

help:  ## List the available targets
	@grep -E '^[a-z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

install:  ## Install runtime and test dependencies
	pip install -r requirements-dev.txt

# What CI runs. REQUIRE_MODEL_STACK=1 makes a broken torch install fail
# the suite instead of skipping the model tests.
test:  ## Run the test suite
	REQUIRE_MODEL_STACK=1 python -m pytest

# results/pytest.txt: the Python and package versions, the command, then the
# test output with the clone's path shortened to the repository name.
test-log:  ## Run the test suite and save versions and output to results/pytest.txt
	@{ python --version; \
	  python -m pip list 2>/dev/null | grep -iE '^(fastapi|httpx2|numpy|pillow|pydantic|pytest|python-multipart|slowapi|starlette|torch|torchvision|uvicorn) '; \
	  echo 'REQUIRE_MODEL_STACK=1 python -m pytest'; } > results/pytest.txt
	@REQUIRE_MODEL_STACK=1 python -m pytest > results/pytest.out 2>&1; status=$$?; \
	  sed 's|$(CURDIR)|$(notdir $(CURDIR))|g' results/pytest.out >> results/pytest.txt; \
	  rm -f results/pytest.out; tail -n 1 results/pytest.txt; exit $$status

lint:  ## Check style with ruff (lint rules and formatting)
	python -m ruff check .
	python -m ruff format --check .

format:  ## Apply ruff formatting and safe lint fixes
	python -m ruff check --fix .
	python -m ruff format .

# results/latency.json and docs/images/latency.png (the figure needs matplotlib). Every number
# depends on the machine's load, which is recorded with them: run it on an otherwise idle machine.
benchmark:  ## Latency, throughput and memory of the model path, random weights (no download)
	python scripts/benchmark.py --plot

# Local development: auth is off unless API_KEY is set (or AUTH_DISABLED=false is passed).
run:  ## Start the API with auto-reload on port 8080, auth off
	AUTH_DISABLED=$${AUTH_DISABLED:-true} uvicorn app.main:app --reload --port 8080
