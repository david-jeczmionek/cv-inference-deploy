.PHONY: install test run

install:
	pip install -r requirements-dev.txt

# What CI runs. REQUIRE_MODEL_STACK=1 makes a broken torch install fail
# the suite instead of skipping the model tests.
test:
	REQUIRE_MODEL_STACK=1 python -m pytest

run:
	uvicorn app.main:app --reload --port 8080
