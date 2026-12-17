PYTHON ?= python3

.PHONY: help install lint test test-unit check

help:
	@printf '%s\n' \
		'make install    Install TensorFleet and development dependencies' \
		'make lint       Check Ruff lint and formatting' \
		'make test       Run the full suite, including supported integration tests' \
		'make test-unit  Run tests that do not start training workers' \
		'make test-models  Live recovery checks for all three models (may incur charges)' \
		'make test-gpt test-claude test-qwen  Select individual live checks' \
		'make ui-install Install dashboard dependencies (once)' \
		'make ui         Build and serve the local dashboard' \
		'make test-ui    Run dashboard API and browser tests' \
		'make check      Run lint and unit tests'

env:
	$(PYTHON) -m venv .venv
	. .venv/bin/activate && pip install --upgrade pip

install:
	$(PYTHON) -m pip install -e '.[dev]'

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

test:
	$(PYTHON) -m pytest -q -ra

test-unit:
	$(PYTHON) -m pytest -q -m 'not integration'

check: lint test-unit

.PHONY: test-models test-gpt test-claude test-qwen

test-models test-gpt test-claude test-qwen:
	$(PYTHON) -m tensorfleet.experiments.model_smoke $(@:test-%=%)

.PHONY: ui-install ui-build ui test-ui

ui-install:
	$(PYTHON) -m pip install -e '.[dev,ui]'
	npm --prefix ui ci

ui-build:
	NEXT_TELEMETRY_DISABLED=1 npm --prefix ui run build

ui: ui-build
	$(PYTHON) -m tensorfleet.dashboard

test-ui: ui-build
	$(PYTHON) -m pytest -q tests/test_dashboard.py
	PYTHON="$(PYTHON)" npm --prefix ui test
