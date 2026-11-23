# Developer shortcuts. Run from the repository root inside the planner_env
# conda environment (see README "Installation").
PYTHON ?= python
export MPLBACKEND ?= Agg

.PHONY: help install hooks lint test test-unit check experiment sumo

help:
	@echo "install    install Python dependencies (poetry + clustering extras)"
	@echo "hooks      install the pre-commit git hooks"
	@echo "lint       black, isort and ruff on all files"
	@echo "test-unit  fast unit tests (tests/)"
	@echo "test       full suite incl. smoke and planner regression"
	@echo "check      lint + full test suite (what CI runs)"
	@echo "experiment run the highway experiment"
	@echo "sumo       run the batch SUMO simulation over all scenarios"

install:
	pip install poetry==1.8.5
	poetry install --no-root
	pip install scikit-learn==1.7.2 frechetdist==0.6 Polygon3==3.0.9.1

hooks:
	pip install pre-commit==4.0.1
	pre-commit install

lint:
	pre-commit run --all-files --show-diff-on-failure

test-unit:
	$(PYTHON) -m pytest tests -q

test:
	$(PYTHON) -m pytest

check: lint test

# The experiment scripts resolve scenario paths relative to test_scripts/.
experiment:
	cd test_scripts && PYTHONPATH=.. $(PYTHON) gt_planner_experiment.py

sumo:
	cd test_scripts && PYTHONPATH=.. $(PYTHON) batch_simulation_for_sumo.py
