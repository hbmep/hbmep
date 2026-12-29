SHELL := bash
.ONESHELL:
.SHELLFLAGS := -eu -o pipefail -c

PY ?= python3.11
VENV := .venv
PIP := $(VENV)/bin/python -m pip
PIP_NO_CACHE := --no-cache-dir

PORT ?= 8000
FORCE ?= 0

ifeq ($(FORCE),1)
DOCS_FLAGS := -D nb_execution_mode=force -D nb_execution_raise_on_error=True
endif

.PHONY: base env env-cuda12 dev dev-cuda12 clean docs

base:
	rm -rf $(VENV) build
	@echo "Creating virtual environment with $(PY)..."
	$(PY) -m venv $(VENV)
	@echo "Upgrading pip..."
	$(PIP) install --upgrade pip

env: base
	@echo "Installing package..."
	$(PIP) install $(PIP_NO_CACHE) .

env-cuda12: base
	@echo "Installing package..."
	$(PIP) install $(PIP_NO_CACHE) ".[cuda12]"

dev: base
	@echo "Installing package for development..."
	$(PIP) install $(PIP_NO_CACHE) -e ".[dev]"

dev-cuda12: base
	@echo "Installing package for development..."
	$(PIP) install $(PIP_NO_CACHE) -e ".[dev,cuda12]"

clean:
	@echo "Cleaning docs output..."
	rm -rf docs/build docs/source/api/generated docs/source/tutorials/generated

docs: clean
	@echo "Building docs with sphinx-autobuild..."
	$(VENV)/bin/sphinx-autobuild --port $(PORT) $(DOCS_FLAGS) docs/source docs/build/html
