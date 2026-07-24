.PHONY: help install api ui test lint format clean demo docker

VENV := .venv
PY   := $(VENV)/bin/python
PIP  := uv pip

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install:  ## Create the venv and install dependencies
	uv venv --python 3.12
	$(PIP) install -e ".[dev]"
	@echo ""
	@echo "Next: cp .env.example .env  (then add an LLM key, or set LLM_PROVIDER=huggingface)"

api:  ## Run the FastAPI backend on :8000
	$(VENV)/bin/uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

ui:  ## Run the Streamlit frontend on :8501
	$(VENV)/bin/streamlit run frontend/streamlit_app.py

test:  ## Run the test suite
	$(VENV)/bin/pytest

test-fast:  ## Run tests that need no network or external binaries
	$(VENV)/bin/pytest -m "not integration"

cov:  ## Run tests with a coverage report
	$(VENV)/bin/pytest --cov=app --cov-report=term-missing

lint:  ## Lint with ruff
	$(VENV)/bin/ruff check app frontend tests

format:  ## Auto-fix lint issues and format
	$(VENV)/bin/ruff check --fix app frontend tests
	$(VENV)/bin/ruff format app frontend tests

demo:  ## Run the end-to-end curl walkthrough (needs `make api` running)
	./scripts/demo.sh

docker:  ## Build and start API + UI in Docker
	docker compose up --build

clean:  ## Remove caches and the local Milvus database
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	# milvus-lite creates a directory, not a single file.
	rm -rf data/milvus.db data/milvus.db.lock
	@echo "Cleaned. The venv and downloaded models were left in place."
