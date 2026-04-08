.PHONY: serve ingest clean install help

# Load .env if it exists
ifneq (,$(wildcard .env))
    include .env
    export
endif

HOST  ?= 0.0.0.0
PORT  ?= 8000

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

serve: ## Start the FastAPI dev server (hot-reload)
	uvicorn medbot.api.app:app --host $(HOST) --port $(PORT) --reload

serve-prod: ## Start the FastAPI production server
	uvicorn medbot.api.app:app --host $(HOST) --port $(PORT) --workers 4

ingest: ## Run the ingestion CLI
	python -m medbot.cli.main ingest

clean: ## Remove __pycache__ and .pyc files
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name '*.pyc' -delete 2>/dev/null || true

install: ## Install dependencies
	pip install -r requirements.txt
