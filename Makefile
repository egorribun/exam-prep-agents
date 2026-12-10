.DEFAULT_GOAL := help
.PHONY: help install lint format typecheck test cov check qdrant lmstudio seed tickets simulate demo clean

help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "\033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Install all dependencies, including dev tools
	uv sync --all-extras --dev

lint: ## Run ruff lint and format check
	uv run ruff check .
	uv run ruff format --check .

format: ## Format code with ruff
	uv run ruff format .

typecheck: ## Run mypy in strict mode on src
	uv run mypy src

test: ## Run the offline test suite (skips the live marker)
	uv run pytest -m "not live"

cov: ## Run the offline test suite with a coverage report
	uv run pytest -m "not live" --cov=exam_prep --cov-report=term-missing --cov-report=html

check: lint typecheck test ## Run lint, typecheck and tests, as in CI

qdrant: ## Start Qdrant in Docker
	docker compose up -d qdrant

lmstudio: ## Start the LM Studio server and load the model
	lms server start && lms load qwen/qwen3.5-9b --context-length 16384 --gpu max -y

seed: ## Load source data (exam-prep seed)
	uv run exam-prep seed

tickets: ## Generate exam tickets (exam-prep tickets)
	uv run exam-prep tickets

simulate: ## Run the student simulation with the configured provider
	uv run exam-prep simulate

demo: ## Offline end-to-end demo: mock LLM, hash embeddings, in-memory Qdrant
	EXAM_PREP_LLM_PROVIDER=mock EXAM_PREP_EMBEDDING_PROVIDER=hash EXAM_PREP_QDRANT_URL=:memory: uv run exam-prep simulate --provider mock

clean: ## Remove caches and coverage artifacts
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage coverage.xml htmlcov
	find . -path ./.venv -prune -o -type d -name __pycache__ -exec rm -rf {} +
