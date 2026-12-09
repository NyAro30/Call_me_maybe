USER := $(shell whoami)

UV_CACHE_DIR := /goinfre/$(USER)/.cache/uv
HF_HOME := /tmp/$(USER)/huggingface
HF_HUB_CACHE := $(HF_HOME)/hub

export UV_CACHE_DIR
export HF_HOME
export HF_HUB_CACHE

.PHONY: install run debug clean lint lint-strict test


install:
	mkdir -p "$(UV_CACHE_DIR)"
	mkdir -p "$(HF_HUB_CACHE)"
	uv sync

run:
	uv run python -m src

debug:
	uv run python -m pdb -m src

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .mypy_cache -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	rm -rf data/output/function_calling_results.json

lint:
	uv run flake8 . --exclude=.venv,llm_sdk
	uv run pydocstyle src/
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 . --exclude=.venv,llm_sdk
	uv run pydocstyle src/
	uv run mypy . --strict

bonus:
	uv run python -m src --model HuggingFaceTB/SmolLM2-360M-Instruct
