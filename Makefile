
.PHONY: install run debug clean lint lint-strict test

GOinfre := /goinfre/$(USER)

export HF_HOME := $(GOinfre)/.cache/huggingface
export HF_HUB_CACHE := $(HF_HOME)/hub
export UV_CACHE_DIR := $(GOinfre)/.cache/uv
export TORCH_HOME := $(GOinfre)/.cache/torch
export XDG_CACHE_HOME := $(GOinfre)/.cache/xdg
export TMPDIR := $(GOinfre)/tmp

install:
	mkdir -p $(HF_HUB_CACHE) $(UV_CACHE_DIR) $(TORCH_HOME) $(XDG_CACHE_HOME) $(TMPDIR)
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
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 . --exclude=.venv,llm_sdk
	uv run mypy . --strict
