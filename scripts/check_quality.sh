#!/usr/bin/env bash
# Full quality gate. Subset pytest commands intentionally do not enable --cov:
# coverage is enforced only when the complete suite is collected.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
"$PY" -m pytest --cov=deep_research --cov-report=term-missing --cov-fail-under=80
"$PY" -m ruff check deep_research tests scripts
"$PY" -m mypy --follow-imports=silent \
  deep_research/research deep_research/llm/gate.py
