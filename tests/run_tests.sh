#!/bin/sh
# Runs the whole test suite from the repository root.
cd "$(dirname "$0")/.." || exit 1
python -m pytest tests -v "$@"
