# Changelog

All notable changes to genopt are documented here. The format follows [Keep a Changelog](https://keepachangelog.com).

## [0.11.0] - Unreleased

### Changed
- `Environment` is renamed to `GeneticOptimizer` (`genopt/optimizer.py`). `Environment` keeps working with a
  `DeprecationWarning` and will be removed in 1.0.0; importing `genopt` alone never warns.
- Packaging moved from `setup.py`, `setup.cfg` and `requirements.txt` to `pyproject.toml`. The version lives in
  `genopt.__version__`. Install for development with `pip install -e ".[dev]"`.
- The package ships a `py.typed` marker.

### Added
- `from genopt import GeneticOptimizer`.
- `from genopt import GeneticOptimizer, Parameters, Results` and `genopt.__version__`.
- Optional extras: `genopt[plot]`, `genopt[dev]` and `genopt[docs]`.

### Removed
- The root `benchmark/` folder (Optuna notebooks). A reproducible benchmark will live inside the package.
