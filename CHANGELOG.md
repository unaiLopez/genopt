# Changelog

All notable changes to genopt are documented here. The format follows [Keep a Changelog](https://keepachangelog.com).

## [0.11.0] - Unreleased

### Changed
- Packaging moved from `setup.py`, `setup.cfg` and `requirements.txt` to `pyproject.toml`. The version lives in
  `genopt.__version__`. Install for development with `pip install -e ".[dev]"`.
- The package ships a `py.typed` marker.

### Added
- `from genopt import Environment, Parameters, Results` and `genopt.__version__`.
- Optional extras: `genopt[plot]`, `genopt[dev]` and `genopt[docs]`.

### Removed
- The root `benchmark/` folder (Optuna notebooks). A reproducible benchmark will live inside the package.
