"""Reproducible benchmark of genopt: `python -m genopt.benchmark --help`. See docs/benchmark.md."""
from genopt.benchmark.problem import Problem
from genopt.benchmark.runner import run

__all__ = ['Problem', 'run']
