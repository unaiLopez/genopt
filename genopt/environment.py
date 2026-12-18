"""Deprecated home of the optimizer. Use `genopt.GeneticOptimizer` instead."""
import warnings

from typing import Any

from genopt.optimizer import GeneticOptimizer


class Environment(GeneticOptimizer):
    """Deprecated alias of `GeneticOptimizer`, kept until genopt 1.0.0."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Same arguments as `GeneticOptimizer`; emits a DeprecationWarning."""
        warnings.warn('Environment is deprecated and will be removed in genopt 1.0.0. Use GeneticOptimizer instead.',
                      DeprecationWarning, stacklevel=2)
        super().__init__(*args, **kwargs)
