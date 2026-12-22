"""
Problems whose good values span several orders of magnitude, so they need `log=True` params: a quadratic bowl in
log10 space around a known optimum. Uniform sampling would waste almost every evaluation on the largest decade.
"""
import math

import numpy as np

from typing import List

from genopt.benchmark.problem import Problem, default_budget, gene_names
from genopt.parameters import Parameters


class HyperparameterSurrogate:
    """
    Validation error of an imaginary gradient boosting model. Minimum 0.1 at learning_rate = 1e-3,
    regularization = 1e-5, trees = 100 and dropout = 0.2.
    """

    def __call__(self, genes: dict) -> float:
        learning_rate = 0.02 * (math.log10(genes['learning_rate']) + 3) ** 2
        regularization = 0.01 * (math.log10(genes['regularization']) + 5) ** 2
        trees = 0.03 * (math.log10(genes['trees']) - 2) ** 2
        dropout = 0.5 * (genes['dropout'] - 0.2) ** 2
        return 0.1 + learning_rate + regularization + trees + dropout


class LogDistance:
    """Sum of squared distances in log10 space to a target per gene. Minimum 0 at the targets."""

    def __init__(self, dims: int, log10_targets: np.ndarray):
        self.names = gene_names(dims)
        self.log10_targets = np.asarray(log10_targets, dtype=float)

    def __call__(self, genes: dict) -> float:
        logs = np.log10([genes[name] for name in self.names])
        return float(np.sum((logs - self.log10_targets) ** 2))

    def targets(self, integers: bool = False) -> dict:
        values = 10.0 ** self.log10_targets
        if integers:
            values = np.round(values).astype(int)
        return dict(zip(self.names, values))


def log_scale_problems() -> List[Problem]:
    surrogate_params = {'learning_rate': Parameters.suggest_float(1e-6, 1, log=True),
                        'regularization': Parameters.suggest_float(1e-8, 0.1, log=True),
                        'trees': Parameters.suggest_int(1, 1000, log=True),
                        'dropout': Parameters.suggest_float(0.0, 0.9)}
    floats = LogDistance(10, np.linspace(-6, 1, 10))
    float_params = {name: Parameters.suggest_float(1e-8, 1e2, log=True) for name in floats.names}
    integers = LogDistance(5, np.log10([3, 20, 150, 1200, 8000]))
    int_params = {name: Parameters.suggest_int(1, 10_000, log=True) for name in integers.names}
    return [
        Problem('log-hyperparameter-surrogate', 'log-scale', surrogate_params, HyperparameterSurrogate(), 'minimize',
                default_budget(4), optimum=0.1,
                optimum_genes={'learning_rate': 1e-3, 'regularization': 1e-5, 'trees': 100, 'dropout': 0.2}),
        Problem('log-distance-10d', 'log-scale', float_params, floats, 'minimize', default_budget(10), optimum=0.0,
                optimum_genes=floats.targets()),
        Problem('log-integer-distance-5d', 'log-scale', int_params, integers, 'minimize', default_budget(5),
                optimum=0.0, optimum_genes=integers.targets(integers=True)),
    ]
