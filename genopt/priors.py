import numpy as np

from typing import Sequence


class MethodPrior:
    """
    Learns which method works best. The success rate of each one starts as Beta(1, 1), the uniform distribution, and
    every child bred with the method updates it. Thompson sampling: a method is chosen as often as it is likely to be
    the best.
    """

    def __init__(self, methods: Sequence):
        self.methods = methods
        self.successes = np.ones(len(methods))
        self.failures = np.ones(len(methods))

    def choose(self, count: int, rng: np.random.Generator) -> np.ndarray:
        """Index of a method for each of `count` uses."""
        success_rates = rng.beta(self.successes, self.failures, (count, len(self.methods)))
        return success_rates.argmax(axis=1)

    def update(self, chosen: np.ndarray, succeeded: np.ndarray) -> None:
        number_of_methods = len(self.methods)
        self.successes += np.bincount(chosen[succeeded], minlength=number_of_methods)
        self.failures += np.bincount(chosen[~succeeded], minlength=number_of_methods)
