"""Bootstrap confidence intervals of the benchmark scores, resampling the seeds of every problem."""
import numpy as np

from typing import Dict, Optional, Sequence, Tuple

Interval = Optional[Tuple[float, float]]
REPLICATES = 2000
CONFIDENCE = 0.95


def bootstrap_scores(scores: Dict[str, Dict[str, Sequence[float]]], replicates: int = REPLICATES,
                     confidence: float = CONFIDENCE, random_state: int = 0) -> dict:
    """
    Percentile bootstrap over the seeds. `scores` maps category -> problem -> the score of each seed.
    Every replicate resamples the seeds of each problem (with replacement, independently per problem) and recomputes the
    problem score (mean over seeds), the category scores (mean over problems) and the suite score (mean over
    categories).

    Returns `{'problems': {name: interval}, 'categories': {category: interval}, 'suite': interval}` where an interval is
    `(low, high)` or None when it is not defined (every problem below it has a single seed). Deterministic: the
    generator is `np.random.default_rng(random_state)` and problems are visited in sorted order.
    """
    rng = np.random.default_rng(random_state)
    low = 100 * (1 - confidence) / 2
    high = 100 * (1 + confidence) / 2
    intervals: dict = {'problems': {}, 'categories': {}}
    category_means = []
    any_defined = False
    for category in sorted(scores):
        problem_means = []
        category_defined = False
        for name in sorted(scores[category]):
            values = np.asarray(scores[category][name], dtype=float)
            draws = rng.integers(0, len(values), size=(replicates, len(values)))
            means = values[draws].mean(axis=1)
            problem_means.append(means)
            defined = len(values) > 1
            category_defined = category_defined or defined
            intervals['problems'][name] = _interval(means, low, high) if defined else None
        means = np.mean(problem_means, axis=0)
        category_means.append(means)
        any_defined = any_defined or category_defined
        intervals['categories'][category] = _interval(means, low, high) if category_defined else None
    suite_means = np.mean(category_means, axis=0)
    intervals['suite'] = _interval(suite_means, low, high) if any_defined else None
    return intervals


def _interval(replicates: np.ndarray, low: float, high: float) -> Tuple[float, float]:
    lower, upper = np.percentile(replicates, [low, high])
    return float(lower), float(upper)
