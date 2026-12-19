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
    problem score (mean over seeds), the category scores (mean over problems) and the suite score (mean over categories).

    Returns `{'problems': {name: interval}, 'categories': {category: interval}, 'suite': interval}` where an interval is
    `(low, high)` or None when it is not defined (every problem below it has a single seed). Deterministic: the
    generator is `np.random.default_rng(random_state)` and problems are visited in sorted order.
    """
    rng = np.random.default_rng(random_state)
    low, high = 100 * (1 - confidence) / 2, 100 * (1 + confidence) / 2
    problem_means: Dict[str, np.ndarray] = {}
    intervals: dict = {'problems': {}, 'categories': {}}
    category_means = []
    for category in sorted(scores):
        means = []
        for name in sorted(scores[category]):
            values = np.asarray(scores[category][name], dtype=float)
            draws = rng.integers(0, len(values), size=(replicates, len(values)))
            problem_means[name] = values[draws].mean(axis=1)
            means.append(problem_means[name])
            intervals['problems'][name] = _interval(problem_means[name], low, high) if len(values) > 1 else None
        category_mean = np.mean(means, axis=0)
        category_means.append(category_mean)
        defined = any(len(v) > 1 for v in scores[category].values())
        intervals['categories'][category] = _interval(category_mean, low, high) if defined else None
    defined = any(len(v) > 1 for problems in scores.values() for v in problems.values())
    intervals['suite'] = _interval(np.mean(category_means, axis=0), low, high) if defined else None
    return intervals


def _interval(replicates: np.ndarray, low: float, high: float) -> Tuple[float, float]:
    lower, upper = np.percentile(replicates, [low, high])
    return float(lower), float(upper)
