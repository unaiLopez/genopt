"""Scale-free quality metrics shared by every benchmark problem."""
import numpy as np

MAX_DIGITS = 8
MIN_REGRET = 10.0 ** -MAX_DIGITS


def quality(regret: float) -> float:
    """Digits of precision: `clip(-log10(max(regret, 1e-8)), 0, 8)`. A regret of 1 (as bad as random) scores 0."""
    digits = -np.log10(max(regret, MIN_REGRET))
    return float(np.clip(digits, 0, MAX_DIGITS)) + 0.0  # + 0.0 turns -0.0 into 0.0.


def to_score(digits: float) -> float:
    """
    The 0-100 score of a quality in digits: `100 * min(digits, MAX_DIGITS) / MAX_DIGITS`. 0 is no better than a random
    point, every +12.5 points is an error 10x smaller, 50 is 1e-4 of a random point's error and 100 is solved.
    """
    return 100.0 * float(np.clip(digits, 0, MAX_DIGITS)) / MAX_DIGITS


def non_dominated(points: np.ndarray) -> np.ndarray:
    """Rows of `points` (minimization) that no other row dominates. Duplicates are kept once."""
    # Sorted lexicographically: only earlier rows can dominate.
    points = np.unique(np.asarray(points, dtype=float), axis=0)
    front = np.empty((0, points.shape[1]))
    for point in points:
        is_dominated = (front <= point).all(axis=1).any()
        if not is_dominated:
            front = np.vstack([front, point])
    return front


def hypervolume(points: np.ndarray, reference: np.ndarray) -> float:
    """
    Volume dominated by `points` and bounded by `reference` (minimization), exact for 2 and 3 objectives.
    Points that do not dominate the reference point add nothing.
    """
    reference = np.asarray(reference, dtype=float)
    points = np.asarray(points, dtype=float).reshape(-1, len(reference))
    is_inside = (points < reference).all(axis=1)
    points = points[is_inside]
    if len(points) == 0:
        return 0.0
    if len(reference) == 2:
        return _hypervolume_2d(points, reference)
    if len(reference) == 3:
        return _hypervolume_3d(points, reference)
    raise ValueError('The hypervolume is implemented for 2 and 3 objectives.')


def _hypervolume_2d(points: np.ndarray, reference: np.ndarray) -> float:
    """Area of the staircase: sweep from the lowest first objective keeping the lowest second objective so far."""
    area = 0.0
    lowest_y = reference[1]
    order = np.argsort(points[:, 0], kind='stable')
    for x, y in points[order]:
        if y < lowest_y:
            area += (reference[0] - x) * (lowest_y - y)
            lowest_y = y
    return float(area)


def _hypervolume_3d(points: np.ndarray, reference: np.ndarray) -> float:
    """Slices the volume along the third objective: each slab is the 2D hypervolume of the points below it."""
    points = points[np.argsort(points[:, 2], kind='stable')]
    next_z = np.append(points[1:, 2], reference[2])
    heights = next_z - points[:, 2]
    volume = 0.0
    for i, height in enumerate(heights):
        if height > 0:
            area = _hypervolume_2d(points[:i + 1, :2], reference[:2])
            volume += height * area
    return float(volume)
