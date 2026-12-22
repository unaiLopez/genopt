"""
Local searches that minimize a function of [0, 1]^d from the point `x`. They are generators: they yield the points to
evaluate, one per row, receive their values, and end when they converge. `spread` is the scale of each coordinate.

They use element-wise operations, never BLAS or LAPACK, whose last bits depend on the CPU (see `search_space`).
"""
import math
import numpy as np

from typing import Generator, List, Optional, Tuple
from genopt.search_space import clip_to_unit

Search = Generator[np.ndarray, np.ndarray, None]

GRADIENT_STEP = 1e-6  # Of forward differences: one evaluation per coordinate.
PRECISE_GRADIENT_STEP = 1e-5  # Of central differences: two evaluations, used once forward differences are not enough.
MAX_GRADIENT = 1e150
FIRST_STEP = 0.05  # Of BFGS while it does not know the curvature.
MAX_BACKTRACKS = 12
SUFFICIENT_DECREASE = 1e-4  # A step is accepted when the value falls at least this share of what the slope promises.
MIN_CURVATURE = 1e-12  # Relative. Below it a step teaches nothing about the curvature.
MIN_IMPROVEMENT = 1e-13  # Relative. Below it a search has converged.
MAX_FULL_MATRIX = 60  # MA-ES learns a full matrix up to these coordinates, and a diagonal one above them.
MIN_STEP = 1e-11  # A search with smaller steps has converged.
MAX_STEP = 0.5


def bfgs(x: np.ndarray, value: float, spread: np.ndarray, rng: np.random.Generator) -> Search:
    """
    Quasi-Newton descent with numerical gradients: it learns the curvature (the inverse Hessian) from their changes.
    """
    precise = False
    inverse_hessian = None
    gradient = yield from _gradient(x, value, precise)
    while True:
        leaves_below = (x <= 0) & (gradient > 0)
        leaves_above = (x >= 1) & (gradient < 0)
        free = ~(leaves_below | leaves_above)
        slope = np.where(free, gradient, 0.0)
        if not slope.any():
            return

        if inverse_hessian is not None:
            direction = np.where(free, -_dot(inverse_hessian, slope), 0.0)
            goes_uphill = _dot(direction, slope) >= 0
            if goes_uphill:
                inverse_hessian = None
        if inverse_hessian is None:
            direction = -slope / np.abs(slope).max()
            step = FIRST_STEP
        else:
            largest = np.abs(direction).max()
            step = 1.0 if largest <= MAX_STEP else MAX_STEP / largest

        better = yield from _line_search(x, value, slope, direction, step)
        if better is None:
            if not precise:
                precise = True
                gradient = yield from _gradient(x, value, precise)
            elif inverse_hessian is not None:
                inverse_hessian = None
            else:
                return
            continue

        new_x, new_value = better
        new_gradient = yield from _gradient(new_x, new_value, precise)
        moved = new_x - x
        inverse_hessian = _updated(inverse_hessian, moved, new_gradient - gradient)
        barely_improved = value - new_value <= MIN_IMPROVEMENT * abs(value)
        barely_moved = np.abs(moved).max() < MIN_STEP
        x = new_x
        value = new_value
        gradient = new_gradient
        if barely_improved or barely_moved:
            if precise:
                return
            precise = True
            gradient = yield from _gradient(x, value, precise)


def _line_search(x: np.ndarray, value: float, slope: np.ndarray, direction: np.ndarray,
                 step: float) -> Generator[np.ndarray, np.ndarray, Optional[Tuple[np.ndarray, float]]]:
    """The first point along the direction, and its value, that improves enough. The step gets shorter until then."""
    for _ in range(MAX_BACKTRACKS):
        new_x = clip_to_unit(x + step * direction)
        values = yield new_x[None]
        new_value = float(values[0])
        promised_change = _dot(slope, new_x - x)
        if new_value < value + SUFFICIENT_DECREASE * promised_change:
            return new_x, new_value
        step /= 4
    return None


def _gradient(x: np.ndarray, value: float, precise: bool) -> Generator[np.ndarray, np.ndarray, np.ndarray]:
    """
    By finite differences. It is 0 where it is not finite or its square may overflow: the search does not move there.
    """
    dims = len(x)
    if precise:
        steps = np.diag(np.full(dims, PRECISE_GRADIENT_STEP))
        above = clip_to_unit(x + steps)
        below = clip_to_unit(x - steps)
        values = yield np.concatenate([above, below])
        ahead = values[:dims]
        behind = values[dims:]
        distance = np.diag(above - below)
    else:
        distance = np.where(x + GRADIENT_STEP <= 1, GRADIENT_STEP, -GRADIENT_STEP)
        ahead = yield x + np.diag(distance)
        behind = value
    with np.errstate(invalid='ignore', over='ignore'):
        gradient = (ahead - behind) / distance
    return np.where(np.abs(gradient) < MAX_GRADIENT, gradient, 0.0)


def _updated(inverse_hessian: Optional[np.ndarray], step: np.ndarray, change: np.ndarray) -> Optional[np.ndarray]:
    """The BFGS update for a step and the change of gradient it caused. Skipped when the curvature is not positive."""
    curvature = _dot(step, change)
    size = _dot(change, change)
    if size < np.finfo(float).tiny:
        return inverse_hessian
    if curvature <= MIN_CURVATURE * math.sqrt(_dot(step, step) * size):
        return inverse_hessian
    if inverse_hessian is None:
        inverse_hessian = np.diag(np.full(len(step), curvature / size))
    product = _dot(inverse_hessian, change)
    step_weight = (1 + _dot(change, product) / curvature) / curvature
    cross = np.outer(product, step)
    return inverse_hessian + np.outer(step, step) * step_weight - (cross + cross.T) / curvature


def ma_es(x: np.ndarray, value: float, spread: np.ndarray, rng: np.random.Generator) -> Search:
    """
    Matrix adaptation evolution strategy (Beyer and Sendhoff, 2017), a CMA-ES without eigenvalues: it samples around a
    mean, moves it to the best points and learns the shape (`matrix`) and the size (`sigma`) of the steps that work.
    """
    dims = len(x)
    samples = 4 + int(3 * math.log(dims))
    parents = samples // 2
    weights = _rank_weights(parents)
    mass = 1 / float((weights * weights).sum())  # The number of parents that really count.
    full = dims <= MAX_FULL_MATRIX

    # How fast it learns. A diagonal has fewer values to learn, so it learns faster.
    speed = 1.0 if full else (dims + 2) / 3
    path_rate = (mass + 2) / (dims + mass + 5)
    path_share = min(0.5, speed * 2 / ((dims + 1.3) ** 2 + mass))
    samples_share = min(1 - path_share, speed * 2 * (mass - 2 + 1 / mass) / ((dims + 2) ** 2 + mass))
    path_push = math.sqrt(path_rate * (2 - path_rate) * mass)
    damping = 1 + path_rate + 2 * max(0.0, math.sqrt((mass - 1) / (dims + 1)) - 1)
    expected_length = math.sqrt(dims) * (1 - 1 / (4 * dims) + 1 / (21 * dims ** 2))  # Of a random path.
    patience = 10 + 30 * dims // samples

    sigma = float(np.median(spread))
    matrix = np.eye(dims) if full else np.ones(dims)
    path = np.zeros(dims)
    best_values = []
    while True:
        normals = rng.normal(size=(samples, dims))
        if full:
            steps = np.array([_dot(matrix, normal) for normal in normals])
        else:
            steps = matrix * normals
        values = yield _reflect(x + sigma * steps)

        best = np.argsort(values, kind='stable')[:parents]
        normals = normals[best]
        steps = steps[best]
        x = x + sigma * (weights * steps).sum(axis=0)
        path = (1 - path_rate) * path + path_push * (weights * normals).sum(axis=0)

        if full:
            kept_share = 1 - (path_share + samples_share) / 2
            matrix = kept_share * matrix + path_share / 2 * np.outer(_dot(matrix, path), path)
            for weight, step, normal in zip(weights, steps, normals):
                matrix += samples_share / 2 * weight * np.outer(step, normal)
        else:
            path_change = path_share / 2 * (path * path - 1)
            samples_change = samples_share / 2 * ((weights * normals * normals).sum(axis=0) - 1)
            matrix = matrix * (1 + path_change + samples_change)

        path_length = math.sqrt(_dot(path, path))
        growth = math.exp(path_rate / damping * (path_length / expected_length - 1))
        sigma = min(MAX_STEP, sigma * growth)

        if sigma * np.abs(matrix).max() < MIN_STEP:
            return
        best_values.append(float(values[best[0]]))
        best_values = best_values[-patience:]
        if len(best_values) == patience and _is_flat(best_values):
            return


def _rank_weights(parents: int) -> np.ndarray:
    """The weight of each parent, one per row: the best one weighs the most, and they add up to 1."""
    weights = np.array([math.log(parents + 0.5) - math.log(rank) for rank in range(1, parents + 1)])
    return (weights / weights.sum())[:, None]


def _is_flat(values: List[float]) -> bool:
    lowest = min(values)
    gain = max(values) - lowest
    return not gain > MIN_IMPROVEMENT * abs(lowest)  # Also when the gain is NaN: every value is infinite.


def _reflect(points: np.ndarray) -> np.ndarray:
    """Folds the points at the bounds. Clipped, they would teach MA-ES steps it did not take."""
    return 1 - np.abs(1 - np.mod(points, 2))


def _dot(a: np.ndarray, b: np.ndarray):
    return (a * b).sum(axis=-1)
