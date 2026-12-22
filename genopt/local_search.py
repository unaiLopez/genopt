"""
Local searches that minimize a function of [0, 1]^d from the point `x`. They are generators: they yield the points to
evaluate, one per row, receive their values, and end when they converge. `spread` is the scale of each coordinate.

They use element-wise operations, never BLAS or LAPACK, whose last bits depend on the CPU (see `search_space`).
"""
import math
import numpy as np

from typing import Generator

Search = Generator[np.ndarray, np.ndarray, None]

GRADIENT_STEP = 1e-6  # Of forward differences: one evaluation per coordinate.
PRECISE_GRADIENT_STEP = 1e-5  # Of central differences: two evaluations, used once forward differences are not enough.
MAX_GRADIENT = 1e150
FIRST_STEP = 0.05  # Of BFGS while it does not know the curvature.
MAX_BACKTRACKS = 12
MIN_IMPROVEMENT = 1e-13  # Relative. Below it a search has converged.
MAX_FULL_MATRIX = 60  # MA-ES learns a full matrix up to these coordinates, and a diagonal one above them.
MIN_STEP, MAX_STEP = 1e-11, 0.5  # A search with smaller steps has converged.


def bfgs(x: np.ndarray, value: float, spread: np.ndarray, rng: np.random.Generator) -> Search:
    """Quasi-Newton descent with numerical gradients: it learns the curvature (the inverse Hessian) from their changes."""
    precise, inverse_hessian = False, None
    gradient = yield from _gradient(x, value, precise)
    while True:
        free = ~((x <= 0) & (gradient > 0) | (x >= 1) & (gradient < 0))  # The others would leave the bounds.
        slope = np.where(free, gradient, 0.0)
        if not slope.any():
            return
        direction = -slope if inverse_hessian is None else np.where(free, -_dot(inverse_hessian, slope), 0.0)
        if _dot(direction, slope) >= 0:
            inverse_hessian, direction = None, -slope
        largest = np.abs(direction).max()
        if inverse_hessian is None:
            direction, step = direction / largest, FIRST_STEP
        else:
            step = 1.0 if largest <= MAX_STEP else MAX_STEP / largest
        for _ in range(MAX_BACKTRACKS):
            new_x = _clip(x + step * direction)
            new_value = float((yield new_x[None])[0])
            if new_value < value + 1e-4 * _dot(slope, new_x - x):
                break
            step /= 4
        else:
            if not precise:
                precise = True
                gradient = yield from _gradient(x, value, precise)
            elif inverse_hessian is not None:
                inverse_hessian = None
            else:
                return
            continue

        new_gradient = yield from _gradient(new_x, new_value, precise)
        inverse_hessian = _updated(inverse_hessian, new_x - x, new_gradient - gradient)
        converged = value - new_value <= MIN_IMPROVEMENT * abs(value) or np.abs(new_x - x).max() < MIN_STEP
        x, value, gradient = new_x, new_value, new_gradient
        if converged and precise:
            return
        if converged:
            precise = True
            gradient = yield from _gradient(x, value, precise)


def _gradient(x: np.ndarray, value: float, precise: bool) -> Generator[np.ndarray, np.ndarray, np.ndarray]:
    """By finite differences. It is 0 where it is not finite or its square may overflow: the search does not move there."""
    if precise:
        steps = np.diag(np.full(len(x), PRECISE_GRADIENT_STEP))
        above, below = _clip(x + steps), _clip(x - steps)
        steps = np.diag(above - below)
        values = yield np.concatenate([above, below])
        values, value = values[:len(x)], values[len(x):]
    else:
        steps = np.where(x + GRADIENT_STEP <= 1, GRADIENT_STEP, -GRADIENT_STEP)
        values = yield x + np.diag(steps)
    with np.errstate(invalid='ignore', over='ignore'):
        gradient = (values - value) / steps
    return np.where(np.abs(gradient) < MAX_GRADIENT, gradient, 0.0)


def _updated(inverse_hessian, step: np.ndarray, change: np.ndarray):
    """The BFGS update for a step and the change of gradient it caused. Skipped when the curvature is not positive."""
    curvature, size = _dot(step, change), _dot(change, change)
    if size < np.finfo(float).tiny or curvature <= 1e-12 * math.sqrt(_dot(step, step) * size):
        return inverse_hessian
    if inverse_hessian is None:
        inverse_hessian = np.diag(np.full(len(step), curvature / size))
    product = _dot(inverse_hessian, change)
    cross = np.outer(product, step)
    return (inverse_hessian + np.outer(step, step) * ((1 + _dot(change, product) / curvature) / curvature)
            - (cross + cross.T) / curvature)


def ma_es(x: np.ndarray, value: float, spread: np.ndarray, rng: np.random.Generator) -> Search:
    """
    Matrix adaptation evolution strategy (Beyer and Sendhoff, 2017), a CMA-ES without eigenvalues: it samples around a
    mean, moves it to the best points and learns the shape (`matrix`) and the size (`sigma`) of the steps that work.
    """
    dims = len(x)
    samples = 4 + int(3 * math.log(dims))
    parents = samples // 2
    weights = np.array([math.log(parents + 0.5) - math.log(rank) for rank in range(1, parents + 1)])
    weights = (weights / weights.sum())[:, None]
    mass = 1 / float((weights * weights).sum())
    full = dims <= MAX_FULL_MATRIX
    speed = 1.0 if full else (dims + 2) / 3  # A diagonal has fewer values to learn.
    path_rate = (mass + 2) / (dims + mass + 5)
    path_share = min(0.5, speed * 2 / ((dims + 1.3) ** 2 + mass))
    samples_share = min(1 - path_share, speed * 2 * (mass - 2 + 1 / mass) / ((dims + 2) ** 2 + mass))
    damping = 1 + path_rate + 2 * max(0.0, math.sqrt((mass - 1) / (dims + 1)) - 1)
    expected_length = math.sqrt(dims) * (1 - 1 / (4 * dims) + 1 / (21 * dims ** 2))
    patience = 10 + 30 * dims // samples

    sigma = float(np.median(spread))
    matrix, path, best_values = np.eye(dims) if full else np.ones(dims), np.zeros(dims), []
    while True:
        normals = rng.normal(size=(samples, dims))
        steps = np.array([_dot(matrix, normal) for normal in normals]) if full else matrix * normals
        values = yield _reflect(x + sigma * steps)
        best = np.argsort(values, kind='stable')[:parents]
        normals, steps = normals[best], steps[best]
        x = x + sigma * (weights * steps).sum(axis=0)
        path = (1 - path_rate) * path + math.sqrt(path_rate * (2 - path_rate) * mass) * (weights * normals).sum(axis=0)
        if full:
            matrix = (1 - (path_share + samples_share) / 2) * matrix + path_share / 2 * np.outer(_dot(matrix, path), path)
            for weight, step, normal in zip(weights, steps, normals):
                matrix += samples_share / 2 * weight * np.outer(step, normal)
        else:
            matrix = matrix * (1 + path_share / 2 * (path * path - 1) + samples_share / 2 * ((weights * normals * normals).sum(axis=0) - 1))
        sigma = min(MAX_STEP, sigma * math.exp(path_rate / damping * (math.sqrt(_dot(path, path)) / expected_length - 1)))

        best_values = (best_values + [float(values[best[0]])])[-patience:]
        gain = max(best_values) - min(best_values)
        if sigma * np.abs(matrix).max() < MIN_STEP or len(best_values) == patience and not gain > MIN_IMPROVEMENT * abs(min(best_values)):
            return


def _clip(points: np.ndarray) -> np.ndarray:
    return np.minimum(np.maximum(points, 0.0), 1.0)


def _reflect(points: np.ndarray) -> np.ndarray:
    """Folds the points at the bounds. Clipped, they would teach MA-ES steps it did not take."""
    return 1 - np.abs(1 - np.mod(points, 2))


def _dot(a: np.ndarray, b: np.ndarray):
    return (a * b).sum(axis=-1)
