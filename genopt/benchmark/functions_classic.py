"""
Classic low-dimensional test functions (minimization) with their published global optimum. Source: Virtual Library of
Simulation Experiments (https://www.sfu.ca/~ssurjano), Jamil & Yang (2013), "A literature survey of benchmark
functions for global optimization problems".
"""
import numpy as np

from typing import List, Sequence, Tuple

from genopt.benchmark.problem import Problem, VectorObjective, default_budget, gene_names
from genopt.parameters import Parameters


def branin(v):
    """a (y - b x^2 + c x - r)^2 + s (1 - t) cos(x) + s. Minimum 0.397887357729739 at (pi, 2.275)."""
    x, y = v
    b = 5.1 / (4 * np.pi ** 2)
    c = 5 / np.pi
    t = 1 / (8 * np.pi)
    parabola = (y - b * x ** 2 + c * x - 6) ** 2
    return parabola + 10 * (1 - t) * np.cos(x) + 10


def six_hump_camel(v):
    """(4 - 2.1 x^2 + x^4 / 3) x^2 + x y + (-4 + 4 y^2) y^2. Minimum -1.031628453489877 at (0.08984, -0.71266)."""
    x, y = v
    return (4 - 2.1 * x ** 2 + x ** 4 / 3) * x ** 2 + x * y + (-4 + 4 * y ** 2) * y ** 2


def goldstein_price(v):
    """Product of two polynomial factors. Minimum 3 at (0, -1)."""
    x, y = v
    a = 1 + (x + y + 1) ** 2 * (19 - 14 * x + 3 * x ** 2 - 14 * y + 6 * x * y + 3 * y ** 2)
    b = 30 + (2 * x - 3 * y) ** 2 * (18 - 32 * x + 12 * x ** 2 + 48 * y - 36 * x * y + 27 * y ** 2)
    return a * b


def beale(v):
    """(1.5 - x + x y)^2 + (2.25 - x + x y^2)^2 + (2.625 - x + x y^3)^2. Minimum 0 at (3, 0.5)."""
    x, y = v
    return (1.5 - x + x * y) ** 2 + (2.25 - x + x * y ** 2) ** 2 + (2.625 - x + x * y ** 3) ** 2


def easom(v):
    """-cos(x) cos(y) exp(-((x - pi)^2 + (y - pi)^2)): a needle in a flat plateau. Minimum -1 at (pi, pi)."""
    x, y = v
    return -np.cos(x) * np.cos(y) * np.exp(-((x - np.pi) ** 2 + (y - np.pi) ** 2))


def three_hump_camel(v):
    """2 x^2 - 1.05 x^4 + x^6 / 6 + x y + y^2. Minimum 0 at the origin."""
    x, y = v
    return 2 * x ** 2 - 1.05 * x ** 4 + x ** 6 / 6 + x * y + y ** 2


def himmelblau(v):
    """(x^2 + y - 11)^2 + (x + y^2 - 7)^2. Minimum 0 at (3, 2) (and three more)."""
    x, y = v
    return (x ** 2 + y - 11) ** 2 + (x + y ** 2 - 7) ** 2


def cross_in_tray(v):
    """
    -0.0001 (|sin x sin y exp(|100 - sqrt(x^2 + y^2) / pi|)| + 1)^0.1. Minimum -2.062611870822739 at (1.34941, 1.34941).
    """
    x, y = v
    growth = np.exp(abs(100 - np.hypot(x, y) / np.pi))
    return -0.0001 * (abs(np.sin(x) * np.sin(y) * growth) + 1) ** 0.1


def holder_table(v):
    """-|sin x cos y exp(|1 - sqrt(x^2 + y^2) / pi|)|. Minimum -19.20850256788675 at (8.05502, 9.66459)."""
    x, y = v
    growth = np.exp(abs(1 - np.hypot(x, y) / np.pi))
    return -abs(np.sin(x) * np.cos(y) * growth)


def eggholder(v):
    """-(y + 47) sin(sqrt|y + x / 2 + 47|) - x sin(sqrt|x - (y + 47)|). Minimum -959.6406627208 at (512, 404.2319)."""
    x, y = v
    first = -(y + 47) * np.sin(np.sqrt(abs(y + x / 2 + 47)))
    second = x * np.sin(np.sqrt(abs(x - (y + 47))))
    return first - second


def shubert(v):
    """(sum_i i cos((i + 1) x + i)) (sum_i i cos((i + 1) y + i)), i = 1..5. Minimum -186.7309088 (18 global minima)."""
    i = np.arange(1, 6)
    x, y = v
    x_sum = np.sum(i * np.cos((i + 1) * x + i))
    y_sum = np.sum(i * np.cos((i + 1) * y + i))
    return x_sum * y_sum


def michalewicz(v):
    """-sum sin(x_i) sin^20(i x_i^2 / pi). In 2D the minimum is -1.8013034100985 at (2.20290552, 1.57079633)."""
    i = np.arange(1, len(v) + 1)
    valleys = np.sin(i * v ** 2 / np.pi) ** 20
    return -np.sum(np.sin(v) * valleys)


_ALPHA = np.array([1.0, 1.2, 3.0, 3.2])
_A3 = np.array([[3, 10, 30], [0.1, 10, 35], [3, 10, 30], [0.1, 10, 35]])
_P3 = 1e-4 * np.array([[3689, 1170, 2673], [4699, 4387, 7470], [1091, 8732, 5547], [381, 5743, 8828]])
_A6 = np.array([[10, 3, 17, 3.5, 1.7, 8],
                [0.05, 10, 17, 0.1, 8, 14],
                [3, 3.5, 1.7, 10, 17, 8],
                [17, 8, 0.05, 10, 0.1, 14]])
_P6 = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886],
                       [2329, 4135, 8307, 3736, 1004, 9991],
                       [2348, 1451, 3522, 2883, 3047, 6650],
                       [4047, 8828, 8732, 5743, 1091, 381]])


def _hartmann(v, scales: np.ndarray, centers: np.ndarray) -> float:
    distances = np.sum(scales * (v - centers) ** 2, axis=1)
    return -np.sum(_ALPHA * np.exp(-distances))


def hartmann_3(v):
    """-sum_i alpha_i exp(-sum_j A_ij (x_j - P_ij)^2). Minimum -3.86278215 at (0.114614, 0.555649, 0.852547)."""
    return _hartmann(v, _A3, _P3)


def hartmann_6(v):
    """Same form with 6 variables. Minimum -3.32237 at (0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573)."""
    return _hartmann(v, _A6, _P6)


# (name, function, bounds per variable, optimum value, optimum point)
Classic = Tuple[str, object, Sequence[Tuple[float, float]], float, Sequence[float]]
CLASSICS: List[Classic] = [
    ('branin', branin, [(-5, 10), (0, 15)], 0.397887357729739, (np.pi, 2.275)),
    ('six-hump-camel', six_hump_camel, [(-3, 3), (-2, 2)], -1.031628453489877, (0.08984201, -0.7126564)),
    ('goldstein-price', goldstein_price, [(-2, 2)] * 2, 3.0, (0, -1)),
    ('beale', beale, [(-4.5, 4.5)] * 2, 0.0, (3, 0.5)),
    ('easom', easom, [(-100, 100)] * 2, -1.0, (np.pi, np.pi)),
    ('three-hump-camel', three_hump_camel, [(-5, 5)] * 2, 0.0, (0, 0)),
    ('himmelblau', himmelblau, [(-5, 5)] * 2, 0.0, (3, 2)),
    ('cross-in-tray', cross_in_tray, [(-10, 10)] * 2, -2.062611870822739, (1.34941, 1.34941)),
    ('holder-table', holder_table, [(-10, 10)] * 2, -19.20850256788675, (8.05502, 9.66459)),
    ('eggholder', eggholder, [(-512, 512)] * 2, -959.6406627208, (512, 404.2319)),
    ('shubert', shubert, [(-10, 10)] * 2, -186.7309088, (-7.0835, 4.858)),
    ('michalewicz-2d', michalewicz, [(0, np.pi)] * 2, -1.8013034100985, (2.20290552, 1.57079633)),
    ('hartmann-3d', hartmann_3, [(0, 1)] * 3, -3.86278215, (0.114614, 0.555649, 0.852547)),
    ('hartmann-6d', hartmann_6, [(0, 1)] * 6, -3.32237, (0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573)),
]


def classic_problems() -> List[Problem]:
    problems = []
    for name, function, bounds, optimum, point in CLASSICS:
        dims = len(bounds)
        params = {gene: Parameters.suggest_float(low, high) for gene, (low, high) in zip(gene_names(dims), bounds)}
        objective = VectorObjective(function, dims)
        problems.append(Problem(name, 'low-dimensional', params, objective, 'minimize', default_budget(dims),
                                optimum=optimum, optimum_genes=objective.genes(point)))
    return problems
