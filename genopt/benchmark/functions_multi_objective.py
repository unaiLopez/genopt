"""
Multi-objective problems. Every problem has a true Pareto front sampled with about 1000 points (in minimization
space). Definitions: ZDT (Zitzler, Deb & Thiele 2000), DTLZ (Deb, Thiele, Laumanns & Zitzler 2002), Schaffer N.1 (two variables),
Fonseca & Fleming (1995). The front points of ZDT3 are the non dominated points of its curve.
"""
import numpy as np

from typing import Callable, List

from genopt.benchmark.metrics import non_dominated
from genopt.benchmark.problem import INSTANCE_SEED, Problem, VectorObjective, default_budget, float_params, gene_names, list_params
from genopt.parameters import Parameters

FRONT_POINTS = 1001


def zdt1(x):
    """f1 = x_0, f2 = g (1 - sqrt(f1 / g)), g = 1 + 9 mean(x_1..). Front: f2 = 1 - sqrt(f1)."""
    g = 1 + 9 * np.mean(x[1:])
    return x[0], g * (1 - np.sqrt(x[0] / g))


def zdt2(x):
    """f2 = g (1 - (f1 / g)^2). Concave front: f2 = 1 - f1^2."""
    g = 1 + 9 * np.mean(x[1:])
    return x[0], g * (1 - (x[0] / g) ** 2)


def zdt3(x):
    """f2 = g (1 - sqrt(f1 / g) - f1 / g sin(10 pi f1)). Disconnected front: f2 = 1 - sqrt(f1) - f1 sin(10 pi f1)."""
    g = 1 + 9 * np.mean(x[1:])
    return x[0], g * (1 - np.sqrt(x[0] / g) - x[0] / g * np.sin(10 * np.pi * x[0]))


def zdt4(x):
    """ZDT1 with the multimodal g = 1 + 10 (n - 1) + sum x_i^2 - 10 cos(4 pi x_i), x_i in [-5, 5] for i > 0."""
    g = 1 + 10 * (len(x) - 1) + np.sum(x[1:] ** 2 - 10 * np.cos(4 * np.pi * x[1:]))
    return x[0], g * (1 - np.sqrt(x[0] / g))


def zdt6(x):
    """f1 = 1 - exp(-4 x_0) sin^6(6 pi x_0), g = 1 + 9 (mean(x_1..))^0.25, f2 = g (1 - (f1 / g)^2). Front: f2 = 1 - f1^2."""
    f1 = 1 - np.exp(-4 * x[0]) * np.sin(6 * np.pi * x[0]) ** 6
    g = 1 + 9 * np.mean(x[1:]) ** 0.25
    return f1, g * (1 - (f1 / g) ** 2)


def dtlz1(x):
    """Linear front: the objectives sum to 0.5. The last n - 2 variables only enter the multimodal g (optimum 0.5)."""
    z = x[2:] - 0.5
    g = 100 * (len(z) + np.sum(z ** 2 - np.cos(20 * np.pi * z)))
    a, b = x[0], x[1]
    return 0.5 * a * b * (1 + g), 0.5 * a * (1 - b) * (1 + g), 0.5 * (1 - a) * (1 + g)


def dtlz2(x):
    """Spherical front: the squares of the objectives sum to 1. g = sum (x_i - 0.5)^2 over the last variables."""
    g = np.sum((x[2:] - 0.5) ** 2)
    a, b = x[0] * np.pi / 2, x[1] * np.pi / 2
    return (1 + g) * np.cos(a) * np.cos(b), (1 + g) * np.cos(a) * np.sin(b), (1 + g) * np.sin(a)


def schaffer(x):
    """Schaffer N.1 with two variables: f1 = sum x_i^2, f2 = sum (x_i - 2)^2. Front: x_0 = x_1 = t in [0, 2]."""
    return np.sum(x ** 2), np.sum((x - 2) ** 2)


def fonseca_fleming(x):
    """f1 = 1 - exp(-sum (x_i - 1 / sqrt(n))^2), f2 = 1 - exp(-sum (x_i + 1 / sqrt(n))^2). Front: all x_i equal in [-1/sqrt(n), 1/sqrt(n)]."""
    shift = 1 / np.sqrt(len(x))
    return 1 - np.exp(-np.sum((x - shift) ** 2)), 1 - np.exp(-np.sum((x + shift) ** 2))


class BiObjectiveKnapsack:
    """Maximize the value and minimize the weight of the chosen items (15 items, no capacity)."""

    def __init__(self, n: int, seed: int):
        rng = np.random.default_rng(seed)
        self.n = n
        self.weights, self.values = rng.integers(5, 41, n), rng.integers(10, 101, n)

    def __call__(self, bits):
        return self.values @ bits, self.weights @ bits

    def front(self) -> np.ndarray:
        """Exhaustive enumeration of the 2^n subsets; the front is returned in minimization space (-value, weight)."""
        bits = (np.arange(2 ** self.n)[:, None] >> np.arange(self.n)) & 1
        return non_dominated(np.column_stack([-(bits @ self.values), bits @ self.weights]))


def _minimize(objectives: int) -> List[str]:
    return ['minimize'] * objectives


def _front_2d(f1: np.ndarray, f2: np.ndarray) -> np.ndarray:
    return non_dominated(np.column_stack([f1, f2]))


def _simplex_points(divisions: int) -> np.ndarray:
    """Points a, b, c >= 0 with a + b + c = 1 on a regular grid."""
    return np.array([(i, j, divisions - i - j) for i in range(divisions + 1) for j in range(divisions + 1 - i)]) / divisions


def _sphere_front(divisions: int = 40) -> np.ndarray:
    """Unit sphere octant: normalized grid directions."""
    directions = _simplex_points(divisions)
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)


def _zdt_problem(name: str, function: Callable, front: np.ndarray, dims: int = 10, low_other: float = 0.0, high_other: float = 1.0,
                  x0: float = 0.5) -> Problem:
    params = float_params(dims, low_other, high_other)
    params['x0'] = Parameters.suggest_float(0.0, 1.0)
    x = np.zeros(dims)
    x[0] = x0
    objective = VectorObjective(function, dims)
    return Problem(name, 'multi-objective', params, objective, _minimize(2), default_budget(dims), true_front=front,
                   optimum_genes=objective.genes(x))


def multi_objective_problems() -> List[Problem]:
    f1 = np.linspace(0, 1, FRONT_POINTS)
    zdt3_f1 = np.concatenate([np.linspace(a, b, 250) for a, b in
                              [(0, 0.0830015349), (0.1822287280, 0.2577623634), (0.4093136748, 0.4538821041),
                               (0.6183967944, 0.6525117038), (0.8233317983, 0.8518328654)]])
    zdt4_params_other = (-5.0, 5.0)
    f1_zdt6 = np.linspace(0.2807753191, 1, FRONT_POINTS)
    problems = [
        _zdt_problem('zdt1', zdt1, _front_2d(f1, 1 - np.sqrt(f1))),
        _zdt_problem('zdt2', zdt2, _front_2d(f1, 1 - f1 ** 2)),
        _zdt_problem('zdt3', zdt3, _front_2d(zdt3_f1, 1 - np.sqrt(zdt3_f1) - zdt3_f1 * np.sin(10 * np.pi * zdt3_f1)), x0=0.0),
        _zdt_problem('zdt4', zdt4, _front_2d(f1, 1 - np.sqrt(f1)), 10, *zdt4_params_other),
        _zdt_problem('zdt6', zdt6, _front_2d(f1_zdt6, 1 - f1_zdt6 ** 2)),
    ]

    dtlz1_objective = VectorObjective(dtlz1, 7)
    problems.append(Problem('dtlz1', 'multi-objective', float_params(7, 0.0, 1.0), dtlz1_objective, _minimize(3), default_budget(7),
                            true_front=0.5 * _simplex_points(40),
                            optimum_genes=dtlz1_objective.genes([1.0, 0.5] + [0.5] * 5)))
    dtlz2_objective = VectorObjective(dtlz2, 12)
    problems.append(Problem('dtlz2', 'multi-objective', float_params(12, 0.0, 1.0), dtlz2_objective, _minimize(3), default_budget(12),
                            true_front=_sphere_front(),
                            optimum_genes=dtlz2_objective.genes([0.0, 0.5] + [0.5] * 10)))

    schaffer_x = np.linspace(0, 2, FRONT_POINTS)
    schaffer_objective = VectorObjective(schaffer, 2)
    problems.append(Problem('schaffer-n1', 'multi-objective', float_params(2, -10.0, 10.0), schaffer_objective, _minimize(2),
                            default_budget(2), true_front=_front_2d(2 * schaffer_x ** 2, 2 * (schaffer_x - 2) ** 2),
                            optimum_genes=schaffer_objective.genes([1.0, 1.0])))
    t = np.linspace(-1 / np.sqrt(3), 1 / np.sqrt(3), FRONT_POINTS)
    fonseca_objective = VectorObjective(fonseca_fleming, 3)
    problems.append(Problem('fonseca-fleming', 'multi-objective', float_params(3, -4.0, 4.0), fonseca_objective, _minimize(2),
                            default_budget(3),
                            true_front=_front_2d(1 - np.exp(-3 * (t - 1 / np.sqrt(3)) ** 2), 1 - np.exp(-3 * (t + 1 / np.sqrt(3)) ** 2)),
                            optimum_genes=fonseca_objective.genes([0.0] * 3)))

    knapsack = BiObjectiveKnapsack(15, seed=INSTANCE_SEED)
    problems.append(Problem('bi-objective-knapsack-15', 'multi-objective', list_params(15, [0, 1]),
                            VectorObjective(knapsack, 15), ['maximize', 'minimize'], default_budget(15),
                            true_front=knapsack.front(), optimum_genes=dict.fromkeys(gene_names(15), 0)))
    return problems
