"""
Scalable continuous functions (minimization), each tested in 2, 10 and 30 dimensions. Definitions follow the
Virtual Library of Simulation Experiments (Surjanovic & Bingham) and the BBOB / CEC suites. Functions whose optimum
is the origin are shifted by a fixed vector so that the optimum is not at the centre of the search space.
"""
import numpy as np

from dataclasses import dataclass
from typing import Callable, List, Optional

from genopt.benchmark.problem import DEFAULT_SEEDS, Problem, VectorObjective, default_budget, float_params

DIMENSIONS = (2, 10, 30)


def sphere(x):
    """sum x_i^2. Minimum 0 at the origin."""
    return np.sum(x ** 2)


def ellipsoid(x):
    """sum 10^(6 i / (d - 1)) x_i^2: condition number 1e6. Minimum 0 at the origin."""
    exponents = 6 * np.arange(len(x)) / max(len(x) - 1, 1)
    return np.sum(10.0 ** exponents * x ** 2)


def rosenbrock(x):
    """sum 100 (x_{i+1} - x_i^2)^2 + (1 - x_i)^2. Minimum 0 at (1, ..., 1)."""
    return np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)


def zakharov(x):
    """sum x_i^2 + s^2 + s^4 with s = sum 0.5 i x_i (i from 1). Minimum 0 at the origin."""
    s = np.sum(0.5 * np.arange(1, len(x) + 1) * x)
    return np.sum(x ** 2) + s ** 2 + s ** 4


def bent_cigar(x):
    """x_0^2 + 1e6 sum_{i>0} x_i^2. Minimum 0 at the origin."""
    return x[0] ** 2 + 1e6 * np.sum(x[1:] ** 2)


def discus(x):
    """1e6 x_0^2 + sum_{i>0} x_i^2. Minimum 0 at the origin."""
    return 1e6 * x[0] ** 2 + np.sum(x[1:] ** 2)


def dixon_price(x):
    """(x_0 - 1)^2 + sum_{i>=1} (i + 1) (2 x_i^2 - x_{i-1})^2. Minimum 0 at x_i = 2^(-(2^(i+1) - 2) / 2^(i+1))."""
    weights = np.arange(2, len(x) + 1)
    return (x[0] - 1) ** 2 + np.sum(weights * (2 * x[1:] ** 2 - x[:-1]) ** 2)


def sum_of_different_powers(x):
    """sum |x_i|^(i + 2). Minimum 0 at the origin."""
    exponents = np.arange(len(x)) + 2
    return np.sum(np.abs(x) ** exponents)


def step(x):
    """sum floor(x_i + 0.5)^2: plateaus without gradient. Minimum 0 for every x_i in [-0.5, 0.5)."""
    return np.sum(np.floor(x + 0.5) ** 2)


def rastrigin(x):
    """10 d + sum x_i^2 - 10 cos(2 pi x_i). Minimum 0 at the origin."""
    return 10 * len(x) + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x))


def ackley(x):
    """-20 exp(-0.2 sqrt(mean x^2)) - exp(mean cos(2 pi x)) + 20 + e. Minimum 0 at the origin."""
    funnel = -20 * np.exp(-0.2 * np.sqrt(np.mean(x ** 2)))
    waves = np.exp(np.mean(np.cos(2 * np.pi * x)))
    return funnel - waves + 20 + np.e


def griewank(x):
    """1 + sum x_i^2 / 4000 - prod cos(x_i / sqrt(i + 1)). Minimum 0 at the origin."""
    i = np.arange(1, len(x) + 1)
    waves = np.prod(np.cos(x / np.sqrt(i)))
    return 1 + np.sum(x ** 2) / 4000 - waves


def schwefel(x):
    """418.982887272434 d - sum x_i sin(sqrt|x_i|). Minimum 0 at x_i = 420.968746."""
    return 418.982887272434 * len(x) - np.sum(x * np.sin(np.sqrt(np.abs(x))))


def levy(x):
    """
    With w = 1 + (x - 1) / 4: sin^2(pi w_0) + sum (w_i - 1)^2 (1 + 10 sin^2(pi w_i + 1)) + last term. Minimum 0 at ones.
    """
    w = 1 + (x - 1) / 4
    first = np.sin(np.pi * w[0]) ** 2
    middle = np.sum((w[:-1] - 1) ** 2 * (1 + 10 * np.sin(np.pi * w[:-1] + 1) ** 2))
    last = (w[-1] - 1) ** 2 * (1 + np.sin(2 * np.pi * w[-1]) ** 2)
    return first + middle + last


def styblinski_tang(x):
    """0.5 sum x_i^4 - 16 x_i^2 + 5 x_i. Minimum -39.16616570377142 d at x_i = -2.903534."""
    return 0.5 * np.sum(x ** 4 - 16 * x ** 2 + 5 * x)


def _ones(dims: int) -> np.ndarray:
    return np.ones(dims)


def _zero(dims: int) -> float:
    return 0.0


def _dixon_price_optimum(dims: int) -> np.ndarray:
    i = np.arange(1, dims + 1)
    return 2.0 ** (-(2.0 ** i - 2) / 2.0 ** i)


def _schwefel_optimum(dims: int) -> np.ndarray:
    return np.full(dims, 420.968746)


def _styblinski_tang_minimum(dims: int) -> float:
    return -39.16616570377142 * dims


def _styblinski_tang_optimum(dims: int) -> np.ndarray:
    return np.full(dims, -2.903534)


@dataclass(frozen=True)
class ContinuousFunction:
    name: str
    category: str
    function: Callable
    low: float
    high: float
    # Value of the optimum for d dimensions, and its location when it is not the (shifted) origin.
    optimum: Callable[[int], float] = _zero
    optimum_point: Optional[Callable[[int], np.ndarray]] = None  # None: the optimum is the origin, moved by the shift.


FUNCTIONS: List[ContinuousFunction] = [
    ContinuousFunction('sphere', 'unimodal', sphere, -5.12, 5.12),
    ContinuousFunction('ellipsoid', 'unimodal', ellipsoid, -5.12, 5.12),
    ContinuousFunction('rosenbrock', 'unimodal', rosenbrock, -5, 10, optimum_point=_ones),
    ContinuousFunction('zakharov', 'unimodal', zakharov, -5, 10),
    ContinuousFunction('bent-cigar', 'unimodal', bent_cigar, -100, 100),
    ContinuousFunction('discus', 'unimodal', discus, -100, 100),
    ContinuousFunction('dixon-price', 'unimodal', dixon_price, -10, 10, optimum_point=_dixon_price_optimum),
    ContinuousFunction('sum-of-different-powers', 'unimodal', sum_of_different_powers, -1, 1),
    ContinuousFunction('step', 'unimodal', step, -5.12, 5.12),
    ContinuousFunction('rastrigin', 'multimodal', rastrigin, -5.12, 5.12),
    ContinuousFunction('ackley', 'multimodal', ackley, -32.768, 32.768),
    ContinuousFunction('griewank', 'multimodal', griewank, -600, 600),
    ContinuousFunction('schwefel', 'multimodal', schwefel, -500, 500, optimum_point=_schwefel_optimum),
    ContinuousFunction('levy', 'multimodal', levy, -10, 10, optimum_point=_ones),
    ContinuousFunction('styblinski-tang', 'multimodal', styblinski_tang, -5, 5,
                       optimum=_styblinski_tang_minimum, optimum_point=_styblinski_tang_optimum),
]


def shift_vector(dims: int, low: float, high: float) -> np.ndarray:
    """Deterministic shift inside the middle 40 % of the range, different for every coordinate."""
    fractions = (np.arange(dims) * 0.618034) % 1
    return (fractions - 0.5) * 0.4 * (high - low)


def continuous_problem(spec: ContinuousFunction, dims: int, category: str, budget: int,
                       seeds: int = DEFAULT_SEEDS) -> Problem:
    if spec.optimum_point is None:
        shift = shift_vector(dims, spec.low, spec.high)
        point = shift
    else:
        shift = None
        point = spec.optimum_point(dims)
    objective = VectorObjective(spec.function, dims, shift)
    params = float_params(dims, spec.low, spec.high)
    return Problem(f'{spec.name}-{dims}d', category, params, objective, 'minimize', budget, optimum=spec.optimum(dims),
                   optimum_genes=objective.genes(point), seeds=seeds)


def continuous_problems() -> List[Problem]:
    problems = []
    for spec in FUNCTIONS:
        for dims in DIMENSIONS:
            problems.append(continuous_problem(spec, dims, spec.category, default_budget(dims)))
    return problems
