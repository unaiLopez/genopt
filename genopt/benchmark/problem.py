"""A benchmark problem: search space, objective, known optimum and the scoring of a run."""
import numpy as np

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from genopt.benchmark.metrics import hypervolume, non_dominated, quality
from genopt.pareto import to_minimization_space
from genopt.parameters import Parameters
from genopt.search_space import SearchSpace

MIN_BUDGET = 2000
MAX_BUDGET = 20000
EVALUATIONS_PER_DIMENSION = 1000
REFERENCE_SAMPLES = 1000
RANDOM_BLOCK = 1000  # Random genomes drawn at once: a whole budget would take 160 MB at 1000 dimensions.
INSTANCE_SEED = 12345  # Seed of the random instances (graph, tables, ...): different from the seeds of the runs.
HYPERVOLUME_REFERENCE_POINT = 1.1
DEFAULT_SEEDS = 10


def default_budget(dims: int) -> int:
    """Evaluations per run: `clip(1000 * dims, 2000, 20000)`."""
    return int(np.clip(EVALUATIONS_PER_DIMENSION * dims, MIN_BUDGET, MAX_BUDGET))


def gene_names(dims: int) -> List[str]:
    return [f'x{i}' for i in range(dims)]


def float_params(dims: int, low: float, high: float) -> Dict[str, dict]:
    return {name: Parameters.suggest_float(low, high) for name in gene_names(dims)}


def int_params(dims: int, low: int, high: int) -> Dict[str, dict]:
    return {name: Parameters.suggest_int(low, high) for name in gene_names(dims)}


def list_params(dims: int, values: list) -> Dict[str, list]:
    return {name: list(values) for name in gene_names(dims)}


class VectorObjective:
    """
    Picklable objective for params named x0, x1, ...: calls `function((x - shift) * scale)` and returns a float,
    or a tuple of floats when the function returns several objectives.
    """

    def __init__(self, function: Callable, dims: int, shift: Optional[np.ndarray] = None, scale: float = 1.0):
        self.function = function
        self.dims = dims
        self.scale = scale
        self.names = gene_names(dims)
        self.shift = np.zeros(dims) if shift is None else np.asarray(shift, dtype=float)

    def __call__(self, genes: dict):
        x = np.fromiter((genes[name] for name in self.names), dtype=float, count=self.dims)
        value = self.function((x - self.shift) * self.scale)
        if np.ndim(value) == 0:
            return float(value)
        return tuple(float(v) for v in value)

    def genes(self, x: Sequence[float]) -> dict:
        """The genes of a point x (for tests and documentation)."""
        return dict(zip(self.names, x))


@dataclass(eq=False)
class Problem:
    """
    `direction` is 'minimize' / 'maximize' or one direction per objective. `optimum` (single objective) is in the
    original space, `true_front` (multiple objectives) in minimization space. `optimum_genes` is a point that
    reaches the optimum or lies on the true front.
    """
    name: str
    category: str
    params: dict
    objective: Callable[[dict], Any]
    direction: Union[str, List[str]]
    budget: int
    optimum: Optional[float] = None
    true_front: Optional[np.ndarray] = None
    optimum_genes: Optional[dict] = None
    seeds: int = DEFAULT_SEEDS  # Number of seeds (0 .. seeds - 1) of the full suite; the quick suite uses at most 3.
    reference: float = field(init=False, default=float('nan'))
    _ideal: Optional[np.ndarray] = field(init=False, default=None, repr=False)
    _span: Optional[np.ndarray] = field(init=False, default=None, repr=False)
    _front_hypervolume: float = field(init=False, default=float('nan'), repr=False)

    def __post_init__(self) -> None:
        if self.is_multi_objective:
            self._ideal = self.true_front.min(axis=0)
            self._span = self.true_front.max(axis=0) - self._ideal
            self._front_hypervolume = self._normalized_hypervolume(self.true_front)
        else:
            values = self.random_values(REFERENCE_SAMPLES, np.random.default_rng(0))
            self.reference = float(np.median(values))

    def random_values(self, count: int, rng: np.random.Generator) -> list:
        """The objective at `count` uniformly random points."""
        space = SearchSpace(self.params)
        values = []
        while len(values) < count:
            block_size = min(RANDOM_BLOCK, count - len(values))
            for codes in space.random(block_size, rng):
                genes = space.to_dict(codes)
                values.append(self.objective(genes))
        return values

    @property
    def dims(self) -> int:
        return len(self.params)

    @property
    def is_multi_objective(self) -> bool:
        return isinstance(self.direction, list)

    def quality(self, values: Sequence) -> float:
        """
        Digits of precision of the best of the evaluated `values` (floats, or one row per solution when there are
        several objectives): single objective regret = (best - optimum) / (reference - optimum), with the reference
        the median of random points; multiple objectives regret = 1 - HV(found) / HV(true front).
        """
        if self.is_multi_objective:
            found = to_minimization_space(values, self.direction)
            regret = 1 - self._normalized_hypervolume(found) / self._front_hypervolume
        else:
            sign = 1.0 if self.direction == 'minimize' else -1.0
            best = min(sign * value for value in values)
            optimum = sign * self.optimum
            reference = sign * self.reference
            regret = (best - optimum) / max(reference - optimum, 1e-12)
        return quality(regret)

    def _normalized_hypervolume(self, points_in_minimization_space: np.ndarray) -> float:
        """Objectives are scaled so that the true front spans [0, 1]; the reference point is 1.1 in each one."""
        span = np.where(self._span > 0, self._span, 1.0)
        scaled = (points_in_minimization_space - self._ideal) / span
        reference = np.full(scaled.shape[1], HYPERVOLUME_REFERENCE_POINT)
        is_inside = (scaled < reference).all(axis=1)
        if not is_inside.any():
            return 0.0
        front = non_dominated(scaled[is_inside])
        return hypervolume(front, reference)
