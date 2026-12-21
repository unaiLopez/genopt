import numpy as np

from typing import Tuple
from genopt.individual import Individual
from genopt.search_space import CHOICE, INT, SearchSpace, decode, encode

CROSSOVER_POINTS = {'one-point': 1, 'two-point': 2, 'three-point': 3, 'uniform': 0, 'sbx': 0}
SBX_DISTRIBUTION_INDEX = 15  # Simulated binary crossover: the higher, the closer the children are to the parents.


class Crossover:
    """Combines the genomes (codes) of two parents into two children."""

    def __init__(self, crossover_type: str):
        if crossover_type not in CROSSOVER_POINTS:
            raise ValueError(f'Crossover {crossover_type} not supported. Must be one of {tuple(CROSSOVER_POINTS)}.')
        self.crossover_type = crossover_type
        self.number_of_points = CROSSOVER_POINTS[crossover_type]

    @property
    def min_genes(self) -> int:
        return self.number_of_points + 1

    def crossover(self, parent_1: Individual, parent_2: Individual, rng: np.random.Generator) -> Tuple[Individual, Individual]:
        if self.crossover_type == 'sbx':
            genomes = _sbx(parent_1.space, parent_1.codes, parent_2.codes, rng)
        elif self.crossover_type == 'uniform':
            genomes = _uniform(parent_1.codes, parent_2.codes, rng)
        else:
            genomes = self._n_point(parent_1.codes, parent_2.codes, rng)
        parents = (parent_1.id, parent_2.id)
        return tuple(Individual(parent_1.space, genome, parents=parents, origin='crossover') for genome in genomes)

    def _n_point(self, codes_1: np.ndarray, codes_2: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        # Distinct cut points in 1..n-1, so every segment has at least one gene. Segments alternate parents.
        points = sorted(rng.choice(np.arange(1, len(codes_1)), size=self.number_of_points, replace=False))
        child_1, child_2 = codes_1.copy(), codes_2.copy()
        for segment, (start, end) in enumerate(zip([0] + points, points + [len(codes_1)])):
            if segment % 2 == 1:
                child_1[start:end], child_2[start:end] = codes_2[start:end], codes_1[start:end]
        return child_1, child_2


def _uniform(codes_1: np.ndarray, codes_2: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    # Every gene comes from a random parent.
    def child():
        return np.where(rng.integers(2, size=len(codes_1)) == 0, codes_1, codes_2)
    return child(), child()


def _sbx(space: SearchSpace, codes_1: np.ndarray, codes_2: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """
    Numeric genes: simulated binary crossover in the unit space. Then every gene is swapped with probability 0.5.
    Gene by gene, a numeric gene draws its SBX number then its swap, another gene only its swap (always drawn, so the
    random stream does not depend on the genes): one array holds them all in that order.
    """
    numeric = space.kinds != CHOICE
    draws = rng.random(len(codes_1) + int(numeric.sum())).tolist()
    swap_index = np.cumsum(numeric + 1) - 1
    child_1, child_2 = codes_1.copy(), codes_2.copy()
    # Equal genes stay unchanged (no encode/decode drift).
    for column in np.flatnonzero(numeric & (codes_1 != codes_2)).tolist():
        param = space.spaces[column]
        convert = int if space.kinds[column] == INT else float
        gene_1, gene_2 = convert(codes_1[column]), convert(codes_2[column])
        unit_1, unit_2 = _sbx_units(encode(gene_1, param), encode(gene_2, param), draws[swap_index[column] - 1])
        child_1[column], child_2[column] = decode(unit_1, param), decode(unit_2, param)
    swap = np.array(draws)[swap_index] < 0.5
    child_1[swap], child_2[swap] = child_2[swap], child_1[swap]
    return child_1, child_2


def _sbx_units(unit_1: float, unit_2: float, r: float) -> Tuple[float, float]:
    """Simulated binary crossover of two points of [0, 1] with a random number r in [0, 1)."""
    exponent = 1 / (SBX_DISTRIBUTION_INDEX + 1)
    beta = (2 * r) ** exponent if r <= 0.5 else (1 / (2 * (1 - r))) ** exponent
    children = 0.5 * ((1 + beta) * unit_1 + (1 - beta) * unit_2), 0.5 * ((1 - beta) * unit_1 + (1 + beta) * unit_2)
    return tuple(min(max(child, 0.0), 1.0) for child in children)
