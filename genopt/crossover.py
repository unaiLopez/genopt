import numpy as np

from typing import Tuple
from genopt.search_space import SearchSpace, sbx

CROSSOVER_POINTS = {'one-point': 1, 'two-point': 2, 'three-point': 3, 'uniform': 0, 'sbx': 0}


class Crossover:
    """Combines the genomes (codes) of pairs of parents into two children per pair."""

    def __init__(self, crossover_type: str):
        if crossover_type not in CROSSOVER_POINTS:
            raise ValueError(f'Crossover {crossover_type} not supported. Must be one of {list(CROSSOVER_POINTS)}.')
        self.crossover_type = crossover_type
        self.number_of_points = CROSSOVER_POINTS[crossover_type]

    @property
    def min_genes(self) -> int:
        return self.number_of_points + 1

    def crossover(self, codes_1: np.ndarray, codes_2: np.ndarray, space: SearchSpace, rng: np.random.Generator) -> np.ndarray:
        """Row k of `codes_1` and of `codes_2` are the parents of pair k, whose children are rows 2k and 2k + 1."""
        if self.crossover_type == 'sbx':
            child_1, child_2 = _sbx(space, codes_1, codes_2, rng)
        elif self.crossover_type == 'uniform':
            # Every gene comes from a random parent.
            child_1, child_2 = (np.where(rng.random(codes_1.shape) < 0.5, codes_1, codes_2) for _ in range(2))
        else:
            child_1, child_2 = self._n_point(codes_1, codes_2, rng)
        return np.stack([child_1, child_2], axis=1).reshape(-1, codes_1.shape[1])

    def _n_point(self, codes_1: np.ndarray, codes_2: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        # Distinct cut points in 1..n-1 (the smallest of random keys), so every segment has at least one gene.
        # Segments alternate parents.
        pairs, genes = codes_1.shape
        points = np.argpartition(rng.random((pairs, genes - 1)), self.number_of_points - 1, axis=1)[:, :self.number_of_points] + 1
        cuts = np.zeros((pairs, genes), dtype=np.int8)
        np.put_along_axis(cuts, points, 1, axis=1)
        swap = np.cumsum(cuts, axis=1) % 2 == 1
        return np.where(swap, codes_2, codes_1), np.where(swap, codes_1, codes_2)


def _sbx(space: SearchSpace, codes_1: np.ndarray, codes_2: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Numeric genes: simulated binary crossover in the unit space. Then every gene is swapped with probability 0.5."""
    columns = space.numeric_columns
    child_1, child_2 = codes_1.copy(), codes_2.copy()
    units_1, units_2 = sbx(space.encode(codes_1[:, columns], columns), space.encode(codes_2[:, columns], columns), rng)
    child_1[:, columns], child_2[:, columns] = space.decode(units_1, columns), space.decode(units_2, columns)
    equal = codes_1 == codes_2  # Equal genes stay unchanged (no encode/decode drift).
    child_1[equal], child_2[equal] = codes_1[equal], codes_2[equal]
    swap = rng.random(codes_1.shape) < 0.5
    return np.where(swap, child_2, child_1), np.where(swap, child_1, child_2)
