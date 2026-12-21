import numpy as np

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

    def crossover(self, parents: np.ndarray, space: SearchSpace, rng: np.random.Generator) -> np.ndarray:
        """`parents` has shape (2, pairs, genes). The children of pair k are the rows 2k and 2k + 1 of the result."""
        if self.crossover_type == 'sbx':
            children = _sbx(space, parents, rng)
        elif self.crossover_type == 'uniform':
            children = np.where(rng.random(parents.shape) < 0.5, parents[0], parents[1])  # Every gene comes from a random parent.
        else:
            children = self._n_point(parents, rng)
        return children.swapaxes(0, 1).reshape(-1, len(space))

    def _n_point(self, parents: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        # Distinct cut points in 1..n-1 (the smallest of random keys), so every segment has at least one gene.
        # Segments alternate parents.
        _, pairs, genes = parents.shape
        points = np.argpartition(rng.random((pairs, genes - 1)), self.number_of_points - 1, axis=1)[:, :self.number_of_points] + 1
        cuts = np.zeros((pairs, genes), dtype=np.int8)
        np.put_along_axis(cuts, points, 1, axis=1)
        return np.where(np.cumsum(cuts, axis=1) % 2 == 1, parents[::-1], parents)


def _sbx(space: SearchSpace, parents: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Numeric genes: simulated binary crossover in the unit space. Then every gene is swapped with probability 0.5."""
    columns = space.numeric_columns
    children = parents.copy()
    children[..., columns] = space.decode(sbx(space.encode(parents[..., columns], columns), rng), columns)
    children = np.where(parents[0] == parents[1], parents, children)  # Equal genes stay unchanged (no encode/decode drift).
    return np.where(rng.random(parents.shape[1:]) < 0.5, children[::-1], children)
