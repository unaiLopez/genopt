import numpy as np

from genopt.search_space import SearchSpace, sbx

CROSSOVER_POINTS = {'sbx': 0, 'gene-pool': 0, 'one-point': 1, 'two-point': 2, 'three-point': 3, 'uniform': 0}
POOL_SHARE = 0.2  # Gene pool crossover: share of the best individuals that give genes.
POOL_NOISE = 0.5  # Gene pool crossover: standard deviation of the noise, relative to that of the gene in the pool.


class Crossover:
    """Breeds two children per pair of parents."""

    def __init__(self, crossover_type: str):
        self.crossover_type = crossover_type
        self.number_of_points = CROSSOVER_POINTS[crossover_type]

    @property
    def min_genes(self) -> int:
        return self.number_of_points + 1

    def crossover(self, codes: np.ndarray, pairs: np.ndarray, space: SearchSpace,
                  rng: np.random.Generator) -> np.ndarray:
        """
        `codes` has a genome per row, from best to worst, and `pairs` the rows of the two parents of each pair. The
        children of pair k are the rows 2k and 2k + 1 of the result.
        """
        if self.crossover_type == 'gene-pool':
            return _gene_pool(space, codes, 2 * len(pairs), rng)
        parents = codes[pairs.T]  # Shape (2, pairs, genes).
        if self.crossover_type == 'sbx':
            children = _sbx(space, parents, rng)
        elif self.crossover_type == 'uniform':
            from_first = rng.random(parents.shape) < 0.5  # Every gene comes from a random parent.
            children = np.where(from_first, parents[0], parents[1])
        else:
            children = self._n_point(parents, rng)
        return children.swapaxes(0, 1).reshape(-1, len(space))

    def _n_point(self, parents: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        # Distinct cut points in 1..n-1 (the smallest of random keys), so every segment has at least one gene.
        # Segments alternate parents.
        _, pairs, genes = parents.shape
        keys = rng.random((pairs, genes - 1))
        smallest_first = np.argpartition(keys, self.number_of_points - 1, axis=1)
        points = smallest_first[:, :self.number_of_points] + 1
        cuts = np.zeros((pairs, genes), dtype=np.int8)
        np.put_along_axis(cuts, points, 1, axis=1)
        is_swapped = np.cumsum(cuts, axis=1) % 2 == 1
        return np.where(is_swapped, parents[::-1], parents)


def _gene_pool(space: SearchSpace, codes: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """
    Every gene comes from a random individual among the best ones. Numeric genes get noise that shrinks as they
    converge.
    """
    pool_size = max(2, int(len(codes) * POOL_SHARE))
    pool = codes[:pool_size]
    givers = rng.integers(pool_size, size=(count, len(space)))
    children = pool[givers, np.arange(len(space))]

    columns = space.numeric_columns
    deviation = space.encode(pool[:, columns], columns).std(axis=0)
    noise = POOL_NOISE * deviation * rng.normal(size=(count, len(columns)))
    genes = children[:, columns]
    noisy = space.decode(space.encode(genes, columns) + noise, columns)
    children[:, columns] = np.where(noise == 0, genes, noisy)  # No encode/decode drift in genes that have converged.
    return children


def _sbx(space: SearchSpace, parents: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Numeric genes: simulated binary crossover in the unit space. Then every gene is swapped with probability 0.5."""
    columns = space.numeric_columns
    units = space.encode(parents[..., columns], columns)
    children = parents.copy()
    children[..., columns] = space.decode(sbx(units, rng), columns)
    are_equal = parents[0] == parents[1]
    children = np.where(are_equal, parents, children)  # They stay unchanged (no encode/decode drift).
    is_swapped = rng.random(parents.shape[1:]) < 0.5
    return np.where(is_swapped, children[::-1], children)
