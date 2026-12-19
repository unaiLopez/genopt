import numpy as np

from typing import List, Tuple
from genopt.individual import Individual
from genopt.search_space import decode, encode, is_numeric

CROSSOVER_POINTS = {'one-point': 1, 'two-point': 2, 'three-point': 3, 'uniform': 0, 'sbx': 0}
SBX_DISTRIBUTION_INDEX = 15  # Simulated binary crossover: the higher, the closer the children are to the parents.


class Crossover:
    """Combines the genomes of two parents into two children."""

    def __init__(self, crossover_type: str):
        if crossover_type not in CROSSOVER_POINTS:
            raise ValueError(f'Crossover {crossover_type} not supported. Must be one of {tuple(CROSSOVER_POINTS)}.')
        self.crossover_type = crossover_type
        self.number_of_points = CROSSOVER_POINTS[crossover_type]

    @property
    def min_genes(self) -> int:
        return self.number_of_points + 1

    def crossover(self, parent_1: Individual, parent_2: Individual, rng: np.random.Generator) -> Tuple[Individual, Individual]:
        if len(parent_1) < self.min_genes:
            raise ValueError(f'Crossover {self.crossover_type} needs at least {self.min_genes} genes. Got {len(parent_1)}.')
        if self.crossover_type == 'sbx':
            genomes = self._sbx(parent_1, parent_2, rng)
        elif self.crossover_type == 'uniform':
            genomes = self._uniform(parent_1.genome, parent_2.genome, rng)
        else:
            genomes = self._n_point(parent_1.genome, parent_2.genome, rng)
        parents = (parent_1.id, parent_2.id)
        return tuple(Individual(parent_1.params, genome, parents=parents, origin='crossover') for genome in genomes)

    def _n_point(self, genome_1: list, genome_2: list, rng: np.random.Generator) -> Tuple[List, List]:
        # Distinct cut points in 1..n-1, so every segment has at least one gene. Segments alternate parents.
        points = sorted(rng.choice(np.arange(1, len(genome_1)), size=self.number_of_points, replace=False))
        child_1, child_2 = list(), list()
        for segment, (start, end) in enumerate(zip([0] + points, points + [len(genome_1)])):
            first, second = (genome_1, genome_2) if segment % 2 == 0 else (genome_2, genome_1)
            child_1 += list(first[start:end])
            child_2 += list(second[start:end])
        return child_1, child_2

    @staticmethod
    def _uniform(genome_1: list, genome_2: list, rng: np.random.Generator) -> Tuple[List, List]:
        # Every gene comes from a random parent. Genes are picked by index to keep their type.
        def child():
            return [genes[rng.integers(2)] for genes in zip(genome_1, genome_2)]
        return child(), child()

    @staticmethod
    def _sbx(parent_1: Individual, parent_2: Individual, rng: np.random.Generator) -> Tuple[List, List]:
        # Numeric genes: simulated binary crossover in the unit space. Other genes are swapped uniformly.
        child_1, child_2 = list(), list()
        for gene_1, gene_2, space in zip(parent_1.genome, parent_2.genome, parent_1.params.values()):
            if is_numeric(space):
                r = rng.random()  # Always drawn, so the random stream does not depend on the genes.
                if gene_1 != gene_2:  # Equal genes stay unchanged (no encode/decode drift).
                    unit_1, unit_2 = _sbx_units(encode(gene_1, space), encode(gene_2, space), r)
                    gene_1, gene_2 = decode(unit_1, space), decode(unit_2, space)
            if rng.random() < 0.5:
                gene_1, gene_2 = gene_2, gene_1
            child_1.append(gene_1)
            child_2.append(gene_2)
        return child_1, child_2


def _sbx_units(unit_1: float, unit_2: float, r: float) -> Tuple[float, float]:
    """Simulated binary crossover of two points of [0, 1] with a random number r in [0, 1)."""
    exponent = 1 / (SBX_DISTRIBUTION_INDEX + 1)
    beta = (2 * r) ** exponent if r <= 0.5 else (1 / (2 * (1 - r))) ** exponent
    children = 0.5 * ((1 + beta) * unit_1 + (1 - beta) * unit_2), 0.5 * ((1 - beta) * unit_1 + (1 + beta) * unit_2)
    return tuple(min(max(child, 0.0), 1.0) for child in children)
