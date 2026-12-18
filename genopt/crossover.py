import numpy as np

from typing import List, Tuple
from genopt.individual import Individual

CROSSOVER_POINTS = {'one-point': 1, 'two-point': 2, 'three-point': 3, 'uniform': 0}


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
        if self.crossover_type == 'uniform':
            genomes = self._uniform(parent_1.genome, parent_2.genome, rng)
        else:
            genomes = self._n_point(parent_1.genome, parent_2.genome, rng)
        return tuple(Individual(parent_1.params, parent_1.objective, genome) for genome in genomes)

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
