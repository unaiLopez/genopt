import numpy as np

from typing import Callable

from genopt.search_space import random_gene


class Individual:
    """A candidate solution: one gene (value) per param."""

    def __init__(self, params: dict, objective: Callable, genome: list):
        self.params = params
        self.objective = objective
        self.genome = genome
        self.fitness = None

    @classmethod
    def random(cls, params: dict, objective: Callable, rng: np.random.Generator) -> 'Individual':
        return cls(params, objective, [random_gene(space, rng) for space in params.values()])

    def __len__(self) -> int:
        return len(self.genome)

    def get_name_genome_genes(self) -> dict:
        return dict(zip(self.params, self.genome))

    def calculate_fitness(self) -> None:
        self.fitness = self.objective(self.get_name_genome_genes())
