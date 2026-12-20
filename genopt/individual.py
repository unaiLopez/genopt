import numpy as np

from typing import Tuple
from genopt.search_space import random_gene

ORIGINS = ('random', 'crossover', 'mutation')
UNREGISTERED = -1  # The id of an individual that has not been added to a Genealogy yet.


class Individual:
    """
    A candidate solution: one gene (value) per param. Its family data are `id` (set by the Genealogy), `parents`
    (ids of the individuals it was bred from), `origin` (one of ORIGINS) and `generation` (when it was born).
    """

    def __init__(self, params: dict, genome: list, *, parents: Tuple[int, ...] = (), origin: str = 'random', generation: int = 0):
        self.params = params
        self.genome = genome
        self.fitness = None
        self.id = UNREGISTERED
        self.parents = parents
        self.origin = origin
        self.generation = generation

    @classmethod
    def random(cls, params: dict, rng: np.random.Generator) -> 'Individual':
        return cls(params, [random_gene(space, rng) for space in params.values()])

    def __len__(self) -> int:
        return len(self.genome)

    def as_dict(self) -> dict:
        """The genes by param name: what the objective receives."""
        return dict(zip(self.params, self.genome))
