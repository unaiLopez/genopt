import numpy as np

from typing import Tuple
from genopt.search_space import SearchSpace

UNREGISTERED = -1  # The id of an individual that has not been added to a Genealogy yet.


class Individual:
    """
    A candidate solution: one code per param of its search space (see SearchSpace). Its family data are `id` (set
    by the Genealogy), `parents` (ids of the individuals it was bred from), `origin` ('random', 'crossover' or
    'mutation') and `generation` (when it was born).
    """

    def __init__(self, space: SearchSpace, codes: np.ndarray, *, parents: Tuple[int, ...] = (), origin: str = 'random',
                 generation: int = 0):
        self.space = space
        self.codes = codes
        self.fitness = None
        self.id = UNREGISTERED
        self.parents = parents
        self.origin = origin
        self.generation = generation

    @classmethod
    def random(cls, space: SearchSpace, rng: np.random.Generator) -> 'Individual':
        return cls(space, space.random_row(rng))

    def __len__(self) -> int:
        return len(self.codes)

    @property
    def key(self) -> bytes:
        """Equal genomes have equal keys. Computed on demand, as mutation changes the codes in place."""
        return self.space.key(self.codes)

    def as_dict(self) -> dict:
        """The genes by param name: what the objective receives."""
        return self.space.to_dict(self.codes)
