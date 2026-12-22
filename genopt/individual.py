import numpy as np

from typing import Tuple
from genopt.search_space import SearchSpace

UNREGISTERED = -1  # The id of an individual that has not been added to a Genealogy yet.


class Individual:
    """
    A candidate solution: one code per param of its search space (see SearchSpace). Its family data are `id` (set
    by the Genealogy), `parents` (ids of the individuals it was bred from), `origin` ('random', 'crossover',
    'mutation' or 'local search') and `generation` (when it was born).

    Equal genomes have equal `key`s. The codes are a read-only view of the key, so each genome is stored once.
    """
    __slots__ = ('space', 'key', 'codes', 'fitness', 'id', 'parents', 'origin', 'generation')

    def __init__(self, space: SearchSpace, codes: np.ndarray, *, parents: Tuple[int, ...] = (), origin: str = 'random',
                 generation: int = 0):
        self.space = space
        self.key = (codes + 0.0).tobytes()  # + 0.0 turns -0.0 into 0.0: equal floats are the same gene.
        self.codes = np.frombuffer(self.key)
        self.fitness = None
        self.id = UNREGISTERED
        self.parents = parents
        self.origin = origin
        self.generation = generation

    def __len__(self) -> int:
        return len(self.codes)

    def as_dict(self) -> dict:
        """The genes by param name: what the objective receives."""
        return self.space.to_dict(self.codes)
