import numpy as np

from typing import List, Tuple
from genopt.individual import Individual

SELECTION_TYPES = ('roulette', 'tournament', 'ranking')


class Selection:
    """Chooses pairs of parents. Individuals must be ordered from best to worst."""

    def __init__(self, selection_type: str, tournament_size: int = 5):
        if selection_type not in SELECTION_TYPES:
            raise ValueError(f'Selection {selection_type} not supported. Must be one of {SELECTION_TYPES}.')
        if selection_type == 'tournament' and tournament_size < 2:
            raise ValueError(f'Tournament size must be at least 2. Got {tournament_size}.')
        self.selection_type = selection_type
        self.tournament_size = tournament_size

    def select(self, individuals: List[Individual], number_of_pairs: int, rng: np.random.Generator) -> List[Tuple[Individual, Individual]]:
        select_pair = {'roulette': self._roulette, 'tournament': self._tournament, 'ranking': self._ranking}[self.selection_type]
        return [select_pair(individuals, i, rng) for i in range(number_of_pairs)]

    @staticmethod
    def _roulette(individuals: List[Individual], _, rng: np.random.Generator) -> Tuple[Individual, Individual]:
        # The probability of being selected decreases linearly with the rank.
        weights = np.arange(len(individuals), 0, -1)
        parent_1, parent_2 = rng.choice(len(individuals), size=2, p=weights / weights.sum())
        return individuals[parent_1], individuals[parent_2]

    def _tournament(self, individuals: List[Individual], _, rng: np.random.Generator) -> Tuple[Individual, Individual]:
        # Distinct random contestants. As individuals are ordered, the two lowest indexes win.
        size = min(self.tournament_size, len(individuals))
        winners = sorted(rng.choice(len(individuals), size=size, replace=False))[:2]
        return individuals[winners[0]], individuals[winners[-1]]

    @staticmethod
    def _ranking(individuals: List[Individual], pair_index: int, _) -> Tuple[Individual, Individual]:
        # Best ranked individuals are paired in order: (1st, 2nd), (3rd, 4th), ...
        return individuals[(2 * pair_index) % len(individuals)], individuals[(2 * pair_index + 1) % len(individuals)]
