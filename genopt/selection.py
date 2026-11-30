import random
import numpy as np

from typing import List, Tuple
from genopt.individual import Individual


class Selection:
    __instance = None

    @staticmethod
    def getInstance(selection_type: str, tournament_size: int):
        instance = Selection.__instance
        if instance is None or instance.selection_type != selection_type or instance.tournament_size != tournament_size:
            Selection(selection_type, tournament_size)
        return Selection.__instance

    def __init__(self, selection_type: str, tournament_size: int):
        Selection.__instance = self
        self.selection_type = selection_type
        self.tournament_size = tournament_size

    # All the selection methods expect the individuals to be ordered from best to worst.

    def _roulette_selection(self, individuals: List[Individual], number_of_parents: int) -> List[Tuple[Individual, Individual]]:
        all_parents = list()
        weights = np.arange(len(individuals), 0, step=-1)
        for _ in range(number_of_parents):
            parents = random.choices(
                population=individuals,
                weights=weights,
                k=2
            )
            all_parents.append(parents)

        return all_parents

    def _tournament_selection(self, individuals: List[Individual], number_of_parents: int) -> List[Tuple[Individual, Individual]]:
        if self.tournament_size < 2:
            raise Exception(f'Tournament size must be at least 2. Got {self.tournament_size}.')
        all_parents = list()
        tournament_size = min(self.tournament_size, len(individuals))
        for _ in range(number_of_parents):
            # Distinct contestants from the whole population. As individuals are ordered, the two lowest indexes win.
            indexes = sorted(np.random.choice(len(individuals), size=tournament_size, replace=False))
            winner_2 = indexes[1] if len(indexes) > 1 else indexes[0]
            all_parents.append([individuals[indexes[0]], individuals[winner_2]])

        return all_parents

    def _ranking_selection(self, individuals: List[Individual], number_of_parents: int) -> List[Tuple[Individual, Individual]]:
        # Best ranked individuals are paired in order: (1st, 2nd), (3rd, 4th), ...
        all_parents = list()
        for i in range(number_of_parents):
            parent_index_1 = (2 * i) % len(individuals)
            parent_index_2 = (2 * i + 1) % len(individuals)
            all_parents.append([individuals[parent_index_1], individuals[parent_index_2]])

        return all_parents

    def selection(self, individuals: List[Individual], number_of_parents: int) -> List[Tuple[Individual, Individual]]:
        if self.selection_type == 'tournament':
            return self._tournament_selection(individuals, number_of_parents)
        elif self.selection_type == 'roulette':
            return self._roulette_selection(individuals, number_of_parents)
        elif self.selection_type == 'ranking':
            return self._ranking_selection(individuals, number_of_parents)
        else:
            raise Exception(f'Selection {self.selection_type} not supported.')
