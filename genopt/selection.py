import numpy as np


SELECTION_TYPES = ('roulette', 'tournament', 'ranking')


class Selection:
    """Chooses pairs of parents. Individuals must be ordered from best to worst."""

    def __init__(self, selection_type: str, tournament_size: int):
        self.selection_type = selection_type
        self.tournament_size = tournament_size

    def select(self, population_size: int, number_of_pairs: int, rng: np.random.Generator) -> np.ndarray:
        """Indexes of the parents in the population, one row per pair."""
        if self.selection_type == 'roulette':
            # The probability of being selected decreases linearly with the rank (inverse of the cumulative weights).
            weights = np.cumsum(np.arange(population_size, 0, -1))
            targets = rng.random((number_of_pairs, 2)) * weights[-1]
            return np.searchsorted(weights, targets, side='right')
        if self.selection_type == 'tournament':
            # As individuals are ordered, the two contestants with the lowest indexes win.
            size = min(self.tournament_size, population_size)
            contestants = np.sort(_distinct(population_size, size, number_of_pairs, rng), axis=1)
            second = min(1, size - 1)
            return contestants[:, [0, second]]
        # Ranking: best ranked individuals are paired in order: (1st, 2nd), (3rd, 4th), ...
        first = 2 * np.arange(number_of_pairs)
        ranks = np.column_stack([first, first + 1])
        return ranks % population_size


def _distinct(population_size: int, size: int, rows: int, rng: np.random.Generator) -> np.ndarray:
    """
    `size` distinct random indexes per row (Floyd's algorithm: it draws only `size` numbers, whatever the population).
    """
    chosen = np.empty((rows, size), dtype=np.int64)
    for column, last in enumerate(range(population_size - size, population_size)):
        drawn = rng.integers(last + 1, size=rows)
        matches = chosen[:, :column] == drawn[:, None]
        repeated = matches.any(axis=1)
        chosen[:, column] = np.where(repeated, last, drawn)
    return chosen
