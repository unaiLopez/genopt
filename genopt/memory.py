"""
Fixed-size structures for long runs: nothing that grows with the number of generations is kept without a bound.
"""
import heapq
import itertools

import numpy as np

from typing import Any, List, Tuple


HISTORY_SIZE = 10_000  # Maximum number of generations kept in the history.
TOP_SOLUTIONS_SIZE = 100  # Number of best distinct solutions kept (single objective).
# Upper bound of the genes stored in the history and in the genealogy (each), whatever the dimension of the problem.
# The genealogy, the larger one, takes at most about 62 MB.
MAX_STORED_GENES = 1_000_000
GENEALOGY_SIZE = 100_000  # Maximum number of individuals kept in the genealogy.


def history_size(number_of_genes: int) -> int:
    """Generations kept in the history: HISTORY_SIZE, fewer in high dimensions so the stored genes stay bounded."""
    return _bounded_size(HISTORY_SIZE, number_of_genes)


def genealogy_size(number_of_genes: int) -> int:
    """Individuals kept in the genealogy: GENEALOGY_SIZE, fewer in high dimensions so the stored genes stay bounded."""
    return _bounded_size(GENEALOGY_SIZE, number_of_genes)


def _bounded_size(max_size: int, number_of_genes: int) -> int:
    genomes_that_fit = MAX_STORED_GENES // max(1, number_of_genes)
    return max(2, min(max_size, genomes_that_fit))


class ThinnedHistory:
    """
    A list that covers a whole run with at most `max_size` items: when it is full, it keeps one item out of two
    and from then on stores one out of every two times more appends. The first and the last item are always kept.
    """

    def __init__(self, max_size: int):
        if max_size < 2:
            raise ValueError(f'max_size must be at least 2. Got {max_size}.')
        self.max_size = max_size
        self._items: List[Any] = list()
        self._last: Any = None
        self._stride = 1
        self._last_is_stored = False
        self._appended = 0

    def append(self, item: Any) -> None:
        self._last = item
        self._last_is_stored = False
        if self._appended % self._stride == 0:
            self._items.append(item)
            self._last_is_stored = True
            if len(self._items) >= self.max_size:
                self._last_is_stored = (len(self._items) - 1) % 2 == 0  # Position of the last item before thinning.
                self._items = self._items[::2]
                self._stride *= 2
        self._appended += 1

    def items(self) -> List[Any]:
        if self._last_is_stored or self._appended == 0:
            return list(self._items)
        return self._items + [self._last]


class TopSolutions:
    """The best distinct genomes ever seen for a single objective, as (generation, codes, fitness) solutions."""

    def __init__(self, max_size: int, direction: str):
        self.max_size = max_size
        self._sign = 1.0 if direction == 'minimize' else -1.0
        # The worst kept solution first. The entries are (-score, number, key, generation, individual).
        self._heap: List[Tuple] = list()
        self._keys = set()
        self._worst = float('inf')  # Score of the worst kept solution once the heap is full.
        self._numbers = itertools.count()

    def update(self, individuals: list, generation: int) -> None:
        for individual in individuals:
            score = self._sign * individual.fitness
            if score != score or score >= self._worst:  # NaN or not better than the worst kept solution.
                continue
            key = individual.key
            if key in self._keys:
                continue
            entry = (-score, next(self._numbers), key, generation, individual)
            if len(self._heap) == self.max_size:
                _, _, replaced_key, _, _ = heapq.heapreplace(self._heap, entry)
                self._keys.discard(replaced_key)
            else:
                heapq.heappush(self._heap, entry)
            self._keys.add(key)
            if len(self._heap) == self.max_size:
                worst_entry = self._heap[0]
                self._worst = -worst_entry[0]

    def solutions(self) -> List[Tuple[int, np.ndarray, Any]]:
        """From the best to the worst."""
        from_the_best = sorted(self._heap, key=lambda entry: (-entry[0], entry[1]))
        return [(generation, individual.codes, individual.fitness) for *_, generation, individual in from_the_best]

    def ids(self) -> List[int]:
        """The ids of the solutions, in no particular order."""
        return [individual.id for *_, individual in self._heap]
