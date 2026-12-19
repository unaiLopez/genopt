"""
Fixed-size structures for long runs: nothing that grows with the number of generations is kept without a bound.
"""
import heapq
import itertools

from typing import Any, List, Tuple

from genopt.evaluation import genome_key

HISTORY_SIZE = 10_000  # Maximum number of generations kept in the history.
TOP_SOLUTIONS_SIZE = 100  # Number of best distinct solutions kept (single objective).
# Upper bound of the genes stored in the history, whatever the dimension of the problem (about 100 MB worst case).
MAX_STORED_GENES = 1_000_000


def history_size(number_of_genes: int) -> int:
    """Generations kept in the history: HISTORY_SIZE, fewer in high dimensions so the stored genes stay bounded."""
    return max(2, min(HISTORY_SIZE, MAX_STORED_GENES // max(1, number_of_genes)))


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
        self._last, self._last_is_stored = item, False
        if self._appended % self._stride == 0:
            self._items.append(item)
            self._last_is_stored = True
            if len(self._items) >= self.max_size:
                self._last_is_stored = (len(self._items) - 1) % 2 == 0  # Position of the last item before thinning.
                self._items = self._items[::2]
                self._stride *= 2
        self._appended += 1

    def items(self) -> List[Any]:
        return self._items + ([] if self._last_is_stored or self._appended == 0 else [self._last])


class TopSolutions:
    """The best distinct genomes ever seen for a single objective, as (generation, genes, fitness) solutions."""

    def __init__(self, max_size: int, direction: str):
        self.max_size = max_size
        self._sign = 1.0 if direction == 'minimize' else -1.0
        self._heap: List[Tuple] = list()  # The worst kept solution first: entries are (-score, number, key, solution).
        self._keys = set()
        self._numbers = itertools.count()

    def update(self, individuals: list, generation: int) -> None:
        for individual in individuals:
            score = self._sign * individual.fitness
            if score != score:  # NaN
                continue
            if len(self._heap) == self.max_size and score >= -self._heap[0][0]:
                continue
            key = genome_key(individual.genome)
            if key in self._keys:
                continue
            entry = (-score, next(self._numbers), key, (generation, individual.get_name_genome_genes(), individual.fitness))
            if len(self._heap) == self.max_size:
                self._keys.discard(heapq.heapreplace(self._heap, entry)[2])
            else:
                heapq.heappush(self._heap, entry)
            self._keys.add(key)

    def solutions(self) -> List[Tuple[int, dict, Any]]:
        """From the best to the worst."""
        return [entry[3] for entry in sorted(self._heap, key=lambda entry: (-entry[0], entry[1]))]
