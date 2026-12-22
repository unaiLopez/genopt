from collections import OrderedDict
import multiprocessing
from multiprocessing import cpu_count
import sys

from typing import Any, Callable, Hashable, List, Optional

from genopt.individual import Individual


# Upper bound of the genes held by a cache, whatever the dimension of the problem.
MAX_CACHED_GENES = 2_000_000


def cache_capacity(cache_size: int, genes_per_genome: int) -> int:
    """
    Genomes a cache holds: at most `cache_size`, and at most MAX_CACHED_GENES genes in total (at least one genome).
    """
    if cache_size == 0:
        return 0
    genomes_that_fit = max(1, MAX_CACHED_GENES // genes_per_genome)
    return min(cache_size, genomes_that_fit)


class EvaluationCache:
    """Least recently used map genome key -> fitness, with at most `max_size` genomes. `max_size=0` disables it."""

    def __init__(self, max_size: int):
        self.max_size = max_size
        self._items: 'OrderedDict[Hashable, Any]' = OrderedDict()

    def __contains__(self, key: Hashable) -> bool:
        return key in self._items

    def __len__(self) -> int:
        return len(self._items)

    def get(self, key: Hashable) -> Any:
        self._items.move_to_end(key)
        return self._items[key]

    def put(self, key: Hashable, fitness: Any) -> None:
        if self.max_size == 0:
            return
        self._items[key] = fitness
        self._items.move_to_end(key)
        while len(self._items) > self.max_size:
            self._items.popitem(last=False)


# The objective of the current worker process. It is set when the pool starts, so it never has to be pickled
# (lambdas and closures work with the fork start method).
_worker_objective: Optional[Callable] = None


def _set_worker_objective(objective: Callable) -> None:
    global _worker_objective
    _worker_objective = objective


def _call_worker_objective(genes: dict):
    return _worker_objective(genes)


def _create_pool(processes: int, objective: Callable):
    """
    Linux always forks (Python 3.14 changed its default to forkserver, which would have to pickle the objective, so
    lambdas and closures would fail). Elsewhere the default context is used and the objective must be picklable.
    """
    context = multiprocessing.get_context('fork') if sys.platform.startswith('linux') else multiprocessing
    return context.Pool(processes, initializer=_set_worker_objective, initargs=(objective,))


class Evaluator:
    """
    Calls the objective only for individuals without fitness and for genomes that are not in the cache, once per
    distinct genome. With `n_jobs != 1` it owns one process pool for its whole lifetime (use it as a context manager).
    """

    def __init__(self, objective: Callable, n_jobs: int, cache: EvaluationCache):
        self.objective = objective
        self.n_jobs = n_jobs
        self.cache = cache
        self.num_evaluations = 0
        self._pool = None

    def __enter__(self) -> 'Evaluator':
        if self.n_jobs != 1:
            processes = cpu_count() if self.n_jobs == -1 else self.n_jobs
            self._pool = _create_pool(processes, self.objective)
        return self

    def __exit__(self, *exc_info) -> None:
        if self._pool is not None:
            self._pool.terminate()
            self._pool = None

    def evaluate(self, individuals: List[Individual]) -> List[Individual]:
        pending = [individual for individual in individuals if individual.fitness is None]
        keys = [individual.key for individual in pending]
        fitnesses = {key: self.cache.get(key) for key in keys if key in self.cache}
        to_evaluate = {key: individual for key, individual in zip(keys, pending) if key not in fitnesses}
        new_fitnesses = self._call_objective(list(to_evaluate.values()))
        for key, fitness in zip(to_evaluate, new_fitnesses):
            fitnesses[key] = fitness
            self.cache.put(key, fitness)
        for key, individual in zip(keys, pending):
            individual.fitness = fitnesses[key]
        return individuals

    def _call_objective(self, individuals: List[Individual]) -> list:
        # A generator makes one dict at a time: they are the largest objects.
        genes = (individual.as_dict() for individual in individuals)
        self.num_evaluations += len(individuals)
        if self._pool is None:
            return [self.objective(single_genes) for single_genes in genes]
        return self._pool.map(_call_worker_objective, genes)
