from collections import OrderedDict
import multiprocessing
from multiprocessing import cpu_count
import sys
import numpy as np

from typing import Any, Callable, Hashable, List, Optional, Tuple

from genopt.individual import Individual


def genome_key(genome: list) -> Hashable:
    """
    Hashable identity of a genome: (types, values), so that 0, False and 0.0 stay different while numpy scalars are
    converted to Python ones. Unhashable genes (e.g. lists in a fixed list space) fall back to the repr.
    """
    values = tuple(gene.item() if isinstance(gene, np.generic) else gene for gene in genome)
    key = (tuple(type(value) for value in values), values)
    try:
        hash(key)
    except TypeError:
        return repr(key)
    return key


# Upper bound of the genes stored in a cache (about 80 MB worst case), whatever the dimension of the problem.
MAX_CACHED_GENES = 2_000_000


class EvaluationCache:
    """
    Least recently used map genome key -> fitness. It evicts the oldest genomes while it holds more than `max_size`
    genomes or more than `max_genes` genes in total, so the memory is bounded in high dimensions too. `max_size=0`
    disables it.
    """

    def __init__(self, max_size: int, max_genes: int = MAX_CACHED_GENES):
        self.max_size = max_size
        self.max_genes = max_genes
        self._items: 'OrderedDict[Hashable, Tuple[Any, int]]' = OrderedDict()  # key -> (fitness, number of genes)
        self._genes = 0

    def __contains__(self, key: Hashable) -> bool:
        return key in self._items

    def __len__(self) -> int:
        return len(self._items)

    def get(self, key: Hashable) -> Any:
        self._items.move_to_end(key)
        return self._items[key][0]

    def put(self, key: Hashable, fitness: Any, genes: int = 1) -> None:
        """`genes` is the length of the genome, which counts against `max_genes`."""
        if self.max_size == 0:
            return
        if key in self._items:
            self._genes -= self._items[key][1]
        self._items[key] = (fitness, genes)
        self._items.move_to_end(key)
        self._genes += genes
        while len(self._items) > self.max_size or (self._genes > self.max_genes and len(self._items) > 1):
            self._genes -= self._items.popitem(last=False)[1][1]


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
        keys = [genome_key(individual.genome) for individual in pending]
        fitnesses = {key: self.cache.get(key) for key in keys if key in self.cache}
        to_evaluate = {key: individual for key, individual in zip(keys, pending) if key not in fitnesses}
        new_fitnesses = self._call_objective([individual.get_name_genome_genes() for individual in to_evaluate.values()])
        for (key, individual), fitness in zip(to_evaluate.items(), new_fitnesses):
            fitnesses[key] = fitness
            self.cache.put(key, fitness, len(individual.genome))
        for key, individual in zip(keys, pending):
            individual.fitness = fitnesses[key]
        return individuals

    def _call_objective(self, genes: List[dict]) -> list:
        if self._pool is None:
            fitnesses = []
            for gene in genes:
                self.num_evaluations += 1  # Counted per call, so the count is right even if the objective raises.
                fitnesses.append(self.objective(gene))
            return fitnesses
        fitnesses = self._pool.map(_call_worker_objective, genes)
        self.num_evaluations += len(genes)
        return fitnesses
