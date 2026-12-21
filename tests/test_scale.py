"""Very high dimensional genomes and very long runs: the stored structures and the peak memory stay bounded."""
import math
import tracemalloc

import pytest

import genopt.optimizer
from genopt import GeneticOptimizer, memory
from genopt.evaluation import MAX_CACHED_GENES
from genopt.parameters import Parameters


def floats(dims: int) -> dict:
    return {f'x{i}': Parameters.suggest_float(-5.0, 5.0) for i in range(dims)}


def sphere(genes: dict) -> float:
    return math.fsum(value * value for value in genes.values())


@pytest.fixture
def caches(monkeypatch):
    """The evaluation caches created by the runs of the test."""
    created = []

    class RecordedCache(genopt.optimizer.EvaluationCache):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(self)
    monkeypatch.setattr(genopt.optimizer, 'EvaluationCache', RecordedCache)
    return created


def run(params: dict, **arguments):
    optimize_arguments = {key: arguments.pop(key) for key in ('max_evaluations', 'num_generations') if key in arguments}
    return GeneticOptimizer(params, verbose=0, random_state=0, **arguments).optimize(sphere, 'minimize', **optimize_arguments)


def peak_mb(params: dict, **arguments) -> float:
    tracemalloc.start()
    try:
        run(params, **arguments)
        return tracemalloc.get_traced_memory()[1] / 1e6
    finally:
        tracemalloc.stop()


def test_high_dimensional_run_stays_within_gene_bounds(caches):
    # 4 individuals: 3 new random ones per generation, so 400 evaluations make about 130 generations, past every bound.
    dims, population = 10_000, 4
    results = run(floats(dims), num_population=population, max_evaluations=400)
    assert len(caches[0]) * dims <= MAX_CACHED_GENES
    assert len(results.genealogy) <= memory.genealogy_size(dims) + population + memory.TOP_SOLUTIONS_SIZE + 1
    assert len(results.history_dataframe) <= memory.history_size(dims) + 1
    assert len(results.best_per_generation_dataframe) <= memory.history_size(dims) + 1


def test_peak_memory_is_linear_in_dimension():
    small, large = (peak_mb(floats(dims), num_population=4, max_evaluations=20) for dims in (10_000, 20_000))
    assert large <= 2.2 * small


@pytest.mark.parametrize('selection_type', ['roulette', 'tournament', 'ranking'])
def test_peak_memory_is_linear_in_the_population(selection_type):
    small, large = (peak_mb(floats(5), num_population=population, selection_type=selection_type, num_generations=2)
                    for population in (1_000, 4_000))
    assert large <= 4.5 * small


def test_peak_memory_is_linear_in_the_length_of_the_lists():
    small, large = (peak_mb({'a': list(range(length)), 'b': [0, 1]}, max_evaluations=200) for length in (2_000, 20_000))
    assert large <= 12 * small


def test_long_run_memory_does_not_grow(monkeypatch, caches):
    monkeypatch.setattr(memory, 'HISTORY_SIZE', 500)
    monkeypatch.setattr(memory, 'GENEALOGY_SIZE', 500)
    arguments = {'num_population': 10, 'cache_size': 500}
    # Every structure is full after 1 500 generations: twice as many must not need more memory.
    shorter, longer = (peak_mb(floats(2), num_generations=generations, **arguments) for generations in (1_500, 3_000))
    assert longer <= 1.05 * shorter

    results = run(floats(2), num_generations=3_000, **arguments)
    assert all(len(cache) <= 500 for cache in caches)
    assert len(results.history_dataframe) <= 501
    assert len(results.best_per_generation_dataframe) <= 501
    assert len(results.genealogy) <= 500 + 10 + memory.TOP_SOLUTIONS_SIZE + 1
    assert len(results.top_solutions_dataframe) <= memory.TOP_SOLUTIONS_SIZE
    assert len(results.last_generation_individuals_dataframe) == 10
