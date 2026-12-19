from unittest import mock

import numpy as np
import pytest

from genopt import GeneticOptimizer, evaluation
from genopt.evaluation import EvaluationCache, Evaluator, genome_key
from genopt.individual import Individual

PARAMS = {'x': list(range(8)), 'y': list(range(8))}


def individuals(*genomes):
    return [Individual(PARAMS, list(genome)) for genome in genomes]


def counting_objective():
    calls = []

    def objective(genes):
        calls.append(genes)
        return genes['x'] + genes['y']
    return objective, calls


def test_cache_is_a_bounded_lru():
    cache = EvaluationCache(max_size=10)
    for key in range(25):
        cache.put(key, key)
    assert len(cache) == 10
    assert 24 in cache and 14 not in cache


def test_cache_is_bounded_by_the_total_number_of_genes():
    cache = EvaluationCache(max_size=1000, max_genes=10_000)
    for key in range(50):
        cache.put(key, key, genes=1000)
    assert len(cache) == 10
    assert 49 in cache and 39 not in cache


def test_cache_keeps_honouring_max_size_when_genomes_are_small():
    cache = EvaluationCache(max_size=5, max_genes=10_000)
    for key in range(20):
        cache.put(key, key, genes=2)
    assert len(cache) == 5


def test_evaluator_weighs_the_cache_by_the_genes_of_each_genome():
    cache = EvaluationCache(max_size=1000, max_genes=20)
    evaluator = Evaluator(lambda genes: 0.0, 1, cache)
    evaluator.evaluate(individuals(*[(x, y) for x in range(8) for y in range(8)]))
    assert len(cache) == 10


def test_cache_get_refreshes_the_entry():
    cache = EvaluationCache(max_size=2)
    cache.put('a', 1)
    cache.put('b', 2)
    cache.get('a')
    cache.put('c', 3)
    assert 'a' in cache and 'b' not in cache


def test_cache_of_size_zero_stores_nothing():
    cache = EvaluationCache(max_size=0)
    cache.put('a', 1)
    assert len(cache) == 0 and 'a' not in cache


def test_genome_key_supports_unhashable_genes():
    assert genome_key([1, 'a']) == ((int, str), (1, 'a'))
    assert genome_key([[1, 2], {'a': 1}]) == genome_key([[1, 2], {'a': 1}])
    assert genome_key([[1, 2], {'a': 1}]) != genome_key([[1, 3], {'a': 1}])
    hash(genome_key([[1, 2], {'a': 1}]))


def test_genome_key_distinguishes_types_but_not_numpy_scalars():
    assert genome_key([0]) != genome_key([False]) != genome_key([0.0])
    assert genome_key([1]) != genome_key([1.0])
    assert genome_key([np.int64(3), np.float64(0.5)]) == genome_key([3, 0.5])


def test_fixed_list_with_equal_values_of_different_types_keeps_every_fitness():
    objective = lambda genes: {int: 1, bool: 2, float: 3}[type(genes['x'])] + 0 * genes['y']
    results = GeneticOptimizer({'x': [0, False, 0.0], 'y': [0, 1]}, num_population=6, verbose=0, random_state=0).optimize(
        objective, 'maximize', num_generations=3)
    assert results.best_score == 3 and results.best_individual['x'] == 0.0 and type(results.best_individual['x']) is float


def test_objective_error_still_reports_the_evaluations_made():
    calls = []

    def objective(genes):
        calls.append(genes)
        if len(calls) == 3:
            raise RuntimeError('boom')
        return 0
    optimizer = GeneticOptimizer(PARAMS, verbose=0, random_state=0)
    with pytest.raises(RuntimeError):
        optimizer.optimize(objective, 'minimize', num_generations=3)
    assert optimizer.num_evaluations == len(calls) == 3


def test_duplicates_in_a_call_are_evaluated_once():
    objective, calls = counting_objective()
    with Evaluator(objective, 1, EvaluationCache(100)) as evaluator:
        evaluated = evaluator.evaluate(individuals((1, 2), (1, 2), (3, 4)))
    assert [individual.fitness for individual in evaluated] == [3, 3, 7]
    assert len(calls) == evaluator.num_evaluations == 2


def test_evaluated_individuals_and_cached_genomes_are_not_evaluated_again():
    objective, calls = counting_objective()
    with Evaluator(objective, 1, EvaluationCache(100)) as evaluator:
        first = evaluator.evaluate(individuals((1, 2)))
        evaluator.evaluate(first + individuals((1, 2), (5, 5)))
    assert len(calls) == evaluator.num_evaluations == 2


def test_without_cache_only_individuals_with_fitness_are_skipped():
    objective, calls = counting_objective()
    with Evaluator(objective, 1, EvaluationCache(0)) as evaluator:
        first = evaluator.evaluate(individuals((1, 2)))
        evaluator.evaluate(first + individuals((1, 2)))
    assert len(calls) == 2


def test_evicted_cache_entries_are_evaluated_again():
    objective, calls = counting_objective()
    with Evaluator(objective, 1, EvaluationCache(1)) as evaluator:
        evaluator.evaluate(individuals((1, 2), (3, 4)))
        evaluator.evaluate(individuals((1, 2)))
    assert len(calls) == 3


def test_unhashable_genes_work_in_an_optimization():
    params = {'a': [[1, 2], [3, 4]], 'b': [{'k': 1}, {'k': 2}]}
    optimizer = GeneticOptimizer(params, num_population=6, verbose=0, random_state=0)
    results = optimizer.optimize(lambda genes: genes['a'][0] + genes['b']['k'], 'minimize', num_generations=5)
    assert results.num_evaluations <= 4


def test_elite_is_not_reevaluated_and_small_spaces_are_evaluated_once():
    objective, calls = counting_objective()
    optimizer = GeneticOptimizer(PARAMS, num_population=20, verbose=0, random_state=0)
    results = optimizer.optimize(objective, 'minimize', num_generations=50)
    assert len(calls) == results.num_evaluations <= 64
    assert len({tuple(call.values()) for call in calls}) == len(calls)


def test_multi_objective_survivors_are_not_reevaluated():
    calls = []

    def objective(genes):
        calls.append(tuple(genes.values()))
        return genes['x'], 7 - genes['y']
    optimizer = GeneticOptimizer(PARAMS, num_population=20, verbose=0, random_state=0)
    optimizer.optimize(objective, ['minimize', 'minimize'], num_generations=20)
    assert len(calls) == len(set(calls))


def test_max_evaluations_stops_when_the_search_space_is_exhausted():
    optimizer = GeneticOptimizer(PARAMS, num_population=20, verbose=0, random_state=0)
    results = optimizer.optimize(lambda genes: genes['x'], 'minimize', max_evaluations=10_000)
    assert results.num_evaluations <= 64


def test_cache_size_zero_never_reevaluates_the_elite():
    objective, calls = counting_objective()
    optimizer = GeneticOptimizer(PARAMS, num_population=20, verbose=0, random_state=0, cache_size=0)
    results = optimizer.optimize(objective, 'minimize', num_generations=20)
    elite = 2
    assert len(calls) == results.num_evaluations <= 20 + 19 * (20 - elite)


@pytest.mark.parametrize('cache_size', [-1, 1.5, True, '10'])
def test_invalid_cache_size_fails(cache_size):
    with pytest.raises(ValueError):
        GeneticOptimizer(PARAMS, cache_size=cache_size)


def test_one_pool_per_run_and_lambda_objectives_work():
    with mock.patch('genopt.evaluation._create_pool', wraps=evaluation._create_pool) as pool:
        optimizer = GeneticOptimizer({'x': list(range(100)), 'y': [0, 1]}, num_population=10, verbose=0, random_state=0)
        results = optimizer.optimize(lambda genes: (genes['x'] - 50) ** 2 + genes['y'], 'minimize', num_generations=4, n_jobs=2)
    assert pool.call_count == 1
    assert results.best_score <= 2500
