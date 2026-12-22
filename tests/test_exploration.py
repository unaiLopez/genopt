import numpy as np
import pytest

from genopt import GeneticOptimizer, Parameters
from genopt.breeding import Breeder
from genopt.evaluation import EvaluationCache, Evaluator
from genopt.exploration import MAX_BFGS_PARAMS, Explorer, random_individuals
from genopt.local_search import bfgs, ma_es
from genopt.search_space import SearchSpace

from tests.individuals import genes

FLOAT, INT = Parameters.suggest_float(-5, 5), Parameters.suggest_int(-50, 50)
CATEGORY = Parameters.suggest_categorical(['a', 'b'])


def floats(dims):
    return {f'x{i}': FLOAT for i in range(dims)}


def sphere(solution):
    return sum((value - 1) ** 2 for value in solution.values())


def explorer(params, directions=('minimize',)):
    space = SearchSpace(params)
    return Explorer(space, list(directions), Breeder(space, 5, 0.1))


def population(params, evaluator, size=20):
    individuals = evaluator.evaluate(random_individuals(SearchSpace(params), size, np.random.default_rng(0), evaluator.cache))
    for id_, individual in enumerate(individuals):
        individual.id = id_
    return sorted(individuals, key=lambda individual: individual.fitness)


def test_random_individuals_avoid_genomes_seen_before():
    space = SearchSpace({'x': list(range(100)), 'y': list(range(100))})
    individuals = random_individuals(space, 100, np.random.default_rng(0), EvaluationCache(1000))
    # With 10000 possible genomes and 5 attempts per individual, duplicates are practically impossible.
    assert len({individual.key for individual in individuals}) == 100


def test_random_individuals_accept_duplicates_when_search_space_is_exhausted():
    individuals = random_individuals(SearchSpace({'x': [0, 1], 'y': [0, 1]}), 10, np.random.default_rng(0), EvaluationCache(1000))
    assert len(individuals) == 10
    assert {tuple(genes(individual)) for individual in individuals} == {(0, 0), (0, 1), (1, 0), (1, 1)}


@pytest.mark.parametrize('params, directions, searches', [
    (floats(2), ['minimize'], [bfgs, ma_es]),
    ({'n': INT, 'c': CATEGORY}, ['minimize'], [ma_es]),
    ({'c': CATEGORY}, ['minimize'], []),
    ({'x': Parameters.suggest_float(1, 1), 'c': CATEGORY}, ['minimize'], []),
    ({'x': [0.1, 0.2]}, ['minimize'], []),
    (floats(2), ['minimize', 'maximize'], []),
    (floats(MAX_BFGS_PARAMS + 1), ['minimize'], [ma_es]),
])
def test_the_local_searches_depend_on_the_params_and_the_objectives(params, directions, searches):
    exploring = explorer(params, directions)
    assert [search.method for search in exploring.searches] == searches
    assert len(exploring.prior.methods) == 1 + max(1, len(searches))  # Without local searches, more children.


@pytest.mark.parametrize('index', [0, 1])
def test_a_local_search_pauses_and_resumes_within_its_evaluations(index):
    params = floats(30)
    search = explorer(params).searches[index]
    with Evaluator(sphere, 1, EvaluationCache(10_000)) as evaluator:
        individuals, rng = population(params, evaluator), np.random.default_rng(0)
        best = individuals[0].fitness
        for _ in range(100):
            before = evaluator.num_evaluations
            found = search(individuals, 7, evaluator, rng)  # Less than one gradient of 30 params.
            assert evaluator.num_evaluations - before <= 7
            for individual in found:
                individual.id = 1000
                assert individual.origin == 'local search'
                best = min(best, individual.fitness)
    assert best < individuals[0].fitness / 2


def test_each_solution_is_refined_once_and_its_choices_do_not_move():
    params = {'x': FLOAT, 'c': CATEGORY}
    search = explorer(params).searches[0]
    with Evaluator(lambda solution: (solution['x'] - 1) ** 2, 1, EvaluationCache(10_000)) as evaluator:
        individuals = population(params, evaluator, size=3)
        found = search(individuals, 1000, evaluator, np.random.default_rng(0))
        assert search(individuals, 1000, evaluator, np.random.default_rng(1)) == []
    assert sorted(individual.parents for individual in found) == [(0,), (1,), (2,)]
    for individual in found:
        assert individual.as_dict() == {'x': pytest.approx(1), 'c': next(i for i in individuals if (i.id,) == individual.parents).as_dict()['c']}


def test_a_method_succeeds_when_it_finds_something_new_and_better():
    params, exploring = floats(2), explorer(floats(2))
    with Evaluator(sphere, 1, EvaluationCache(10_000)) as evaluator:
        individuals = population(params, evaluator)
        better, worse = individuals[0], individuals[1]
        for found, success in [([better], True), ([worse], False), ([], False)]:
            exploring.prior.methods = [lambda *arguments, found=found: found] * 3
            successes, failures = exploring.prior.successes.sum(), exploring.prior.failures.sum()
            exploring.explore(individuals[2:] if success else individuals, [], 5, evaluator, np.random.default_rng(0))
            assert (exploring.prior.successes.sum() - successes, exploring.prior.failures.sum() - failures) == (success, not success)


@pytest.mark.parametrize('direction, sign', [('minimize', 1), ('maximize', -1)])
def test_continuous_problems_are_solved_to_high_precision(direction, sign):
    def rosenbrock(solution):
        x = np.array(list(solution.values()))
        return sign * float((100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2).sum())

    results = GeneticOptimizer(floats(5), random_state=0, verbose=0).optimize(rosenbrock, direction, max_evaluations=5000)
    assert abs(results.best_score) < 1e-9
    lineage = results.genealogy.ancestors(results.best_id)
    assert 'local search' in {node.origin for node in lineage}
    assert lineage[0].generation == 0


@pytest.mark.parametrize('params', [floats(300), {'n': INT, 'c': CATEGORY}, {'c': CATEGORY, 'n': Parameters.suggest_int(0, 2)}],
                         ids=['many floats', 'integer and choice', 'tiny space'])
def test_a_generation_evaluates_at_most_the_population(params):
    evaluations = []
    results = GeneticOptimizer(params, num_population=20, random_state=0, verbose=0).optimize(
        lambda solution: evaluations.append(1) or sum(len(str(value)) for value in solution.values()), 'minimize', num_generations=30)
    assert results.num_evaluations == len(evaluations)
    assert results.history_dataframe['num_evaluations'].diff().max() <= 20


@pytest.mark.parametrize('cache_size', [0, 1000])
def test_undefined_and_infinite_scores_do_not_stop_the_search(cache_size):
    def objective(solution):
        value = sphere(solution)
        return float('nan') if value > 60 else float('inf') if value > 40 else value

    results = GeneticOptimizer(floats(3), random_state=0, verbose=0, cache_size=cache_size).optimize(objective, 'minimize', max_evaluations=3000)
    assert results.best_score < 1e-9


def test_a_run_whose_scores_are_all_undefined_ends():
    results = GeneticOptimizer(floats(3), num_population=10, random_state=0, verbose=0).optimize(
        lambda solution: float('nan'), 'minimize', num_generations=5)
    assert np.isnan(results.best_score)
