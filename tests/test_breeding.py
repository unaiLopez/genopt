import numpy as np

from genopt.breeding import Breeder, Brood
from genopt.parameters import Parameters
from genopt.priors import MethodPrior
from genopt.search_space import SearchSpace

from tests.individuals import make_individual


def floats(dims):
    return SearchSpace({f'x{i}': Parameters.suggest_float(0, 1) for i in range(dims)})


def test_every_method_starts_equally_likely():
    chosen = MethodPrior(['a', 'b', 'c', 'd']).choose(40_000, np.random.default_rng(0))
    np.testing.assert_allclose(np.bincount(chosen) / 40_000, 0.25, atol=0.01)


def test_the_prior_moves_to_the_method_that_succeeds_most():
    rng = np.random.default_rng(0)
    prior = MethodPrior(['a', 'b', 'c'])
    success_rates = np.array([0.1, 0.5, 0.2])
    for _ in range(50):
        chosen = prior.choose(20, rng)
        prior.update(chosen, rng.random(20) < success_rates[chosen])
    assert np.mean(prior.choose(1000, rng) == 1) > 0.95
    assert prior.successes.sum() + prior.failures.sum() == 2 * 3 + 50 * 20  # Every use counts once.


def test_only_crossovers_with_enough_params_are_used():
    names = []
    for dims in (1, 2, 3, 4):
        methods = Breeder(floats(dims), 5, 0.1).crossover.methods
        names.append([method.crossover_type for method in methods])
    assert names == [['sbx', 'gene-pool', 'uniform'], ['sbx', 'gene-pool', 'one-point', 'uniform'],
                     ['sbx', 'gene-pool', 'one-point', 'two-point', 'uniform'],
                     ['sbx', 'gene-pool', 'one-point', 'two-point', 'three-point', 'uniform']]


def learn(parent_fitnesses, child_fitness, directions, is_new=True, mutated=True):
    """The successes and failures added to the first method of each prior by one child."""
    space = floats(2)
    breeder = Breeder(floats(2), 5, 0.1)
    population = [make_individual(space, [0.1, 0.1], fitness) for fitness in parent_fitnesses]
    first = np.array([0])
    child = make_individual(space, [0.2, 0.2], child_fitness)
    brood = Brood([child], np.array([[0, 1]]), first, first, first, np.array([mutated]))
    breeder.learn(brood, np.array([is_new]), population, directions)
    priors = (breeder.selection, breeder.crossover, breeder.mutation)
    return [(prior.successes[0] - 1, prior.failures[0] - 1) for prior in priors]


def test_a_method_succeeds_when_the_child_beats_both_parents():
    success = (1, 0)
    failure = (0, 1)
    unused = (0, 0)
    assert learn([2.0, 3.0], 1.0, ['minimize']) == [success] * 3
    assert learn([2.0, 3.0], 2.5, ['minimize']) == [failure] * 3
    assert learn([2.0, 3.0], 2.0, ['minimize']) == [failure] * 3
    assert learn([2.0, 3.0], 4.0, ['maximize']) == [success] * 3
    assert learn([2.0, 3.0], float('nan'), ['minimize']) == [failure] * 3
    assert learn([2.0, 3.0], 1.0, ['minimize'], is_new=False) == [failure] * 3
    assert learn([2.0, 3.0], 1.0, ['minimize'], mutated=False) == [success, success, unused]


def test_with_several_objectives_the_child_must_dominate_both_parents():
    directions = ['minimize', 'maximize']
    assert learn([(2.0, 5.0), (3.0, 6.0)], (2.0, 7.0), directions)[0] == (1, 0)
    assert learn([(2.0, 5.0), (3.0, 6.0)], (1.0, 5.5), directions)[0] == (0, 1)
