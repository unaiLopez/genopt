import random

import numpy as np
import pandas as pd
import pytest

from genopt import GeneticOptimizer, Parameters

PARAMS = {'x': Parameters.suggest_float(-5, 5), 'y': Parameters.suggest_int(-5, 5),
          'c': Parameters.suggest_categorical(['a', 'b', 'c'])}


def objective(p):
    return (p['x'] - 1) ** 2 + p['y'] ** 2 + (p['c'] != 'b')


def run(random_state, num_generations=5):
    optimizer = GeneticOptimizer(PARAMS, num_population=20, verbose=0, random_state=random_state)
    return optimizer.optimize(objective, 'minimize', num_generations=num_generations)


def assert_same_results(results_1, results_2):
    pd.testing.assert_frame_equal(results_1.best_per_generation_dataframe, results_2.best_per_generation_dataframe)
    pd.testing.assert_frame_equal(results_1.last_generation_individuals_dataframe,
                                  results_2.last_generation_individuals_dataframe)


def test_optimize_does_not_change_the_global_random_state():
    random.seed(123)
    np.random.seed(123)
    python_state = random.getstate()
    numpy_state = np.random.get_state()

    run(random_state=0)

    assert random.getstate() == python_state
    after = np.random.get_state()
    assert after[0] == numpy_state[0] and after[2:] == numpy_state[2:]
    assert np.array_equal(after[1], numpy_state[1])


def test_the_users_random_numbers_are_the_same_with_and_without_optimize():
    np.random.seed(7)
    expected = np.random.rand(3)
    np.random.seed(7)
    run(random_state=0)
    assert np.array_equal(np.random.rand(3), expected)


def test_same_seed_same_results():
    assert_same_results(run(random_state=1), run(random_state=1))


def test_optimize_twice_with_a_seed_gives_the_same_results():
    optimizer = GeneticOptimizer(PARAMS, num_population=20, verbose=0, random_state=1)
    first = optimizer.optimize(objective, 'minimize', num_generations=5)
    second = optimizer.optimize(objective, 'minimize', num_generations=5)
    assert_same_results(first, second)


def test_different_seeds_give_different_results():
    results_1 = run(random_state=1)
    results_2 = run(random_state=2)
    assert not results_1.last_generation_individuals_dataframe.equals(results_2.last_generation_individuals_dataframe)


def test_generator_is_accepted_and_advances():
    generator = np.random.default_rng(0)
    optimizer = GeneticOptimizer(PARAMS, num_population=20, verbose=0, random_state=generator)
    first = optimizer.optimize(objective, 'minimize', num_generations=5)
    second = optimizer.optimize(objective, 'minimize', num_generations=5)
    assert not first.last_generation_individuals_dataframe.equals(second.last_generation_individuals_dataframe)
    assert_same_results(first, run(random_state=np.random.default_rng(0)))


def test_interleaved_optimizers_are_independent():
    optimizer_a = GeneticOptimizer(PARAMS, num_population=20, verbose=0, random_state=1)
    first = optimizer_a.optimize(objective, 'minimize', num_generations=5)
    run(random_state=2)
    assert_same_results(first, optimizer_a.optimize(objective, 'minimize', num_generations=5))


@pytest.mark.parametrize('random_state', ['a', -1, 1.5, [1.5]])
def test_invalid_random_state_raises(random_state):
    with pytest.raises(ValueError, match='random_state'):
        GeneticOptimizer(PARAMS, random_state=random_state)
