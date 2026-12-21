import itertools
import os
import subprocess
import sys
import time
import unittest

import numpy as np
import pandas as pd

from genopt import GeneticOptimizer
from genopt.evaluation import EvaluationCache
from genopt.parameters import Parameters
from genopt.pareto import non_dominated_sort

from tests.individuals import genes, make_individual


FLEXIBLE_PARAMS = {
    'x': Parameters.suggest_float(-10, 10),
    'y': Parameters.suggest_int(-10, 10),
    'z': Parameters.suggest_categorical(['a', 'b', 'c']),
    'k': Parameters.suggest_float(-10, 10),
}
FIXED_PARAMS = {
    'x': list(range(-10, 11)),
    'y': np.arange(-10, 11),
    'z': ['a', 'b', 'c'],
    'k': [0, 1],
}


def single_objective(individual):
    return individual['x'] ** 2 + individual['y'] ** 2 + (0 if individual['z'] == 'a' else 1) + individual['k'] ** 2


def multiple_objective(individual):
    return individual['x'] ** 2 + individual['y'] ** 2, individual['k']


def schaffer(individual):
    # Pareto optimal solutions are exactly x in [0, 2].
    return individual['x'] ** 2, (individual['x'] - 2) ** 2


def concave_front(individual):
    # ZDT2 like problem with a concave Pareto front f2 = 1 - f1^2 (reached when g = 1). A weighted sum population
    # ordering can only find the two extremes of a concave front.
    f1 = individual['x']
    g = 1 + 9 * individual['y']
    return f1, g * (1 - (f1 / g) ** 2)


def zdt1(individual):
    xs = [individual[f'x{i}'] for i in range(5)]
    g = 1 + 9 * sum(xs[1:]) / 4
    return xs[0], g * (1 - np.sqrt(xs[0] / g))


def hypervolume_2d(points, reference):
    # Area dominated by the points (minimization) and bounded by the reference point.
    area, best_f2 = 0.0, reference[1]
    for f1, f2 in sorted(point for point in points if point[0] < reference[0] and point[1] < reference[1]):
        if f2 < best_f2:
            area += (reference[0] - f1) * (best_f2 - f2)
            best_f2 = f2
    return area


def two_params_objective(individual):
    return individual['x'] ** 2 + individual['y'] ** 2


def run(params=FLEXIBLE_PARAMS, objective=single_objective, optimizer_kwargs=None, **optimize_kwargs):
    optimizer_kwargs = dict({'num_population': 20, 'verbose': 0, 'random_state': 0}, **(optimizer_kwargs or {}))
    optimizer = GeneticOptimizer(params, **optimizer_kwargs)
    optimize_kwargs.setdefault('direction', 'minimize')
    optimize_kwargs.setdefault('num_generations', 5)
    return optimizer, optimizer.optimize(objective=objective, **optimize_kwargs)


class TestGeneticOptimizer(unittest.TestCase):

    def test_every_operator_combination_runs_in_both_search_spaces(self):
        combinations = itertools.product(
            ['roulette', 'tournament', 'ranking'],
            ['one-point', 'two-point', 'three-point', 'uniform'],
            ['single-gene', 'multiple-genes'],
            [FLEXIBLE_PARAMS, FIXED_PARAMS],
        )
        for selection_type, crossover_type, mutation_type, params in combinations:
            with self.subTest(selection=selection_type, crossover=crossover_type, mutation=mutation_type):
                _, results = run(params, optimizer_kwargs={
                    'selection_type': selection_type, 'crossover_type': crossover_type,
                    'mutation_type': mutation_type, 'prob_mutation': 0.5,
                })
                self.assertEqual(len(results.best_per_generation_dataframe), 5)
                self.assertEqual(len(results.last_generation_individuals_dataframe), 20)
                self.assertEqual(results.best_score, results.best_per_generation_dataframe['best_score'].iloc[0])
                self.assertEqual(single_objective(results.best_individual), results.best_score)
                self._assert_genes_in_search_space(results.last_generation_individuals_dataframe, params)

    def _assert_genes_in_search_space(self, df, params):
        for name, values in params.items():
            for gene in df[name]:
                if isinstance(values, dict):
                    if values['type'] == 'categorical':
                        self.assertIn(gene, values['choices'])
                    else:
                        self.assertTrue(values['low'] <= gene <= values['high'])
                else:
                    self.assertIn(gene, list(values))

    def test_best_score_never_gets_worse_thanks_to_elitism(self):
        _, results = run(num_generations=15)
        scores = results.best_per_generation_dataframe.sort_values('generation')['best_score'].tolist()
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_maximize(self):
        _, results = run(direction='maximize', num_generations=10)
        scores = results.best_per_generation_dataframe.sort_values('generation')['best_score'].tolist()
        self.assertEqual(scores, sorted(scores))
        self.assertEqual(results.best_score, max(scores))

    def test_num_generations(self):
        for num_generations in [1, 2, 7]:
            _, results = run(num_generations=num_generations)
            self.assertEqual(sorted(results.best_per_generation_dataframe['generation']), list(range(num_generations)))
            self.assertTrue((results.last_generation_individuals_dataframe['generation'] == num_generations - 1).all())

    def test_population_size_is_kept(self):
        for elite_rate, selection_rate in [(0.0, 1.0), (0.05, 1.0), (1.0, 1.0), (0.3, 0.0), (0.15, 0.7)]:
            optimizer = GeneticOptimizer(FLEXIBLE_PARAMS, num_population=10, elite_rate=elite_rate, selection_rate=selection_rate, verbose=0)
            results = optimizer.optimize(single_objective, 'minimize', num_generations=3)
            self.assertEqual(len(results.last_generation_individuals_dataframe), 10)

    def test_random_state_makes_results_reproducible(self):
        _, results_1 = run(num_generations=5)
        _, results_2 = run(num_generations=5)
        pd.testing.assert_frame_equal(results_1.best_per_generation_dataframe, results_2.best_per_generation_dataframe)

    def test_optimize_twice_starts_from_scratch(self):
        optimizer = GeneticOptimizer(FLEXIBLE_PARAMS, num_population=10, verbose=0)
        first_results = optimizer.optimize(single_objective, 'minimize', num_generations=3)
        second_results = optimizer.optimize(single_objective, 'minimize', num_generations=4)
        self.assertEqual(len(first_results.best_per_generation_dataframe), 3)
        self.assertEqual(len(second_results.best_per_generation_dataframe), 4)
        self.assertEqual(len(second_results.last_generation_individuals_dataframe), 10)

    def test_several_environments_do_not_share_operators(self):
        run(FIXED_PARAMS, optimizer_kwargs={'mutation_type': 'single-gene', 'prob_mutation': 1.0})
        int_params = {'a': Parameters.suggest_int(0, 3), 'b': Parameters.suggest_int(0, 3)}
        _, results = run(int_params, objective=lambda individual: individual['a'] + individual['b'],
                         optimizer_kwargs={'mutation_type': 'multiple-genes', 'prob_mutation': 1.0, 'selection_type': 'tournament'})
        for name in ['a', 'b']:
            for gene in results.last_generation_individuals_dataframe[name]:
                self.assertIn(gene, [0, 1, 2, 3])
                self.assertEqual(int(gene), gene)

    def test_score_names_single_objective(self):
        _, results = run(score_names='loss')
        self.assertIn('loss', results.best_per_generation_dataframe.columns)
        self.assertIn('loss', results.last_generation_individuals_dataframe.columns)
        self.assertNotIn('best_score', results.last_generation_individuals_dataframe.columns)

    def test_multiple_objectives(self):
        _, results = run(objective=multiple_objective, direction=['minimize', 'maximize'], weights=[0.5, 0.5], score_names=['a', 'b'])
        for df in [results.best_per_generation_dataframe, results.last_generation_individuals_dataframe]:
            self.assertIn('a', df.columns)
            self.assertIn('b', df.columns)
            self.assertNotIn('best_score', df.columns)
        self.assertIsInstance(results.best_score, tuple)
        self.assertEqual(len(results.best_score), 2)

    def test_multiple_objectives_returned_as_list_or_numpy_array(self):
        for container in [list, np.array]:
            _, results = run(objective=lambda individual: container(multiple_objective(individual)), direction=['minimize', 'maximize'], score_names=['a', 'b'])
            self.assertEqual(len(results.best_score), 2)
            self.assertIn('a', results.last_generation_individuals_dataframe.columns)

    def test_multiple_objectives_best_score_matches_tables(self):
        _, results = run(objective=multiple_objective, direction=['minimize', 'maximize'], weights=[0.7, 0.3], score_names=['a', 'b'], num_generations=15)
        best_row = results.best_per_generation_dataframe.iloc[0]
        front_row = results.pareto_front_dataframe.iloc[0]
        self.assertEqual((best_row['a'], best_row['b']), tuple(results.best_score))
        self.assertEqual((front_row['a'], front_row['b']), tuple(results.best_score))
        self.assertEqual({name: front_row[name] for name in results.best_individual}, results.best_individual)

    def test_multiple_objectives_pareto_front_contains_only_non_dominated_solutions(self):
        evaluated = list()

        def objective(individual):
            fitness = multiple_objective(individual)
            evaluated.append(fitness)
            return fitness

        _, results = run(objective=objective, direction=['minimize', 'maximize'], num_generations=20)
        scores = np.array([[f0, -f1] for f0, f1 in evaluated])
        dominated = ((scores[:, None] <= scores[None]).all(-1) & (scores[:, None] < scores[None]).any(-1)).any(0)
        non_dominated = {tuple(fitness) for fitness, is_dominated in zip(evaluated, dominated) if not is_dominated}
        front = set(zip(results.pareto_front_dataframe['best_score_0'], results.pareto_front_dataframe['best_score_1']))
        self.assertTrue(front.issubset(non_dominated))
        self.assertLessEqual(len(front), 20)

    def test_multiple_objectives_population_is_ordered_by_pareto_front(self):
        _, results = run(objective=multiple_objective, direction=['minimize', 'maximize'], num_generations=3)
        df = results.last_generation_individuals_dataframe
        scores = np.column_stack([df['best_score_0'], -df['best_score_1']])
        ranks = np.empty(len(df))
        for rank, front in enumerate(non_dominated_sort(scores)):
            ranks[front] = rank
        self.assertTrue((np.diff(ranks) >= 0).all(), ranks)

    def test_multiple_objectives_converge_on_zdt1(self):
        # Hypervolume of the front found for ZDT1 (best possible ~0.87). Pareto ordering with (mu + lambda)
        # survival reaches ~0.75, a weighted sum ordering or keeping only the elite reach ~0.65.
        params = {f'x{i}': Parameters.suggest_float(0, 1) for i in range(5)}
        hypervolumes = list()
        for seed in range(3):
            optimizer = GeneticOptimizer(params, num_population=50, prob_mutation=0.3, verbose=0, random_state=seed)
            front = optimizer.optimize(zdt1, ['minimize', 'minimize'], num_generations=60).pareto_front_dataframe
            hypervolumes.append(hypervolume_2d(zip(front['best_score_0'], front['best_score_1']), (1.1, 1.1)))
        self.assertGreater(np.mean(hypervolumes), 0.72, hypervolumes)

    def test_multiple_objectives_best_compromise_is_not_lost(self):
        # Regression: with population relative normalization, a better compromise found in generation 0 could be
        # dropped because outliers of later populations changed the normalization.
        _, results = run(objective=multiple_objective, direction=['minimize', 'maximize'], weights=[0.7, 0.3], num_generations=20)
        df = results.best_per_generation_dataframe.sort_values('generation')
        reference = results.pareto_front_dataframe
        ideal = np.array([reference['best_score_0'].min(), -reference['best_score_1'].max()])
        nadir = np.array([reference['best_score_0'].max(), -reference['best_score_1'].min()])
        scores = np.column_stack([df['best_score_0'], -df['best_score_1']])
        weighted = (((nadir - scores) / np.where(nadir - ideal > 0, nadir - ideal, 1)) * [0.7, 0.3]).sum(axis=1)
        # No earlier best compromise is better than the final one (the last generation).
        self.assertTrue(weighted[-1] >= weighted.max() - 1e-12, weighted)

    def test_multiple_objectives_schaffer_front(self):
        params = {'x': Parameters.suggest_float(-10, 10), 'y': Parameters.suggest_float(-10, 10)}
        _, results = run(params, objective=schaffer, direction=['minimize', 'minimize'], num_generations=40,
                         optimizer_kwargs={'num_population': 40, 'prob_mutation': 0.5})
        x = results.pareto_front_dataframe['x']
        # The front found is an approximation, so points slightly outside [0, 2] can still be non dominated.
        self.assertTrue(((x >= -0.05) & (x <= 2.05)).all(), x.tolist())
        self.assertLess(x.min(), 0.2)
        self.assertGreater(x.max(), 1.8)
        self.assertTrue(((x > 0.5) & (x < 1.5)).any())

    def test_multiple_objectives_concave_front_is_covered(self):
        params = {'x': Parameters.suggest_float(0, 1), 'y': Parameters.suggest_float(0, 1)}
        _, results = run(params, objective=concave_front, direction=['minimize', 'minimize'], num_generations=40,
                         optimizer_kwargs={'num_population': 40, 'prob_mutation': 0.5})
        f1 = results.pareto_front_dataframe['best_score_0']
        self.assertTrue(((f1 > 0.3) & (f1 < 0.7)).any(), f1.tolist())
        self.assertLess(f1.min(), 0.1)
        self.assertGreater(f1.max(), 0.9)

    def test_negative_weights_fail(self):
        with self.assertRaises(Exception):
            run(objective=multiple_objective, direction=['minimize', 'maximize'], weights=[1.5, -0.5])

    def test_single_objective_has_empty_pareto_front(self):
        _, results = run()
        self.assertTrue(results.pareto_front_dataframe.empty)

    def test_multiple_objectives_with_default_weights_and_names(self):
        _, results = run(objective=multiple_objective, direction=['minimize', 'maximize'])
        self.assertIn('best_score_0', results.best_per_generation_dataframe.columns)
        self.assertIn('best_score_0', results.last_generation_individuals_dataframe.columns)

    def test_multiple_objectives_with_weights_that_have_float_rounding(self):
        three_objectives = lambda individual: (individual['x'] ** 2, individual['y'], individual['k'])
        _, results = run(objective=three_objectives, direction=['minimize', 'maximize', 'minimize'], weights=[0.7, 0.2, 0.1])
        self.assertEqual(len(results.best_score), 3)

    def test_multiple_objectives_with_a_constant_objective(self):
        _, results = run(objective=lambda individual: (individual['x'] ** 2, 1.0), direction=['minimize', 'maximize'], weights=[0.5, 0.5], num_generations=10)
        scores = results.best_per_generation_dataframe.sort_values('generation')['best_score_0'].tolist()
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_multiple_objectives_sort_population(self):
        individuals = []
        for fitness in [(5, 1), (1, 10), (3, 5)]:
            individual = make_individual(FLEXIBLE_PARAMS, [0.0, 0, 'a', 0.0], fitness)
            individuals.append(individual)
        ordered = GeneticOptimizer._sort(individuals, ['minimize', 'maximize'])
        self.assertEqual([individual.fitness for individual in ordered], [(1, 10), (3, 5), (5, 1)])

    def test_multiple_objectives_wrong_inputs_fail(self):
        for kwargs in [
            {'direction': ['minimize', 'maximize'], 'weights': [0.5, 0.6]},
            {'direction': ['minimize', 'maximize'], 'weights': [1.0]},
            {'direction': ['minimize', 'maximize'], 'score_names': ['a']},
            {'direction': ['minimize', 'maximize'], 'score_names': 'a'},
            {'direction': ['minimize', 'maximize'], 'stop_score': 1},
            {'direction': ['minimize', 'maximize', 'minimize']},
        ]:
            with self.assertRaises(Exception):
                run(objective=multiple_objective, **kwargs)

    def test_single_objective_wrong_inputs_fail(self):
        for kwargs in [{'direction': 'unknown'}, {'direction': 3}, {'score_names': ['a']}, {'stop_score': [1]}]:
            with self.assertRaises(Exception):
                run(**kwargs)

    def test_stop_score(self):
        _, results = run(num_generations=None, stop_score=5)
        self.assertLessEqual(results.best_score, 5)
        _, results = run(direction='maximize', num_generations=None, stop_score=150)
        self.assertGreaterEqual(results.best_score, 150)

    def test_stop_score_reached_by_initial_population_stops_immediately(self):
        _, results = run(num_generations=50, stop_score=np.inf)
        self.assertEqual(len(results.best_per_generation_dataframe), 1)

    def test_stop_score_multiple_objectives(self):
        _, results = run(objective=multiple_objective, direction=['minimize', 'maximize'], num_generations=None, stop_score=[10, 5])
        self.assertLessEqual(results.best_score[0], 10)
        self.assertGreaterEqual(results.best_score[1], 5)

    def test_timeout(self):
        start = time.time()
        _, results = run(num_generations=None, timeout=0.5)
        self.assertLess(time.time() - start, 5)
        self.assertGreaterEqual(len(results.best_per_generation_dataframe), 1)

    def test_max_evaluations_stops_the_run(self):
        _, results = run(num_generations=None, max_evaluations=55)
        self.assertTrue(55 <= results.num_evaluations < 65)

    def test_num_evaluations_counts_objective_calls(self):
        calls = list()

        def counting_objective(individual):
            calls.append(individual)
            return single_objective(individual)

        _, results = run(objective=counting_objective, num_generations=4)
        self.assertEqual(results.num_evaluations, len(calls))

    def test_max_evaluations_alone_is_a_valid_stop_criterion(self):
        _, results = run(num_generations=None, max_evaluations=1)
        self.assertEqual(len(results.best_per_generation_dataframe), 1)
        self.assertEqual(results.num_evaluations, 20)

    def test_invalid_max_evaluations_fails(self):
        for max_evaluations in [0, -5, 2.5, True]:
            with self.assertRaises(ValueError, msg=str(max_evaluations)):
                run(max_evaluations=max_evaluations)

    def test_without_stop_criteria_fails(self):
        with self.assertRaises(Exception):
            run(num_generations=None)

    def test_invalid_num_generations_fails(self):
        for num_generations in [0, -1, 2.5]:
            with self.assertRaises(Exception):
                run(num_generations=num_generations)

    def test_parallel_fitness_calculation(self):
        _, results_parallel = run(num_generations=3, n_jobs=2)
        _, results_sequential = run(num_generations=3, n_jobs=1)
        pd.testing.assert_frame_equal(results_parallel.best_per_generation_dataframe, results_sequential.best_per_generation_dataframe)

    def test_random_individuals_avoid_genomes_seen_before(self):
        optimizer = GeneticOptimizer({'x': list(range(100)), 'y': list(range(100))}, verbose=0, random_state=0)
        genomes = [tuple(genes(individual)) for individual in optimizer._random_individuals(100, np.random.default_rng(0), EvaluationCache(1000))]
        # With 10000 possible genomes and 5 attempts per individual, duplicates are practically impossible.
        self.assertEqual(len(set(genomes)), 100)

    def test_random_individuals_accept_duplicates_when_search_space_is_exhausted(self):
        optimizer = GeneticOptimizer({'x': [0, 1], 'y': [0, 1]}, verbose=0, random_state=0)
        genomes = [tuple(genes(individual)) for individual in optimizer._random_individuals(10, np.random.default_rng(0), EvaluationCache(1000))]
        self.assertEqual(len(genomes), 10)
        self.assertEqual(set(genomes), {(0, 0), (0, 1), (1, 0), (1, 1)})

    def test_two_params_with_default_crossover(self):
        params = {'x': Parameters.suggest_float(-10, 10), 'y': Parameters.suggest_float(-10, 10)}
        _, results = run(params, objective=two_params_objective)
        self.assertEqual(len(results.best_per_generation_dataframe), 5)

    def test_single_param_with_uniform_crossover_and_multiple_genes_mutation(self):
        _, results = run({'x': Parameters.suggest_float(-10, 10)}, objective=lambda individual: individual['x'] ** 2,
                         optimizer_kwargs={'crossover_type': 'uniform', 'mutation_type': 'multiple-genes', 'prob_mutation': 1.0})
        self.assertEqual(len(results.best_per_generation_dataframe), 5)

    def test_fixed_params_with_mixed_types_keep_their_types(self):
        params = {'max_depth': [None, 3, 5], 'max_features': ['auto', 'sqrt', 0.5], 'n': [10, 20]}
        seen = list()

        def objective(individual):
            seen.append(individual)
            return 0 if individual['max_depth'] is None else individual['max_depth']

        run(params, objective=objective, optimizer_kwargs={'crossover_type': 'uniform', 'prob_mutation': 1.0})
        for individual in seen:
            self.assertIn(individual['max_depth'], [None, 3, 5])
            self.assertIn(individual['max_features'], ['auto', 'sqrt', 0.5])

    def test_invalid_environment_arguments_fail(self):
        for kwargs in [
            {'num_population': 0}, {'num_population': 2.5}, {'selection_rate': 1.5}, {'selection_rate': -0.1},
            {'elite_rate': 2}, {'prob_mutation': -1}, {'selection_type': 'unknown'}, {'crossover_type': 'unknown'},
            {'mutation_type': 'unknown'}, {'selection_type': 'tournament', 'tournament_size': 1},
        ]:
            with self.assertRaises(ValueError, msg=str(kwargs)):
                GeneticOptimizer(FLEXIBLE_PARAMS, **kwargs)

    def test_crossover_needs_enough_params(self):
        for crossover_type, params in [('one-point', {'x': [1, 2]}), ('two-point', {'x': [1, 2], 'y': [1, 2]}),
                                       ('three-point', {'x': [1, 2], 'y': [1, 2], 'z': [1, 2]})]:
            with self.assertRaises(ValueError):
                GeneticOptimizer(params, crossover_type=crossover_type)

    def test_importing_genopt_does_not_configure_the_root_logger(self):
        code = (
            'import logging, genopt.optimizer, genopt.utils; '
            'root = logging.getLogger(); '
            'assert root.handlers == [], root.handlers; '
            'assert root.level == logging.WARNING, root.level'
        )
        subprocess.run([sys.executable, '-c', code], check=True, cwd=os.path.join(os.path.dirname(__file__), '..'))

    def test_verbose_logs_progress(self):
        with self.assertLogs('genopt', level='INFO') as logs:
            run(optimizer_kwargs={'verbose': 1}, num_generations=2)
        self.assertTrue(any('GENERATION 1' in line for line in logs.output))

if __name__ == '__main__':
    unittest.main()


class TestObjectiveValues(unittest.TestCase):
    PARAMS = {'x': Parameters.suggest_float(-10, 10)}

    def test_nan_is_the_worst_score_in_single_objective_runs(self):
        for direction in ('minimize', 'maximize'):
            # Half of the space returns NaN: it must never be reported as the best score.
            results = GeneticOptimizer(self.PARAMS, num_population=20, random_state=0, verbose=0).optimize(
                lambda individual: float('nan') if individual['x'] > 0 else individual['x'], direction, num_generations=5)
            self.assertFalse(np.isnan(results.best_score))
            self.assertLessEqual(results.best_individual['x'], 0)

    def test_single_objective_must_return_a_number(self):
        optimizer = GeneticOptimizer(self.PARAMS, num_population=4, verbose=0)
        with self.assertRaisesRegex(ValueError, 'must return a number'):
            optimizer.optimize(lambda individual: (individual['x'], 1), 'minimize', num_generations=2)

    def test_n_jobs_is_validated(self):
        optimizer = GeneticOptimizer(self.PARAMS, num_population=4, verbose=0)
        for n_jobs in (0, -2, 1.5):
            with self.assertRaisesRegex(ValueError, 'n_jobs'):
                optimizer.optimize(lambda individual: individual['x'], 'minimize', num_generations=2, n_jobs=n_jobs)
