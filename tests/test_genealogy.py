import unittest
from unittest import mock

import numpy as np

from genopt import GeneticOptimizer, memory
from genopt.evaluation import EvaluationCache
from genopt.genealogy import Genealogy
from genopt.parameters import Parameters
from genopt.search_space import SearchSpace

from tests.individuals import make_individual

PARAMS = {'x': Parameters.suggest_float(-5, 5), 'y': Parameters.suggest_float(-5, 5)}
SPACE = SearchSpace(PARAMS)


def registered(genealogy, generation, genes=(0.0, 0.0), parents=(), origin='random', fitness=1.0):
    individual = make_individual(SPACE, list(genes), fitness, parents=parents, origin=origin, generation=generation)
    genealogy.add(individual)
    return individual


class TestIndividualOrigin(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        genealogy = Genealogy()
        self.population = [registered(genealogy, 0, (float(i), -float(i))) for i in range(4)]

    def test_random_individuals_have_no_parents_and_origin_random(self):
        for individual in GeneticOptimizer(PARAMS)._random_individuals(5, self.rng, EvaluationCache(0)):
            self.assertEqual((individual.parents, individual.origin, individual.generation), ((), 'random', 0))

    def test_crossover_children_record_their_parents(self):
        ids = {individual.id for individual in self.population}
        for crossover_type in ('sbx', 'uniform', 'one-point'):
            optimizer = GeneticOptimizer(PARAMS, crossover_type=crossover_type, prob_mutation=0.0)
            children = optimizer._children(self.population, 3, self.rng)
            self.assertEqual(len(children), 6)
            for child in children:
                self.assertEqual(child.origin, 'crossover')
                self.assertEqual(len(child.parents), 2)
                self.assertTrue(set(child.parents) <= ids)
            self.assertEqual([child.parents for child in children[0::2]], [child.parents for child in children[1::2]])

    def test_mutation_marks_only_children_that_changed(self):
        children = GeneticOptimizer(PARAMS, prob_mutation=1.0)._children(self.population, 20, self.rng)
        self.assertGreater(sum(child.origin == 'mutation' for child in children), 30)
        fixed = {'k': [7]}  # Only one possible value: the gene cannot change.
        population = [make_individual(fixed, [7]) for _ in range(4)]
        children = GeneticOptimizer(fixed, crossover_type='uniform', prob_mutation=1.0)._children(population, 5, self.rng)
        self.assertEqual({child.origin for child in children}, {'crossover'})


class TestGenealogy(unittest.TestCase):
    def test_add_assigns_distinct_ids_and_ancestors_returns_the_lineage_oldest_first(self):
        genealogy = Genealogy()
        a, b = registered(genealogy, 0), registered(genealogy, 0)
        child = registered(genealogy, 1, parents=(a.id, b.id), origin='crossover')
        grandchild = registered(genealogy, 2, parents=(child.id,), origin='mutation')
        self.assertEqual(len({a.id, b.id, child.id, grandchild.id}), 4)
        nodes = genealogy.ancestors(grandchild.id)
        self.assertEqual([node.id for node in nodes], sorted([a.id, b.id, child.id, grandchild.id]))
        self.assertEqual(nodes[-1].origin, 'mutation')
        self.assertEqual(nodes[-1].genes, {'x': 0.0, 'y': 0.0})
        self.assertEqual(nodes[-1].fitness, 1.0)
        self.assertEqual(genealogy.ancestors(12345), [])

    def test_adding_a_registered_individual_again_keeps_its_id(self):
        genealogy = Genealogy()
        individual = registered(genealogy, 0)
        before = individual.id
        genealogy.add(individual)
        self.assertEqual((individual.id, len(genealogy)), (before, 1))

    def test_prune_drops_what_no_root_descends_from(self):
        genealogy = Genealogy()
        a, b = registered(genealogy, 0), registered(genealogy, 0)
        child = registered(genealogy, 1, parents=(a.id, b.id), origin='crossover')
        orphan = registered(genealogy, 1, parents=(b.id,), origin='mutation')
        genealogy.prune([child.id])
        self.assertEqual(sorted(node.id for node in genealogy.ancestors(child.id)), sorted([a.id, b.id, child.id]))
        self.assertEqual(genealogy.ancestors(orphan.id), [])
        self.assertEqual(len(genealogy), 3)
        later = registered(genealogy, 2, parents=(child.id,), origin='mutation')
        genealogy.prune([later.id])  # The old root is now an ancestor, kept through its descendant.
        self.assertEqual(len(genealogy), 4)
        genealogy.prune([a.id])  # Everything that is not an ancestor of a is gone.
        self.assertEqual(len(genealogy), 1)

    def test_prune_enforces_max_nodes_dropping_the_oldest_generations_but_keeping_roots(self):
        genealogy = Genealogy(max_nodes=10)
        root = registered(genealogy, 0)
        previous = root
        for generation in range(1, 40):
            previous = registered(genealogy, generation, parents=(previous.id,), origin='mutation')
            genealogy.prune([previous.id, root.id])
            self.assertLessEqual(len(genealogy), 10)
        self.assertTrue(genealogy.ancestors(root.id))
        ids = [node.id for node in genealogy.ancestors(previous.id)]
        self.assertEqual(ids[-1], previous.id)
        self.assertGreater(len(ids), 5)


class TestGenealogyInRuns(unittest.TestCase):
    def run_optimizer(self, direction='minimize', **kwargs):
        def objective(genes):
            return genes['x'] ** 2 + genes['y'] ** 2 if direction == 'minimize' else (genes['x'] ** 2, (genes['x'] - 2) ** 2 + genes['y'] ** 2)
        optimizer = GeneticOptimizer(PARAMS, num_population=20, random_state=3, verbose=0)
        return optimizer.optimize(objective, direction, num_generations=kwargs.get('num_generations', 15))

    def test_the_best_individual_has_a_lineage_that_reaches_generation_zero(self):
        results = self.run_optimizer()
        nodes = results.genealogy.ancestors(results.best_id)
        self.assertEqual(nodes[-1].fitness, results.best_score)
        self.assertEqual(nodes[-1].genes, results.best_individual)
        self.assertEqual(min(node.generation for node in nodes), 0)
        by_id = {node.id: node for node in nodes}
        for node in nodes:
            self.assertEqual((node.origin == 'random'), len(node.parents) == 0)
            for parent in node.parents:
                self.assertLess(by_id[parent].generation, node.generation)

    def test_multi_objective_runs_have_a_genealogy_of_the_best_compromise(self):
        results = self.run_optimizer(direction=['minimize', 'minimize'])
        nodes = results.genealogy.ancestors(results.best_id)
        self.assertEqual(tuple(nodes[-1].fitness), tuple(results.best_score))
        self.assertEqual(nodes[-1].genes, results.best_individual)

    def test_elite_survivors_keep_their_id(self):
        optimizer = GeneticOptimizer(PARAMS, num_population=10, elite_rate=0.3, random_state=0, verbose=0)
        generations = []
        original = optimizer._sort

        def spy(population, direction):
            result = original(population, direction)
            generations.append([individual.id for individual in result])
            return result
        with mock.patch.object(GeneticOptimizer, '_sort', staticmethod(spy)):
            optimizer.optimize(lambda genes: genes['x'] ** 2, 'minimize', num_generations=4)
        # The 3 best individuals of a generation survive as elite into the next one (same ids).
        for previous, current in zip(generations, generations[1:]):
            self.assertTrue(set(previous[:3]) <= set(current))

    def test_a_single_generation_run_has_a_genealogy_with_only_roots(self):
        results = self.run_optimizer(num_generations=1)
        nodes = results.genealogy.ancestors(results.best_id)
        self.assertEqual([(node.generation, node.origin, node.parents) for node in nodes], [(0, 'random', ())])

    def test_empty_results_have_no_genealogy(self):
        from genopt.results import Results
        self.assertEqual((Results().genealogy, Results().best_id), (None, None))

    def test_genealogy_stays_bounded_in_a_long_run(self):
        optimizer = GeneticOptimizer(PARAMS, num_population=8, random_state=0, verbose=0)
        with mock.patch.object(memory, 'GENEALOGY_SIZE', 200):
            results = optimizer.optimize(lambda genes: genes['x'] ** 2 + genes['y'] ** 2, 'minimize', num_generations=1500)
        self.assertLessEqual(len(results.genealogy), 200)
        self.assertTrue(results.genealogy.ancestors(results.best_id))
        self.assertEqual(results.genealogy.ancestors(results.best_id)[-1].fitness, results.best_score)

    def test_genealogy_size_is_bounded_by_stored_genes(self):
        with mock.patch.object(memory, 'MAX_STORED_GENES', 1000):
            self.assertEqual(memory.genealogy_size(100), 10)
            self.assertEqual(memory.genealogy_size(10_000), 2)


if __name__ == '__main__':
    unittest.main()
