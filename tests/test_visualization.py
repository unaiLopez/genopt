import os
import subprocess
import sys
import tempfile
import unittest

import pytest

pytest.importorskip('plotly')

import numpy as np
import plotly.graph_objects as go

from genopt import GeneticOptimizer, Parameters
from genopt.results import Results
from genopt.visualization import Visualizer
from genopt.visualization.evolution_tree import _most_relevant
from genopt.visualization.tree import layered_layout

PARAMS = {'x': Parameters.suggest_float(0, 1), 'n': Parameters.suggest_int(1, 9),
          'c': Parameters.suggest_categorical(['a', 'b'])}


def run(objective, direction, generations=8, params=None, **kwargs):
    # A seed whose best solutions have ancestors, so the evolution trees have edges and frames.
    optimizer = GeneticOptimizer(params or PARAMS, num_population=12, verbose=0, random_state=2)
    return optimizer.optimize(objective, direction, num_generations=generations, **kwargs)


def single(genes):
    return genes['x'] ** 2 + genes['n']


def multi(count):
    return lambda genes: tuple(genes['x'] * (k + 1) + genes['n'] / (k + 1) for k in range(count))


def crossings(layout, generations, parents):
    """Number of pairs of edges that cross each other (a measure of the quality of a layout; quadratic)."""
    edges = []
    for node in generations:
        for parent in parents.get(node, ()):
            if parent in generations:
                edges.append(((generations[parent], layout[parent]), (generations[node], layout[node])))
    count = 0
    for i, ((xa0, ya0), (xa1, ya1)) in enumerate(edges):
        for (xb0, yb0), (xb1, yb1) in edges[i + 1:]:
            if xa0 == xb0 and xa1 == xb1 and (ya0 - yb0) * (ya1 - yb1) < 0:
                count += 1
    return count


def has_traces(figure):
    return isinstance(figure, go.Figure) and len(figure.data) > 0


class TestVisualizer(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.single = Visualizer(run(single, 'minimize'))
        directions = ['minimize', 'maximize', 'minimize', 'minimize']
        cls.multi = {count: Visualizer(run(multi(count), directions[:count])) for count in (2, 3, 4)}

    def test_single_objective_figures(self):
        for figure in (self.single.convergence(), self.single.convergence(x='evaluations'),
                       self.single.parameter_evolution(),
                       self.single.evolution_tree(), self.single.evolution_tree(animate=False)):
            self.assertTrue(has_traces(figure))

    def test_convergence_uses_the_requested_axis(self):
        history = self.single.results.history_dataframe
        best_trace = [t for t in self.single.convergence(x='evaluations').data if t.name == 'Best so far'][0]
        np.testing.assert_array_equal(best_trace.x, history['num_evaluations'])
        with self.assertRaises(ValueError):
            self.single.convergence(x='time')

    def test_convergence_has_one_panel_per_objective(self):
        figure = self.multi[3].convergence()
        self.assertEqual(len({trace.yaxis for trace in figure.data}), 3)

    def test_convergence_is_logarithmic_only_for_wide_positive_ranges(self):
        params = {'x': Parameters.suggest_float(0, 1)}
        wide = Visualizer(run(lambda genes: 10 ** (10 * genes['x']), 'minimize', generations=15, params=params))
        self.assertEqual(wide.convergence().layout.yaxis.type, 'log')
        self.assertNotEqual(self.single.convergence().layout.yaxis.type, 'log')

    def test_pareto_front_for_every_number_of_objectives(self):
        kinds = {2: go.Scatter, 3: go.Scatter3d, 4: go.Parcoords}
        for count, visualizer in self.multi.items():
            figure = visualizer.pareto_front()
            self.assertIsInstance(figure.data[-1] if count < 4 else figure.data[0], kinds[count])
            self.assertTrue(has_traces(figure))

    def test_pareto_front_labels_the_axes_with_the_direction(self):
        figure = self.multi[2].pareto_front()
        self.assertEqual(figure.layout.xaxis.title.text, 'best_score_0 (minimize)')
        self.assertEqual(figure.layout.yaxis.title.text, 'best_score_1 (maximize)')

    def test_pareto_front_needs_a_multiple_objective_run(self):
        with self.assertRaises(ValueError):
            self.single.pareto_front()

    def test_parameter_evolution_has_one_panel_per_param_and_a_categorical_axis(self):
        figure = self.single.parameter_evolution()
        self.assertEqual(len([a for a in figure.layout.annotations if a.text in PARAMS]), 3)
        self.assertEqual(figure.layout.yaxis3.type, 'category')

    def test_parameter_evolution_marks_log_params(self):
        params = {'x': Parameters.suggest_float(1e-3, 1, log=True)}
        visualizer = Visualizer(run(lambda g: g['x'], 'minimize', params=params))
        self.assertEqual(visualizer.parameter_evolution().layout.yaxis.type, 'log')

    def test_results_record_the_log_params(self):
        self.assertEqual(self.single.results.log_params, [])
        params = {'x': Parameters.suggest_float(1e-3, 1, log=True), 'y': Parameters.suggest_float(0, 1)}
        self.assertEqual(run(lambda g: g['x'], 'minimize', params=params).log_params, ['x'])

    def test_convergence_axis_title_uses_a_readable_default_score_name(self):
        self.assertEqual(self.single.convergence().layout.yaxis.title.text, 'Score (minimize)')

    def test_parameter_evolution_shows_at_most_twelve_params(self):
        params = {f'p{i}': Parameters.suggest_float(0, 1) for i in range(20)}
        figure = Visualizer(run(lambda g: sum(g.values()), 'minimize', params=params)).parameter_evolution()
        self.assertEqual(len(figure.layout.annotations), 12)

    def test_evolution_tree_animation_has_frames_play_button_and_slider(self):
        figure = self.single.evolution_tree()
        self.assertGreater(len(figure.frames), 1)
        self.assertEqual(figure.layout.sliders[0].currentvalue.prefix, 'Generation: ')
        self.assertIn('Play', figure.layout.updatemenus[0].buttons[0].label)
        self.assertEqual(len(self.single.evolution_tree(animate=False).frames), 0)

    def test_evolution_tree_marks_the_chosen_solution_and_its_hover_has_genes(self):
        figure = self.single.evolution_tree()
        lineage = figure.data[-6]  # Last real trace before the legend entries.
        self.assertEqual(lineage.marker.color, '#F59E0B')
        self.assertIn('x = ', lineage.text[-1])

    def test_hover_truncates_long_genomes(self):
        params = {f'p{i}': Parameters.suggest_float(0, 1) for i in range(20)}
        figure = Visualizer(run(lambda g: sum(g.values()), 'minimize', generations=3, params=params)).evolution_tree()
        text = [t for trace in figure.data if trace.text is not None for t in trace.text][0]
        self.assertEqual(text.count(' = '), 8 + 1)  # Eight genes and the score.
        self.assertIn('…', text)

    def test_evolution_tree_of_multiple_objectives(self):
        self.assertTrue(has_traces(self.multi[2].evolution_tree()))

    def test_one_generation_run(self):
        visualizer = Visualizer(run(single, 'minimize', generations=1))
        for figure in (visualizer.convergence(), visualizer.parameter_evolution(), visualizer.evolution_tree()):
            self.assertTrue(has_traces(figure))
        visualizer = Visualizer(run(multi(2), ['minimize', 'minimize'], generations=1, weights=[0.5, 0.5]))
        self.assertTrue(has_traces(visualizer.pareto_front()))

    def test_run_without_genealogy(self):
        results = run(single, 'minimize')
        results.genealogy = None
        figure = Visualizer(results).evolution_tree()
        self.assertEqual(len(figure.data), 0)
        self.assertEqual(figure.layout.annotations[0].text, 'No genealogy to show')

    def test_titles(self):
        self.assertIn('My title', self.single.convergence(title='My title').layout.title.text)
        self.assertIn('Convergence', self.single.convergence().layout.title.text)

    def test_empty_results_are_rejected(self):
        with self.assertRaises(ValueError):
            Visualizer(Results())

    def test_report_is_one_html_with_every_figure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'report.html')
            self.assertEqual(self.multi[2].report(path), path)
            page = open(path, encoding='utf-8').read()
            for text in ('genopt optimization report', 'Convergence', 'Pareto front', 'Parameter evolution',
                         'Evolution tree', 'Evaluations'):
                self.assertIn(text, page)
            self.assertNotIn('<script src="https://cdn.plot.ly', page)  # plotly.js is inline.
            self.assertEqual(page.count('<section class="card">'), 4)
            self.single.report(path, plotlyjs='cdn')
            self.assertIn('<script src="https://cdn.plot.ly', open(path, encoding='utf-8').read())
            with self.assertRaises(ValueError):
                self.single.report(path, plotlyjs='file')

    def test_report_title(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'report.html')
            self.single.report(path, title='My <run>')
            page = open(path, encoding='utf-8').read()
            self.assertIn('<title>My &lt;run&gt;</title>', page)
            self.assertIn('<h1>My &lt;run&gt;</h1>', page)

    def test_tree_animation_is_small_and_every_frame_is_complete(self):
        figure = Visualizer(run(single, 'minimize', generations=60)).evolution_tree()
        self.assertLessEqual(len(figure.frames), 30)
        self.assertEqual(figure.frames[-1].name, str(max(int(f.name) for f in figure.frames)))
        for frame in figure.frames:
            self.assertEqual(list(frame.traces), list(range(len(frame.data))))


class TestTreeLayout(unittest.TestCase):

    def test_crossing_edges_are_untangled(self):
        generations = {0: 0, 1: 0, 2: 1, 3: 1}
        parents = {2: (1,), 3: (0,)}  # By id the children would cross their parents.
        layout = layered_layout(generations, parents)
        self.assertEqual(crossings(layout, generations, parents), 0)

    def test_every_node_has_a_distinct_position_in_its_generation(self):
        rng = np.random.default_rng(0)
        generations = {i: i // 10 for i in range(100)}
        parents = {}
        for i in range(10, 100):
            generation_start = i // 10 * 10
            parents[i] = tuple(rng.integers(generation_start - 10, generation_start, 2).tolist())
        layout = layered_layout(generations, parents)
        for generation in range(10):
            ys = [layout[i] for i in generations if generations[i] == generation]
            self.assertEqual(len(set(ys)), len(ys))
        random_order = {i: float(rng.random()) for i in generations}
        self.assertLessEqual(crossings(layout, generations, parents), crossings(random_order, generations, parents))

    def test_unknown_parents_are_ignored(self):
        self.assertEqual(layered_layout({5: 3}, {5: (1, 2)}), {5: 0.0})

    def test_nodes_are_capped_around_the_main_lineage(self):
        results = run(single, 'minimize', generations=3)
        nodes = results.genealogy.ancestors(results.best_id)
        self.assertEqual(len(_most_relevant(nodes, [results.best_id], cap=len(nodes) + 5)), len(nodes))
        capped = _most_relevant(nodes, [results.best_id], cap=3)
        self.assertEqual(len(capped), 3)
        self.assertIn(results.best_id, [n.id for n in capped])


class TestImport(unittest.TestCase):

    def run_python(self, code):
        return subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)

    def test_importing_genopt_does_not_import_plotly(self):
        result = self.run_python('import sys, genopt; print("plotly" in sys.modules)')
        self.assertEqual(result.stdout.strip(), 'False')

    def test_clear_error_without_plotly(self):
        result = self.run_python('import sys; sys.modules["plotly"] = None; import genopt.visualization')
        self.assertIn('pip install genopt[plot]', result.stderr)
