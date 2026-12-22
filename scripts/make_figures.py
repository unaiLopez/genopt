"""
Generates the PNG figures of the documentation in docs/images with plotly and kaleido (needs Chrome or Chromium; set
BROWSER_PATH if kaleido cannot find it).

    python scripts/make_figures.py              # every figure
    python scripts/make_figures.py --benchmark  # only the two of the benchmark, from docs/benchmark/baseline.json
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
from genopt import GeneticOptimizer, Parameters
from genopt.benchmark.figure import figure as benchmark_chart, speed_figure
from genopt.benchmark.report import build_report
from genopt.visualization import Visualizer
from explanation_figures import explanation_figures

IMAGES = os.path.join(ROOT, 'docs', 'images')
WIDTH = 1100


def shifted_sphere(genes):
    """
    A shifted, ill-conditioned sphere on six floats plus a category and an integer: its score spans several orders of
    magnitude.
    """
    xs = np.array([genes[f'x{i}'] for i in range(6)])
    weights = (1 + np.arange(6)) ** 2
    sphere = float(np.sum(weights * (xs - 1.5) ** 2))
    mode_penalty = 0.0 if genes['mode'] == 'fast' else 3.0
    depth_penalty = abs(genes['depth'] - 6) * 0.5
    return sphere + mode_penalty + depth_penalty + 1e-4


def zdt1(genes):
    xs = [genes[f'x{i}'] for i in range(6)]
    g = 1 + 9 * sum(xs[1:]) / 5
    return xs[0], g * (1 - np.sqrt(xs[0] / g))


def dtlz2(count):
    def objective(genes):
        xs = np.array([genes[f'x{i}'] for i in range(6)])
        g = np.sum((xs[count - 1:] - 0.5) ** 2)
        scores = list()
        angles = xs[:count - 1] * np.pi / 2
        for k in range(count):
            number_of_cosines = count - 1 - k
            score = (1 + g) * np.prod(np.cos(angles[:number_of_cosines]))
            if k > 0:
                score *= np.sin(angles[number_of_cosines])
            scores.append(float(score))
        return tuple(scores)
    return objective


def unit_space() -> dict:
    return {f'x{i}': Parameters.suggest_float(0, 1) for i in range(6)}


def mixed_space() -> dict:
    params = {f'x{i}': Parameters.suggest_float(-5.12, 5.12) for i in range(6)}
    params['mode'] = Parameters.suggest_categorical(['fast', 'balanced', 'precise'])
    params['depth'] = Parameters.suggest_int(1, 12)
    return params


def optimize(objective, direction, generations, params, score_names=None):
    optimizer = GeneticOptimizer(params, num_population=40, prob_mutation=0.3, verbose=0, random_state=0)
    return optimizer.optimize(objective, direction, num_generations=generations, score_names=score_names)


def benchmark_figures() -> dict:
    with open(os.path.join(ROOT, 'docs', 'benchmark', 'baseline.json'), encoding='utf-8') as file:
        results = json.load(file)
    return {'benchmark': benchmark_chart(build_report(results)), 'benchmark_speed': speed_figure(results)}


def run_figures() -> dict:
    one = Visualizer(optimize(shifted_sphere, 'minimize', 80, mixed_space()))
    two = Visualizer(optimize(zdt1, ['minimize'] * 2, 80, unit_space(), score_names=['f1', 'f2']))
    three = Visualizer(optimize(dtlz2(3), ['minimize'] * 3, 80, unit_space(), score_names=['f1', 'f2', 'f3']))
    return {
        'convergence': one.convergence(),
        'parameter_evolution': one.parameter_evolution(),
        'evolution_tree': one.evolution_tree(),
        'pareto_front_2d': two.pareto_front(),
        'pareto_front_3d': three.pareto_front(),
    }


def main(only_benchmark: bool) -> None:
    figures = benchmark_figures()
    if not only_benchmark:
        figures.update(run_figures())
        figures.update(explanation_figures())
    for name, figure in figures.items():
        path = os.path.join(IMAGES, f'{name}.png')
        figure.write_image(path, width=WIDTH, height=figure.layout.height, scale=2)
    print(f'Figures saved in {os.path.abspath(IMAGES)}')


if __name__ == '__main__':
    main('--benchmark' in sys.argv[1:])
