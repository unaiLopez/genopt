"""
Generates the figures of the documentation: interactive HTML pages and PNG screenshots in docs/images.

    pip install genopt[plot]                       # plotly
    python docs/scripts/make_figures.py            # needs Node.js with Playwright + Chromium (set NODE_PATH if needed)
    python docs/scripts/make_figures.py --benchmark  # only docs/images/benchmark.png and benchmark_speed.png, from docs/benchmark/baseline.json
    python docs/scripts/make_figures.py --review   # also screenshots every variant (4 objectives, 1 generation...) in a temp folder
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import plotly.offline

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, ROOT)
from genopt import GeneticOptimizer, Parameters  # noqa: E402
from genopt.benchmark.figure import figure as benchmark_chart, speed_figure  # noqa: E402
from genopt.benchmark.report import build_report  # noqa: E402
from genopt.visualization import Visualizer  # noqa: E402

IMAGES = os.path.join(ROOT, 'docs', 'images')
SCREENSHOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'screenshot.js')
WIDTH = 1100


def shifted_sphere(genes):
    """A shifted, ill-conditioned sphere on six floats plus a category and an integer: its score spans several orders of magnitude."""
    xs = np.array([genes[f'x{i}'] for i in range(6)])
    return float(np.sum((1 + np.arange(6)) ** 2 * (xs - 1.5) ** 2)) + (0.0 if genes['mode'] == 'fast' else 3.0) + abs(genes['depth'] - 6) * 0.5 + 1e-4


def zdt1(genes):
    xs = [genes[f'x{i}'] for i in range(6)]
    g = 1 + 9 * sum(xs[1:]) / 5
    return xs[0], g * (1 - np.sqrt(xs[0] / g))


def dtlz2(count):
    def objective(genes):
        xs = np.array([genes[f'x{i}'] for i in range(6)])
        g = np.sum((xs[count - 1:] - 0.5) ** 2)
        scores = list()
        for k in range(count):
            value = (1 + g) * np.prod(np.cos(xs[:count - 1 - k] * np.pi / 2))
            scores.append(float(value * (np.sin(xs[count - 1 - k] * np.pi / 2) if k > 0 else 1)))
        return tuple(scores)
    return objective


def space(numeric: int = 6, extra: bool = False) -> dict:
    params = {f'x{i}': Parameters.suggest_float(-5.12 if extra else 0, 5.12 if extra else 1) for i in range(numeric)}
    if extra:
        params.update(mode=Parameters.suggest_categorical(['fast', 'balanced', 'precise']), depth=Parameters.suggest_int(1, 12))
    return params


def optimize(objective, direction, generations, params, **kwargs):  # kwargs: weights, score_names
    optimizer = GeneticOptimizer(params, num_population=40, prob_mutation=0.3, verbose=0, random_state=0)
    return optimizer.optimize(objective, direction, num_generations=generations, **kwargs)


def write_page(directory: str, name: str, figures: list) -> str:
    """One page with the figures side by side, without the modebar and without playing the animations."""
    cell = WIDTH // len(figures)
    with open(os.path.join(directory, 'plotly.min.js'), 'w', encoding='utf-8') as file:
        file.write(plotly.offline.get_plotlyjs())
    cells = ''.join(figure.to_html(full_html=False, include_plotlyjs=False, default_width=cell, default_height=figure.layout.height,
                                   auto_play=False, config=dict(displayModeBar=False)) for figure in figures)
    path = os.path.join(directory, f'{name}.html')
    with open(path, 'w', encoding='utf-8') as file:
        file.write(f'<!DOCTYPE html><html><head><meta charset="utf-8"><script src="plotly.min.js"></script></head>'
                   f'<body style="margin:0;background:white"><div style="display:flex">{cells}</div></body></html>')
    return path


def screenshot(page: str, name: str, height: int, folder: str) -> None:
    env = dict(os.environ, NODE_PATH=os.environ.get('NODE_PATH', '/opt/node-tools/node_modules'))
    subprocess.run(['node', SCREENSHOT, os.path.abspath(page), os.path.join(folder, f'{name}.png'), str(WIDTH), str(height)], check=True, env=env)


def benchmark_figures() -> dict:
    with open(os.path.join(ROOT, 'docs', 'benchmark', 'baseline.json'), encoding='utf-8') as file:
        results = json.load(file)
    return {'benchmark': [benchmark_chart(build_report(results))], 'benchmark_speed': [speed_figure(results)]}


def main(review: bool, only_benchmark: bool) -> None:
    if only_benchmark:
        work = tempfile.mkdtemp(prefix='genopt_figures_')
        for name, group in benchmark_figures().items():
            screenshot(write_page(work, name, group), name, group[0].layout.height, IMAGES)
        print(f'Figure saved in {os.path.abspath(IMAGES)}')
        return
    single = Visualizer(optimize(shifted_sphere, 'minimize', 80, space(extra=True)))
    params_zdt = space()
    zdt = Visualizer(optimize(zdt1, ['minimize', 'minimize'], 80, params_zdt, weights=[0.5, 0.5], score_names=['f1', 'f2']))
    sphere = Visualizer(optimize(dtlz2(3), ['minimize'] * 3, 80, params_zdt, weights=[1 / 3] * 3, score_names=['f1', 'f2', 'f3']))
    figures = {
        'convergence': [single.convergence()],
        'pareto_fronts': [zdt.pareto_front(), sphere.pareto_front()],
        'parameter_evolution': [single.parameter_evolution()],
        'evolution_tree': [single.evolution_tree()],
    }
    figures.update(benchmark_figures())
    if review:
        many = Visualizer(optimize(dtlz2(4), ['minimize'] * 4, 60, params_zdt, weights=[0.25] * 4))
        one = Visualizer(optimize(shifted_sphere, 'minimize', 1, space(extra=True)))
        figures.update({'review_convergence_multi': [zdt.convergence()], 'review_pareto_4d': [many.pareto_front()],
                        'review_one_generation': [one.convergence(), one.parameter_evolution()], 'review_tree_static': [single.evolution_tree(animate=False)],
                        'review_tree_zdt': [zdt.evolution_tree()], 'review_convergence_evaluations': [single.convergence(x='evaluations')]})
    work = tempfile.mkdtemp(prefix='genopt_figures_')
    review_folder = os.path.join(work, 'review')
    os.makedirs(review_folder)
    os.makedirs(IMAGES, exist_ok=True)
    for name, group in figures.items():
        height = max(f.layout.height for f in group)
        screenshot(write_page(work, name, group), name, height, review_folder if name.startswith('review') else IMAGES)
    print(f'Figures saved in {os.path.abspath(IMAGES)}' + (f'; review images in {review_folder}' if review else ''))


if __name__ == '__main__':
    main('--review' in sys.argv[1:], '--benchmark' in sys.argv[1:])
