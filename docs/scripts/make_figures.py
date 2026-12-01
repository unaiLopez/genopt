"""
Generates the figures of the documentation in docs/images.

    pip install matplotlib
    python docs/scripts/make_figures.py
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, ROOT)
from genopt.environment import Environment  # noqa: E402
from genopt.parameters import Parameters  # noqa: E402

IMAGES = os.path.join(ROOT, 'docs', 'images')
BLUE, ORANGE, GRAY = '#257de0', '#f47230', '#9c9c9c'
TEXT, TEXT_SECONDARY, GRID = '#191919', '#666666', '#e6e6e6'

plt.rcParams.update({
    'font.size': 10, 'text.color': TEXT, 'axes.labelcolor': TEXT_SECONDARY, 'axes.edgecolor': GRID,
    'xtick.color': TEXT_SECONDARY, 'ytick.color': TEXT_SECONDARY, 'axes.grid': True, 'grid.color': GRID,
    'grid.linewidth': 0.8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 11,
    'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'legend.frameon': False, 'figure.dpi': 200,
})


def zdt(individual, concave):
    xs = [individual[f'x{i}'] for i in range(5)]
    g = 1 + 9 * sum(xs[1:]) / 4
    return xs[0], g * (1 - ((xs[0] / g) ** 2 if concave else np.sqrt(xs[0] / g)))


def zdt1(individual):
    return zdt(individual, concave=False)


def zdt2(individual):
    return zdt(individual, concave=True)


def rastrigin(individual):
    xs = np.array(list(individual.values()))
    return 10 * len(xs) + float(np.sum(xs ** 2 - 10 * np.cos(2 * np.pi * xs)))


def convergence_figure():
    params = {f'x{i}': Parameters.suggest_float(-5.12, 5.12) for i in range(5)}
    curves = list()
    for seed in range(10):
        environment = Environment(params, num_population=100, prob_mutation=0.3, verbose=0, random_state=seed)
        results = environment.optimize(rastrigin, 'minimize', num_generations=100)
        curves.append(results.best_per_generation_dataframe.sort_values('generation')['best_score'].to_numpy())
    curves = np.array(curves)
    generations = np.arange(curves.shape[1])
    low, median, high = np.percentile(curves, [10, 50, 90], axis=0)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.fill_between(generations, low, high, color=BLUE, alpha=0.15, linewidth=0)
    ax.plot(generations, median, color=BLUE, linewidth=2)
    ax.annotate('median of 10 runs', (generations[60], median[60]), xytext=(0, 10), textcoords='offset points',
                ha='center', color=TEXT)
    ax.annotate('10th-90th percentile', (generations[25], high[25]), xytext=(6, 6), textcoords='offset points', color=TEXT_SECONDARY)
    ax.set_yscale('log')
    ax.set_xlabel('Generation')
    ax.set_ylabel('Best score (log scale)')
    ax.set_title('Best Rastrigin score per generation (5 variables, lower is better)')
    fig.tight_layout()
    fig.savefig(os.path.join(IMAGES, 'convergence.png'))


def pareto_fronts_figure():
    params = {f'x{i}': Parameters.suggest_float(0, 1) for i in range(5)}
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
    f1 = np.linspace(0, 1, 200)
    for ax, objective, true_front, name in [
        (axes[0], zdt1, 1 - np.sqrt(f1), 'ZDT1: convex front'),
        (axes[1], zdt2, 1 - f1 ** 2, 'ZDT2: concave front'),
    ]:
        environment = Environment(params, num_population=100, prob_mutation=0.3, verbose=0, random_state=0)
        front = environment.optimize(objective, ['minimize', 'minimize'], weights=[0.5, 0.5], num_generations=150).pareto_front_dataframe
        ax.plot(f1, true_front, color=GRAY, linewidth=2, label='True Pareto front')
        ax.scatter(front['best_score_0'], front['best_score_1'], s=22, color=BLUE, edgecolors='white', linewidths=1,
                   zorder=3, label='Front found by genopt')
        ax.set_title(name)
        ax.set_xlabel('Objective 1 (minimize)')
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.05, 1.4)
    axes[0].set_ylabel('Objective 2 (minimize)')
    axes[0].legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(os.path.join(IMAGES, 'pareto_fronts.png'))


if __name__ == '__main__':
    os.makedirs(IMAGES, exist_ok=True)
    convergence_figure()
    pareto_fronts_figure()
    print(f'Figures saved in {os.path.abspath(IMAGES)}')
