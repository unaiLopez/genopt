"""The figures of docs/guides/learning.md, drawn from real runs: what the priors learn and what the local searches do."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from unittest.mock import patch

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from genopt import GeneticOptimizer
from genopt.benchmark.catalog import all_problems
from genopt.benchmark.problem import Problem
from genopt.benchmark.runner import TrackedObjective
from genopt.crossover import CROSSOVER_POINTS
from genopt.local_search import Search, bfgs, ma_es
from genopt.priors import MethodPrior
from genopt.visualization.theme import AMBER, GRAY, INDIGO, INK, MUTED, SEQUENTIAL, new_layout

PROBLEMS = {problem.name: problem for problem in all_problems()}
SEEDS = range(10)
CROSSOVERS = [name.replace('-', ' ').replace('sbx', 'SBX') for name in CROSSOVER_POINTS]
STEPS = {'Selection': ['roulette', 'tournament', 'ranking'], 'Crossover': CROSSOVERS, 'Mutation': ['one gene', 'several genes'],
         'Exploration': ['random', 'BFGS', 'MA-ES', 'more children']}


class RecordedPrior(MethodPrior):
    """A prior that remembers how often it chose each method and its state after every generation."""
    created = []

    def __init__(self, methods):
        super().__init__(methods)
        self.uses, self.states = np.zeros(len(methods)), [(self.successes.copy(), self.failures.copy())]
        self.created.append(self)

    def choose(self, count, rng):
        chosen = super().choose(count, rng)
        self.uses += np.bincount(chosen, minlength=len(self.methods))
        return chosen

    def update(self, chosen, succeeded):
        super().update(chosen, succeeded)
        self.states.append((self.successes.copy(), self.failures.copy()))


def recorded_run(problem: Problem, seed: int) -> list:
    """The priors of a run: selection, crossover, mutation and exploration."""
    RecordedPrior.created.clear()
    with patch('genopt.breeding.MethodPrior', RecordedPrior), patch('genopt.exploration.MethodPrior', RecordedPrior):
        optimizer = GeneticOptimizer(problem.params, verbose=0, random_state=seed)
        optimizer.optimize(problem.objective, problem.direction, max_evaluations=problem.budget)
    return list(RecordedPrior.created)


def beliefs_figure() -> go.Figure:
    """The Beta distributions of the crossover methods at three moments of one run."""
    states, moments = recorded_run(PROBLEMS['ackley-10d'], seed=0)[1].states, [0, 3, 40]
    figure = make_subplots(cols=len(moments), shared_xaxes='all', horizontal_spacing=0.05,
                           subplot_titles=['Start: nothing is known'] + [f'After {moment} generations' for moment in moments[1:]])
    rate = np.linspace(0.0005, 0.9995, 1000)
    winner = CROSSOVERS.index('gene pool')
    for col, moment in enumerate(moments, 1):
        for index in [i for i in range(len(CROSSOVERS)) if i != winner] + [winner]:
            successes, failures = (counts[index] for counts in states[moment])
            log_density = (successes - 1) * np.log(rate) + (failures - 1) * np.log(1 - rate)
            density = np.exp(log_density - log_density.max())
            color, width = (INDIGO, 3) if index == winner else (GRAY, 1.5)
            figure.add_scatter(x=rate, y=density / density.mean(), mode='lines', line=dict(color=color, width=width), row=1, col=col,
                               name='Gene pool' if index == winner else 'The other five crossovers', showlegend=col == 1 and index in (0, winner))
    new_layout(figure, 'The crossover prior learns which method works', 'Belief about the success rate of each crossover · one run on ackley-10d', 380)
    figure.update_xaxes(title_text='Success rate θ', range=[0, 1], tickformat='.0%')
    figure.update_yaxes(rangemode='tozero', showticklabels=False, ticks='')
    figure.update_yaxes(title_text='Probability density', col=1)
    return _finished(figure, legend_y=1.12)


def usage_figure() -> go.Figure:
    """How often each method was used, per problem: the mean of the seeds."""
    names = ['ackley-10d', 'rosenbrock-10d', 'step-10d', 'onemax-100', 'deceptive-trap-40', 'zdt1']
    with ProcessPoolExecutor() as executor:
        shares = list(executor.map(_shares, *zip(*[(name, seed) for name in names for seed in SEEDS])))
    figure = make_subplots(cols=len(STEPS), shared_yaxes=True, subplot_titles=list(STEPS), horizontal_spacing=0.015,
                           column_widths=[len(methods) for methods in STEPS.values()])
    for col, (step, methods) in enumerate(STEPS.items(), 1):
        values = np.array([[share[step] for share in shares[row * len(SEEDS):][:len(SEEDS)]] for row in range(len(names))]).mean(axis=1)
        text = [['' if np.isnan(value) else f'{value:.0f}' for value in row] for row in values]
        figure.add_heatmap(z=values, x=methods, y=names, text=text, texttemplate='%{text}', textfont=dict(size=13), xgap=2, ygap=2,
                           zmin=0, zmax=100, colorscale=[[0, '#F3F4FB'], [0.5, '#8E9BE8'], [1, '#1E3A8A']], showscale=False, row=1, col=col)
    new_layout(figure, 'Each problem ends up with its own methods',
               'How often each method was used, in % of the uses of its step · mean of 10 runs · empty: not available', 440)
    figure.update_xaxes(tickangle=-40, ticks='')
    figure.update_yaxes(autorange='reversed', showgrid=False, ticks='')
    return _finished(figure)


def _shares(name: str, seed: int) -> dict:
    priors = dict(zip(STEPS, recorded_run(PROBLEMS[name], seed)))
    shares = {step: 100 * prior.uses / prior.uses.sum() for step, prior in priors.items()}
    has_local_search = len(shares['Exploration']) == 3
    exploration = np.full(4, np.nan)
    exploration[[0, 1, 2] if has_local_search else [0, 3]] = shares['Exploration']
    return {**shares, 'Exploration': exploration}


def valley(points: np.ndarray) -> np.ndarray:
    """Rosenbrock's function, a smooth and curved valley, with [0, 1]^2 mapped to [-2, 2] x [-1, 3]."""
    x, y = 4 * points[..., 0] - 2, 4 * points[..., 1] - 1
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2


def stairs(points: np.ndarray) -> np.ndarray:
    """Flat steps around (0.7, 0.6): the gradient is 0 everywhere."""
    return np.floor(10 * np.abs(points[..., 0] - 0.7)) + np.floor(10 * np.abs(points[..., 1] - 0.6))


def paths_figure() -> go.Figure:
    """The points that each local search evaluates on a smooth function and on a stepped one."""
    start = np.array([0.15, 0.85])
    cases = [(function, method) for function in (valley, stairs) for method in (bfgs, ma_es)]
    runs = [_followed(method(start, float(function(start)), np.full(2, 0.05), np.random.default_rng(0)), function) for function, method in cases]
    titles = []
    for (function, method), (points, values) in zip(cases, runs):
        best = min(values.min(), function(start))
        found = f'optimum in {np.argmax(values <= 1e-8) + 1} evaluations' if best <= 1e-8 else 'no gradient, it stops at the start'
        titles.append(f"{'BFGS' if method is bfgs else 'MA-ES'} · {'smooth valley' if function is valley else 'steps'}: {found}")
    figure = make_subplots(rows=2, cols=2, subplot_titles=titles, horizontal_spacing=0.05, vertical_spacing=0.09)
    axis = np.linspace(0, 1, 301)
    grid = np.stack(np.meshgrid(axis, axis), axis=-1)
    for index, ((function, method), (points, values)) in enumerate(zip(cases, runs)):
        position = dict(row=index // 2 + 1, col=index % 2 + 1)
        figure.add_contour(x=axis, y=axis, z=np.log10(1 + function(grid)), ncontours=14, showscale=False, line=dict(width=0.6, color='white'),
                           colorscale=[[0, '#FFFFFF'], [1, '#C9CED8']], **position)
        figure.add_scatter(x=points[:, 0], y=points[:, 1], mode='markers', name='Evaluated point (darker is later)', showlegend=index == 0,
                           marker=dict(size=7, color=np.arange(len(points)), colorscale=SEQUENTIAL, line=dict(width=0.7, color='white')), **position)
        path = np.vstack([start, points[values < np.minimum.accumulate(np.r_[function(start), values])[:-1]]])
        figure.add_scatter(x=path[:, 0], y=path[:, 1], mode='lines', name='Best so far', showlegend=index == 0,
                           line=dict(color=AMBER, width=2.5), **position)
        optimum = (0.75, 0.5) if function is valley else (0.7, 0.6)
        for name, point, symbol in [('Start', start, 'circle-open'), ('Optimum', optimum, 'x-thin')]:
            figure.add_scatter(x=[point[0]], y=[point[1]], mode='markers', name=name, showlegend=index == 0,
                               marker=dict(size=13, symbol=symbol, color=INK, line=dict(width=2.5, color=INK)), **position)
    new_layout(figure, 'Two local searches for two kinds of functions', 'Both start from the same point · lighter background is better', 900)
    figure.update_xaxes(range=[0, 1], showticklabels=False, ticks='')
    figure.update_yaxes(range=[0, 1], showticklabels=False, ticks='', showgrid=False)
    return _finished(figure, legend_y=1.04)


def _followed(search: Search, function) -> tuple:
    """Runs a local search until the end: the points it evaluates and their values."""
    batches, values = [next(search)], []
    while True:
        values.append(function(batches[-1]))
        try:
            batches.append(search.send(values[-1]))
        except StopIteration:
            return np.concatenate(batches), np.concatenate(values)


def effect_figure() -> go.Figure:
    """The error during a run with and without the local searches."""
    names = {'rosenbrock-10d': 'Smooth valley (rosenbrock-10d)', 'ackley-30d': 'Bumpy bowl (ackley-30d)',
             'rastrigin-10d': 'Many deep optima (rastrigin-10d)'}
    figure = make_subplots(cols=len(names), shared_yaxes=True, subplot_titles=list(names.values()), horizontal_spacing=0.03)
    for col, name in enumerate(names, 1):
        for local_search, label, color, band in [(False, 'Without local search', MUTED, 'rgba(107, 114, 128, 0.15)'),
                                                 (True, 'With local search', INDIGO, 'rgba(59, 76, 202, 0.15)')]:
            with ProcessPoolExecutor() as executor:
                errors = np.array(list(executor.map(partial(_errors, name, local_search), SEEDS)))
            low, middle, high = np.quantile(errors, [0.25, 0.5, 0.75], axis=0)
            evaluations = np.arange(1, len(middle) + 1)[::50]
            figure.add_scatter(x=np.r_[evaluations, evaluations[::-1]], y=np.r_[high[::50], low[::50][::-1]], fill='toself', fillcolor=band,
                               line=dict(width=0), hoverinfo='skip', showlegend=False, row=1, col=col)
            figure.add_scatter(x=evaluations, y=middle[::50], mode='lines', name=label, line=dict(color=color, width=2.5), showlegend=col == 1, row=1, col=col)
    new_layout(figure, 'What the local searches add', 'Error compared with a random point · median and middle half of 10 runs · lower is better', 420)
    figure.update_xaxes(title_text='Evaluations', nticks=5)
    figure.update_yaxes(type='log', dtick=2, exponentformat='power', range=[-8.2, 0.2])
    return _finished(figure, legend_y=1.12)


def _errors(name: str, local_search: bool, seed: int) -> np.ndarray:
    """The error of the best solution after each evaluation, at least the 1e-8 that counts as solved."""
    problem = PROBLEMS[name]
    tracked = TrackedObjective(problem.objective)
    optimizer = GeneticOptimizer(problem.params, verbose=0, random_state=seed)
    with nullcontext() if local_search else patch('genopt.exploration._local_searches', return_value=[]):
        optimizer.optimize(tracked, problem.direction, max_evaluations=problem.budget)
    best = np.minimum.accumulate(tracked.values[:problem.budget])
    return np.maximum((best - problem.optimum) / (problem.reference - problem.optimum), 1e-8)


def _finished(figure: go.Figure, legend_y: float = 1.0) -> go.Figure:
    figure.update_annotations(font=dict(size=13, color=INK))
    figure.update_layout(legend_y=legend_y, margin_t=130, title_y=1 - 30 / figure.layout.height)
    return figure


def explanation_figures() -> dict:
    return dict(prior_beliefs=beliefs_figure(), prior_usage=usage_figure(), local_search_paths=paths_figure(), local_search_effect=effect_figure())
