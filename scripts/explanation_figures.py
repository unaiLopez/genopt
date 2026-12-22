"""
The figures of docs/guides/learning.md, drawn from real runs: what the priors learn and what the local searches do.
"""
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from typing import Callable, NamedTuple, Tuple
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
STEPS = {
    'Selection': ['roulette', 'tournament', 'ranking'],
    'Crossover': CROSSOVERS,
    'Mutation': ['one gene', 'several genes'],
    'Exploration': ['random', 'BFGS', 'MA-ES', 'more children'],
}
SOLVED = 1e-8  # The error that counts as solved.


class RecordedPrior(MethodPrior):
    """A prior that remembers how often it chose each method and its state after every generation."""
    created = []

    def __init__(self, methods):
        super().__init__(methods)
        self.uses = np.zeros(len(methods))
        self.states = []
        self._record()
        self.created.append(self)

    def choose(self, count, rng):
        chosen = super().choose(count, rng)
        self.uses += np.bincount(chosen, minlength=len(self.methods))
        return chosen

    def update(self, chosen, succeeded):
        super().update(chosen, succeeded)
        self._record()

    def _record(self):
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
    _, crossover, _, _ = recorded_run(PROBLEMS['ackley-10d'], seed=0)
    moments = {0: 'Start: nothing is known', 3: 'After 3 generations', 40: 'After 40 generations'}
    figure = make_subplots(cols=len(moments), shared_xaxes='all', horizontal_spacing=0.05,
                           subplot_titles=list(moments.values()))
    winner = CROSSOVERS.index('gene pool')
    others = [index for index in range(len(CROSSOVERS)) if index != winner]
    for col, moment in enumerate(moments, 1):
        successes, failures = crossover.states[moment]
        for index in others:
            in_legend = col == 1 and index == others[0]
            _add_belief(figure, col, successes[index], failures[index], 'The other five crossovers', GRAY, 1.5,
                        in_legend)
        _add_belief(figure, col, successes[winner], failures[winner], 'Gene pool', INDIGO, 3, in_legend=col == 1)
    new_layout(figure, 'The crossover prior learns which method works',
               'Belief about the success rate of each crossover · one run on ackley-10d', 380)
    figure.update_xaxes(title_text='Success rate θ', range=[0, 1], tickformat='.0%')
    figure.update_yaxes(rangemode='tozero', showticklabels=False, ticks='')
    figure.update_yaxes(title_text='Probability density', col=1)
    return _finished(figure, legend_y=1.12)


def _add_belief(figure: go.Figure, col: int, successes: float, failures: float, name: str, color: str, width: float,
                in_legend: bool) -> None:
    """The density of Beta(successes, failures)."""
    rate = np.linspace(0.0005, 0.9995, 1000)
    log_density = (successes - 1) * np.log(rate) + (failures - 1) * np.log(1 - rate)
    density = np.exp(log_density - log_density.max())
    figure.add_scatter(x=rate, y=density / density.mean(), mode='lines', line=dict(color=color, width=width), name=name,
                       showlegend=in_legend, row=1, col=col)


def usage_figure() -> go.Figure:
    """How often each method was used, per problem: the mean of the seeds."""
    names = ['ackley-10d', 'rosenbrock-10d', 'step-10d', 'onemax-100', 'deceptive-trap-40', 'zdt1']
    with ProcessPoolExecutor() as executor:
        shares = list(executor.map(_mean_shares, names))
    figure = make_subplots(cols=len(STEPS), shared_yaxes=True, subplot_titles=list(STEPS), horizontal_spacing=0.015,
                           column_widths=[len(methods) for methods in STEPS.values()])
    colorscale = [[0, '#F3F4FB'], [0.5, '#8E9BE8'], [1, '#1E3A8A']]
    for col, (step, methods) in enumerate(STEPS.items(), 1):
        values = np.array([problem_shares[step] for problem_shares in shares])
        text = np.array([f'{value:.0f}' for value in values.ravel()]).reshape(values.shape)
        text[np.isnan(values)] = ''
        figure.add_heatmap(z=values, x=methods, y=names, text=text, texttemplate='%{text}', textfont=dict(size=13),
                           xgap=2, ygap=2, zmin=0, zmax=100, colorscale=colorscale, showscale=False, row=1, col=col)
    subtitle = 'How often each method was used, in % of the uses of its step · mean of 10 runs · empty: not available'
    new_layout(figure, 'Each problem ends up with its own methods', subtitle, 440)
    figure.update_xaxes(tickangle=-40, ticks='')
    figure.update_yaxes(autorange='reversed', showgrid=False, ticks='')
    return _finished(figure)


def _mean_shares(name: str) -> dict:
    runs = [_shares(name, seed) for seed in SEEDS]
    means = {}
    for step in STEPS:
        means[step] = np.mean([shares[step] for shares in runs], axis=0)
    return means


def _shares(name: str, seed: int) -> dict:
    """The % of the uses of each step that went to each of its methods. NaN: the method is not available."""
    priors = recorded_run(PROBLEMS[name], seed)
    shares = {step: 100 * prior.uses / prior.uses.sum() for step, prior in zip(STEPS, priors)}
    has_local_search = len(shares['Exploration']) == 3
    available = [0, 1, 2] if has_local_search else [0, 3]
    exploration = np.full(4, np.nan)
    exploration[available] = shares['Exploration']
    shares['Exploration'] = exploration
    return shares


def valley(points: np.ndarray) -> np.ndarray:
    """Rosenbrock's function, a smooth and curved valley, with [0, 1]^2 mapped to [-2, 2] x [-1, 3]."""
    x = 4 * points[..., 0] - 2
    y = 4 * points[..., 1] - 1
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2


def stairs(points: np.ndarray) -> np.ndarray:
    """Flat steps around (0.7, 0.6): the gradient is 0 everywhere."""
    x_steps = np.floor(10 * np.abs(points[..., 0] - 0.7))
    y_steps = np.floor(10 * np.abs(points[..., 1] - 0.6))
    return x_steps + y_steps


class Landscape(NamedTuple):
    name: str
    function: Callable
    optimum: Tuple[float, float]


def paths_figure() -> go.Figure:
    """The points that each local search evaluates on a smooth function and on a stepped one."""
    start = np.array([0.15, 0.85])
    landscapes = [Landscape('smooth valley', valley, (0.75, 0.5)), Landscape('steps', stairs, (0.7, 0.6))]
    methods = {'BFGS': bfgs, 'MA-ES': ma_es}
    figure = make_subplots(rows=2, cols=2, subplot_titles=[' '] * 4, horizontal_spacing=0.05, vertical_spacing=0.09)
    titles = []
    for row, landscape in enumerate(landscapes, 1):
        for col, (method_name, method) in enumerate(methods.items(), 1):
            value = float(landscape.function(start))
            search = method(start, value, np.full(2, 0.05), np.random.default_rng(0))
            points, values = _followed(search, landscape.function)
            points = np.vstack([start, points])
            values = np.append(value, values)
            _add_path(figure, landscape, points, values, row, col)
            titles.append(f'{method_name} · {landscape.name}: {_outcome(values)}')
    for annotation, title in zip(figure.layout.annotations, titles):
        annotation.text = title
    new_layout(figure, 'Two local searches for two kinds of functions',
               'Both start from the same point · lighter background is better', 900)
    figure.update_xaxes(range=[0, 1], showticklabels=False, ticks='')
    figure.update_yaxes(range=[0, 1], showticklabels=False, ticks='', showgrid=False)
    return _finished(figure, legend_y=1.04)


def _followed(search: Search, function: Callable) -> Tuple[np.ndarray, np.ndarray]:
    """Runs a local search until the end: the points it evaluates and their values."""
    batches = [next(search)]
    values = []
    while True:
        values.append(function(batches[-1]))
        try:
            batches.append(search.send(values[-1]))
        except StopIteration:
            return np.concatenate(batches), np.concatenate(values)


def _outcome(values: np.ndarray) -> str:
    """`values` starts with the one of the starting point, which is not an evaluation of the search."""
    if values.min() > SOLVED:
        return 'no gradient, it stops at the start'
    return f'optimum in {np.argmax(values <= SOLVED)} evaluations'


def _add_path(figure: go.Figure, landscape: Landscape, points: np.ndarray, values: np.ndarray, row: int,
              col: int) -> None:
    """The evaluated points over the contours of the function. The first point is the start."""
    in_legend = row == 1 and col == 1
    axis = np.linspace(0, 1, 301)
    grid = np.stack(np.meshgrid(axis, axis), axis=-1)
    heights = np.log10(1 + landscape.function(grid))
    figure.add_contour(x=axis, y=axis, z=heights, ncontours=14, showscale=False, line=dict(width=0.6, color='white'),
                       colorscale=[[0, '#FFFFFF'], [1, '#C9CED8']], row=row, col=col)

    evaluated = points[1:]
    marker = dict(size=7, color=np.arange(len(evaluated)), colorscale=SEQUENTIAL, line=dict(width=0.7, color='white'))
    figure.add_scatter(x=evaluated[:, 0], y=evaluated[:, 1], mode='markers', name='Evaluated point (darker is later)',
                       showlegend=in_legend, marker=marker, row=row, col=col)

    best_before = np.append(np.inf, np.minimum.accumulate(values)[:-1])
    path = points[values < best_before]
    figure.add_scatter(x=path[:, 0], y=path[:, 1], mode='lines', name='Best so far', showlegend=in_legend,
                       line=dict(color=AMBER, width=2.5), row=row, col=col)

    for name, (x, y), symbol in [('Start', points[0], 'circle-open'), ('Optimum', landscape.optimum, 'x-thin')]:
        marker = dict(size=13, symbol=symbol, color=INK, line=dict(width=2.5, color=INK))
        figure.add_scatter(x=[x], y=[y], mode='markers', name=name, showlegend=in_legend, marker=marker, row=row,
                           col=col)


def effect_figure() -> go.Figure:
    """The error during a run with and without the local searches."""
    names = {'rosenbrock-10d': 'Smooth valley (rosenbrock-10d)', 'ackley-30d': 'Bumpy bowl (ackley-30d)',
             'rastrigin-10d': 'Many deep optima (rastrigin-10d)'}
    figure = make_subplots(cols=len(names), shared_yaxes=True, subplot_titles=list(names.values()),
                           horizontal_spacing=0.03)
    for col, name in enumerate(names, 1):
        _add_errors(figure, col, name, False, 'Without local search', MUTED, 'rgba(107, 114, 128, 0.15)')
        _add_errors(figure, col, name, True, 'With local search', INDIGO, 'rgba(59, 76, 202, 0.15)')
    new_layout(figure, 'What the local searches add',
               'Error compared with a random point · median and middle half of 10 runs · lower is better', 420)
    figure.update_xaxes(title_text='Evaluations', nticks=5)
    figure.update_yaxes(type='log', dtick=2, exponentformat='power', range=[-8.2, 0.2])
    return _finished(figure, legend_y=1.12)


def _add_errors(figure: go.Figure, col: int, name: str, local_search: bool, label: str, color: str,
                band_color: str) -> None:
    """The median of the seeds and a band with their middle half."""
    with ProcessPoolExecutor() as executor:
        errors = list(executor.map(partial(_errors, name, local_search), SEEDS))
    every = 50  # One evaluation out of 50 is enough to draw the curves.
    low, middle, high = np.quantile(errors, [0.25, 0.5, 0.75], axis=0)[:, ::every]
    evaluations = 1 + every * np.arange(len(middle))
    band_x = np.append(evaluations, evaluations[::-1])
    band_y = np.append(high, low[::-1])
    figure.add_scatter(x=band_x, y=band_y, fill='toself', fillcolor=band_color, line=dict(width=0), hoverinfo='skip',
                       showlegend=False, row=1, col=col)
    figure.add_scatter(x=evaluations, y=middle, mode='lines', name=label, line=dict(color=color, width=2.5),
                       showlegend=col == 1, row=1, col=col)


def _errors(name: str, local_search: bool, seed: int) -> np.ndarray:
    """The error of the best solution after each evaluation, at least the one that counts as solved."""
    problem = PROBLEMS[name]
    tracked = TrackedObjective(problem.objective)
    optimizer = GeneticOptimizer(problem.params, verbose=0, random_state=seed)
    searches = nullcontext() if local_search else patch('genopt.exploration._local_searches', return_value=[])
    with searches:
        optimizer.optimize(tracked, problem.direction, max_evaluations=problem.budget)
    best = np.minimum.accumulate(tracked.values[:problem.budget])
    errors = (best - problem.optimum) / (problem.reference - problem.optimum)
    return np.maximum(errors, SOLVED)


def _finished(figure: go.Figure, legend_y: float = 1.0) -> go.Figure:
    figure.update_annotations(font=dict(size=13, color=INK))
    figure.update_layout(legend_y=legend_y, margin_t=130, title_y=1 - 30 / figure.layout.height)
    return figure


def explanation_figures() -> dict:
    return {
        'prior_beliefs': beliefs_figure(),
        'prior_usage': usage_figure(),
        'local_search_paths': paths_figure(),
        'local_search_effect': effect_figure(),
    }
