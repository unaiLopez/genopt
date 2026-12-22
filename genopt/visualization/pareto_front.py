"""The non dominated solutions of a multiple objective run."""
from typing import List, Optional

import numpy as np
import plotly.graph_objects as go

from genopt.results import Results
from genopt.visualization.common import genes_text, number, objective_label, objectives, param_columns
from genopt.visualization.theme import AMBER, GRAY, INK, MUTED, SEQUENTIAL, new_layout

COLORBAR = dict(title=dict(text='Generation', font=dict(size=12)), thickness=10, len=0.6, outlinewidth=0,
                tickfont=dict(size=11))


def pareto_front(results: Results, title: Optional[str] = None) -> go.Figure:
    front = results.pareto_front_dataframe
    if len(front) == 0:
        raise ValueError('The Pareto front needs a multiple objective run.')
    goals = objectives(results)
    labels = [objective_label(name, direction) for name, direction in goals]
    figure = go.Figure()
    if len(goals) <= 3:
        add_solutions = _add_scatter_3d if len(goals) == 3 else _add_scatter_2d
        add_solutions(figure, results, labels)
        height = 560
        subtitle = f'{len(front)} non dominated solutions · colour is the generation where each was found'
    else:
        _add_parallel_coordinates(figure, results, labels)
        height = 520
        subtitle = f'{len(front)} non dominated solutions · darker lines are better compromises'
    new_layout(figure, title or 'Pareto front', subtitle, height)
    figure.update_layout(margin=dict(t=84))  # No legend: the plot can start higher.
    return figure


def _hover(results: Results) -> List[str]:
    names = [name for name, _ in objectives(results)]
    params = param_columns(results)
    texts = list()
    for _, row in results.pareto_front_dataframe.iterrows():
        generation = int(row['generation'])
        scores = '<br>'.join(f'{name} = {number(row[name])}' for name in names)
        genes = genes_text({param: row[param] for param in params})
        texts.append(f'<b>Generation {generation}</b><br>{scores}<br><br>{genes}')
    return texts


def _solutions_style(results: Results, size: float) -> dict:
    generations = results.pareto_front_dataframe['generation']
    marker = dict(size=size, color=generations, colorscale=SEQUENTIAL, colorbar=COLORBAR,
                  line=dict(width=1, color='white'))
    return dict(mode='markers', marker=marker, text=_hover(results), hovertemplate='%{text}<extra></extra>',
                name='Solutions', showlegend=False)


def _best_style(size: float) -> dict:
    marker = dict(size=size, color=AMBER, line=dict(width=2, color='white'))
    return dict(mode='markers+text', marker=marker, text=['Best compromise'], textfont=dict(size=13, color=INK),
                hoverinfo='skip', showlegend=False)


def _add_scatter_2d(figure: go.Figure, results: Results, labels: List[str]) -> None:
    front = results.pareto_front_dataframe
    x, y = (front[name] for name, _ in objectives(results))
    order = np.argsort(x.to_numpy(), kind='stable')
    figure.add_trace(go.Scatter(x=x.iloc[order], y=y.iloc[order], mode='lines', hoverinfo='skip',
                                line=dict(color=GRAY, width=1), name='Front', showlegend=False))
    figure.add_trace(go.Scatter(x=x, y=y, **_solutions_style(results, size=9)))
    best = dict(x=[x.iloc[0]], y=[y.iloc[0]])  # The first row is the best compromise.
    figure.add_trace(go.Scatter(**best, textposition='top right', cliponaxis=False, **_best_style(size=15)))
    figure.update_xaxes(title_text=labels[0])
    figure.update_yaxes(title_text=labels[1])


def _add_scatter_3d(figure: go.Figure, results: Results, labels: List[str]) -> None:
    front = results.pareto_front_dataframe
    x, y, z = (front[name] for name, _ in objectives(results))
    figure.add_trace(go.Scatter3d(x=x, y=y, z=z, **_solutions_style(results, size=5)))
    best = dict(x=[x.iloc[0]], y=[y.iloc[0]], z=[z.iloc[0]])  # The first row is the best compromise.
    figure.add_trace(go.Scatter3d(**best, textposition='top center', **_best_style(size=9)))
    camera = dict(eye=dict(x=2.0, y=1.8, z=1.0))
    scene = dict(xaxis_title=labels[0], yaxis_title=labels[1], zaxis_title=labels[2], aspectmode='cube', camera=camera)
    figure.update_layout(scene=scene, margin=dict(l=10, r=10, t=84, b=10))


def _add_parallel_coordinates(figure: go.Figure, results: Results, labels: List[str]) -> None:
    front = results.pareto_front_dataframe
    rank = np.arange(len(front), 0, -1)  # The front is sorted from the best to the worst compromise.
    dimensions = list()
    for (name, direction), label in zip(objectives(results), labels):
        low = float(front[name].min())
        high = float(front[name].max())
        if high == low:
            high = low + 1.0
        best_at_the_top = [high, low] if direction == 'minimize' else [low, high]
        dimensions.append(dict(label=label, values=front[name], range=best_at_the_top))
    line = dict(color=rank, colorscale=SEQUENTIAL, showscale=False)
    figure.add_trace(go.Parcoords(dimensions=dimensions, line=line, labelfont=dict(size=12, color=INK),
                                  tickfont=dict(size=11, color=MUTED)))
    figure.update_layout(margin=dict(l=90, r=90, t=120, b=40))
