"""The non dominated solutions of a multiple objective run."""
from typing import List, Optional

import numpy as np
import plotly.graph_objects as go

from genopt.results import Results
from genopt.visualization.common import genes_text, number, objective_label, objectives, param_columns
from genopt.visualization.theme import AMBER, GRAY, INK, SEQUENTIAL, new_layout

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
        _add_scatter(figure, results, labels)
        subtitle = f'{len(front)} non dominated solutions · colour is the generation where each was found'
    else:
        _add_parallel_coordinates(figure, results, labels)
        subtitle = f'{len(front)} non dominated solutions · darker lines are better compromises'
    new_layout(figure, title or 'Pareto front', subtitle, height=560 if len(goals) <= 3 else 520)
    figure.update_layout(margin=dict(t=84))  # No legend: the plot can start higher.
    return figure


def _hover(results: Results) -> List[str]:
    front, names = results.pareto_front_dataframe, [name for name, _ in objectives(results)]
    params = param_columns(results)
    texts = list()
    for _, row in front.iterrows():
        scores = '<br>'.join(f'{name} = {number(row[name])}' for name in names)
        texts.append(f'<b>Generation {int(row["generation"])}</b><br>{scores}<br><br>{genes_text({p: row[p] for p in params})}')
    return texts


def _add_scatter(figure: go.Figure, results: Results, labels: List[str]) -> None:
    front, names = results.pareto_front_dataframe, [name for name, _ in objectives(results)]
    coordinates = [front[name] for name in names]
    hover = _hover(results)
    keys = ['x', 'y', 'z'][:len(names)]
    three_dimensional = len(names) == 3
    trace_type = go.Scatter3d if three_dimensional else go.Scatter
    if not three_dimensional:
        order = np.argsort(coordinates[0].to_numpy(), kind='stable')
        figure.add_trace(go.Scatter(x=coordinates[0].iloc[order], y=coordinates[1].iloc[order], mode='lines', hoverinfo='skip',
                                    line=dict(color=GRAY, width=1), name='Front', showlegend=False))
    marker = dict(size=5 if three_dimensional else 9, color=front['generation'], colorscale=SEQUENTIAL, colorbar=COLORBAR,
                  line=dict(width=1, color='white'))
    figure.add_trace(trace_type(**dict(zip(keys, coordinates)), mode='markers', marker=marker, text=hover,
                                hovertemplate='%{text}<extra></extra>', name='Solutions', showlegend=False))
    best = {key: [coordinate.iloc[0]] for key, coordinate in zip(keys, coordinates)}  # The first row is the best compromise.
    best_marker = dict(size=9 if three_dimensional else 15, color=AMBER, line=dict(width=2, color='white'))
    extra = dict(textposition='top center') if three_dimensional else dict(textposition='top right', cliponaxis=False)
    figure.add_trace(trace_type(**best, mode='markers+text', marker=best_marker, text=['Best compromise'], textfont=dict(size=13, color=INK),
                                hoverinfo='skip', showlegend=False, **extra))
    if three_dimensional:
        figure.update_layout(scene=dict(xaxis_title=labels[0], yaxis_title=labels[1], zaxis_title=labels[2], aspectmode='cube', domain=dict(x=[0.08, 1.0], y=[0, 1]),
                                        camera=dict(eye=dict(x=1.5, y=1.35, z=0.8))), margin=dict(l=40, r=20, t=84, b=20))
    else:
        figure.update_xaxes(title_text=labels[0])
        figure.update_yaxes(title_text=labels[1])


def _add_parallel_coordinates(figure: go.Figure, results: Results, labels: List[str]) -> None:
    front, goals = results.pareto_front_dataframe, objectives(results)
    rank = np.arange(len(front), 0, -1)  # The front is sorted from the best to the worst compromise.
    dimensions = list()
    for (name, direction), label in zip(goals, labels):
        low, high = float(front[name].min()), float(front[name].max())
        high = high if high > low else low + 1.0
        dimensions.append(dict(label=label, values=front[name], range=[high, low] if direction == 'minimize' else [low, high]))
    figure.add_trace(go.Parcoords(dimensions=dimensions, line=dict(color=rank, colorscale=SEQUENTIAL, showscale=False),
                                  labelfont=dict(size=12, color=INK), tickfont=dict(size=11, color='#6B7280')))
    figure.update_layout(margin=dict(l=90, r=90, t=120, b=40))
