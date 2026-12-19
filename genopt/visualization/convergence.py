"""Best score so far and the spread of the population, generation by generation."""
from typing import Optional

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from genopt.results import Results
from genopt.visualization.common import decade_ticks, number, whole_generation_ticks, objective_label, objectives
from genopt.visualization.theme import AMBER, BAND, INDIGO, new_layout

X_COLUMNS = {'generation': 'Generation', 'evaluations': 'Evaluations'}
LOG_SPAN = 1e3  # Orders of magnitude (as a ratio) from which the score axis becomes logarithmic.


def convergence(results: Results, x: str = 'generation', title: Optional[str] = None) -> go.Figure:
    if x not in X_COLUMNS:
        raise ValueError(f"x must be one of {list(X_COLUMNS)}, got {x!r}.")
    history = results.history_dataframe
    x_values = history['num_evaluations' if x == 'evaluations' else 'generation']
    goals = objectives(results)
    figure = make_subplots(rows=len(goals), cols=1, shared_xaxes=True, vertical_spacing=0.1)
    for row, (name, direction) in enumerate(goals, start=1):
        _add_objective(figure, history, x_values, name, direction, row, multiple=len(goals) > 1)
    figure.update_xaxes(title_text=X_COLUMNS[x], row=len(goals), col=1)
    if x == 'generation':
        whole_generation_ticks(figure, x_values)
    single = len(goals) == 1
    better = 'lower is better' if single and goals[0][1] == 'minimize' else 'higher is better' if single else 'best compromise so far'
    subtitle = f'Best score so far and the middle half of each population · {better}'
    new_layout(figure, title or 'Convergence', subtitle, height=470 if single else 190 + 260 * len(goals))
    figure.update_layout(margin=dict(r=96), hovermode='x unified')
    return figure


def _add_objective(figure: go.Figure, history, x_values, name: str, direction: str, row: int, multiple: bool) -> None:
    best, q25, median, q75 = (history[column] for column in (name, f'{name}_q25', f'{name}_median', f'{name}_q75'))
    first = row == 1
    traces = [
        go.Scatter(x=x_values, y=q75, mode='lines', line=dict(width=0), hoverinfo='skip', showlegend=False, legendgroup='band'),
        go.Scatter(x=x_values, y=q25, mode='lines', line=dict(width=0), fill='tonexty', fillcolor=BAND, name='Population (middle half)',
                   legendgroup='band', showlegend=first, hoverinfo='skip'),
        go.Scatter(x=x_values, y=median, mode='lines', line=dict(color=INDIGO, width=1.5, dash='dot'), name='Population median',
                   legendgroup='median', showlegend=first),
        go.Scatter(x=x_values, y=best, mode='lines', line=dict(color=INDIGO, width=2.5, shape='hv'), name='Best so far',
                   legendgroup='best', showlegend=first),
        go.Scatter(x=x_values.iloc[[-1]], y=best.iloc[[-1]], mode='markers+text', text=[number(best.iloc[-1])],
                   textposition='middle right', cliponaxis=False, textfont=dict(size=13, color='#111827'),
                   marker=dict(size=10, color=AMBER, line=dict(width=2, color='white')), hoverinfo='skip', showlegend=False),
    ]
    for trace in traces:
        figure.add_trace(trace, row=row, col=1)
    figure.update_yaxes(title_text=objective_label(name, direction) if multiple else f'{name} ({direction})', row=row, col=1)
    if _spans_orders_of_magnitude(np.concatenate([best, q25, median, q75])):
        decade_ticks(figure, row=row, col=1)


def _spans_orders_of_magnitude(values: np.ndarray) -> bool:
    values = values[np.isfinite(values)]
    return len(values) > 0 and values.min() > 0 and values.max() / values.min() > LOG_SPAN
