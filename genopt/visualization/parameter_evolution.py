"""How the params of the best solution changed generation by generation."""
from typing import Dict, Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from genopt.results import Results
from genopt.visualization.common import decade_ticks, param_columns, whole_generation_ticks
from genopt.visualization.theme import AMBER, INDIGO, INK, new_layout

MAX_PARAMS = 12
MAX_COLUMNS = 3


def parameter_evolution(results: Results, params: Optional[Dict[str, dict]] = None, title: Optional[str] = None) -> go.Figure:
    """`params` (the search space) is optional: it only tells which params are on a log scale."""
    names = param_columns(results)[:MAX_PARAMS]
    table = results.best_per_generation_dataframe.sort_values('generation', kind='stable')
    columns = min(len(names), MAX_COLUMNS) or 1
    rows = -(-len(names) // columns) or 1
    figure = make_subplots(rows=rows, cols=columns, subplot_titles=names, vertical_spacing=0.18 / rows ** 0.5, horizontal_spacing=0.09)
    for i, name in enumerate(names):
        _add_param(figure, table, name, i // columns + 1, i % columns + 1, log=bool((params or {}).get(name, {}).get('log')))
    _left_align_subplot_titles(figure, rows, columns)
    shown = len(names) if len(param_columns(results)) <= MAX_PARAMS else f'the first {MAX_PARAMS} of {len(param_columns(results))}'
    new_layout(figure, title or 'Parameter evolution', f'Params of the best solution found so far · {shown} params', height=190 + 210 * rows)
    figure.update_layout(showlegend=False, hovermode='x unified')
    figure.update_xaxes(title_text='Generation', row=rows)
    whole_generation_ticks(figure, table['generation'])
    return figure


def _add_param(figure: go.Figure, table: pd.DataFrame, name: str, row: int, col: int, log: bool) -> None:
    values = table[name]
    categorical = not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values)
    values = values.astype(str) if categorical else values
    generations = table['generation']
    figure.add_trace(go.Scatter(x=generations, y=values, mode='lines', line=dict(color=INDIGO, width=2, shape='hv'), name=name), row=row, col=col)
    figure.add_trace(go.Scatter(x=generations.iloc[[-1]], y=values.iloc[[-1]], mode='markers', hoverinfo='skip',
                                marker=dict(size=9, color=AMBER, line=dict(width=2, color='white'))), row=row, col=col)
    if categorical:
        figure.update_yaxes(type='category', categoryorder='array', categoryarray=list(dict.fromkeys(values)), row=row, col=col)
    elif log:
        decade_ticks(figure, row=row, col=col)


def _left_align_subplot_titles(figure: go.Figure, rows: int, columns: int) -> None:
    for annotation, (row, col) in zip(figure.layout.annotations, ((r, c) for r in range(1, rows + 1) for c in range(1, columns + 1))):
        domain = figure.get_subplot(row, col).xaxis.domain
        annotation.update(x=domain[0], xanchor='left', font=dict(size=13, color=INK))
