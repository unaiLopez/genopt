"""How the params of the best solution changed generation by generation."""
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from genopt.results import Results
from genopt.visualization.common import decade_ticks, param_columns, whole_generation_ticks
from genopt.visualization.theme import AMBER, INDIGO, INK, new_layout

MAX_PARAMS = 12
MAX_COLUMNS = 3


def parameter_evolution(results: Results, title: Optional[str] = None) -> go.Figure:
    params = param_columns(results)
    names = params[:MAX_PARAMS]
    table = results.best_per_generation_dataframe.sort_values('generation', kind='stable')
    columns = min(len(names), MAX_COLUMNS) or 1
    rows = -(-len(names) // columns) or 1
    figure = make_subplots(rows=rows, cols=columns, subplot_titles=names, vertical_spacing=0.18 / rows ** 0.5,
                           horizontal_spacing=0.09)
    for i, name in enumerate(names):
        row = i // columns + 1
        col = i % columns + 1
        _add_param(figure, table, name, row, col, log=name in results.log_params)
    _left_align_subplot_titles(figure, columns)
    shown = len(params) if len(params) <= MAX_PARAMS else f'the first {MAX_PARAMS} of {len(params)}'
    subtitle = f'Params of the best solution found so far · {shown} params'
    new_layout(figure, title or 'Parameter evolution', subtitle, height=190 + 210 * rows)
    figure.update_layout(showlegend=False, hovermode='x unified')
    figure.update_xaxes(title_text='Generation', row=rows)
    whole_generation_ticks(figure, table['generation'])
    return figure


def _add_param(figure: go.Figure, table: pd.DataFrame, name: str, row: int, col: int, log: bool) -> None:
    values = table[name]
    categorical = not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values)
    if categorical:
        values = values.astype(str)
    generations = table['generation']
    line = go.Scatter(x=generations, y=values, mode='lines', line=dict(color=INDIGO, width=2, shape='hv'), name=name)
    last_point = go.Scatter(x=generations.iloc[[-1]], y=values.iloc[[-1]], mode='markers', hoverinfo='skip',
                            marker=dict(size=9, color=AMBER, line=dict(width=2, color='white')))
    figure.add_trace(line, row=row, col=col)
    figure.add_trace(last_point, row=row, col=col)
    if categorical:
        in_order_of_appearance = list(dict.fromkeys(values))
        figure.update_yaxes(type='category', categoryorder='array', categoryarray=in_order_of_appearance, row=row,
                            col=col)
    elif log:
        decade_ticks(figure, row=row, col=col)


def _left_align_subplot_titles(figure: go.Figure, columns: int) -> None:
    for i, annotation in enumerate(figure.layout.annotations):
        subplot = figure.get_subplot(i // columns + 1, i % columns + 1)
        left, _ = subplot.xaxis.domain
        annotation.update(x=left, xanchor='left', font=dict(size=13, color=INK))
