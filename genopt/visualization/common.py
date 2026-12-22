"""Helpers shared by the figures: what was optimized and how to print it."""
from typing import Any, List, Tuple

import plotly.graph_objects as go

from genopt.results import Results


def objectives(results: Results) -> List[Tuple[str, str]]:
    """(score name, 'minimize' | 'maximize') of every objective."""
    directions = [results.direction] if isinstance(results.direction, str) else results.direction
    return list(zip(results.score_names, directions))


def objective_label(name: str, direction: str) -> str:
    return f'{name} ({direction})'


def number(value: Any) -> str:
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    return f'{value:.4g}' if is_number else str(value)


def genes_text(genes: dict, limit: int = 8) -> str:
    """'name = value' lines, at most `limit` of them (long genomes end with an ellipsis)."""
    lines = [f'{name} = {number(value)}' for name, value in list(genes.items())[:limit]]
    if len(genes) > limit:
        lines.append('…')
    return '<br>'.join(lines)


def param_columns(results: Results) -> List[str]:
    """Names of the params, in the best solution of the run."""
    return list(results.best_individual or {})


def whole_generation_ticks(figure: go.Figure, generations) -> None:
    """Short runs get a tick per generation instead of fractions (a single generation is centered)."""
    low = generations.min()
    high = generations.max()
    if high == low:
        figure.update_xaxes(tickvals=[low], range=[low - 1, high + 1], tickformat='d')
    elif high - low <= 8:
        figure.update_xaxes(dtick=1, tickformat='d')


def decade_ticks(figure: go.Figure, **selector) -> None:
    """Logarithmic axes get one labelled tick per power of ten (the default also labels 2 and 5, which is noisy)."""
    figure.update_yaxes(type='log', dtick=1, **selector)
