"""
Charts of the benchmark: `figure` (the 0-100 score of every category with one dot per problem) and `speed_figure` (the
time genopt spends per evaluation). They need plotly (`pip install genopt[plot]`).
"""
import math

from typing import Dict, List, Optional, Tuple

import plotly.graph_objects as go

from genopt.benchmark.speed import SPEED_CASES
from genopt.visualization.theme import AMBER, INDIGO, INK, MUTED, new_layout

DECADE_TICKS = [0, 25, 50, 75, 100]
DECADE_LABELS = ['×1', '×10⁻²', '×10⁻⁴', '×10⁻⁶', '×10⁻⁸']  # 12.5 points = one decade.
MIN_SEEDS = 5  # Fewer seeds per problem than this get a dagger: the interval is optimistic.
ROW_HEIGHT = 50
WIDTH = 1100
GOLDEN = 0.6180339887498949
BAR_COLOR = 'rgba(59, 76, 202, 0.42)'
DOT_COLOR = '#232F8F'
AMBER_TEXT = '#B45309'  # Amber dark enough to read as text on white.
GRID_COLOR = '#E5E7EB'
GUIDE_COLOR = '#D1D5DB'
SLOW = 0.10  # A case more than 10 % slower than the baseline is flagged.


def _muted(text: str, size: int = 12) -> str:
    return f'<span style="color:#6B7280;font-size:{size}px;font-weight:400">{text}</span>'


def _plural(count: int, word: str) -> str:
    return f'{count} {word}' if count == 1 else f'{count} {word}s'


def _jitter(count: int) -> List[float]:
    """
    Deterministic vertical offsets in [-0.5, 0.5]: spread by rank with the golden ratio so neighbours do not stack.
    """
    return [(rank * GOLDEN) % 1.0 - 0.5 for rank in range(count)]


def _thousands(value: float) -> str:
    return f'{value:,}'.replace(',', ' ')


def _axis_title(text: str, standoff: int) -> dict:
    return dict(text=text, font=dict(size=13, color=MUTED), standoff=standoff)


def _add_text(fig: go.Figure, text: str, xref: str = 'paper', yref: str = 'paper', xanchor: str = 'left',
              yanchor: str = 'middle', **options) -> None:
    fig.add_annotation(text=text, xref=xref, yref=yref, xanchor=xanchor, yanchor=yanchor, showarrow=False, **options)


class _Frame:
    """Converts pixels around the plot area to paper coordinates, so legends and notes keep their size."""

    def __init__(self, width: int, plot_height: int, left: int, right: int):
        self.plot_width = width - left - right
        self.plot_height = plot_height
        self.left = left

    def x(self, px: float) -> float:  # Pixels from the left edge of the figure.
        return (px - self.left) / self.plot_width

    def y(self, px_below: float) -> float:  # Pixels below the bottom of the plot (negative: above).
        return -px_below / self.plot_height

    def pixels_around(self, px: float, below: float) -> dict:
        """The arguments of a shape drawn in pixels around that point."""
        return dict(xref='paper', yref='paper', xsizemode='pixel', ysizemode='pixel', xanchor=self.x(px),
                    yanchor=self.y(below))


def _glyph(fig: go.Figure, kind: str, place: dict) -> None:
    """One legend glyph."""
    if kind == 'bar':
        fig.add_shape(type='rect', x0=0, x1=24, y0=-6, y1=6, fillcolor=BAR_COLOR, line=dict(width=0), **place)
    elif kind == 'whisker':
        line = dict(color=INK, width=1.6)
        fig.add_shape(type='line', x0=0, x1=24, y0=0, y1=0, line=line, **place)
        for x in (0, 24):
            fig.add_shape(type='line', x0=x, x1=x, y0=-5, y1=5, line=line, **place)
    elif kind == 'marker':
        fig.add_shape(type='line', x0=12, x1=12, y0=-9, y1=9, line=dict(color=INK, width=2.5), **place)
    elif kind == 'dot':
        border = dict(color='white', width=1.2)
        fig.add_shape(type='circle', x0=7, x1=17, y0=-5, y1=5, fillcolor=DOT_COLOR, opacity=0.85, line=border, **place)


def figure(report: dict) -> go.Figure:
    """
    Plotly figure of a `report.build_report(results)`. One row per category (highest score first) with the mean score as
    a bar, its 95 % interval over the seeds, one dot per problem, a marker for random search with the same budget and
    the suite ('ALL') as a separate amber row. The bottom axis is the 0-100 score; the top axis says what it means
    (remaining error compared with a random point).
    """
    categories = report['categories']
    names = sorted(categories, key=lambda name: -categories[name]['final'])
    problems: Dict[str, List[Tuple[str, dict]]] = {name: [] for name in names}
    for problem, row in sorted(report['problems'].items()):
        problems[row['category']].append((problem, row))
    seeds = {}
    for name in names:
        seeds[name] = [row['n_seeds'] for _, row in problems[name]]
    few_seeds = [name for name in names if min(seeds[name]) < MIN_SEEDS]

    number_of_rows = len(names)
    total_y = number_of_rows + 0.75
    positions = list(range(number_of_rows)) + [total_y]
    margin = dict(l=250, r=200, t=150, b=190)
    plot_height = int(ROW_HEIGHT * (total_y + 1.4))
    frame = _Frame(WIDTH, plot_height, margin['l'], margin['r'])

    fig = go.Figure()
    _add_score_bars(fig, names, [categories[name] for name in names], report['suite'], total_y)
    _add_problem_dots(fig, [problems[name] for name in names])
    _add_score_labels(fig, frame, frame.x(WIDTH - margin['r'] + 22), names, report, positions, few_seeds)

    number_of_problems = len(report['problems'])
    subtitle = (f'{number_of_problems} problems in {number_of_rows} categories · higher is better · '
                'each +12.5 points = 10× less error')
    title = f"genopt scores {report['suite']['final']:.1f} / 100"
    new_layout(fig, title, subtitle, height=margin['t'] + plot_height + margin['b'])
    fig.update_layout(bargap=0, showlegend=False, margin=margin)
    labels = [_category_label(name, seeds[name]) for name in names]
    labels.append('<b>ALL</b><br>' + _muted(f'{number_of_problems} problems · mean of {number_of_rows} categories'))
    _style_score_axes(fig, positions, labels)
    _add_score_legend(fig, frame)
    _add_score_notes(fig, frame, [min(seeds[name]) for name in few_seeds])
    return fig


def _category_label(name: str, seeds: List[int]) -> str:
    fewest = min(seeds)
    most = max(seeds)
    seeds_text = f'{fewest} seeds' if fewest == most else f'{fewest}–{most} seeds'
    detail = f"{_plural(len(seeds), 'problem')} · {seeds_text}"
    return f'<b>{name}</b><br>{_muted(detail)}'


def _add_score_bars(fig: go.Figure, names: List[str], entries: List[dict], total: dict, total_y: float) -> None:
    rows = list(range(len(names)))
    scores = [entry['final'] for entry in entries]
    hovers = [_score_hover(name, entry) for name, entry in zip(names, entries)]
    fig.add_bar(y=rows, x=scores, orientation='h', width=0.5, marker=dict(color=BAR_COLOR),
                error_x=_error_bars(entries), hovertemplate=hovers, showlegend=False)
    fig.add_bar(y=[total_y], x=[total['final']], orientation='h', width=0.62, marker=dict(color=AMBER),
                error_x=_error_bars([total]), hovertemplate=[_score_hover('ALL', total)], showlegend=False)
    random_scores = [entry['random_search'] for entry in entries + [total]]
    random_marker = dict(symbol='line-ns', size=30, color=INK, line=dict(width=2.5, color=INK))
    fig.add_scatter(y=rows + [total_y], x=random_scores, mode='markers', showlegend=False, hoverinfo='skip',
                    marker=random_marker)


def _error_bars(entries: List[dict]) -> Optional[dict]:
    """The 95 % intervals as distances to the mean. None if no entry has an interval."""
    if all(entry['final_interval'] is None for entry in entries):
        return None
    above = []
    below = []
    for entry in entries:
        low, high = entry['final_interval'] or (entry['final'], entry['final'])
        above.append(max(high - entry['final'], 0))
        below.append(max(entry['final'] - low, 0))
    return dict(type='data', symmetric=False, array=above, arrayminus=below, color=INK, thickness=1.8, width=6)


def _score_hover(name: str, entry: dict) -> str:
    text = f"<b>{name}</b><br>genopt {entry['final']:.1f}"
    if entry['final_interval'] is not None:
        low, high = entry['final_interval']
        text += f' (95 % CI {low:.1f}–{high:.1f})'
    return text + f"<br>random search {entry['random_search']:.1f}<extra></extra>"


def _add_problem_dots(fig: go.Figure, problems_by_row: List[List[Tuple[str, dict]]]) -> None:
    x = []
    y = []
    texts = []
    for row_y, problems in enumerate(problems_by_row):
        for (name, row), offset in zip(problems, _jitter(len(problems))):
            x.append(row['final'])
            y.append(row_y + offset * 0.34)
            scores = f"genopt {row['final']:.1f}<br>random search {row['random_search']:.1f}"
            texts.append(f'<b>{name}</b><br>{scores}<extra></extra>')
    marker = dict(size=7.5, color=DOT_COLOR, opacity=0.8, line=dict(width=1, color='white'))
    fig.add_scatter(y=y, x=x, mode='markers', showlegend=False, hovertemplate=texts, marker=marker)
    # An invisible point: plotly only draws the top axis if a trace uses it.
    fig.add_scatter(y=[0], x=[0], xaxis='x2', mode='markers', marker=dict(opacity=0), hoverinfo='skip',
                    showlegend=False)


def _add_score_labels(fig: go.Figure, frame: _Frame, x: float, names: List[str], report: dict, positions: List[float],
                      few_seeds: List[str]) -> None:
    """An aligned column to the right of the plot: dots can reach 100, so labels next to the bars would collide."""
    heading = _muted('mean score  [95 % interval]', 12)
    _add_text(fig, heading, x=x, y=frame.y(-frame.plot_height - 6), yanchor='bottom', align='left')
    entries = [report['categories'][name] for name in names]
    for y, name, entry in zip(positions, names + ['ALL'], entries + [report['suite']]):
        text = f"<b>{entry['final']:.1f}</b>"
        if entry['final_interval'] is not None:
            low, high = entry['final_interval']
            text += '  ' + _muted(f'[{low:.1f}, {high:.1f}]', 13)
        if name in few_seeds:
            text += f'<b style="color:{AMBER_TEXT};font-size:18px"> †</b>'
        size = 16 if name == 'ALL' else 15
        _add_text(fig, text, yref='y', x=x, y=y, font=dict(size=size, color=INK))


def _style_score_axes(fig: go.Figure, positions: List[float], labels: List[str]) -> None:
    shared = dict(range=[-2, 102], tickvals=DECADE_TICKS, ticks='', tickfont=dict(size=14, color=INK), fixedrange=True)
    fig.update_xaxes(title=_axis_title('Score (0–100)', 8), showgrid=True, gridcolor=GRID_COLOR, gridwidth=1,
                     **shared)
    top_axis = dict(overlaying='x', side='top', ticktext=DECADE_LABELS, showgrid=False, zeroline=False, showline=False,
                    title=_axis_title('Remaining error compared with a random point', 10), **shared)
    fig.update_layout(xaxis2=top_axis)
    lowest = positions[-1] + 0.7
    fig.update_yaxes(tickmode='array', tickvals=positions, ticktext=labels, range=[lowest, -0.7], showgrid=False,
                     ticks='', tickfont=dict(size=15, color=INK), zeroline=False, fixedrange=True)


def _add_score_legend(fig: go.Figure, frame: _Frame) -> None:
    """A row below the title of the axis."""
    items = [('bar', 'genopt mean score'), ('whisker', '95 % confidence interval over seeds'),
             ('marker', 'random search, same budget'), ('dot', 'one problem')]
    px = 24
    below = 92
    for kind, text in items:
        _glyph(fig, kind, frame.pixels_around(px, below))
        _add_text(fig, text, x=frame.x(px + 32), y=frame.y(below), font=dict(size=13, color=INK))
        px += 32 + 7.4 * len(text) + 34


def _add_score_notes(fig: go.Figure, frame: _Frame, few_seeds: List[int]) -> None:
    """`few_seeds` has the number of seeds of the categories with a dagger."""
    notes = []
    if few_seeds:
        counts = set(few_seeds)
        seeds_text = f'only {few_seeds[0]} seeds' if len(counts) == 1 else f'fewer than {MIN_SEEDS} seeds'
        notes.append(f'† {seeds_text} per problem: the interval is optimistic')
    notes.append('Equal weight per category in the total. Intervals cover seed-to-seed variation only, '
                 'not the choice of problems.')
    for index, note in enumerate(notes):
        _add_text(fig, _muted(note, 12), x=frame.x(24), y=frame.y(132 + 22 * index), align='left')


def speed_figure(report: dict, baseline: Optional[dict] = None) -> go.Figure:
    """
    Plotly figure of the speed of the optimizer itself: the microseconds per evaluation genopt spends excluding the
    objective, one row per case (fastest first) on a log axis (equal distances are equal ratios), a dashed line at the
    geometric mean and, with a `baseline` results dict, a hollow marker at the baseline value with the change. `report`
    is the results dict (needs `speed`).
    """
    speed = report.get('speed')
    if not speed or not speed.get('cases'):
        raise ValueError('speed_figure needs a results dict with a "speed" section: '
                         'run the benchmark without --no-speed')
    old_cases = ((baseline or {}).get('speed') or {}).get('cases') or {}
    overheads = {name: case['overhead_us'] for name, case in speed['cases'].items()}
    names = sorted(overheads, key=overheads.get)
    values = [overheads[name] for name in names]
    olds = [old_cases[name]['overhead_us'] if name in old_cases else None for name in names]
    known_olds = [old for old in olds if old is not None]
    typical = speed['overhead_us']
    low, high = _speed_range(values + known_olds)

    margin = dict(l=320, r=130, t=130, b=190)
    plot_height = ROW_HEIGHT * (len(names) + 1)
    frame = _Frame(WIDTH, plot_height, margin['l'], margin['r'])
    fig = go.Figure()
    _add_speed_dots(fig, names, values, olds, low)
    for index, (value, old) in enumerate(zip(values, olds)):
        _add_speed_label(fig, index, value, old)
    _add_typical_line(fig, typical)
    if known_olds:
        note = _muted('● this run   ○ baseline   (change in %)', 12)
        _add_text(fig, note, x=1, y=frame.y(-plot_height - 14), xanchor='right', yanchor='bottom')

    subtitle = ('Time genopt spends per objective evaluation, excluding your objective · lower is better · '
                'log scale: equal distances = equal ratios')
    title = f'genopt overhead: {typical:.0f} µs per evaluation'
    new_layout(fig, title, subtitle, height=margin['t'] + plot_height + margin['b'])
    fig.update_layout(showlegend=False, margin=margin)
    _style_speed_axes(fig, names, low, high)
    _add_speed_notes(fig, frame, typical, speed['calibration_seconds'] * 1000)
    return fig


def _description(name: str) -> str:
    descriptions = {case.name: case.description for case in SPEED_CASES}
    return descriptions.get(name) or name


def _speed_range(values: List[float]) -> Tuple[float, float]:
    """The log10 of the ends of the axis: every value fits, with room for the label of the largest one."""
    lowest = min(10, 0.7 * min(values))
    highest = max(2600, 1.5 * max(values))
    return math.log10(lowest), math.log10(highest)


def _add_speed_dots(fig: go.Figure, names: List[str], values: List[float], olds: List[Optional[float]],
                    low: float) -> None:
    # Cleveland guide lines: a faint line from the axis to every dot makes the row readable without drawing a bar from
    # a log zero.
    for index, value in enumerate(values):
        fig.add_shape(type='line', xref='x', yref='y', x0=low, x1=math.log10(value), y0=index, y1=index,
                      line=dict(color=GUIDE_COLOR, width=1.5), layer='below')
    rows = list(range(len(names)))
    x = [math.log10(value) for value in values]
    marker = dict(size=14, color=INDIGO, line=dict(width=2, color='white'))
    hovers = []
    for name, value in zip(names, values):
        hovers.append(f'<b>{_description(name)}</b><br>{value:.1f} µs per evaluation<extra></extra>')
    fig.add_scatter(y=rows, x=x, mode='markers', showlegend=False, marker=marker, hovertemplate=hovers)

    old_rows = [row for row in rows if olds[row] is not None]
    if old_rows:
        old_x = [math.log10(olds[row]) for row in old_rows]
        old_marker = dict(size=13, symbol='circle-open', color=INK, line=dict(width=2, color=INK))
        fig.add_scatter(y=old_rows, x=old_x, mode='markers', showlegend=False, hoverinfo='skip', marker=old_marker)


def _add_speed_label(fig: go.Figure, y: int, value: float, old: Optional[float]) -> None:
    """The value to the right of the dots and, with a baseline, its change."""
    value_text = f'{value:.1f}' if value < 1000 else _thousands(round(value))
    text = f'<b>{value_text} µs</b>'
    x = value
    if old is not None:
        change = value / old - 1
        change_text = f'{change * 100:+.0f} %'
        if change > SLOW:
            text += f'  <b style="color:{AMBER_TEXT}">{change_text}</b>'
        else:
            text += '  ' + _muted(change_text, 13)
        x = max(value, old)
    _add_text(fig, text, xref='x', yref='y', x=math.log10(x), y=y, xshift=14, font=dict(size=15, color=INK),
              bgcolor='white', borderpad=2)


def _add_typical_line(fig: go.Figure, typical: float) -> None:
    x = math.log10(typical)
    line = dict(color=INK, width=1.6, dash='dash')
    fig.add_shape(type='line', xref='x', yref='paper', x0=x, x1=x, y0=0, y1=1, line=line, layer='below')
    _add_text(fig, f'<b>typical: {typical:.0f} µs</b>', xref='x', x=x, y=1, xanchor='center', yanchor='bottom',
              yshift=4, font=dict(size=14, color=INK))


def _style_speed_axes(fig: go.Figure, names: List[str], low: float, high: float) -> None:
    ticks = []
    for exponent in range(-2, 8):
        for digit in (1, 2, 5):
            tick = digit * 10 ** exponent
            if low <= math.log10(tick) <= high:
                ticks.append(tick)
    tick_positions = [math.log10(tick) for tick in ticks]
    tick_labels = [_thousands(tick) for tick in ticks]
    fig.update_xaxes(range=[low, high], tickvals=tick_positions, ticktext=tick_labels, showgrid=True,
                     title=_axis_title('Microseconds per evaluation (µs)', 8), gridcolor=GRID_COLOR, ticks='',
                     tickfont=dict(size=14, color=INK), fixedrange=True)
    labels = [f'<b>{_description(name)}</b><br>{_muted(name)}' for name in names]
    rows = list(range(len(names)))
    fig.update_yaxes(tickmode='array', tickvals=rows, ticktext=labels, range=[len(names) - 0.4, -0.6],
                     showgrid=False, ticks='', tickfont=dict(size=15, color=INK), zeroline=False, fixedrange=True)


def _add_speed_notes(fig: go.Figure, frame: _Frame, typical: float, calibration_ms: float) -> None:
    fig.add_shape(type='rect', x0=0, x1=4, y0=-14, y1=14, fillcolor=INDIGO, line=dict(width=0),
                  **frame.pixels_around(24, 92))
    share = typical / 1000 * 100
    headline = f'<b>With an objective that takes 1 ms, genopt adds about {share:.0f} %.</b>'
    _add_text(fig, headline, x=frame.x(40), y=frame.y(92), font=dict(size=16, color=INK))
    note = ('Absolute times depend on the machine. CI compares the value relative to a calibration workload '
            f'({calibration_ms:.0f} ms here).')
    _add_text(fig, _muted(note, 12), x=frame.x(24), y=frame.y(138), align='left')
