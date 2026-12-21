"""
Charts of the benchmark: `figure` (the 0-100 score of every category with one dot per problem) and `speed_figure` (the time
genopt spends per evaluation).
"""
import math

from typing import List, Optional, Tuple


DECADE_TICKS = [0, 25, 50, 75, 100]
DECADE_LABELS = ['×1', '×10⁻²', '×10⁻⁴', '×10⁻⁶', '×10⁻⁸']  # 12.5 points = one decade.
MIN_SEEDS = 5  # Fewer seeds per problem than this get a dagger: the interval is optimistic.
ROW_HEIGHT = 50
WIDTH = 1100
GOLDEN = 0.6180339887498949
AMBER_TEXT = '#B45309'  # Amber dark enough to read as text on white.
SLOW = 0.10  # A case more than 10 % slower than the baseline is flagged.


def _import_plotly():
    try:
        import plotly.graph_objects as go
        from genopt.visualization import theme
    except ImportError as error:
        raise ImportError('genopt.benchmark.figure needs plotly: pip install genopt[plot]') from error
    return go, theme


def _muted(text: str, size: int = 12) -> str:
    return f'<span style="color:#6B7280;font-size:{size}px;font-weight:400">{text}</span>'


def _plural(count: int, word: str) -> str:
    return f'{count} {word}' + ('' if count == 1 else 's')


def _group_seeds(problems: List[dict]) -> Tuple[int, int]:
    seeds = [p['n_seeds'] for p in problems]
    return min(seeds), max(seeds)


def _jitter(count: int) -> List[float]:
    """Deterministic vertical offsets in [-0.5, 0.5]: spread by rank with the golden ratio so neighbours do not stack."""
    return [((rank * GOLDEN) % 1.0) - 0.5 for rank in range(count)]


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


def _glyph(fig, frame: '_Frame', kind: str, px: float, below: float, colors: dict) -> None:
    """One legend glyph drawn in pixels around the anchor (left edge `px`, `below` the plot)."""
    base = dict(xref='paper', yref='paper', xsizemode='pixel', ysizemode='pixel', xanchor=frame.x(px), yanchor=frame.y(below))
    if kind == 'bar':
        fig.add_shape(type='rect', x0=0, x1=24, y0=-6, y1=6, fillcolor=colors['bar'], line=dict(width=0), **base)
    elif kind == 'whisker':
        fig.add_shape(type='line', x0=0, x1=24, y0=0, y1=0, line=dict(color=colors['ink'], width=1.6), **base)
        for x in (0, 24):
            fig.add_shape(type='line', x0=x, x1=x, y0=-5, y1=5, line=dict(color=colors['ink'], width=1.6), **base)
    elif kind == 'marker':
        fig.add_shape(type='line', x0=12, x1=12, y0=-9, y1=9, line=dict(color=colors['ink'], width=2.5), **base)
    elif kind == 'dot':
        fig.add_shape(type='circle', x0=7, x1=17, y0=-5, y1=5, fillcolor=colors['dot'], opacity=0.85, line=dict(color='white', width=1.2), **base)


def figure(report: dict):
    """
    Plotly figure of a `report.build_report(results)`. One row per category (highest score first) with the mean score as a bar,
    its 95 % interval over the seeds, one dot per problem, a marker for random search with the same budget and the suite
    ('ALL') as a separate amber row. The bottom axis is the 0-100 score; the top axis says what it means (remaining error
    compared with a random point). Needs plotly (`pip install genopt[plot]`).
    """
    go, theme = _import_plotly()
    INK, MUTED, AMBER = theme.INK, theme.MUTED, theme.AMBER
    bar_color, dot_color = 'rgba(59, 76, 202, 0.42)', '#232F8F'

    categories = report['categories']
    names = sorted(categories, key=lambda name: -categories[name]['final'])
    members = {name: sorted((p, row) for p, row in report['problems'].items() if row['category'] == name) for name in names}
    total = report['suite']
    n_problems = len(report['problems'])
    n_rows = len(names)
    total_y = n_rows + 0.75
    ticktext, daggers = [], {}
    for y, name in enumerate(names):
        rows = [row for _, row in members[name]]
        seeds = _group_seeds(rows)
        detail = _plural(len(rows), 'problem')
        detail += f' · {seeds[0]} seeds' if seeds[0] == seeds[1] else f' · {seeds[0]}–{seeds[1]} seeds'
        daggers[name] = seeds[0] < MIN_SEEDS
        ticktext.append(f'<b>{name}</b><br>{_muted(detail)}')
    ticktext.append('<b>ALL</b><br>' + _muted(f'{n_problems} problems · mean of {n_rows} categories'))
    tickvals = list(range(n_rows)) + [total_y]

    left, right, top, bottom = 250, 200, 150, 190
    plot_height = int(ROW_HEIGHT * (total_y + 1.4))
    frame = _Frame(WIDTH, plot_height, left, right)

    def error_bars(entries, color):
        intervals = [entry['final_interval'] for entry in entries]
        if all(interval is None for interval in intervals):
            return None
        up = [0 if i is None else max(i[1] - e['final'], 0) for i, e in zip(intervals, entries)]
        down = [0 if i is None else max(e['final'] - i[0], 0) for i, e in zip(intervals, entries)]
        return dict(type='data', symmetric=False, array=up, arrayminus=down, color=color, thickness=1.8, width=6)

    def hover(name, entry):
        interval = entry['final_interval']
        text = f"<b>{name}</b><br>genopt {entry['final']:.1f}"
        text += '' if interval is None else f" (95 % CI {interval[0]:.1f}–{interval[1]:.1f})"
        return text + f"<br>random search {entry['random_search']:.1f}<extra></extra>"

    entries = [categories[name] for name in names]
    fig = go.Figure()
    fig.add_bar(y=list(range(n_rows)), x=[e['final'] for e in entries], orientation='h', width=0.5, marker=dict(color=bar_color),
                error_x=error_bars(entries, INK), hovertemplate=[hover(n, e) for n, e in zip(names, entries)], showlegend=False)
    fig.add_bar(y=[total_y], x=[total['final']], orientation='h', width=0.62, marker=dict(color=AMBER),
                error_x=error_bars([total], INK), hovertemplate=[hover('ALL', total)], showlegend=False)
    fig.add_scatter(y=list(range(n_rows)) + [total_y], x=[e['random_search'] for e in entries] + [total['random_search']], mode='markers',
                    showlegend=False, hoverinfo='skip', marker=dict(symbol='line-ns', size=30, color=INK, line=dict(width=2.5, color=INK)))
    dots_x, dots_y, dots_text = [], [], []
    for y, name in enumerate(names):
        rows = members[name]
        for (problem, row), offset in zip(rows, _jitter(len(rows))):
            dots_x.append(row['final'])
            dots_y.append(y + offset * 0.34)
            dots_text.append(f"<b>{problem}</b><br>genopt {row['final']:.1f}<br>random search {row['random_search']:.1f}<extra></extra>")
    fig.add_scatter(y=dots_y, x=dots_x, mode='markers', showlegend=False, hovertemplate=dots_text,
                    marker=dict(size=7.5, color=dot_color, opacity=0.8, line=dict(width=1, color='white')))
    fig.add_scatter(y=[0], x=[0], xaxis='x2', mode='markers', marker=dict(opacity=0), hoverinfo='skip', showlegend=False)  # Draws the top axis.

    # Value labels in an aligned column to the right of the plot (dots can reach 100, so labels next to the bars would collide).
    label_x = frame.x(WIDTH - right + 22)
    fig.add_annotation(xref='paper', yref='paper', x=label_x, y=frame.y(-plot_height - 6) , yanchor='bottom', xanchor='left', showarrow=False,
                       text=_muted('mean score  [95 % interval]', 12), align='left')
    for y, name in zip(tickvals, names + ['ALL']):
        entry = total if name == 'ALL' else categories[name]
        interval = entry['final_interval']
        text = f"<b>{entry['final']:.1f}</b>"
        if interval is not None:
            text += '  ' + _muted(f'[{interval[0]:.1f}, {interval[1]:.1f}]', 13)
        if daggers.get(name):
            text += '<b style="color:#B45309;font-size:18px"> †</b>'
        fig.add_annotation(xref='paper', yref='y', x=label_x, y=y, xanchor='left', yanchor='middle', showarrow=False, text=text,
                           font=dict(size=16 if name == 'ALL' else 15, color=INK))

    subtitle = f'{n_problems} problems in {n_rows} categories · higher is better · each +12.5 points = 10× less error'
    theme.new_layout(fig, f"genopt scores {total['final']:.1f} / 100", subtitle, top + plot_height + bottom)
    fig.update_layout(bargap=0, showlegend=False, margin=dict(l=left, r=right, t=top, b=bottom))
    fig.update_xaxes(range=[-2, 102], tickvals=DECADE_TICKS, title=dict(text='Score (0–100)', font=dict(size=13, color=MUTED), standoff=8),
                     showgrid=True, gridcolor='#E5E7EB', gridwidth=1, ticks='', tickfont=dict(size=14, color=INK), fixedrange=True)
    fig.update_layout(xaxis2=dict(overlaying='x', side='top', range=[-2, 102], tickvals=DECADE_TICKS, ticktext=DECADE_LABELS, showgrid=False,
                                  ticks='', tickfont=dict(size=14, color=INK), zeroline=False, showline=False, fixedrange=True,
                                  title=dict(text='Remaining error compared with a random point', font=dict(size=13, color=MUTED), standoff=10)))
    fig.update_yaxes(tickmode='array', tickvals=tickvals, ticktext=ticktext, range=[total_y + 0.7, -0.7], showgrid=False, ticks='',
                     tickfont=dict(size=15, color=INK), zeroline=False, fixedrange=True)

    # Legend row below the axis title, then the footnotes.
    colors = dict(bar=bar_color, ink=INK, dot=dot_color)
    px, line_y = 24, 92
    for kind, text in [('bar', 'genopt mean score'), ('whisker', '95 % confidence interval over seeds'),
                       ('marker', 'random search, same budget'), ('dot', 'one problem')]:
        _glyph(fig, frame, kind, px, line_y, colors)
        fig.add_annotation(xref='paper', yref='paper', x=frame.x(px + 32), y=frame.y(line_y), xanchor='left', yanchor='middle',
                           showarrow=False, text=text, font=dict(size=13, color=INK))
        px += 32 + 7.4 * len(text) + 34
    notes = []
    flagged = sorted({name for name in names if daggers[name]})
    if flagged:
        counts = sorted({_group_seeds([row for _, row in members[name]])[0] for name in flagged})
        seeds_text = f'only {counts[0]} seeds' if len(counts) == 1 else f'fewer than {MIN_SEEDS} seeds'
        notes.append(f'† {seeds_text} per problem: the interval is optimistic')
    notes.append('Equal weight per category in the total. Intervals cover seed-to-seed variation only, not the choice of problems.')
    for index, note in enumerate(notes):
        fig.add_annotation(xref='paper', yref='paper', x=frame.x(24), y=frame.y(132 + 22 * index), xanchor='left', yanchor='middle',
                           showarrow=False, text=_muted(note, 12), align='left')
    return fig


def speed_figure(report: dict, baseline: Optional[dict] = None):
    """
    Plotly figure of the speed of the optimizer itself: the microseconds per evaluation genopt spends excluding the objective,
    one row per case (fastest first) on a log axis (equal distances are equal ratios), a dashed line at the geometric mean and, with a
    `baseline` results dict, a hollow marker at the baseline value with the change. `report` is the results dict (needs `speed`).
    """
    speed = report.get('speed')
    if not speed or not speed.get('cases'):
        raise ValueError('speed_figure needs a results dict with a "speed" section: run the benchmark without --no-speed')
    go, theme = _import_plotly()
    from genopt.benchmark.speed import SPEED_CASES
    INK, MUTED, INDIGO = theme.INK, theme.MUTED, theme.INDIGO
    descriptions = {case.name: case.description for case in SPEED_CASES}
    old_cases = ((baseline or {}).get('speed') or {}).get('cases') or {}

    cases = sorted(speed['cases'], key=lambda name: speed['cases'][name]['overhead_us'])
    values = [speed['cases'][name]['overhead_us'] for name in cases]
    olds = [old_cases[name]['overhead_us'] if name in old_cases else None for name in cases]
    geo = speed['overhead_us']
    calibration_ms = speed['calibration_seconds'] * 1000
    # The axis reaches 1.5 times the slowest case (room for its label), at least 2 600 µs, and starts at 10 µs or below the fastest.
    shown = values + [old for old in olds if old is not None]
    low, high = math.log10(min(10, 0.7 * min(shown))), math.log10(max(2600, 1.5 * max(shown)))
    ticks = [tick for exponent in range(-2, 8) for tick in (10 ** exponent, 2 * 10 ** exponent, 5 * 10 ** exponent) if low <= math.log10(tick) <= high]
    ticktext = ['<b>' + (descriptions.get(name) or name) + '</b><br>' + _muted(name) for name in cases]

    left, right, top, bottom = 320, 130, 130, 190
    plot_height = ROW_HEIGHT * (len(cases) + 1)
    frame = _Frame(WIDTH, plot_height, left, right)
    fig = go.Figure()
    # Cleveland guide lines: a faint line from the axis to every dot makes the row readable without drawing a bar from a log zero.
    for index, value in enumerate(values):
        fig.add_shape(type='line', xref='x', yref='y', x0=low, x1=math.log10(value), y0=index, y1=index, line=dict(color='#D1D5DB', width=1.5), layer='below')
    fig.add_scatter(y=list(range(len(cases))), x=[math.log10(v) for v in values], mode='markers', showlegend=False,
                    marker=dict(size=14, color=INDIGO, line=dict(width=2, color='white')),
                    hovertemplate=[f'<b>{descriptions.get(n) or n}</b><br>{v:.1f} µs per evaluation<extra></extra>' for n, v in zip(cases, values)])
    if any(old is not None for old in olds):
        have = [i for i, old in enumerate(olds) if old is not None]
        fig.add_scatter(y=have, x=[math.log10(olds[i]) for i in have], mode='markers', showlegend=False, hoverinfo='skip',
                        marker=dict(size=13, symbol='circle-open', color=INK, line=dict(width=2, color=INK)))
    for index, value in enumerate(values):
        old = olds[index]
        text = '<b>' + (f'{value:.1f}' if value < 1000 else f'{value:,.0f}'.replace(',', ' ')) + ' µs</b>'
        anchor = value
        if old is not None:
            change = value / old - 1
            slow = change > SLOW
            text += '  ' + (f'<b style="color:{AMBER_TEXT}">{change * 100:+.0f} %</b>' if slow else _muted(f'{change * 100:+.0f} %', 13))
            anchor = max(value, old)
        fig.add_annotation(xref='x', yref='y', x=math.log10(anchor), y=index, xanchor='left', yanchor='middle', xshift=14, showarrow=False,
                           text=text, font=dict(size=15, color=INK), bgcolor='white', borderpad=2)
    fig.add_shape(type='line', xref='x', yref='paper', x0=math.log10(geo), x1=math.log10(geo), y0=0, y1=1, line=dict(color=INK, width=1.6, dash='dash'), layer='below')
    fig.add_annotation(xref='x', yref='paper', x=math.log10(geo), y=1, yanchor='bottom', xanchor='center', yshift=4, showarrow=False,
                       text=f'<b>typical: {geo:.0f} µs</b>', font=dict(size=14, color=INK))
    if any(old is not None for old in olds):
        fig.add_annotation(xref='paper', yref='paper', x=1, y=frame.y(-plot_height - 14), xanchor='right', yanchor='bottom', showarrow=False,
                           text=_muted('● this run   ○ baseline   (change in %)', 12))

    theme.new_layout(fig, f'genopt overhead: {geo:.0f} µs per evaluation',
                     'Time genopt spends per objective evaluation, excluding your objective · lower is better · log scale: equal distances = equal ratios',
                     top + plot_height + bottom)
    fig.update_layout(showlegend=False, margin=dict(l=left, r=right, t=top, b=bottom))
    fig.update_xaxes(range=[low, high], tickvals=[math.log10(t) for t in ticks], ticktext=[f'{t:,}'.replace(',', ' ') for t in ticks],
                     title=dict(text='Microseconds per evaluation (µs)', font=dict(size=13, color=MUTED), standoff=8), showgrid=True,
                     gridcolor='#E5E7EB', ticks='', tickfont=dict(size=14, color=INK), fixedrange=True)
    fig.update_yaxes(tickmode='array', tickvals=list(range(len(cases))), ticktext=ticktext, range=[len(cases) - 0.4, -0.6], showgrid=False, ticks='',
                     tickfont=dict(size=15, color=INK), zeroline=False, fixedrange=True)

    fig.add_shape(type='rect', xref='paper', yref='paper', xsizemode='pixel', ysizemode='pixel', xanchor=frame.x(24), yanchor=frame.y(92),
                  x0=0, x1=4, y0=-14, y1=14, fillcolor=INDIGO, line=dict(width=0))
    fig.add_annotation(xref='paper', yref='paper', x=frame.x(40), y=frame.y(92), xanchor='left', yanchor='middle', showarrow=False,
                       text=f'<b>With an objective that takes 1 ms, genopt adds about {geo / 1000 * 100:.0f} %.</b>', font=dict(size=16, color=INK))
    fig.add_annotation(xref='paper', yref='paper', x=frame.x(24), y=frame.y(138), xanchor='left', yanchor='middle', showarrow=False, align='left',
                       text=_muted(f'Absolute times depend on the machine. CI compares the value relative to a calibration workload ({calibration_ms:.0f} ms here).', 12))
    return fig

