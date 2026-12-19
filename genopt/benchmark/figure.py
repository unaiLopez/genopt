"""Barplot of the benchmark: the 0-100 score of every category and of the suite, with 95 % intervals and random search."""
from genopt.benchmark.report import build_report

SUBTITLE = 'Score 0–100 · each +12.5 points is 10× less error · marker = random search · bars show 95 % CI over seeds'
BAR_HEIGHT = 40


def figure(report: dict):
    """
    Plotly figure of a `report.build_report(results)`: horizontal bars of the categories (highest score first), a thin
    marker for the random search score of each one, the 95 % interval as error bars and the suite TOTAL as a separate,
    stronger amber bar at the bottom. Needs plotly (`pip install genopt[plot]`).
    """
    try:
        import plotly.graph_objects as go
        from genopt.visualization.theme import AMBER, INDIGO, INK, new_layout
    except ImportError as error:
        raise ImportError('genopt.benchmark.figure needs plotly: pip install genopt[plot]') from error

    names = sorted(report['categories'], key=lambda name: -report['categories'][name]['final'])
    rows = [(name, report['categories'][name]) for name in names]
    total = report['suite']
    order = names + [' ', 'TOTAL']  # The blank row separates the total from the categories.

    def error_bars(entries, color):
        intervals = [entry['final_interval'] for entry in entries]
        if all(interval is None for interval in intervals):
            return None
        up = [0 if i is None else max(i[1] - entry['final'], 0) for i, entry in zip(intervals, entries)]
        down = [0 if i is None else max(entry['final'] - i[0], 0) for i, entry in zip(intervals, entries)]
        return dict(type='data', symmetric=False, array=up, arrayminus=down, color=color, thickness=1.6, width=5)

    def hover(name, entry):
        interval = entry['final_interval']
        text = f"<b>{name}</b><br>score {entry['final']:.1f}"
        text += '' if interval is None else f" [{interval[0]:.1f}, {interval[1]:.1f}]"
        return text + f"<br>random search {entry['random_search']:.1f}<extra></extra>"

    entries = [entry for _, entry in rows]
    fig = go.Figure()
    fig.add_bar(y=names, x=[e['final'] for e in entries], orientation='h', marker=dict(color=INDIGO), width=0.55,
                error_x=error_bars(entries, INK), hovertemplate=[hover(n, e) for n, e in rows], name='genopt', showlegend=False)
    fig.add_bar(y=['TOTAL'], x=[total['final']], orientation='h', marker=dict(color=AMBER), width=0.7,
                error_x=error_bars([total], INK), hovertemplate=[hover('TOTAL', total)], name='total', showlegend=False)
    markers = rows + [('TOTAL', total)]
    fig.add_scatter(y=[n for n, _ in markers], x=[e['random_search'] for _, e in markers], mode='markers', name='random search', showlegend=False,
                    marker=dict(symbol='line-ns', size=24, color=INK, line=dict(width=2.5, color=INK)), hoverinfo='skip')
    for name, entry in markers:
        interval = entry['final_interval']
        right = max(entry['final'], entry['random_search'], interval[1] if interval else 0)
        fig.add_annotation(y=name, x=right, xshift=14, text=f"<b>{entry['final']:.1f}</b>", showarrow=False, xanchor='left',
                           font=dict(size=14 if name == 'TOTAL' else 13, color=INK))
    fig.add_vline(x=50, line=dict(color='#D1D5DB', width=1, dash='dot'), layer='below')
    new_layout(fig, 'genopt benchmark', SUBTITLE, 90 + BAR_HEIGHT * len(order) + 40)
    fig.update_layout(bargap=0.25, showlegend=False, margin=dict(l=130, r=60, t=96, b=56))
    fig.update_xaxes(range=[0, 108], tickvals=[0, 25, 50, 75, 100], title_text='score (0–100)', showgrid=False)
    fig.update_yaxes(categoryorder='array', categoryarray=order, autorange='reversed', showgrid=False, tickfont=dict(size=13, color=INK),
                     ticks='outside', ticklen=10, tickcolor='white')
    return fig


def from_results(results: dict):
    """Convenience: the figure of a results dict (the JSON of a baseline)."""
    return figure(build_report(results))
