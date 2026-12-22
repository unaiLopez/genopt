"""The family tree of the chosen solution, which can be played generation by generation."""
from collections import deque
from typing import Dict, List, NamedTuple, Optional, Sequence

import numpy as np
import plotly.graph_objects as go

from genopt.genealogy import Node
from genopt.results import Results
from genopt.visualization.common import genes_text, number, objectives
from genopt.visualization.theme import AMBER, GRAY, INDIGO, INK, MUTED, SEQUENTIAL, new_layout
from genopt.visualization.tree import layered_layout

MAX_NODES = 1_500
MAX_FRAMES = 20
DECIMALS = 2  # Coordinates are rounded to what is visible: the animation frames repeat them many times.
SYMBOLS = {'random': 'circle', 'crossover': 'diamond', 'mutation': 'square', 'local search': 'triangle-up'}
FRAME_MS = 400  # No tweening: plotly makes entering points fly in from the corner of the plot.


class Layer(NamedTuple):
    """A trace whose points appear when their `born` generation is reached."""
    trace: go.Scatter
    x: np.ndarray
    y: np.ndarray
    born: np.ndarray


def evolution_tree(results: Results, animate: bool = True, title: Optional[str] = None) -> go.Figure:
    nodes = results.genealogy.ancestors(results.best_id) if results.genealogy is not None and results.best_id is not None else []
    figure = go.Figure()
    if not nodes:
        figure.add_annotation(text='No genealogy to show', showarrow=False, font=dict(size=14, color=MUTED))
        figure.update_xaxes(visible=False)
        figure.update_yaxes(visible=False)
        new_layout(figure, title or 'Evolution tree', 'This run has no recorded ancestry', height=360)
        return figure

    quality = _quality(nodes, results)
    lineage = _main_lineage(nodes, results.best_id, quality)
    nodes = _most_relevant(nodes, lineage, MAX_NODES)
    quality = {node.id: quality[node.id] for node in nodes}
    y = layered_layout({n.id: n.generation for n in nodes}, {n.id: n.parents for n in nodes})
    layers = _build_layers(nodes, lineage, quality, y, results)
    for layer in layers:
        figure.add_trace(layer.trace)
    _add_legend_entries(figure)
    generations = sorted({n.generation for n in nodes})
    subtitle = f'Ancestry of the chosen solution · {len(nodes)} solutions over {generations[-1] - generations[0] + 1} generations · darker is fitter'
    new_layout(figure, title or 'Evolution tree', subtitle, height=640 if animate else 560)
    height = max(abs(v) for v in y.values()) + 1.5
    figure.update_xaxes(title_text='Generation', range=[generations[0] - 0.7, generations[-1] + 0.7], showgrid=False)
    figure.update_yaxes(visible=False, range=[-height, height])
    figure.update_layout(hovermode='closest')
    if animate and len(generations) > 1:
        _add_animation(figure, layers, generations)
    return figure


def _quality(nodes: Sequence[Node], results: Results) -> Dict[int, float]:
    """Higher is fitter. Several objectives: mean of the objectives, each scaled from 0 (worst) to 1 (best)."""
    sign = np.array([1.0 if direction == 'maximize' else -1.0 for _, direction in objectives(results)])
    scores = np.array([node.fitness for node in nodes], dtype=float).reshape(len(nodes), -1) * sign
    scores = np.where(np.isnan(scores), -np.inf, scores)
    finite = np.where(np.isfinite(scores), scores, np.nan)
    valid = np.isfinite(finite)
    low = np.where(valid, finite, np.inf).min(axis=0)  # a column without any finite value stays at +-inf ...
    high = np.where(valid, finite, -np.inf).max(axis=0)
    low, high = np.where(valid.any(axis=0), low, 0.0), np.where(valid.any(axis=0), high, 0.0)  # ... so use 0 instead
    span = np.where(high > low, high - low, 1.0)
    scaled = np.where(np.isfinite(scores), (scores - low) / span, -1.0)
    return dict(zip((node.id for node in nodes), scaled.mean(axis=1)))


def _main_lineage(nodes: Sequence[Node], best_id: int, quality: Dict[int, float]) -> List[int]:
    """From the chosen solution back to its oldest ancestor, always following the better parent."""
    by_id = {node.id: node for node in nodes}
    lineage = [best_id]
    while True:
        known = [p for p in by_id[lineage[-1]].parents if p in by_id]
        if not known:
            return lineage[::-1]
        lineage.append(max(known, key=lambda p: quality[p]))


def _most_relevant(nodes: Sequence[Node], lineage: Sequence[int], cap: int) -> List[Node]:
    """The main lineage and then the nodes closest to it (breadth first), at most `cap` nodes, oldest first."""
    if len(nodes) <= cap:
        return list(nodes)
    by_id = {node.id: node for node in nodes}
    neighbours: Dict[int, List[int]] = {node.id: [p for p in node.parents if p in by_id] for node in nodes}
    for node in nodes:
        for parent in neighbours[node.id].copy():
            neighbours[parent].append(node.id)
    kept, queue = set(lineage), deque(lineage)
    while queue and len(kept) < cap:
        for neighbour in neighbours[queue.popleft()]:
            if neighbour not in kept and len(kept) < cap:
                kept.add(neighbour)
                queue.append(neighbour)
    return [node for node in nodes if node.id in kept]


def _hover(node: Node, results: Results) -> str:
    fitness = node.fitness if isinstance(node.fitness, (tuple, list)) else [node.fitness]
    scores = '<br>'.join(f'{name} = {number(value)}' for (name, _), value in zip(objectives(results), fitness))
    return f'<b>Generation {node.generation}</b> · {node.origin}<br>{scores}<br><br>{genes_text(node.genes)}'


def _build_layers(nodes: Sequence[Node], lineage: Sequence[int], quality: Dict[int, float], y: Dict[int, float], results: Results) -> List[Layer]:
    ranks = np.argsort(np.argsort([quality[n.id] for n in nodes]))
    percentile = dict(zip((n.id for n in nodes), ranks / max(1, len(nodes) - 1)))
    on_lineage = set(lineage)
    by_id = {n.id: n for n in nodes}
    edges = [(by_id[p], n) for n in nodes for p in n.parents if p in by_id]
    lineage_pairs = set(zip(lineage, lineage[1:]))
    lineage_edges = [(p, n) for p, n in edges if (p.id, n.id) in lineage_pairs]
    layers = [_edge_layer([e for e in edges if (e[0].id, e[1].id) not in lineage_pairs], y, color='#D1D5DB', width=1),
              _edge_layer(lineage_edges, y, color=AMBER, width=3.5)]
    for origin, symbol in SYMBOLS.items():
        group = [n for n in nodes if n.origin == origin and n.id not in on_lineage]
        if group:
            marker = dict(symbol=symbol, size=9, color=[percentile[n.id] for n in group], colorscale=SEQUENTIAL, cmin=0, cmax=1,
                          line=dict(width=1, color='white'), showscale=False)
            layers.append(_node_layer(group, y, results, marker))
    marker = dict(symbol='circle', size=13, color=AMBER, line=dict(width=2, color='white'))
    layers.append(_node_layer([by_id[i] for i in lineage], y, results, marker))
    return layers


def _edge_layer(edges: Sequence[tuple], y: Dict[int, float], color: str, width: float) -> Layer:
    x = np.full(3 * len(edges), np.nan)
    ys = np.full(3 * len(edges), np.nan)
    born = np.repeat([child.generation for _, child in edges], 3)
    for i, (parent, child) in enumerate(edges):
        x[3 * i: 3 * i + 2], ys[3 * i: 3 * i + 2] = [parent.generation, child.generation], [y[parent.id], y[child.id]]
    trace = go.Scatter(x=x, y=ys, mode='lines', line=dict(color=color, width=width), hoverinfo='skip', showlegend=False)
    return Layer(trace, x, ys, born)


def _node_layer(group: Sequence[Node], y: Dict[int, float], results: Results, marker: dict) -> Layer:
    x = np.array([n.generation for n in group], dtype=float)
    ys = np.array([y[n.id] for n in group])
    trace = go.Scatter(x=x, y=ys, mode='markers', marker=marker, text=[_hover(n, results) for n in group],
                       hovertemplate='%{text}<extra></extra>', showlegend=False)
    return Layer(trace, x, ys, x)


def _add_legend_entries(figure: go.Figure) -> None:
    """Legend: marker shape is the origin of a solution (the real nodes are coloured by fitness, so they cannot show it)."""
    for origin, symbol in SYMBOLS.items():
        figure.add_trace(go.Scatter(x=[None], y=[None], mode='markers', name=origin.capitalize(),
                                    marker=dict(symbol=symbol, size=9, color=GRAY)))
    figure.add_trace(go.Scatter(x=[None], y=[None], mode='markers', name='Main lineage', marker=dict(size=11, color=AMBER)))


def _add_animation(figure: go.Figure, layers: Sequence[Layer], generations: List[int]) -> None:
    levels = sorted({generations[i] for i in np.unique(np.linspace(0, len(generations) - 1, min(MAX_FRAMES, len(generations))).round().astype(int))})
    figure.frames = [_frame(layers, level) for level in levels]
    play = dict(frame=dict(duration=FRAME_MS, redraw=False), transition=dict(duration=0),
                mode='immediate', fromcurrent=False)
    pause = dict(frame=dict(duration=0, redraw=False), transition=dict(duration=0), mode='immediate')
    every = -(-len(levels) // 10)
    steps = [dict(method='animate', label=str(level) if i % every == 0 or i == len(levels) - 1 else '',
                  args=[[str(level)], dict(frame=dict(duration=0, redraw=False), transition=dict(duration=0), mode='immediate')])
             for i, level in enumerate(levels)]
    figure.update_layout(
        updatemenus=[dict(type='buttons', direction='left', x=0, xanchor='left', y=-0.2, yanchor='top', pad=dict(t=0, r=10),
                          bgcolor='white', bordercolor='#D1D5DB', borderwidth=1, font=dict(size=12, color=INK),
                          buttons=[dict(label='▶ Play', method='animate', args=[None, play]),
                                   dict(label='❚❚ Pause', method='animate', args=[[None], pause])])],
        sliders=[dict(active=len(levels) - 1, steps=steps, x=0.16, len=0.84, y=-0.2, yanchor='top', pad=dict(t=0, b=0),
                      currentvalue=dict(prefix='Generation: ', font=dict(size=12, color=INK), xanchor='left'),
                      font=dict(size=11, color=MUTED), tickcolor='#D1D5DB', bordercolor='#D1D5DB', bgcolor='#E5E7EB', activebgcolor=INDIGO,
                      transition=dict(duration=0), minorticklen=0)])
    figure.update_layout(margin=dict(b=130))


def _frame(layers: Sequence[Layer], level: int) -> go.Frame:
    """
    The points born up to `level`, rounded. Every frame is complete, so the slider can jump forwards or backwards.
    """
    data = []
    for layer in layers:
        shown = layer.born <= level
        data.append(go.Scatter(x=_compact(layer.x[shown]), y=_compact(layer.y[shown])))
    return go.Frame(name=str(level), traces=list(range(len(layers))), data=data)


def _compact(values: np.ndarray) -> List[Optional[float]]:
    """Rounded values as short JSON numbers: whole numbers without a decimal point, NaN as None (a gap)."""
    return [None if np.isnan(v) else int(v) if v == round(v) else round(float(v), DECIMALS) for v in values]
