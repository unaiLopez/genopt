"""The family tree of the chosen solution, which can be played generation by generation."""
import math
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
MAX_SLIDER_LABELS = 10
DECIMALS = 2  # Coordinates are rounded to what is visible: the animation frames repeat them many times.
LINE_GRAY = '#D1D5DB'
SYMBOLS = {'random': 'circle', 'crossover': 'diamond', 'mutation': 'square', 'local search': 'triangle-up'}
FRAME_MS = 400  # No tweening: plotly makes entering points fly in from the corner of the plot.


class Layer(NamedTuple):
    """A trace whose points appear when their `born` generation is reached."""
    trace: go.Scatter
    x: np.ndarray
    y: np.ndarray
    born: np.ndarray


def evolution_tree(results: Results, animate: bool = True, title: Optional[str] = None) -> go.Figure:
    nodes = [] if results.genealogy is None else results.genealogy.ancestors(results.best_id)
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
    born = {node.id: node.generation for node in nodes}
    parents = {node.id: node.parents for node in nodes}
    y = layered_layout(born, parents)
    layers = _build_layers(nodes, lineage, quality, y, results)
    for layer in layers:
        figure.add_trace(layer.trace)
    _add_legend_entries(figure)
    generations = sorted(set(born.values()))
    first = generations[0]
    last = generations[-1]
    subtitle = (f'Ancestry of the chosen solution · {len(nodes)} solutions over {last - first + 1} generations · '
                'darker is fitter')
    new_layout(figure, title or 'Evolution tree', subtitle, height=640 if animate else 560)
    top = max(abs(node_y) for node_y in y.values()) + 1.5
    figure.update_xaxes(title_text='Generation', range=[first - 0.7, last + 0.7], showgrid=False)
    figure.update_yaxes(visible=False, range=[-top, top])
    figure.update_layout(hovermode='closest')
    if animate and len(generations) > 1:
        _add_animation(figure, layers, generations)
    return figure


def _quality(nodes: Sequence[Node], results: Results) -> Dict[int, float]:
    """Higher is fitter. Several objectives: mean of the objectives, each scaled from 0 (worst) to 1 (best)."""
    fitnesses = [node.fitness for node in nodes]
    scores = np.array(fitnesses, dtype=float).reshape(len(nodes), -1)
    scaled = np.full(scores.shape, -1.0)  # A score that is not finite is worse than any other.
    for k, (_, direction) in enumerate(objectives(results)):
        is_finite = np.isfinite(scores[:, k])
        if not is_finite.any():
            continue
        finite = scores[is_finite, k]
        if direction == 'minimize':
            finite = -finite
        low = finite.min()
        span = finite.max() - low
        scaled[is_finite, k] = (finite - low) / (span if span > 0 else 1.0)
    return {node.id: quality for node, quality in zip(nodes, scaled.mean(axis=1))}


def _main_lineage(nodes: Sequence[Node], best_id: int, quality: Dict[int, float]) -> List[int]:
    """From the chosen solution back to its oldest ancestor, always following the better parent."""
    by_id = {node.id: node for node in nodes}
    lineage = [best_id]
    while True:
        oldest = by_id[lineage[-1]]
        known_parents = [parent for parent in oldest.parents if parent in by_id]
        if not known_parents:
            return lineage[::-1]
        lineage.append(max(known_parents, key=quality.get))


def _most_relevant(nodes: Sequence[Node], lineage: Sequence[int], cap: int) -> List[Node]:
    """The main lineage and then the nodes closest to it (breadth first), at most `cap` nodes, oldest first."""
    if len(nodes) <= cap:
        return list(nodes)
    by_id = {node.id: node for node in nodes}
    parents: Dict[int, List[int]] = {node.id: [] for node in nodes}
    children: Dict[int, List[int]] = {node.id: [] for node in nodes}
    for node in nodes:
        for parent in node.parents:
            if parent in by_id:
                parents[node.id].append(parent)
                children[parent].append(node.id)
    kept = set(lineage)
    queue = deque(lineage)
    while queue and len(kept) < cap:
        node_id = queue.popleft()
        for neighbour in parents[node_id] + children[node_id]:
            if neighbour not in kept and len(kept) < cap:
                kept.add(neighbour)
                queue.append(neighbour)
    return [node for node in nodes if node.id in kept]


def _hover(node: Node, results: Results) -> str:
    fitness = node.fitness if isinstance(node.fitness, (tuple, list)) else [node.fitness]
    names = [name for name, _ in objectives(results)]
    scores = '<br>'.join(f'{name} = {number(value)}' for name, value in zip(names, fitness))
    return f'<b>Generation {node.generation}</b> · {node.origin}<br>{scores}<br><br>{genes_text(node.genes)}'


def _build_layers(nodes: Sequence[Node], lineage: Sequence[int], quality: Dict[int, float], y: Dict[int, float],
                  results: Results) -> List[Layer]:
    by_id = {node.id: node for node in nodes}
    lineage_pairs = set(zip(lineage, lineage[1:]))
    lineage_edges = []
    other_edges = []
    for node in nodes:
        for parent in node.parents:
            if parent in by_id:
                edges = lineage_edges if (parent, node.id) in lineage_pairs else other_edges
                edges.append((by_id[parent], node))
    layers = [_edge_layer(other_edges, y, color=LINE_GRAY, width=1),
              _edge_layer(lineage_edges, y, color=AMBER, width=3.5)]

    percentile = _percentiles([node.id for node in nodes], quality)
    on_lineage = set(lineage)
    for origin, symbol in SYMBOLS.items():
        group = [node for node in nodes if node.origin == origin and node.id not in on_lineage]
        if group:
            colors = [percentile[node.id] for node in group]
            marker = dict(symbol=symbol, size=9, color=colors, colorscale=SEQUENTIAL, cmin=0, cmax=1,
                          line=dict(width=1, color='white'), showscale=False)
            layers.append(_node_layer(group, y, results, marker))
    marker = dict(symbol='circle', size=13, color=AMBER, line=dict(width=2, color='white'))
    layers.append(_node_layer([by_id[node_id] for node_id in lineage], y, results, marker))
    return layers


def _percentiles(node_ids: List[int], quality: Dict[int, float]) -> Dict[int, float]:
    """The rank of each node by quality, from 0 (the worst) to 1 (the best)."""
    order = np.argsort([quality[node_id] for node_id in node_ids])
    last = max(1, len(node_ids) - 1)
    return {node_ids[index]: rank / last for rank, index in enumerate(order)}


def _edge_layer(edges: Sequence[tuple], y: Dict[int, float], color: str, width: float) -> Layer:
    line_x = []
    line_y = []
    for parent, child in edges:
        line_x += [parent.generation, child.generation, np.nan]  # The NaN separates the edges.
        line_y += [y[parent.id], y[child.id], np.nan]
    line_x = np.array(line_x, dtype=float)
    line_y = np.array(line_y, dtype=float)
    born = np.repeat([child.generation for _, child in edges], 3)
    trace = go.Scatter(x=line_x, y=line_y, mode='lines', line=dict(color=color, width=width), hoverinfo='skip',
                       showlegend=False)
    return Layer(trace, line_x, line_y, born)


def _node_layer(group: Sequence[Node], y: Dict[int, float], results: Results, marker: dict) -> Layer:
    born = np.array([node.generation for node in group], dtype=float)
    group_y = np.array([y[node.id] for node in group])
    texts = [_hover(node, results) for node in group]
    trace = go.Scatter(x=born, y=group_y, mode='markers', marker=marker, text=texts,
                       hovertemplate='%{text}<extra></extra>', showlegend=False)
    return Layer(trace, born, group_y, born)


def _add_legend_entries(figure: go.Figure) -> None:
    """
    Legend: marker shape is the origin of a solution (the real nodes are coloured by fitness, so they cannot show it).
    """
    for origin, symbol in SYMBOLS.items():
        figure.add_trace(go.Scatter(x=[None], y=[None], mode='markers', name=origin.capitalize(),
                                    marker=dict(symbol=symbol, size=9, color=GRAY)))
    figure.add_trace(go.Scatter(x=[None], y=[None], mode='markers', name='Main lineage',
                                marker=dict(size=11, color=AMBER)))


def _add_animation(figure: go.Figure, layers: Sequence[Layer], generations: List[int]) -> None:
    levels = _frame_levels(generations)
    figure.frames = [_frame(layers, level) for level in levels]

    jump = _animation_options(duration=0)
    play = dict(_animation_options(duration=FRAME_MS), fromcurrent=False)
    buttons = [dict(label='▶ Play', method='animate', args=[None, play]),
               dict(label='❚❚ Pause', method='animate', args=[[None], jump])]
    menu = dict(type='buttons', direction='left', x=0, xanchor='left', y=-0.2, yanchor='top', pad=dict(t=0, r=10),
                bgcolor='white', bordercolor=LINE_GRAY, borderwidth=1, font=dict(size=12, color=INK), buttons=buttons)

    steps = []
    labelled_every = math.ceil(len(levels) / MAX_SLIDER_LABELS)
    last = len(levels) - 1
    for i, level in enumerate(levels):
        is_labelled = i % labelled_every == 0 or i == last
        steps.append(dict(method='animate', label=str(level) if is_labelled else '', args=[[str(level)], jump]))
    current_value = dict(prefix='Generation: ', font=dict(size=12, color=INK), xanchor='left')
    slider = dict(active=last, steps=steps, x=0.16, len=0.84, y=-0.2, yanchor='top', pad=dict(t=0, b=0),
                  currentvalue=current_value, font=dict(size=11, color=MUTED), tickcolor=LINE_GRAY,
                  bordercolor=LINE_GRAY, bgcolor='#E5E7EB', activebgcolor=INDIGO, transition=dict(duration=0),
                  minorticklen=0)
    figure.update_layout(updatemenus=[menu], sliders=[slider], margin=dict(b=130))


def _frame_levels(generations: List[int]) -> List[int]:
    """At most MAX_FRAMES generations, evenly spread, with the first and the last one."""
    count = min(MAX_FRAMES, len(generations))
    indexes = np.linspace(0, len(generations) - 1, count).round().astype(int)
    return [generations[index] for index in np.unique(indexes)]


def _animation_options(duration: int) -> dict:
    return dict(frame=dict(duration=duration, redraw=False), transition=dict(duration=0), mode='immediate')


def _frame(layers: Sequence[Layer], level: int) -> go.Frame:
    """
    The points born up to `level`, rounded. Every frame is complete, so the slider can jump forwards or backwards.
    """
    data = []
    for layer in layers:
        is_shown = layer.born <= level
        data.append(go.Scatter(x=_compact(layer.x[is_shown]), y=_compact(layer.y[is_shown])))
    return go.Frame(name=str(level), traces=list(range(len(layers))), data=data)


def _compact(values: np.ndarray) -> List[Optional[float]]:
    """Rounded values as short JSON numbers: whole numbers without a decimal point, NaN as None (a gap)."""
    return [None if np.isnan(value) else _short_number(value) for value in values]


def _short_number(value: float) -> float:
    if value == round(value):
        return int(value)
    return round(float(value), DECIMALS)
