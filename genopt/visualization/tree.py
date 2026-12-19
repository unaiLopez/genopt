"""Layered layout of the evolution tree: x is the generation, y is chosen to keep the edges from crossing."""
from typing import Dict, List, Mapping, Sequence, Tuple

SWEEPS = 3


def layered_layout(generations: Mapping[int, int], parents: Mapping[int, Sequence[int]], sweeps: int = SWEEPS) -> Dict[int, float]:
    """
    The y of every node. Nodes of a generation are ordered with the barycenter heuristic: each node is placed at the
    mean position of its parents (going forward) or of its children (going backward), a few sweeps in a row.
    Only the parents that are keys of `generations` count. Each generation is centered around 0, one unit per node.
    """
    layers: Dict[int, List[int]] = dict()
    for node_id in sorted(generations):
        layers.setdefault(generations[node_id], []).append(node_id)
    children: Dict[int, List[int]] = {node_id: [] for node_id in generations}
    known_parents = {node_id: [p for p in parents.get(node_id, ()) if p in generations] for node_id in generations}
    for node_id, node_parents in known_parents.items():
        for parent in node_parents:
            children[parent].append(node_id)

    order = sorted(layers)
    position = _positions(layers)
    for _ in range(sweeps):
        for neighbours, layer_order in ((known_parents, order), (children, order[::-1])):
            for generation in layer_order:
                layers[generation].sort(key=lambda n: _barycenter(neighbours[n], position, position[n]))  # Stable.
                position.update(_positions({generation: layers[generation]}))
    return {node_id: index - (len(layer) - 1) / 2 for layer in layers.values() for index, node_id in enumerate(layer)}


def _positions(layers: Mapping[int, List[int]]) -> Dict[int, float]:
    """Relative position (0 to 1) of every node in its layer, so layers of different sizes can be compared."""
    return {node_id: (index + 0.5) / len(layer) for layer in layers.values() for index, node_id in enumerate(layer)}


def _barycenter(neighbours: Sequence[int], position: Mapping[int, float], default: float) -> float:
    return sum(position[n] for n in neighbours) / len(neighbours) if neighbours else default


def crossings(layout: Mapping[int, float], generations: Mapping[int, int], parents: Mapping[int, Sequence[int]]) -> int:
    """Number of pairs of edges that cross each other (a measure of the quality of a layout; quadratic, for tests)."""
    edges: List[Tuple[Tuple[int, float], Tuple[int, float]]] = [
        ((generations[p], layout[p]), (generations[n], layout[n])) for n in generations for p in parents.get(n, ()) if p in generations]
    count = 0
    for i, ((xa0, ya0), (xa1, ya1)) in enumerate(edges):
        for (xb0, yb0), (xb1, yb1) in edges[i + 1:]:
            if xa0 == xb0 and xa1 == xb1 and (ya0 - yb0) * (ya1 - yb1) < 0:
                count += 1
    return count
