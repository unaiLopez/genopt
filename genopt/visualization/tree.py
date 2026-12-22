"""Layered layout of the evolution tree: x is the generation, y is chosen to keep the edges from crossing."""
from typing import Dict, List, Mapping, Sequence

SWEEPS = 3


def layered_layout(generations: Mapping[int, int], parents: Mapping[int, Sequence[int]],
                   sweeps: int = SWEEPS) -> Dict[int, float]:
    """
    The y of every node. Nodes of a generation are ordered with the barycenter heuristic: each node is placed at the
    mean position of its parents (going forward) or of its children (going backward), a few sweeps in a row.
    Only the parents that are keys of `generations` count. Each generation is centered around 0, one unit per node.
    """
    layers: Dict[int, List[int]] = dict()
    for node_id in sorted(generations):
        layers.setdefault(generations[node_id], []).append(node_id)
    known_parents: Dict[int, List[int]] = {node_id: [] for node_id in generations}
    children: Dict[int, List[int]] = {node_id: [] for node_id in generations}
    for node_id in generations:
        for parent in parents.get(node_id, ()):
            if parent in generations:
                known_parents[node_id].append(parent)
                children[parent].append(node_id)

    position: Dict[int, float] = dict()
    for layer in layers.values():
        position.update(_positions(layer))
    forward = sorted(layers)
    backward = forward[::-1]
    for _ in range(sweeps):
        for generation in forward:
            _sort_layer(layers[generation], known_parents, position)
        for generation in backward:
            _sort_layer(layers[generation], children, position)

    y = dict()
    for layer in layers.values():
        middle = (len(layer) - 1) / 2
        for index, node_id in enumerate(layer):
            y[node_id] = index - middle
    return y


def _positions(layer: List[int]) -> Dict[int, float]:
    """Relative position (0 to 1) of every node in its layer, so layers of different sizes can be compared."""
    return {node_id: (index + 0.5) / len(layer) for index, node_id in enumerate(layer)}


def _sort_layer(layer: List[int], neighbours: Mapping[int, Sequence[int]], position: Dict[int, float]) -> None:
    """Orders the layer by the mean position of the neighbours of each node, and updates the positions."""
    def barycenter(node_id: int) -> float:
        if not neighbours[node_id]:
            return position[node_id]
        return sum(position[neighbour] for neighbour in neighbours[node_id]) / len(neighbours[node_id])

    layer.sort(key=barycenter)  # Stable.
    position.update(_positions(layer))

