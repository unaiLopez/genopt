"""The family tree of the solutions: who was bred from whom, bounded so it never grows with the run."""
from typing import Any, Dict, Iterable, List, NamedTuple, Set, Tuple

from genopt.individual import UNREGISTERED, Individual


class Node(NamedTuple):
    id: int
    parents: Tuple[int, ...]
    generation: int  # Birth generation.
    origin: str  # 'random', 'crossover' or 'mutation'.
    fitness: Any
    values: tuple  # The genome. Use `genes` for the genes by param name.
    names: tuple  # The param names, shared by every node of a run.

    @property
    def genes(self) -> dict:
        return dict(zip(self.names, self.values))


class Genealogy:
    """
    Nodes are added once an individual is evaluated. `prune` keeps only the nodes some root descends from (the
    individuals still alive and the solutions to report) and never more than `max_nodes`.

    A node is dropped as soon as nothing refers to it: every node counts its children, so a pruning only
    visits the nodes that changed, not the whole history.
    """

    def __init__(self, max_nodes: int = 100_000):
        self.max_nodes = max_nodes
        self._nodes: Dict[int, Node] = dict()  # In insertion order, which is oldest generation first.
        self._children: Dict[int, int] = dict()  # id -> number of children still in the genealogy.
        self._next_id = 0
        self._changed: Set[int] = set()  # Nodes that may have become unreachable since the last prune.
        self._roots: Set[int] = set()
        self._names: tuple = ()

    def __len__(self) -> int:
        return len(self._nodes)

    def __contains__(self, node_id: int) -> bool:
        return node_id in self._nodes

    def add(self, individual: Individual) -> None:
        """Registers an evaluated individual and gives it an id. An individual that already has one is ignored."""
        if individual.id != UNREGISTERED:
            return
        self._names = self._names or tuple(individual.params)
        individual.id, self._next_id = self._next_id, self._next_id + 1
        self._nodes[individual.id] = Node(individual.id, individual.parents, individual.generation, individual.origin,
                                          individual.fitness, tuple(individual.genome), self._names)
        self._children[individual.id] = 0
        self._changed.add(individual.id)
        for parent in individual.parents:
            if parent in self._children:
                self._children[parent] += 1

    def prune(self, roots: Iterable[int]) -> None:
        """Drops the nodes no root descends from and, above `max_nodes`, the oldest nodes that are not roots."""
        roots = set(roots)
        self._remove_unreferenced(self._changed | self._roots, roots)
        self._changed, self._roots = set(), roots
        self._remove_oldest(roots)

    def ancestors(self, node_id: int) -> List[Node]:
        """The node and all its ancestors still in the genealogy, oldest first. Empty if the node is unknown."""
        found, pending = set(), [node_id]
        while pending:
            current = pending.pop()
            if current in self._nodes and current not in found:
                found.add(current)
                pending += self._nodes[current].parents
        return [self._nodes[i] for i in sorted(found)]

    def _remove_unreferenced(self, candidates: Iterable[int], roots: Set[int]) -> None:
        pending = [i for i in candidates if i not in roots]
        while pending:
            node_id = pending.pop()
            if node_id not in self._nodes or self._children[node_id] > 0:
                continue
            for parent in self._nodes.pop(node_id).parents:
                if parent in self._children:
                    self._children[parent] -= 1
                    if parent not in roots:
                        pending.append(parent)
            del self._children[node_id]

    def _remove_oldest(self, roots: Set[int]) -> None:
        excess = len(self._nodes) - self.max_nodes
        if excess <= 0:
            return
        oldest = list()
        for node_id in self._nodes:
            if node_id not in roots:
                oldest.append(node_id)
                if len(oldest) == excess:
                    break
        for node_id in oldest:
            for parent in self._nodes.pop(node_id).parents:
                if parent in self._children:
                    self._children[parent] -= 1
                    self._changed.add(parent)
            del self._children[node_id]
