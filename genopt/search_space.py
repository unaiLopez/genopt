"""
Search space helpers. A param is either a fixed list of values (fixed search) or a dictionary created with
genopt.parameters.Parameters (flexible search): {'type': 'int' | 'float' | 'categorical', ...}.
"""
import math

import numpy as np

from typing import Hashable, List, Tuple

from genopt.utils import random_choice

FLEXIBLE_TYPES = ('int', 'float', 'categorical')
MUTATION_DISTRIBUTION_INDEX = 20  # Polynomial mutation: the higher, the smaller the steps.
SBX_DISTRIBUTION_INDEX = 15  # Simulated binary crossover: the higher, the closer the children are to the parents.
FLOAT, INT, CHOICE = 0, 1, 2  # Kinds of gene.


def validate_params(params: dict) -> None:
    """Every param must be a non empty list of values or a Parameters value. Both kinds cannot be mixed."""
    if not isinstance(params, dict) or len(params) == 0:
        raise ValueError('Params must be a non empty dictionary.')
    for name, space in params.items():
        if not isinstance(name, (str, int)):
            raise ValueError('Params keys must be string or int type.')
        if isinstance(space, dict) and space.get('type') not in FLEXIBLE_TYPES:
            raise ValueError(f'Param {name} has an unsupported type. Use the Parameters class to define it.')
        if not isinstance(space, (dict, list, np.ndarray)):
            raise ValueError(f'Param {name} must be a list of values or a Parameters value.')
        if not isinstance(space, dict) and len(space) == 0:
            raise ValueError(f'Param {name} must contain at least one value.')
    if len({isinstance(space, dict) for space in params.values()}) > 1:
        raise ValueError('Fixed (list of values) and flexible (Parameters) params cannot be mixed.')


def _unit_bounds(space: dict) -> Tuple[float, float]:
    """Interval that is mapped to [0, 1]: ints cover [low, high + 1) so that every value gets the same share."""
    low, high = space['low'], space['high'] + (1 if space['type'] == 'int' else 0)
    return (math.log(low), math.log(high)) if space.get('log', False) else (float(low), float(high))


def decode(unit: float, space: dict):
    """Maps a point of [0, 1] to a gene of a numeric space (linear or log scale)."""
    start, end = _unit_bounds(space)
    position = start + min(max(unit, 0.0), 1.0) * (end - start)
    value = math.exp(position) if space.get('log', False) else position
    if space['type'] == 'int':
        return min(max(math.floor(value), space['low']), space['high'])
    return float(min(max(value, space['low']), space['high']))


def encode(gene, space: dict) -> float:
    """Inverse of `decode`: ints map to the middle of their interval. A single point range maps to 0.5."""
    start, end = _unit_bounds(space)
    if space['type'] == 'int':
        position = (math.log(gene) + math.log(gene + 1)) / 2 if space.get('log', False) else gene + 0.5
    else:
        position = math.log(gene) if space.get('log', False) else gene
    return 0.5 if end == start else (position - start) / (end - start)


def random_gene(space, rng: np.random.Generator):
    if is_numeric(space):
        return decode(rng.random(), space)
    return random_choice(space['choices'] if isinstance(space, dict) else space, rng)


def is_numeric(space) -> bool:
    return isinstance(space, dict) and space['type'] != 'categorical'


def _polynomial_mutation(unit: float, rng: np.random.Generator, eta: int = MUTATION_DISTRIBUTION_INDEX) -> float:
    """Bounded polynomial mutation (Deb) of a point of [0, 1]: mostly small steps, sometimes large ones."""
    r, exponent = rng.random(), 1 / (eta + 1)
    if r < 0.5:
        delta = (2 * r + (1 - 2 * r) * (1 - unit) ** (eta + 1)) ** exponent - 1
    else:
        delta = 1 - (2 * (1 - r) + 2 * (r - 0.5) * unit ** (eta + 1)) ** exponent
    return min(max(unit + delta, 0.0), 1.0)


def mutate_gene(gene, space: dict, rng: np.random.Generator):
    """
    Polynomial mutation of a numeric gene in the unit space: an int that would not change moves to a random
    neighbour, and stays only if it is the only value. A float at a bound may stay unchanged.
    """
    new_gene = decode(_polynomial_mutation(encode(gene, space), rng), space)
    if space['type'] == 'int' and new_gene == gene:
        neighbours = [value for value in (gene - 1, gene + 1) if space['low'] <= value <= space['high']]
        return int(neighbours[rng.integers(len(neighbours))]) if neighbours else gene
    return new_gene


def _value_key(value) -> Hashable:
    """Identity of a value: (type, value), so 0, False and 0.0 differ while NumPy scalars equal Python ones."""
    value = value.item() if isinstance(value, np.generic) else value
    key = (type(value), value)
    try:
        hash(key)
    except TypeError:
        return repr(key)
    return key


class SearchSpace:
    """
    The params compiled once. A genome is a float64 array of codes, one per param: the value of a float or int gene,
    or the index of the value of a categorical or list gene. Equal values (same type and value) share the code of
    their first index, so equal genomes have equal codes.
    """

    def __init__(self, params: dict):
        self.names = tuple(params)
        self.spaces = list(params.values())
        kinds, bounds, units, log, self.choices = [], [], [], [], ()
        for space in params.values():
            numeric = is_numeric(space)
            kinds.append((INT if space['type'] == 'int' else FLOAT) if numeric else CHOICE)
            bounds.append((space['low'], space['high']) if numeric else (np.nan, np.nan))
            units.append(_unit_bounds(space) if numeric else (np.nan, np.nan))
            log.append(numeric and space.get('log', False))
            self.choices += (None if numeric else list(space['choices'] if isinstance(space, dict) else space),)
        self.kinds, self.log = np.array(kinds), np.array(log, dtype=bool)
        self.low, self.high = np.array(bounds, dtype=float).T
        self.unit_start, self.unit_end = np.array(units, dtype=float).T
        choice_values = [values for values in self.choices if values is not None]
        # Per choice column: the code of each index, and the codes a gene can mutate to, in list order (duplicates
        # are kept, so the random draws are those of the list).
        self.canonical: Tuple[List[int], ...] = tuple(_canonical(values) for values in choice_values)
        self.others: Tuple[List[List[int]], ...] = tuple(
            [[canonical[j] for j, other in enumerate(values) if other != value] for value in values]
            for values, canonical in zip(choice_values, self.canonical))
        self._lengths = np.array([len(values) for values in choice_values], dtype=np.int64)
        # Row k: the codes of the indexes of choice column k (padded, as the lists differ in length).
        self._codes_of_index = np.full((len(choice_values), max(map(len, choice_values), default=0)), np.nan)
        for row, codes in enumerate(self.canonical):
            self._codes_of_index[row, :len(codes)] = codes
        self.numeric_columns = np.flatnonzero(self.kinds != CHOICE)
        self._span = self.unit_end - self.unit_start
        self._has_log = bool(self.log.any())
        self._int_columns = np.flatnonzero(self.kinds == INT).tolist()
        self._choice_columns = np.flatnonzero(self.kinds == CHOICE).tolist()
        self._log_columns = np.flatnonzero(self.log).tolist()
        canonical = iter(self.canonical)
        self._draws = [(space, None if is_numeric(space) else next(canonical)) for space in self.spaces]

    def __len__(self) -> int:
        return len(self.names)

    def to_dict(self, codes: np.ndarray) -> dict:
        """The genes by param name: Python floats and ints, and the original objects of categorical and list params."""
        genes = codes.tolist()
        for column in self._int_columns:
            genes[column] = int(genes[column])
        for column in self._choice_columns:
            genes[column] = self.choices[column][int(genes[column])]
        return dict(zip(self.names, genes))

    @staticmethod
    def key(codes: np.ndarray) -> bytes:
        """Hashable identity of a genome. Adding 0.0 turns -0.0 into 0.0, as equal floats are the same gene."""
        return (codes + 0.0).tobytes()

    def random_row(self, rng: np.random.Generator) -> np.ndarray:
        """A random genome, drawn gene by gene in the order of the params (numbers in [0, 1), then indexes)."""
        if not self._choice_columns:
            return self._decode(rng.random(len(self)))
        if len(self._choice_columns) == len(self):
            return self._canonical_codes(rng.integers(0, self._lengths))
        return np.array([decode(rng.random(), space) if canonical is None else canonical[rng.integers(len(canonical))]
                         for space, canonical in self._draws], dtype=float)

    def encode(self, values: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """`encode` element by element: `columns` (numeric only) gives the column of each value, by broadcasting."""
        is_int, log = self.kinds[columns] == INT, self.log[columns]
        positions = np.where(is_int, values + 0.5, values)
        if self._has_log:
            safe = np.where(log, values, 1.0)  # No log of the values of linear columns, which can be negative.
            positions = np.where(log, np.where(is_int, (np.log(safe) + np.log(safe + 1)) / 2, np.log(safe)), positions)
        span = self._span[columns]
        return np.where(span == 0, 0.5, (positions - self.unit_start[columns]) / np.where(span == 0, 1.0, span))

    def decode(self, units: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """`decode` element by element: `columns` (numeric only) gives the column of each point, by broadcasting."""
        positions = self.unit_start[columns] + np.clip(units, 0.0, 1.0) * self._span[columns]
        if self._has_log:
            log = self.log[columns]
            positions = np.where(log, np.exp(np.where(log, positions, 0.0)), positions)
        values = np.where(self.kinds[columns] == INT, np.floor(positions), positions)
        return np.clip(values, self.low[columns], self.high[columns])

    def random(self, count: int, rng: np.random.Generator) -> np.ndarray:
        """`count` random genomes, one per row: uniform in the unit space, then uniform indexes of the choice lists."""
        codes = np.empty((count, len(self)))
        columns = self.numeric_columns
        codes[:, columns] = self.decode(rng.random((count, len(columns))), columns)
        indexes = rng.integers(0, self._lengths, (count, len(self._lengths)))
        codes[:, self._choice_columns] = self._codes_of_index[np.arange(len(self._lengths)), indexes]
        return codes

    def _decode(self, units: np.ndarray) -> np.ndarray:
        """Same arithmetic as `decode`, gene by gene for log columns (NumPy's exp differs from math.exp in the last bits)."""
        positions = self.unit_start + units * (self.unit_end - self.unit_start)
        values = positions.copy()
        for column in self._log_columns:
            values[column] = math.exp(positions[column])
        is_int = self.kinds == INT
        values[is_int] = np.floor(values[is_int])
        return np.minimum(np.maximum(values, self.low), self.high)

    def _canonical_codes(self, indexes: np.ndarray) -> np.ndarray:
        return np.array([canonical[index] for canonical, index in zip(self.canonical, indexes.tolist())], dtype=float)


def sbx(units_1: np.ndarray, units_2: np.ndarray, rng: np.random.Generator,
        eta: int = SBX_DISTRIBUTION_INDEX) -> Tuple[np.ndarray, np.ndarray]:
    """Simulated binary crossover of points of [0, 1], element by element. Equal points stay unchanged."""
    r = rng.random(np.shape(units_1))
    beta = np.where(r <= 0.5, 2 * r, 1 / (2 * (1 - r))) ** (1 / (eta + 1))
    child_1 = np.clip(0.5 * ((1 + beta) * units_1 + (1 - beta) * units_2), 0.0, 1.0)
    child_2 = np.clip(0.5 * ((1 - beta) * units_1 + (1 + beta) * units_2), 0.0, 1.0)
    equal = units_1 == units_2
    return np.where(equal, units_1, child_1), np.where(equal, units_2, child_2)


def polynomial_mutation(units: np.ndarray, rng: np.random.Generator, eta: int = MUTATION_DISTRIBUTION_INDEX) -> np.ndarray:
    """Bounded polynomial mutation (Deb) of points of [0, 1], element by element: mostly small steps, sometimes large ones."""
    r, exponent = rng.random(np.shape(units)), 1 / (eta + 1)
    down = (2 * r + (1 - 2 * r) * (1 - units) ** (eta + 1)) ** exponent - 1
    up = 1 - (2 * (1 - r) + 2 * (r - 0.5) * units ** (eta + 1)) ** exponent
    return np.clip(units + np.where(r < 0.5, down, up), 0.0, 1.0)


def _canonical(values: list) -> List[int]:
    first = dict()
    return [first.setdefault(_value_key(value), index) for index, value in enumerate(values)]
