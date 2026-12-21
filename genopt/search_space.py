"""
Search space helpers. A param is either a fixed list of values (fixed search) or a dictionary created with
genopt.parameters.Parameters (flexible search): {'type': 'int' | 'float' | 'categorical', ...}.
"""
import math

import numpy as np

from typing import Callable, Hashable, List, Tuple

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


def random_gene(space, rng: np.random.Generator):
    if is_numeric(space):
        return decode(rng.random(), space)
    return random_choice(space['choices'] if isinstance(space, dict) else space, rng)


def is_numeric(space) -> bool:
    return isinstance(space, dict) and space['type'] != 'categorical'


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
        # Per column, so `encode` is one expression: 0.5 for an int, and the 0 / 1 + 0.5 of a single point range.
        self._int_middle = np.where(self.kinds == INT, 0.5, 0.0)
        self._divisor = np.where(self._span == 0, 1.0, self._span)
        self._single_point = np.where(self._span == 0, 0.5, 0.0)
        self._has_log = bool(self.log.any())
        self._int_columns = np.flatnonzero(self.kinds == INT).tolist()
        self._choice_columns = np.flatnonzero(self.kinds == CHOICE).tolist()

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

    def columns(self, codes: np.ndarray) -> dict:
        """The genes of a 2-D array of codes (one row per genome) by param name, one array or list each, as `to_dict`."""
        columns = dict()
        for column, (name, kind) in enumerate(zip(self.names, self.kinds)):
            values = codes[:, column]
            if kind == INT:
                values = values.astype(np.int64)
            elif kind == CHOICE:
                values = [self.choices[column][index] for index in values.astype(np.int64).tolist()]
            columns[name] = values
        return columns

    @staticmethod
    def key(codes: np.ndarray) -> bytes:
        """Hashable identity of a genome. Adding 0.0 turns -0.0 into 0.0, as equal floats are the same gene."""
        return (codes + 0.0).tobytes()

    def encode(self, values: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """
        Values of numeric columns to points of [0, 1], element by element (`columns` gives the column of each value, by
        broadcasting). Ints map to the middle of their interval, a single point range to 0.5.
        """
        positions = values + self._int_middle[columns]
        if self._has_log:
            log = np.broadcast_to(self.log[columns], values.shape)
            is_int = np.broadcast_to(self.kinds[columns] == INT, values.shape)[log]
            logs = _apply(math.log, values[log])
            positions[log] = np.where(is_int, (logs + _apply(math.log, values[log] + 1)) / 2, logs)
        return (positions - self.unit_start[columns]) / self._divisor[columns] + self._single_point[columns]

    def decode(self, units: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """Inverse of `encode`: points of [0, 1] to values of numeric columns (linear or log scale), element by element."""
        positions = self.unit_start[columns] + np.minimum(np.maximum(units, 0.0), 1.0) * self._span[columns]
        if self._has_log:
            log = np.broadcast_to(self.log[columns], units.shape)
            positions[log] = _apply(math.exp, positions[log])
        if self._int_columns:
            positions = np.where(self.kinds[columns] == INT, np.floor(positions), positions)
        return np.minimum(np.maximum(positions, self.low[columns]), self.high[columns])

    def random(self, count: int, rng: np.random.Generator) -> np.ndarray:
        """`count` random genomes, one per row: uniform in the unit space, then uniform indexes of the choice lists."""
        codes = np.empty((count, len(self)))
        columns = self.numeric_columns
        codes[:, columns] = self.decode(rng.random((count, len(columns))), columns)
        indexes = rng.integers(0, self._lengths, (count, len(self._lengths)))
        codes[:, self._choice_columns] = self._codes_of_index[np.arange(len(self._lengths)), indexes]
        return codes

# NumPy's log, exp and power are SIMD code whose last bits depend on its version and on the CPU, so the same seed would
# give different results on different machines. Python's math and square roots (exactly rounded) do not.
def _apply(function: Callable[[float], float], values: np.ndarray) -> np.ndarray:
    return np.array([function(value) for value in values.ravel().tolist()], dtype=float).reshape(values.shape)


def _power(base: np.ndarray, exponent: float) -> np.ndarray:
    return _apply(lambda value: value ** exponent, base)


def _root(values: np.ndarray, degree: int) -> np.ndarray:
    """values ** (1 / degree): by repeated square roots when the degree is a power of 2."""
    if degree & (degree - 1):
        return _power(values, 1 / degree)
    for _ in range(degree.bit_length() - 1):
        values = np.sqrt(values)
    return values


def sbx(parents: np.ndarray, rng: np.random.Generator, eta: int = SBX_DISTRIBUTION_INDEX) -> np.ndarray:
    """Simulated binary crossover of points of [0, 1]: `parents[0]` with `parents[1]`, element by element."""
    r = rng.random(parents.shape[1:])
    beta = _root(np.where(r <= 0.5, 2 * r, 1 / (2 * (1 - r))), eta + 1)
    children = 0.5 * ((1 + beta) * parents + (1 - beta) * parents[::-1])
    return np.minimum(np.maximum(children, 0.0), 1.0)


def polynomial_mutation(units: np.ndarray, rng: np.random.Generator, eta: int = MUTATION_DISTRIBUTION_INDEX) -> np.ndarray:
    """Bounded polynomial mutation (Deb) of points of [0, 1], element by element: mostly small steps, sometimes large ones."""
    r, exponent = rng.random(np.shape(units)), 1 / (eta + 1)
    down = _power(2 * r + (1 - 2 * r) * _power(1 - units, eta + 1), exponent) - 1
    up = 1 - _power(2 * (1 - r) + 2 * (r - 0.5) * _power(units, eta + 1), exponent)
    return np.minimum(np.maximum(units + np.where(r < 0.5, down, up), 0.0), 1.0)


def _canonical(values: list) -> List[int]:
    first = dict()
    return [first.setdefault(_value_key(value), index) for index, value in enumerate(values)]
