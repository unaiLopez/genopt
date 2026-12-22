"""
Search space helpers. A param is either a fixed list of values (fixed search) or a dictionary created with
genopt.parameters.Parameters (flexible search): {'type': 'int' | 'float' | 'categorical', ...}.
"""
import math

import numpy as np

from typing import Callable, Hashable, List, Tuple

FLEXIBLE_TYPES = ('int', 'float', 'categorical')
MUTATION_DISTRIBUTION_INDEX = 20  # Polynomial mutation: the higher, the smaller the steps.
SBX_DISTRIBUTION_INDEX = 15  # Simulated binary crossover: the higher, the closer the children are to the parents.
# Kinds of gene.
FLOAT = 0
INT = 1
CHOICE = 2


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
    low = space['low']
    high = space['high']
    if space['type'] == 'int':
        high += 1
    if space.get('log', False):
        return math.log(low), math.log(high)
    return float(low), float(high)


def is_numeric(space) -> bool:
    return isinstance(space, dict) and space['type'] != 'categorical'


def _value_key(value) -> Hashable:
    """Identity of a value: (type, value), so 0, False and 0.0 differ while NumPy scalars equal Python ones."""
    if isinstance(value, np.generic):
        value = value.item()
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
        count = len(params)
        self.kinds = np.full(count, CHOICE)
        self.log = np.zeros(count, dtype=bool)
        self.low = np.full(count, np.nan)
        self.high = np.full(count, np.nan)
        self.unit_start = np.full(count, np.nan)
        self.unit_end = np.full(count, np.nan)
        # Per column (None if numeric): its list of values and the code of each index of the list.
        choices = [None] * count
        canonical = [None] * count
        for column, space in enumerate(params.values()):
            if is_numeric(space):
                self.kinds[column] = INT if space['type'] == 'int' else FLOAT
                self.log[column] = space.get('log', False)
                self.low[column] = space['low']
                self.high[column] = space['high']
                self.unit_start[column], self.unit_end[column] = _unit_bounds(space)
            else:
                values = space['choices'] if isinstance(space, dict) else space
                choices[column] = list(values)
                canonical[column] = _canonical(choices[column])
        self.choices = tuple(choices)
        self.canonical = tuple(canonical)

        lists = [codes for codes in self.canonical if codes is not None]
        # The lists end to end, to draw from all of them at once: list k starts at _starts[k].
        self._codes = np.array([code for codes in lists for code in codes], dtype=float)
        self._lengths = np.array([len(codes) for codes in lists], dtype=np.int64)
        self._starts = np.cumsum(self._lengths) - self._lengths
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
        """
        The genes of a 2-D array of codes (one row per genome) by param name, one array or list each, as `to_dict`.
        """
        columns = dict()
        for column, (name, kind) in enumerate(zip(self.names, self.kinds)):
            values = codes[:, column]
            if kind == INT:
                values = values.astype(np.int64)
            elif kind == CHOICE:
                values = [self.choices[column][index] for index in values.astype(np.int64).tolist()]
            columns[name] = values
        return columns

    def other_codes(self, column: int, code: float) -> List[int]:
        """The codes a gene of a choice column can mutate to, in list order. Repeated values are more likely."""
        values = self.choices[column]
        current = values[int(code)]
        return [other_code for other_code, value in zip(self.canonical[column], values) if value != current]

    def encode(self, values: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """
        Values of numeric columns to points of [0, 1], element by element (`columns` gives the column of each value, by
        broadcasting). Ints map to the middle of their interval, a single point range to 0.5.
        """
        positions = values + self._int_middle[columns]
        if self._has_log:
            log = np.broadcast_to(self.log[columns], values.shape)
            is_int = np.broadcast_to(self.kinds[columns] == INT, values.shape)[log]
            start = _apply(math.log, values[log])
            end = _apply(math.log, values[log] + 1)  # Of the interval of an int.
            positions[log] = np.where(is_int, (start + end) / 2, start)
        return (positions - self.unit_start[columns]) / self._divisor[columns] + self._single_point[columns]

    def decode(self, units: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """
        Inverse of `encode`: points of [0, 1] to values of numeric columns (linear or log scale), element by element.
        """
        positions = self.unit_start[columns] + clip_to_unit(units) * self._span[columns]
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
        codes[:, self._choice_columns] = self._codes[self._starts + indexes]
        return codes


# The last bits of NumPy's log, exp and power depend on its version and on the vector instructions of the CPU, so a seed
# would give different results on two machines. Python's math and square roots (exactly rounded) avoid it.
def _apply(function: Callable[[float], float], values: np.ndarray) -> np.ndarray:
    results = [function(value) for value in values.ravel().tolist()]
    return np.array(results, dtype=float).reshape(values.shape)


def _power(base: np.ndarray, exponent: float) -> np.ndarray:
    return _apply(lambda value: value ** exponent, base)


def _root(values: np.ndarray, degree: int) -> np.ndarray:
    """values ** (1 / degree): by repeated square roots when the degree is a power of 2."""
    if degree & (degree - 1):
        return _power(values, 1 / degree)
    for _ in range(degree.bit_length() - 1):
        values = np.sqrt(values)
    return values


def clip_to_unit(points: np.ndarray) -> np.ndarray:
    return np.minimum(np.maximum(points, 0.0), 1.0)


def sbx(parents: np.ndarray, rng: np.random.Generator, eta: int = SBX_DISTRIBUTION_INDEX) -> np.ndarray:
    """Simulated binary crossover of points of [0, 1]: `parents[0]` with `parents[1]`, element by element."""
    r = rng.random(parents.shape[1:])
    spread = np.where(r <= 0.5, 2 * r, 1 / (2 * (1 - r)))
    beta = _root(spread, eta + 1)
    children = 0.5 * ((1 + beta) * parents + (1 - beta) * parents[::-1])
    return clip_to_unit(children)


def polynomial_mutation(units: np.ndarray, rng: np.random.Generator,
                        eta: int = MUTATION_DISTRIBUTION_INDEX) -> np.ndarray:
    """
    Bounded polynomial mutation (Deb) of points of [0, 1], element by element: mostly small steps, sometimes large ones.
    """
    r = rng.random(np.shape(units))
    exponent = 1 / (eta + 1)
    down_base = 2 * r + (1 - 2 * r) * _power(1 - units, eta + 1)
    up_base = 2 * (1 - r) + 2 * (r - 0.5) * _power(units, eta + 1)
    down = _power(down_base, exponent) - 1
    up = 1 - _power(up_base, exponent)
    steps = np.where(r < 0.5, down, up)
    return clip_to_unit(units + steps)


def _canonical(values: list) -> List[int]:
    """The code of each index: the first index with an equal value."""
    first_index = dict()
    return [first_index.setdefault(_value_key(value), index) for index, value in enumerate(values)]
