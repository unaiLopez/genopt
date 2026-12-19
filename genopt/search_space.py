"""
Search space helpers. A param is either a fixed list of values (fixed search) or a dictionary created with
genopt.parameters.Parameters (flexible search): {'type': 'int' | 'float' | 'categorical', ...}.
"""
import math

import numpy as np

from typing import Tuple

from genopt.utils import random_choice

FLEXIBLE_TYPES = ('int', 'float', 'categorical')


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
    return min(max(value, space['low']), space['high'])


def encode(gene, space: dict) -> float:
    """Inverse of `decode`: ints map to the middle of their interval. A single point range maps to 0.5."""
    start, end = _unit_bounds(space)
    if space['type'] == 'int':
        position = (math.log(gene) + math.log(gene + 1)) / 2 if space.get('log', False) else gene + 0.5
    else:
        position = math.log(gene) if space.get('log', False) else gene
    return 0.5 if end == start else (position - start) / (end - start)


def random_gene(space, rng: np.random.Generator):
    if isinstance(space, dict) and space['type'] != 'categorical':
        return decode(rng.random(), space)
    return random_choice(space['choices'] if isinstance(space, dict) else space, rng)


def mutate_gene(gene, space, rng: np.random.Generator):
    """Returns a different value from the search space. The gene is kept when it is the only possible value."""
    if isinstance(space, dict) and space['type'] == 'float':
        return decode(rng.random(), space)
    if isinstance(space, dict) and space['type'] == 'int':
        if space['low'] == space['high']:
            return gene
        if space.get('log', False):
            new_gene = decode(rng.random(), space)
            while new_gene == gene:  # Every value has a positive probability below 1, so this ends.
                new_gene = decode(rng.random(), space)
            return new_gene
        # Draws one of the other (high - low) values: values from the gene upwards are shifted to skip it.
        new_gene = rng.integers(space['low'], space['high'])
        return new_gene + 1 if new_gene >= gene else new_gene
    values = space['choices'] if isinstance(space, dict) else space
    other_values = [value for value in values if value != gene]
    return random_choice(other_values, rng) if other_values else gene
