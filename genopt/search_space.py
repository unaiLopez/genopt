"""
Search space helpers. A param is either a fixed list of values (fixed search) or a dictionary created with
genopt.parameters.Parameters (flexible search): {'type': 'int' | 'float' | 'categorical', ...}.
"""
import numpy as np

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


def random_gene(space, rng: np.random.Generator):
    if isinstance(space, dict):
        if space['type'] == 'int':
            return rng.integers(space['low'], space['high'], endpoint=True)
        if space['type'] == 'float':
            return rng.uniform(space['low'], space['high'])
        return random_choice(space['choices'], rng)
    return random_choice(space, rng)


def mutate_gene(gene, space, rng: np.random.Generator):
    """Returns a different value from the search space. The gene is kept when it is the only possible value."""
    if isinstance(space, dict) and space['type'] == 'float':
        return rng.uniform(space['low'], space['high'])
    if isinstance(space, dict) and space['type'] == 'int':
        if space['low'] == space['high']:
            return gene
        # Draws one of the other (high - low) values: values from the gene upwards are shifted to skip it.
        new_gene = rng.integers(space['low'], space['high'])
        return new_gene + 1 if new_gene >= gene else new_gene
    values = space['choices'] if isinstance(space, dict) else space
    other_values = [value for value in values if value != gene]
    return random_choice(other_values, rng) if other_values else gene
