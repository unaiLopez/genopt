import logging
import numpy as np

from typing import List, Optional, Sequence


def get_logger(name: str) -> logging.Logger:
    """Logger that prints INFO messages to the console without configuring the root logger of the application."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


logger = get_logger('genopt')


def random_choice(values: Sequence, rng: np.random.Generator):
    """Random element of values. Unlike rng.choice it keeps mixed types: [3, 'auto'] does not become ['3', 'auto']."""
    return values[rng.integers(len(values))]


def resolve_weights(weights: Optional[Sequence[float]], number_of_objectives: int) -> List[float]:
    """Validates the weights of a multiple objective optimization. Without weights every objective weighs the same."""
    if weights is None:
        weights = [1 / number_of_objectives] * number_of_objectives
        logger.warning(f'Weights value is None. Weights will be defined as {weights}.')
    elif len(weights) != number_of_objectives:
        raise ValueError('Direction length does not match weights length.')
    elif any(weight < 0 for weight in weights):
        raise ValueError('Weights must be positive or zero.')
    elif not np.isclose(np.sum(weights), 1):
        raise ValueError('Weights must sum up to 1.')

    return list(weights)


def format_duration(seconds: float) -> str:
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    seconds_text = f'{int(seconds):02d}' if seconds == int(seconds) else f'{seconds:09.6f}'
    return f'{int(hours)} hours {int(minutes):02d} minutes {seconds_text} seconds'
