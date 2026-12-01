import logging
import pandas as pd
import numpy as np

from typing import List, Union

LOG_FORMAT = '%(asctime)s - %(levelname)s - %(message)s'


def get_logger(name: str) -> logging.Logger:
    """
    Returns a library logger that prints INFO messages to the console without
    modifying the root logger configuration of the user application.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


logger = get_logger('RESULTS')


def normalize_best_score_by_index(df: pd.DataFrame, direction: List[str], i: int) -> pd.DataFrame:
    scores = df[f'best_score_{i}'].astype(float)
    min_score = scores.min()
    max_score = scores.max()
    score_range = max_score - min_score
    if direction[i] == 'maximize':
        normalized = (scores - min_score) / score_range if score_range != 0 else 0.0
    elif direction[i] == 'minimize':
        normalized = (max_score - scores) / score_range if score_range != 0 else 0.0
    else:
        raise Exception(f'Direction {direction[i]} is not supported.')
    # When every value is equal the objective does not discriminate, so every row gets the same normalized score.
    df[f'normalized_best_score_{i}'] = normalized

    return df


def rename_best_score_name_by_index(df: pd.DataFrame, score_names: Union[List[str], None], i: int) -> pd.DataFrame:
    if score_names is not None:
        df.rename(columns={
            f'best_score_{i}': score_names[i]
        }, inplace=True)

    return df


def calculate_weighted_sum_score_by_index(df: pd.DataFrame, weights: List[float], i: int) -> pd.DataFrame:
    if i == 0:
        df['overall_best_score'] = df[f'normalized_best_score_{i}'].values * weights[i]
    else:
        df['overall_best_score'] = df['overall_best_score'].values + df[f'normalized_best_score_{i}'].values * weights[i]

    return df


def define_weights_by_default_if_not_defined(weights: Union[List[float], None], direction: List[str]) -> List[float]:
    if weights is None:
        weights = [1 / len(direction)] * len(direction)
        logger.warning(f'Weights value is None. Weights will be defined as {weights}.')
    elif len(weights) != len(direction):
        raise Exception(f'Direction length does not match weights length.')
    elif any(weight < 0 for weight in weights):
        raise Exception(f'Weights must be positive or zero.')
    elif not np.isclose(np.sum(weights), 1):
        raise Exception(f'Weights must sum up to 1.')

    return list(weights)
