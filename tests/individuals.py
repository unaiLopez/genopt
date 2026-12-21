"""Individuals written as genes, for tests: the optimizer itself builds them from codes."""
import numpy as np

from genopt.individual import Individual
from genopt.search_space import SearchSpace, _value_key


def make_individual(params, genes, fitness=None, **family) -> Individual:
    """`params` is a dict of params or a SearchSpace; `genes` lists one value per param, as the objective sees it."""
    space = params if isinstance(params, SearchSpace) else SearchSpace(params)
    codes = [gene if values is None else [_value_key(value) for value in values].index(_value_key(gene))
             for gene, values in zip(genes, space.choices)]
    individual = Individual(space, np.array(codes, dtype=float), **family)
    individual.fitness = fitness
    return individual


def genes(individual: Individual) -> list:
    return list(individual.as_dict().values())
