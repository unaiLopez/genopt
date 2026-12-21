"""Individuals written as genes, for tests: the optimizer itself builds them from codes."""
import numpy as np

from genopt.individual import Individual
from genopt.search_space import CHOICE, SearchSpace, _value_key


def make_individual(params, genes, fitness=None, **family) -> Individual:
    """`params` is a dict of params or a SearchSpace; `genes` lists one value per param, as the objective sees it."""
    space = params if isinstance(params, SearchSpace) else SearchSpace(params)
    codes, choice = [], 0
    for kind, gene, values in zip(space.kinds, genes, space.choices):
        if kind == CHOICE:
            keys = [_value_key(value) for value in values]
            codes.append(space.canonical[choice][keys.index(_value_key(gene))])
            choice += 1
        else:
            codes.append(gene)
    individual = Individual(space, np.array(codes, dtype=float), **family)
    individual.fitness = fitness
    return individual


def genes(individual: Individual) -> list:
    return list(individual.as_dict().values())
