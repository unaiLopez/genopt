"""
Integer, mixed (floats + integers + categoricals) and combinatorial problems. Combinatorial problems use fixed value
lists as params. Their optima are exact: closed form, dynamic programming or exhaustive enumeration, computed once per
process.
"""
import numpy as np

from functools import lru_cache
from typing import List

from genopt.benchmark.functions_continuous import rastrigin, rosenbrock, sphere
from genopt.benchmark.problem import (INSTANCE_SEED, Problem, VectorObjective, default_budget, float_params, gene_names,
                                      int_params, list_params)
from genopt.parameters import Parameters

LETTERS = list('abcdefghijklmnopqrstuvwxyz')


def _int_shift(dims: int, spread: int) -> np.ndarray:
    values = np.arange(dims) * 37 % (2 * spread + 1)  # Pseudo-random, in [0, 2 * spread].
    return (values - spread).astype(float)


def _integer_problem(name: str, bound: int, objective: VectorObjective, optimum_point) -> Problem:
    return Problem(name, 'integer', int_params(objective.dims, -bound, bound), objective, 'minimize',
                   default_budget(objective.dims), optimum=0.0, optimum_genes=objective.genes(optimum_point))


def integer_problems() -> List[Problem]:
    """Integer versions of classic functions; their optimum is an integer point."""
    sphere_shift = _int_shift(10, 30)
    rastrigin_shift = _int_shift(10, 3)
    sphere_objective = VectorObjective(sphere, 10, sphere_shift)
    rastrigin_objective = VectorObjective(rastrigin, 10, rastrigin_shift, scale=0.1)
    rosenbrock_objective = VectorObjective(rosenbrock, 5)
    return [
        _integer_problem('integer-sphere-10d', 100, sphere_objective, sphere_shift.astype(int)),
        _integer_problem('integer-rastrigin-10d', 50, rastrigin_objective, rastrigin_shift.astype(int)),
        _integer_problem('integer-rosenbrock-5d', 10, rosenbrock_objective, [1] * 5),
    ]


class ShiftedByCategory:
    """
    3 floats, 3 ints and 2 categoricals. The category of c0 shifts the optimum of the floats and the category of c1
    shifts the optimum of the ints, and each category has its own penalty. Minimum 0 with c0 = c1 = 'b',
    floats = 2.5 and ints = 1.
    """
    FLOAT_SHIFT = {'a': 0.0, 'b': 1.5, 'c': -1.0, 'd': 3.0}
    INT_SHIFT = {'a': 0, 'b': 2, 'c': -1, 'd': 4}
    PENALTY = {'a': 2.0, 'b': 0.0, 'c': 1.0, 'd': 3.0}

    def __call__(self, genes: dict) -> float:
        float_shift = self.FLOAT_SHIFT[genes['c0']]
        int_shift = self.INT_SHIFT[genes['c1']]
        floats = sum((genes[name] - 1 - float_shift) ** 2 for name in ('x0', 'x1', 'x2'))
        ints = sum((genes[name] - 3 + int_shift) ** 2 for name in ('n0', 'n1', 'n2'))
        return floats + ints + self.PENALTY[genes['c0']] + self.PENALTY[genes['c1']]


class HyperparameterSurrogate:
    """
    Validation error of an imaginary model: a quadratic bowl around the best learning rate of each optimizer (log10
    scale), depth, dropout and batch size, plus a penalty per optimizer and activation. Minimum 0.1 at
    adam, log_lr = -3, depth = 6, dropout = 0.2, gelu, batch_size_exponent = 6.
    """
    BEST_LOG_LR = {'sgd': -1.5, 'adam': -3.0, 'rmsprop': -3.5}
    OPTIMIZER_PENALTY = {'sgd': 0.08, 'adam': 0.0, 'rmsprop': 0.03}
    ACTIVATION_PENALTY = {'relu': 0.01, 'tanh': 0.04, 'gelu': 0.0}

    def __call__(self, genes: dict) -> float:
        best_log_lr = self.BEST_LOG_LR[genes['optimizer']]
        learning_rate = 0.4 * ((genes['log_lr'] - best_log_lr) / 2.5) ** 2
        depth = 0.002 * (genes['depth'] - 6) ** 2
        dropout = 0.5 * (genes['dropout'] - 0.2) ** 2
        batch_size = 0.003 * (genes['batch_size_exponent'] - 6) ** 2
        optimizer = self.OPTIMIZER_PENALTY[genes['optimizer']]
        activation = self.ACTIVATION_PENALTY[genes['activation']]
        return 0.1 + learning_rate + depth + dropout + batch_size + optimizer + activation


def mixed_problems() -> List[Problem]:
    category = Parameters.suggest_categorical(['a', 'b', 'c', 'd'])
    shifted_params = float_params(3, -5, 5)
    shifted_params.update({f'n{i}': Parameters.suggest_int(-10, 10) for i in range(3)})
    shifted_params.update({'c0': category, 'c1': category})
    shifted_optimum = {'x0': 2.5, 'x1': 2.5, 'x2': 2.5, 'n0': 1, 'n1': 1, 'n2': 1, 'c0': 'b', 'c1': 'b'}
    surrogate_params = {
        'log_lr': Parameters.suggest_float(-5, 0),
        'depth': Parameters.suggest_int(1, 12),
        'dropout': Parameters.suggest_float(0, 0.8),
        'batch_size_exponent': Parameters.suggest_int(3, 9),
        'optimizer': Parameters.suggest_categorical(['sgd', 'adam', 'rmsprop']),
        'activation': Parameters.suggest_categorical(['relu', 'tanh', 'gelu']),
    }
    surrogate_optimum = {'log_lr': -3.0, 'depth': 6, 'dropout': 0.2, 'batch_size_exponent': 6, 'optimizer': 'adam',
                         'activation': 'gelu'}
    return [
        Problem('mixed-shifted-by-category', 'mixed', shifted_params, ShiftedByCategory(), 'minimize',
                default_budget(8), optimum=0.0, optimum_genes=shifted_optimum),
        Problem('mixed-hyperparameter-surrogate', 'mixed', surrogate_params, HyperparameterSurrogate(), 'minimize',
                default_budget(6), optimum=0.1, optimum_genes=surrogate_optimum),
    ]


# Combinatorial objectives receive the vector of bits (or letter indexes) of the genome and are maximized.

def one_max(bits):
    """Number of ones. Maximum: the number of bits."""
    return np.sum(bits)


def leading_ones(bits):
    """Length of the prefix of ones. Maximum: the number of bits."""
    zeros = np.flatnonzero(bits == 0)
    return zeros[0] if len(zeros) else len(bits)


def deceptive_trap(bits, block: int = 4):
    """
    Blocks of `block` bits score `block` when all are ones and `block - 1 - ones` otherwise, so local search is led
    towards all zeros. Maximum: the number of bits.
    """
    ones = bits.reshape(-1, block).sum(axis=1)
    block_scores = np.where(ones == block, block, block - 1 - ones)
    return np.sum(block_scores)


class NKLandscape:
    """Kauffman NK landscape: the fitness is the mean of N random tables, each indexed by a bit and K other bits."""

    def __init__(self, n: int, k: int, seed: int):
        rng = np.random.default_rng(seed)
        self.n = n
        self.tables = rng.random((n, 2 ** (k + 1)))
        columns = []
        for i in range(n):
            others = [j for j in range(n) if j != i]
            neighbours = rng.choice(others, size=k, replace=False)
            columns.append([i, *neighbours])
        self.columns = np.array(columns)
        self.powers = 2 ** np.arange(k + 1)  # To read the bits of the columns as the index of a table.

    def __call__(self, bits):
        indexes = (bits[self.columns].astype(int) * self.powers).sum(axis=1)
        return np.mean(self.tables[np.arange(self.n), indexes])

    def maximum(self) -> float:
        """Exhaustive enumeration of the 2^N genomes."""
        codes = np.arange(2 ** self.n)
        fitness = np.zeros(len(codes))
        for i, columns in enumerate(self.columns):
            index = sum(((codes >> column) & 1) * power for column, power in zip(columns, self.powers))
            fitness += self.tables[i][index]
        return float(fitness.max() / self.n)


class Knapsack:
    """Maximize the value of the chosen items. Overweight solutions score `capacity - weight` (negative)."""

    def __init__(self, n: int, seed: int):
        rng = np.random.default_rng(seed)
        self.weights = rng.integers(5, 41, n)
        self.values = rng.integers(10, 101, n)
        self.capacity = int(self.weights.sum() // 2)

    def __call__(self, bits):
        weight = int(self.weights @ bits)
        if weight > self.capacity:
            return self.capacity - weight
        return self.values @ bits

    def maximum(self) -> float:
        """Dynamic programming over the capacity: best[w] is the best value with total weight at most w."""
        best = np.zeros(self.capacity + 1)
        for weight, value in zip(self.weights, self.values):
            with_item = best[:self.capacity + 1 - weight] + value
            best[weight:] = np.maximum(best[weight:], with_item)
        return float(best[-1])


class MaxCut:
    """Weight of the edges between the two sides of a random weighted graph (edge probability 0.5)."""

    def __init__(self, n: int, seed: int):
        rng = np.random.default_rng(seed)
        self.n = n
        weights = rng.integers(1, 11, (n, n))
        has_edge = rng.random((n, n)) < 0.5
        self.weights = np.triu(weights * has_edge, 1).astype(float)

    def __call__(self, bits):
        bits = np.asarray(bits, dtype=float)
        is_cut = np.abs(bits[:, None] - bits[None, :])
        return float(np.sum(self.weights * is_cut))

    def maximum(self) -> float:
        """Exhaustive enumeration of the 2^N partitions."""
        codes = np.arange(2 ** self.n)
        sides = [((codes >> i) & 1).astype(np.int8) for i in range(self.n)]
        cuts = np.zeros(len(codes))
        for i, j in zip(*np.nonzero(self.weights)):
            cuts += self.weights[i, j] * (sides[i] ^ sides[j])
        return float(cuts.max())


class StringMatching:
    """Number of positions equal to a hidden target; genes are letter indexes 0..25."""

    def __init__(self, length: int, seed: int):
        self.target = np.random.default_rng(seed).integers(0, len(LETTERS), length)

    def __call__(self, letters):
        return np.sum(letters == self.target)


class LetterObjective(VectorObjective):
    """Objective for letter genes: converts each letter to its index before calling the function."""

    def __call__(self, genes: dict):
        indexes = {name: LETTERS.index(genes[name]) for name in self.names}
        return super().__call__(indexes)


@lru_cache(maxsize=None)
def _nk() -> NKLandscape:
    return NKLandscape(20, 3, seed=INSTANCE_SEED)


@lru_cache(maxsize=None)
def _knapsack() -> Knapsack:
    return Knapsack(30, seed=INSTANCE_SEED)


@lru_cache(maxsize=None)
def _max_cut() -> MaxCut:
    return MaxCut(20, seed=INSTANCE_SEED)


def combinatorial_problems() -> List[Problem]:
    def bits_problem(name: str, dims: int, function, optimum: float, optimum_genes: dict = None) -> Problem:
        return Problem(name, 'combinatorial', list_params(dims, [0, 1]), VectorObjective(function, dims), 'maximize',
                       default_budget(dims), optimum=float(optimum), optimum_genes=optimum_genes)

    def all_ones(dims: int) -> dict:
        return dict.fromkeys(gene_names(dims), 1)

    nk = _nk()
    knapsack = _knapsack()
    max_cut = _max_cut()
    problems = [
        bits_problem('onemax-50', 50, one_max, 50, all_ones(50)),
        bits_problem('onemax-100', 100, one_max, 100, all_ones(100)),
        bits_problem('leading-ones-30', 30, leading_ones, 30, all_ones(30)),
        bits_problem('deceptive-trap-40', 40, deceptive_trap, 40, all_ones(40)),
        bits_problem('nk-landscape-20', 20, nk, nk.maximum()),
        bits_problem('knapsack-30', 30, knapsack, knapsack.maximum()),
        bits_problem('max-cut-20', 20, max_cut, max_cut.maximum()),
    ]
    string = StringMatching(20, seed=INSTANCE_SEED)
    target = [LETTERS[index] for index in string.target]
    problems.append(Problem('string-matching-20', 'combinatorial', list_params(20, LETTERS),
                            LetterObjective(string, 20), 'maximize', default_budget(20), optimum=20.0,
                            optimum_genes=dict(zip(gene_names(20), target))))
    return problems
