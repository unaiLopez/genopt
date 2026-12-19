"""
Integer, mixed (floats + integers + categoricals) and combinatorial problems. Combinatorial problems use fixed value
lists as params. Their optima are exact: closed form, dynamic programming or exhaustive enumeration, computed once per process.
"""
import numpy as np

from functools import lru_cache
from typing import List

from genopt.benchmark.functions_continuous import rastrigin, rosenbrock, sphere
from genopt.benchmark.problem import (INSTANCE_SEED, Problem, VectorObjective, default_budget, gene_names, int_params,
                                      list_params)
from genopt.parameters import Parameters

LETTERS = list('abcdefghijklmnopqrstuvwxyz')


def _int_shift(dims: int, spread: int) -> np.ndarray:
    return np.array([(i * 37) % (2 * spread + 1) - spread for i in range(dims)], dtype=float)


def integer_problems() -> List[Problem]:
    """Integer versions of classic functions; their optimum is an integer point."""
    sphere_objective = VectorObjective(sphere, 10, _int_shift(10, 30))
    rastrigin_objective = VectorObjective(rastrigin, 10, _int_shift(10, 3), scale=0.1)
    rosenbrock_objective = VectorObjective(rosenbrock, 5)
    return [
        Problem('integer-sphere-10d', 'integer', int_params(10, -100, 100), sphere_objective, 'minimize', default_budget(10),
                optimum=0.0, optimum_genes=sphere_objective.genes(sphere_objective.shift.astype(int))),
        Problem('integer-rastrigin-10d', 'integer', int_params(10, -50, 50), rastrigin_objective, 'minimize', default_budget(10),
                optimum=0.0, optimum_genes=rastrigin_objective.genes(rastrigin_objective.shift.astype(int))),
        Problem('integer-rosenbrock-5d', 'integer', int_params(5, -10, 10), rosenbrock_objective, 'minimize', default_budget(5),
                optimum=0.0, optimum_genes=rosenbrock_objective.genes([1] * 5)),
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
        floats = sum((genes[f'x{i}'] - 1 - self.FLOAT_SHIFT[genes['c0']]) ** 2 for i in range(3))
        ints = sum((genes[f'n{i}'] - 3 + self.INT_SHIFT[genes['c1']]) ** 2 for i in range(3))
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
        return (0.1 + 0.4 * ((genes['log_lr'] - self.BEST_LOG_LR[genes['optimizer']]) / 2.5) ** 2
                + 0.002 * (genes['depth'] - 6) ** 2 + 0.5 * (genes['dropout'] - 0.2) ** 2
                + 0.003 * (genes['batch_size_exponent'] - 6) ** 2
                + self.OPTIMIZER_PENALTY[genes['optimizer']] + self.ACTIVATION_PENALTY[genes['activation']])


def mixed_problems() -> List[Problem]:
    category = Parameters.suggest_categorical(['a', 'b', 'c', 'd'])
    shifted_params = {**{f'x{i}': Parameters.suggest_float(-5, 5) for i in range(3)},
                      **{f'n{i}': Parameters.suggest_int(-10, 10) for i in range(3)}, 'c0': category, 'c1': category}
    surrogate_params = {'log_lr': Parameters.suggest_float(-5, 0), 'depth': Parameters.suggest_int(1, 12),
                        'dropout': Parameters.suggest_float(0, 0.8), 'batch_size_exponent': Parameters.suggest_int(3, 9),
                        'optimizer': Parameters.suggest_categorical(['sgd', 'adam', 'rmsprop']),
                        'activation': Parameters.suggest_categorical(['relu', 'tanh', 'gelu'])}
    return [
        Problem('mixed-shifted-by-category', 'mixed', shifted_params, ShiftedByCategory(), 'minimize', default_budget(8), optimum=0.0,
                optimum_genes={'x0': 2.5, 'x1': 2.5, 'x2': 2.5, 'n0': 1, 'n1': 1, 'n2': 1, 'c0': 'b', 'c1': 'b'}),
        Problem('mixed-hyperparameter-surrogate', 'mixed', surrogate_params, HyperparameterSurrogate(), 'minimize',
                default_budget(6), optimum=0.1,
                optimum_genes={'log_lr': -3.0, 'depth': 6, 'dropout': 0.2, 'batch_size_exponent': 6, 'optimizer': 'adam',
                               'activation': 'gelu'}),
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
    return np.sum(np.where(ones == block, block, block - 1 - ones))


class NKLandscape:
    """Kauffman NK landscape: the fitness is the mean of N random tables, each indexed by a bit and K other bits."""

    def __init__(self, n: int, k: int, seed: int):
        rng = np.random.default_rng(seed)
        self.n, self.k = n, k
        self.tables = rng.random((n, 2 ** (k + 1)))
        self.columns = [[i] + list(rng.choice([j for j in range(n) if j != i], size=k, replace=False)) for i in range(n)]

    def __call__(self, bits):
        indexes = [sum(int(bits[c]) << position for position, c in enumerate(columns)) for columns in self.columns]
        return np.mean(self.tables[np.arange(self.n), indexes])

    def maximum(self) -> float:
        """Exhaustive enumeration of the 2^N genomes."""
        codes = np.arange(2 ** self.n)
        fitness = np.zeros(len(codes))
        for i, columns in enumerate(self.columns):
            index = sum(((codes >> c) & 1) << position for position, c in enumerate(columns))
            fitness += self.tables[i][index]
        return float(fitness.max() / self.n)


class Knapsack:
    """Maximize the value of the chosen items. Overweight solutions score `capacity - weight` (negative)."""

    def __init__(self, n: int, seed: int):
        rng = np.random.default_rng(seed)
        self.weights, self.values = rng.integers(5, 41, n), rng.integers(10, 101, n)
        self.capacity = int(self.weights.sum() // 2)

    def __call__(self, bits):
        weight = int(self.weights @ bits)
        return self.values @ bits if weight <= self.capacity else self.capacity - weight

    def maximum(self) -> float:
        """Dynamic programming over the capacity: best[w] is the best value with total weight at most w."""
        best = np.zeros(self.capacity + 1)
        for weight, value in zip(self.weights, self.values):
            best[weight:] = np.maximum(best[weight:], best[:self.capacity + 1 - weight] + value)
        return float(best[-1])


class MaxCut:
    """Weight of the edges between the two sides of a random weighted graph (edge probability 0.5)."""

    def __init__(self, n: int, seed: int):
        rng = np.random.default_rng(seed)
        self.n = n
        self.weights = np.triu(rng.integers(1, 11, (n, n)) * (rng.random((n, n)) < 0.5), 1).astype(float)

    def __call__(self, bits):
        bits = np.asarray(bits, dtype=float)
        return float(np.sum(self.weights * np.abs(bits[:, None] - bits[None, :])))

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
        return super().__call__({name: LETTERS.index(genes[name]) for name in self.names})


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

    nk, knapsack, max_cut = _nk(), _knapsack(), _max_cut()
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
    problems.append(Problem('string-matching-20', 'combinatorial', list_params(20, LETTERS),
                            LetterObjective(string, 20), 'maximize', default_budget(20), optimum=20.0,
                            optimum_genes={name: LETTERS[i] for name, i in zip(gene_names(20), string.target)}))
    return problems
