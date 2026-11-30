import numpy as np

from copy import copy
from typing import List, Tuple
from genopt.individual import Individual


class Crossover:
    __instance = None

    @staticmethod
    def getInstance(crossover_type: str):
        instance = Crossover.__instance
        if instance is None or instance.crossover_type != crossover_type:
            Crossover(crossover_type)
        return Crossover.__instance

    def __init__(self, crossover_type: str):
        Crossover.__instance = self
        self.crossover_type = crossover_type

    @staticmethod
    def _get_crossover_points(genome_length: int, number_of_points: int) -> List[int]:
        # Valid cut points are 1..genome_length-1 so that every segment contains at least one gene.
        if genome_length - 1 < number_of_points:
            raise Exception(f'Too much points tried for a genome of {genome_length} genes. Try less points for the crossover.')
        points = np.random.choice(np.arange(1, genome_length), size=number_of_points, replace=False)
        return sorted(int(point) for point in points)

    @staticmethod
    def _create_childs(parent_1: Individual, parent_2: Individual, child_1_genome: list, child_2_genome: list) -> Tuple[Individual, Individual]:
        child_1 = copy(parent_1)
        child_2 = copy(parent_2)
        child_1.genome = child_1_genome
        child_2.genome = child_2_genome
        # Childs are new individuals and must not inherit the fitness of their parents.
        child_1.fitness = None
        child_2.fitness = None

        return child_1, child_2

    def _n_point_crossover(self, parent_1: Individual, parent_2: Individual, number_of_points: int) -> Tuple[Individual, Individual]:
        points = self._get_crossover_points(len(parent_1), number_of_points)
        bounds = [0] + points + [len(parent_1)]
        child_1_genome, child_2_genome = list(), list()
        for segment, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
            first, second = (parent_1, parent_2) if segment % 2 == 0 else (parent_2, parent_1)
            child_1_genome += list(first.genome[start:end])
            child_2_genome += list(second.genome[start:end])

        return self._create_childs(parent_1, parent_2, child_1_genome, child_2_genome)

    def _one_point_crossover(self, parent_1: Individual, parent_2: Individual) -> Tuple[Individual, Individual]:
        return self._n_point_crossover(parent_1, parent_2, 1)

    def _two_point_crossover(self, parent_1: Individual, parent_2: Individual) -> Tuple[Individual, Individual]:
        return self._n_point_crossover(parent_1, parent_2, 2)

    def _three_point_crossover(self, parent_1: Individual, parent_2: Individual) -> Tuple[Individual, Individual]:
        return self._n_point_crossover(parent_1, parent_2, 3)

    def _uniform_crossover(self, parent_1: Individual, parent_2: Individual) -> Tuple[Individual, Individual]:
        # Genes are picked by index to preserve their original type (np.random.choice casts mixed types).
        child_1_genome = [genes[np.random.randint(0, 2)] for genes in zip(parent_1.genome, parent_2.genome)]
        child_2_genome = [genes[np.random.randint(0, 2)] for genes in zip(parent_1.genome, parent_2.genome)]

        return self._create_childs(parent_1, parent_2, child_1_genome, child_2_genome)

    def crossover(self, parent_1: Individual, parent_2: Individual) -> Tuple[Individual, Individual]:
        if self.crossover_type == 'one-point':
            return self._one_point_crossover(parent_1, parent_2)
        elif self.crossover_type == 'two-point':
            return self._two_point_crossover(parent_1, parent_2)
        elif self.crossover_type == 'three-point':
            return self._three_point_crossover(parent_1, parent_2)
        elif self.crossover_type == 'uniform':
            return self._uniform_crossover(parent_1, parent_2)
        else:
            raise Exception(f'Crossover {self.crossover_type} not supported.')
