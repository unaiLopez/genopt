import math
import time
import numpy as np

from multiprocessing import Pool, cpu_count
from typing import Callable, List, Optional, Tuple, Union
from genopt.crossover import Crossover
from genopt.individual import Individual
from genopt.mutation import Mutation
from genopt.pareto import ParetoArchive, pareto_order, to_minimization_space
from genopt.results import Results, build_results
from genopt.search_space import validate_params
from genopt.selection import Selection
from genopt.utils import format_duration, get_logger, resolve_weights

MAX_ATTEMPTS_PER_INDIVIDUAL = 5
DIRECTIONS = ('minimize', 'maximize')
logger = get_logger('genopt')

Score = Union[int, float]
Direction = Union[str, List[str]]


class GeneticOptimizer:
    def __init__(self, params: dict, num_population: int = 100, selection_rate: float = 0.5, selection_type: str = 'roulette',
                 tournament_size: int = 5, crossover_type: str = 'one-point', mutation_type: str = 'single-gene',
                 prob_mutation: float = 0.1, elite_rate: float = 0.1, verbose: int = 1,
                 random_state: Union[int, np.random.Generator, None] = None):
        if not _is_positive_integer(num_population):
            raise ValueError(f'num_population must be a positive integer. Got {num_population}.')
        for name, rate in [('selection_rate', selection_rate), ('prob_mutation', prob_mutation), ('elite_rate', elite_rate)]:
            if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not 0 <= rate <= 1:
                raise ValueError(f'{name} must be a number between 0 and 1. Got {rate}.')

        validate_params(params)
        self.params = params
        self.num_population = num_population
        self.selection_rate = selection_rate
        self.elite_rate = elite_rate
        self.verbose = verbose
        self.selection = Selection(selection_type, tournament_size)
        self.crossover = Crossover(crossover_type)
        self.mutation = Mutation(mutation_type, prob_mutation, params)
        if len(params) < self.crossover.min_genes:
            raise ValueError(f'Crossover {crossover_type} needs at least {self.crossover.min_genes} params. '
                             f'Got {len(params)}. Try a crossover with less points.')
        _validate_random_state(random_state)
        self.random_state = random_state
        self.results = Results()
        self.history_genomes = set()
        self.num_evaluations = 0

    def optimize(self, objective: Callable[[dict], Union[Score, Tuple[Score, ...]]], direction: Direction,
                 weights: List[float] = None, score_names: Union[str, List[str]] = None, num_generations: int = None,
                 timeout: float = None, stop_score: Union[Score, List[Score]] = None, n_jobs: int = 1, *,
                 max_evaluations: Optional[int] = None) -> Results:
        """
        Optimizes the objective. To optimize several objectives, pass a list of directions (one per objective):
        the best solution is then the best compromise of the Pareto front according to the weights.

        `max_evaluations` stops after the first generation in which the objective has been called that many times
        (or more), so the run may exceed it by at most one generation.
        """
        _validate_optimize_arguments(direction, score_names, num_generations, timeout, stop_score, max_evaluations)
        multiple_objectives = isinstance(direction, list)
        weights = resolve_weights(weights, len(direction)) if multiple_objectives else None
        archive = ParetoArchive(direction, max_size=self.num_population) if multiple_objectives else None
        self.history_genomes = set()
        self.num_evaluations = 0
        rng = np.random.default_rng(self.random_state)
        start_time = time.time()
        best_per_generation = list()

        # Generation 0 is the initial random population.
        generation = 0
        population = self._evaluate(self._random_individuals(self.num_population, objective, rng), n_jobs)
        population = self._sort(population, direction)
        while True:
            if archive is None:
                best_individual, best_score = population[0].get_name_genome_genes(), population[0].fitness
            else:
                archive.update(population, generation)
                best_individual, best_score = archive.best(weights)
            best_per_generation.append((generation, best_individual, best_score))
            if self.verbose >= 1:
                logger.info(f'THE BEST SOLUTION IN GENERATION {generation} IS {best_individual} WITH A SCORE OF {best_score}')

            stop_reasons = [reason for reason, is_satisfied in [
                ('TIMEOUT STOP CRITERIA SATISFIED.', timeout is not None and time.time() - start_time >= timeout),
                ('SCORE STOP CRITERIA SATISFIED.', stop_score is not None and _reaches(best_score, stop_score, direction)),
                ('NUM GENERATIONS CRITERIA SATISFIED.', num_generations is not None and generation >= num_generations - 1),
                ('MAX EVALUATIONS CRITERIA SATISFIED.', max_evaluations is not None and self.num_evaluations >= max_evaluations),
            ] if is_satisfied]
            if stop_reasons:
                if self.verbose >= 1:
                    for message in stop_reasons + ['STOPPING OPTIMIZATION...']:
                        logger.info(message)
                break

            generation += 1
            population = self._next_generation(population, objective, direction, n_jobs, rng, keep_previous=multiple_objectives)

        last_generation = [(generation, individual.get_name_genome_genes(), individual.fitness) for individual in population]
        self.results = build_results(best_per_generation, last_generation, direction, score_names,
                                     format_duration(time.time() - start_time), archive, weights, self.num_evaluations)
        return self.results

    def _next_generation(self, population: List[Individual], objective: Callable, direction: Direction, n_jobs: int,
                         rng: np.random.Generator, keep_previous: bool) -> List[Individual]:
        """Elite + mutated children of the selected parents + new random individuals up to num_population."""
        elite = population[:math.ceil(len(population) * self.elite_rate)]
        number_of_pairs = int(len(population) * (1 - self.elite_rate) * self.selection_rate // 2)
        if self.verbose > 1:
            logger.info('Selecting parents and creating children...')
        children = list()
        for parent_1, parent_2 in self.selection.select(population, number_of_pairs, rng):
            for child in self.crossover.crossover(parent_1, parent_2, rng):
                child = self.mutation.mutate(child, rng)
                self.history_genomes.add(tuple(child.genome))
                children.append(child)

        new_population = children + elite
        new_population += self._random_individuals(self.num_population - len(new_population), objective, rng)
        new_population = self._evaluate(new_population, n_jobs)
        if keep_previous:
            # NSGA-II survival: the best individuals of the previous and the new population survive.
            new_population = list({tuple(individual.genome): individual for individual in population + new_population}.values())
        return self._sort(new_population, direction)[:self.num_population]

    def _random_individuals(self, count: int, objective: Callable, rng: np.random.Generator) -> List[Individual]:
        """Random individuals avoiding genomes seen before (a few attempts, so small search spaces still work)."""
        individuals = list()
        for _ in range(count):
            for _ in range(MAX_ATTEMPTS_PER_INDIVIDUAL):
                individual = Individual.random(self.params, objective, rng)
                if tuple(individual.genome) not in self.history_genomes:
                    break
            self.history_genomes.add(tuple(individual.genome))
            individuals.append(individual)
        return individuals

    def _evaluate(self, individuals: List[Individual], n_jobs: int) -> List[Individual]:
        if self.verbose > 1:
            logger.info('Calculating population fitness...')
        self.num_evaluations += len(individuals)
        if n_jobs == 1:
            return [_calculate_fitness(individual) for individual in individuals]
        with Pool(cpu_count() if n_jobs == -1 else n_jobs) as pool:
            return pool.map(_calculate_fitness, individuals)

    @staticmethod
    def _sort(population: List[Individual], direction: Direction) -> List[Individual]:
        """From best to worst. Multiple objectives are sorted by Pareto front and crowding distance (NSGA-II)."""
        if isinstance(direction, str):
            return sorted(population, key=lambda individual: individual.fitness, reverse=direction == 'maximize')
        for individual in population:
            if not isinstance(individual.fitness, (list, tuple, np.ndarray)) or len(individual.fitness) != len(direction):
                raise ValueError('The objective must return one value per direction.')
        scores = to_minimization_space([individual.fitness for individual in population], direction)
        return [population[i] for i in pareto_order(scores)]


def _calculate_fitness(individual: Individual) -> Individual:
    individual.calculate_fitness()
    return individual


def _reaches(score, stop_score, direction: Direction) -> bool:
    """True if the score reaches the stop score in every objective."""
    if isinstance(direction, str):
        score, stop_score, direction = [score], [stop_score], [direction]
    return all(value <= limit if single_direction == 'minimize' else value >= limit
               for value, limit, single_direction in zip(score, stop_score, direction))


def _validate_random_state(random_state) -> None:
    try:
        np.random.default_rng(random_state)
    except (TypeError, ValueError) as error:
        raise ValueError(f'random_state must be None, a non negative integer or a numpy Generator. Got {random_state!r}.') from error


def _is_positive_integer(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value >= 1


def _validate_optimize_arguments(direction: Direction, score_names, num_generations: Optional[int],
                                 timeout: Optional[float], stop_score, max_evaluations: Optional[int]) -> None:
    if num_generations is None and timeout is None and stop_score is None and max_evaluations is None:
        raise ValueError('Stop criteria does not exist. Define num_generations, timeout, stop_score, max_evaluations or all of them.')
    if num_generations is not None and not _is_positive_integer(num_generations):
        raise ValueError(f'num_generations must be a positive integer. Got {num_generations}.')
    if max_evaluations is not None and not _is_positive_integer(max_evaluations):
        raise ValueError(f'max_evaluations must be a positive integer. Got {max_evaluations}.')
    if timeout is not None and timeout < 0:
        raise ValueError(f'timeout must be a positive number. Got {timeout}.')

    if isinstance(direction, str):
        directions = [direction]
        if score_names is not None and not isinstance(score_names, str):
            raise ValueError('score_names must be a string for single objective optimization.')
        if isinstance(stop_score, (list, tuple)):
            raise ValueError('stop_score must be a number for single objective optimization.')
    elif isinstance(direction, list):
        directions = direction
        for name, value in [('score_names', score_names), ('stop_score', stop_score)]:
            if value is not None and (not isinstance(value, (list, tuple)) or len(value) != len(direction)):
                raise ValueError(f'{name} must be a list with a value per objective for multiple objective optimization.')
    else:
        raise ValueError(f'Direction {direction} not supported. Must be of type str or List[str].')
    for single_direction in directions:
        if single_direction not in DIRECTIONS:
            raise ValueError(f'Direction {single_direction} not supported. Must be one of {DIRECTIONS}.')
