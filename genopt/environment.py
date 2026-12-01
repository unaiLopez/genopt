import numpy as np
import pandas as pd
import random
import time
import math

from typing import Callable, List, Tuple, Union
from multiprocessing import Pool, cpu_count
from genopt.selection import Selection
from genopt.crossover import Crossover
from genopt.mutation import Mutation
from genopt.individual import Individual
from genopt.datatype_inference import DataTypeInference
from genopt.results import Results
from genopt.utils import define_weights_by_default_if_not_defined, get_logger
from genopt.pareto import ParetoArchive, pareto_order, to_minimization_space


MAX_GENERATIONS = 999999999999999
MAX_ATTEMPS_PER_INDIVIDUAL = 5
SELECTION_TYPES = ('roulette', 'tournament', 'ranking')
CROSSOVER_TYPES = ('one-point', 'two-point', 'three-point', 'uniform')
MIN_GENES_PER_CROSSOVER_TYPE = {'one-point': 2, 'two-point': 3, 'three-point': 4, 'uniform': 1}
MUTATION_TYPES = ('single-gene', 'multiple-genes')
DIRECTIONS = ('minimize', 'maximize')
logger = get_logger('ENVIRONMENT')


def _validate_rate(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f'{name} must be a number between 0 and 1. Got {value}.')


class Environment:
    def __init__(self, params: dict, num_population: int = 100, selection_rate: float = 0.5, selection_type: str = 'roulette', tournament_size: int = 5, crossover_type: str = 'one-point', mutation_type: str = 'single-gene', prob_mutation: float = 0.1, elite_rate: float = 0.1, verbose: int = 1, random_state: int = None):
        if isinstance(num_population, bool) or not isinstance(num_population, (int, np.integer)) or num_population < 1:
            raise ValueError(f'num_population must be a positive integer. Got {num_population}.')
        _validate_rate('selection_rate', selection_rate)
        _validate_rate('prob_mutation', prob_mutation)
        _validate_rate('elite_rate', elite_rate)
        if selection_type not in SELECTION_TYPES:
            raise ValueError(f'Selection {selection_type} not supported. Must be one of {SELECTION_TYPES}.')
        if selection_type == 'tournament' and tournament_size < 2:
            raise ValueError(f'Tournament size must be at least 2. Got {tournament_size}.')
        if crossover_type not in CROSSOVER_TYPES:
            raise ValueError(f'Crossover {crossover_type} not supported. Must be one of {CROSSOVER_TYPES}.')
        if mutation_type not in MUTATION_TYPES:
            raise ValueError(f'Mutation type {mutation_type} not supported. Must be one of {MUTATION_TYPES}.')

        self.params = params
        self.num_population = num_population
        self.selection_rate = selection_rate
        self.selection_type = selection_type
        self.tournament_size = tournament_size
        self.crossover_type = crossover_type
        self.mutation_type = mutation_type
        self.prob_mutation = prob_mutation
        self.elite_rate = elite_rate
        self.verbose = verbose
        self.results = Results()
        self.history_genomes = set()
        self.search_space_type = DataTypeInference.infer_search_space_type(params)
        min_genes = MIN_GENES_PER_CROSSOVER_TYPE[crossover_type]
        if len(params) < min_genes:
            raise ValueError(f'Crossover {crossover_type} needs at least {min_genes} params. Got {len(params)}. Try a crossover with less points.')
        random.seed(random_state)
        np.random.seed(random_state)

    def _is_in_history(self, individual: Individual) -> bool:
        return tuple(individual.genome) in self.history_genomes

    def _add_individual_in_history(self, individual: Individual) -> None:
        self.history_genomes.add(tuple(individual.genome))

    def _create_individual_checking_duplicates(self, objective):
        # Tries to create an individual that has not been seen before. After MAX_ATTEMPS_PER_INDIVIDUAL attemps
        # the last individual is accepted even if it is a duplicate (e.g. small search spaces).
        attemps = 0
        keep = True
        while keep:
            attemps += 1
            individual = Individual(self.params, self.search_space_type, objective)
            individual.initialize_genome()
            if self._is_in_history(individual) == False or attemps >= MAX_ATTEMPS_PER_INDIVIDUAL:
                self._add_individual_in_history(individual)
                keep = False

        return individual

    def _initialize_population(self, objective: Callable[[dict], Union[int,float]]) -> List[Individual]:
        if self.verbose > 1: logger.info(f'Initializing population...')
        population = list()
        for _ in range(self.num_population):
            individual = self._create_individual_checking_duplicates(objective)
            population.append(individual)

        return population

    def _calculate_fitness_process(self, individual: Individual) -> Individual:
        individual.calculate_fitness()
        return individual

    def _calculate_population_fitness(self, individuals: List[Individual], n_jobs: int = 1) -> List[Individual]:
        if self.verbose > 1: logger.info(f'Calculating population fitness...')
        if n_jobs == -1: n_jobs = cpu_count()
        if n_jobs != 1:
            with Pool(n_jobs) as pool:
                new_individuals = pool.map(self._calculate_fitness_process, individuals)
        else:
            new_individuals = list()
            for individual in individuals:
                new_individuals.append(self._calculate_fitness_process(individual))

        return new_individuals

    def _order_population_by_multiple_fitness(self, individuals: List[Individual], direction: List[str], weights: List[Union[int, float]]) -> List[Individual]:
        # Individuals are ordered by Pareto front and, inside each front, by crowding distance (NSGA-II). The order
        # only depends on dominance relations, so it does not change with the scale of the objectives or with the
        # rest of the population. Weights are not used here: they only choose the best compromise solution.
        for individual in individuals:
            if not isinstance(individual.fitness, (list, tuple, np.ndarray)) or len(individual.fitness) != len(direction):
                raise Exception(f'Direction and weights do not match number of fitness values.')
        scores = to_minimization_space([individual.fitness for individual in individuals], direction)

        return [individuals[i] for i in pareto_order(scores)]

    def _order_population_by_single_fitness(self, individuals: List[Individual], direction: str):
        if direction == 'maximize':
            individuals = sorted(individuals, key=lambda individual: individual.fitness, reverse=True)
        elif direction == 'minimize':
            individuals = sorted(individuals, key=lambda individual: individual.fitness)
        else:
            raise Exception(f'Direction {direction} not supported.')

        return individuals

    def _order_population_by_fitness(self, individuals: List[Individual], direction: Union[str, List[str]], weights: List[Union[int, float]]) -> List[Individual]:
        if self.verbose > 1: logger.info(f'Ordering population by fitness...')
        if isinstance(direction, str):
            individuals = self._order_population_by_single_fitness(individuals, direction)
        elif isinstance(direction, list):
            individuals = self._order_population_by_multiple_fitness(individuals, direction, weights)
        else:
            raise Exception(f'Direction {direction} not supported. Must be of type str or List[str]')

        return individuals

    def _run_selection(self, individuals: List[Individual]) -> List[Tuple[Individual, Individual]]:
        if self.verbose > 1: logger.info(f'Selecting parents...')
        selection = Selection.getInstance(self.selection_type, self.tournament_size)

        number_of_parents = int((len(individuals) * (1 - self.elite_rate) * self.selection_rate) // 2)
        parents = selection.selection(individuals, number_of_parents)

        return parents

    def _run_crossover_with_mutation(self, best_parents: List[Tuple[Individual, Individual]]) -> List[Individual]:
        crossover = Crossover.getInstance(self.crossover_type)
        mutation = Mutation.getInstance(self.mutation_type, self.prob_mutation, self.search_space_type, self.params)
        if self.verbose > 1: logger.info(f'Running crossover with mutation...')
        childs = list()
        for parents in best_parents:
            child_1, child_2 = crossover.crossover(parents[0], parents[1])
            child_1 = mutation.mutate(child_1)
            child_2 = mutation.mutate(child_2)
            self._add_individual_in_history(child_1)
            self._add_individual_in_history(child_2)
            childs.append(child_1)
            childs.append(child_2)

        return childs

    def _get_elite(self, individuals: List[Individual]) -> List[Individual]:
        if self.verbose > 1: logger.info(f'Getting elite individuals...')
        elite = individuals[:math.ceil(len(individuals) * self.elite_rate)]

        return elite

    def _check_stop_criterias(self, num_generations, timeout, stop_score):
        if num_generations is None and timeout is None and stop_score is None:
            raise Exception('Stop criteria does not exist. Define num_generations, timeout, stop_score or all of them.')
        if num_generations is None:
            num_generations = MAX_GENERATIONS
        elif isinstance(num_generations, bool) or not isinstance(num_generations, (int, np.integer)) or num_generations < 1:
            raise ValueError(f'num_generations must be a positive integer. Got {num_generations}.')
        if timeout is not None and timeout < 0:
            raise ValueError(f'timeout must be a positive number. Got {timeout}.')
        return num_generations, timeout, stop_score

    def _check_direction(self, direction: Union[str, List[str]], stop_score) -> None:
        if isinstance(direction, str):
            if direction not in DIRECTIONS:
                raise Exception(f'Direction {direction} not supported.')
            if stop_score is not None and isinstance(stop_score, (list, tuple)):
                raise Exception('stop_score must be a number for single objective optimization.')
        elif isinstance(direction, list):
            for single_direction in direction:
                if single_direction not in DIRECTIONS:
                    raise Exception(f'Direction {single_direction} not supported.')
            if stop_score is not None and (not isinstance(stop_score, (list, tuple)) or len(stop_score) != len(direction)):
                raise Exception('stop_score must be a list with a value per objective for multiple objective optimization.')
        else:
            raise Exception(f'Direction {direction} not supported. Must be of type str or List[str]')

    def _check_stop_timeout(self, timeout: Union[float, int], start_time: float) -> bool:
        if timeout is not None:
            elapsed_time = time.time() - start_time
            if elapsed_time >= timeout:
                return True
            else:
                return False
        else:
            return False

    @staticmethod
    def _is_stop_score_reached(stop_score: Union[float, int], best_score: Union[float, int], direction: str) -> bool:
        if direction == 'minimize' and stop_score >= best_score:
            return True
        elif direction == 'maximize' and stop_score <= best_score:
            return True
        else:
            return False

    def _check_stop_score(self, stop_score: Union[float, int, List[Union[float, int]]], best_score: Union[float, int, Tuple[Union[float, int]]], direction: Union[str, List[str]]) -> bool:
        if stop_score is not None:
            if isinstance(direction, list):
                # For multiple objectives the optimization stops when every objective reaches its stop score.
                return all(
                    self._is_stop_score_reached(single_stop_score, single_best_score, single_direction)
                    for single_stop_score, single_best_score, single_direction in zip(stop_score, best_score, direction)
                )
            return self._is_stop_score_reached(stop_score, best_score, direction)
        else:
            return False

    def _check_num_generations_criteria(self, num_generations: int, generation: int) -> bool:
        if num_generations is not None:
            if generation >= num_generations - 1:
                return True
            else:
                return False
        else:
            return False

    def _create_new_individuals(self, individuals, objective):
        num_individuals_to_create = self.num_population - len(individuals)
        for _ in range(num_individuals_to_create):
            individual = self._create_individual_checking_duplicates(objective)
            individuals.append(individual)

        return individuals

    def optimize(self, objective: Callable[[dict], Union[int,float, Tuple[Union[int, float]]]], direction: Union[str, List[str]], weights: List[Union[int, float]] = None, score_names: Union[str, List[str]] = None, num_generations: int = None, timeout: int = None, stop_score: Union[float, int, List[Union[float, int]]] = None, n_jobs: int = 1) -> Results:
        num_generations, timeout, stop_score = self._check_stop_criterias(num_generations, timeout, stop_score)
        self._check_direction(direction, stop_score)
        if isinstance(direction, list):
            weights = define_weights_by_default_if_not_defined(weights, direction)
            if score_names is not None and (not isinstance(score_names, list) or len(score_names) != len(direction)):
                raise Exception('Score_names must be a list with a name per objective for multiple objective optimization.')
        elif score_names is not None and not isinstance(score_names, str):
            raise Exception('Score_names must be string or None type for single objective optimization.')

        # Every optimization starts from scratch.
        self.results = Results()
        self.history_genomes = set()
        start_time = time.time()

        # Generation 0 is the initial random population.
        generation = 0
        individuals = self._initialize_population(objective)
        individuals = self._calculate_population_fitness(individuals, n_jobs)
        individuals = self._order_population_by_fitness(individuals, direction, weights)

        # For multiple objectives, the non dominated solutions found are kept in an archive and the best solution
        # is the best compromise of the archive according to the weights.
        archive = ParetoArchive(direction, max_size=self.num_population) if isinstance(direction, list) else None

        while True:
            if archive is None:
                best_individual = individuals[0].get_name_genome_genes()
                best_score = individuals[0].fitness
                stop_score_criteria = self._check_stop_score(stop_score, best_score, direction)
            else:
                archive.update(individuals, generation)
                best_individual, best_score = archive.best(weights)
                stop_score_criteria = self._check_stop_score(stop_score, best_score, direction)
            self.results.add_generation_results(generation, best_score, best_individual)

            stop_timeout_criteria = self._check_stop_timeout(timeout, start_time)
            stop_num_generations_criteria = self._check_num_generations_criteria(num_generations, generation)
            if self.verbose >= 1:
                logger.info(f'THE BEST SOLUTION IN GENERATION {generation} IS {best_individual} WITH A SCORE OF {best_score}')
                if archive is not None:
                    logger.info(f'PARETO FRONT SIZE IN GENERATION {generation} IS {len(archive)}')
                if stop_timeout_criteria:
                    logger.info('TIMEOUT STOP CRITERIA SATISFIED.')
                if stop_score_criteria:
                    logger.info('SCORE STOP CRITERIA SATISFIED.')
                if stop_num_generations_criteria:
                    logger.info('NUM GENERATIONS CRITERIA SATISFIED.')
            if stop_timeout_criteria or stop_score_criteria or stop_num_generations_criteria:
                if self.verbose >= 1: logger.info('STOPPING OPTIMIZATION...')
                break

            generation += 1
            previous_individuals = individuals
            elite_individuals = self._get_elite(individuals)
            parents = self._run_selection(individuals)
            individuals = self._run_crossover_with_mutation(parents)
            individuals.extend(elite_individuals)
            individuals = self._create_new_individuals(individuals, objective)
            individuals = self._calculate_population_fitness(individuals, n_jobs)
            if archive is not None:
                # NSGA-II survival: the best individuals of the previous and the new population survive.
                individuals = list({id(individual): individual for individual in individuals + previous_individuals}.values())
            individuals = self._order_population_by_fitness(individuals, direction, weights)[:self.num_population]

        end_time = time.time()
        self.results.execution_time = end_time - start_time
        self.results.best_score = best_score
        self.results.best_individual = best_individual
        self.results.create_last_generation_individuals_dataframe(generation, individuals, score_names)
        if archive is None:
            self.results.sort_best_per_generation_dataframe(direction, weights, score_names)
        else:
            # Every table is scored with the same fixed reference (the final Pareto front), so the best solution
            # is also the first row of the best per generation dataframe.
            self.results.pareto_front_dataframe = archive.to_dataframe(weights, score_names)
            self.results.sort_best_per_generation_dataframe(direction, weights, score_names, reference=(archive.ideal, archive.nadir))

        return self.results
