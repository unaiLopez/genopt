import math
import numbers
import time
import numpy as np

from typing import Callable, List, Optional, Tuple, Union
from genopt.breeding import Breeder
from genopt.evaluation import EvaluationCache, Evaluator, cache_capacity
from genopt.exploration import Explorer, random_individuals
from genopt import memory
from genopt.genealogy import Genealogy
from genopt.history import history_dataframe, record_generation
from genopt.individual import UNREGISTERED, Individual
from genopt.memory import ThinnedHistory, TopSolutions
from genopt.pareto import ParetoArchive, pareto_order, scores_of
from genopt.results import Results, build_results
from genopt.search_space import SearchSpace, validate_params
from genopt.utils import format_duration, get_logger, resolve_weights

DIRECTIONS = ('minimize', 'maximize')
logger = get_logger('genopt')

Score = Union[int, float]
Direction = Union[str, List[str]]


class GeneticOptimizer:
    def __init__(self, params: dict, num_population: int = 100, selection_rate: float = 0.5, tournament_size: int = 5,
                 prob_mutation: float = 0.1, elite_rate: float = 0.1, verbose: int = 1,
                 random_state: Union[int, np.random.Generator, None] = None, *, cache_size: int = 100_000):
        if not _is_positive_integer(num_population):
            raise ValueError(f'num_population must be a positive integer. Got {num_population}.')
        rates = {'selection_rate': selection_rate, 'prob_mutation': prob_mutation, 'elite_rate': elite_rate}
        for name, rate in rates.items():
            if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not 0 <= rate <= 1:
                raise ValueError(f'{name} must be a number between 0 and 1. Got {rate}.')

        if not _is_positive_integer(tournament_size) or tournament_size < 2:
            raise ValueError(f'tournament_size must be an integer of at least 2. Got {tournament_size}.')
        if not isinstance(cache_size, (int, np.integer)) or isinstance(cache_size, bool) or cache_size < 0:
            raise ValueError(f'cache_size must be a non negative integer. Got {cache_size}.')

        validate_params(params)
        self.params = params
        self.space = SearchSpace(params)
        self.num_population = num_population
        self.selection_rate = selection_rate
        self.elite_rate = elite_rate
        self.verbose = verbose
        self.tournament_size = tournament_size
        self.prob_mutation = prob_mutation
        _validate_random_state(random_state)
        self.random_state = random_state
        self.cache_size = cache_size

    def optimize(self, objective: Callable[[dict], Union[Score, Tuple[Score, ...]]], direction: Direction,
                 weights: List[float] = None, score_names: Union[str, List[str]] = None, num_generations: int = None,
                 timeout: float = None, stop_score: Union[Score, List[Score]] = None, n_jobs: int = 1, *,
                 max_evaluations: Optional[int] = None) -> Results:
        """
        Optimizes the objective. To optimize several objectives, pass a list of directions (one per objective):
        the best solution is then the best compromise of the Pareto front according to the weights.

        `max_evaluations` stops after the first generation in which the objective has been called that many times
        (or more), so the run may exceed it by at most one generation.

        The objective is called once per distinct genome: elite individuals are never re-evaluated and the last
        `cache_size` evaluated genomes are remembered. Use `cache_size=0` for noisy objectives.
        """
        _validate_optimize_arguments(direction, score_names, num_generations, timeout, stop_score, max_evaluations,
                                     n_jobs)
        multiple_objectives = isinstance(direction, list)
        if multiple_objectives:
            directions = direction
            weights = resolve_weights(weights, len(direction))
            archive = ParetoArchive(direction, max_size=self.num_population)
            top_solutions = None
        else:
            directions = [direction]
            weights = None
            archive = None
            top_solutions = TopSolutions(memory.TOP_SOLUTIONS_SIZE, direction)
        rng = np.random.default_rng(self.random_state)
        breeder = Breeder(self.space, self.tournament_size, self.prob_mutation)
        explorer = Explorer(self.space, directions, breeder)
        start_time = time.time()
        history = ThinnedHistory(memory.history_size(len(self.params)))
        genealogy = Genealogy(memory.genealogy_size(len(self.params)))

        cache = EvaluationCache(cache_capacity(self.cache_size, len(self.space)))
        with Evaluator(objective, n_jobs, cache) as evaluator:
            # Generation 0 is the initial random population.
            generation = 0
            evaluations_before = 0
            population = random_individuals(self.space, self.num_population, rng, cache)
            evaluator.evaluate(population)
            _register(population, generation, genealogy)
            population = self._sort(population, direction)
            while True:
                if archive is None:
                    best = population[0]
                    best_score = best.fitness
                    top_solutions.update(population, generation)
                    solution_ids = top_solutions.ids()
                else:
                    archive.update(population, generation)
                    best = archive.best(weights)
                    best_score = tuple(best.fitness)
                    solution_ids = archive.ids
                record = record_generation(generation, evaluator.num_evaluations, best.codes, best_score, population)
                history.append(record)
                population_ids = [individual.id for individual in population]
                genealogy.prune(population_ids + solution_ids + explorer.parents + [best.id])
                if self.verbose >= 1:
                    logger.info(f'THE BEST SOLUTION IN GENERATION {generation} IS {best.as_dict()} '
                                f'WITH A SCORE OF {best_score}')

                stop_reasons = []
                if timeout is not None and time.time() - start_time >= timeout:
                    stop_reasons.append('TIMEOUT STOP CRITERIA SATISFIED.')
                if stop_score is not None and _reaches(best_score, stop_score, direction):
                    stop_reasons.append('SCORE STOP CRITERIA SATISFIED.')
                if num_generations is not None and generation >= num_generations - 1:
                    stop_reasons.append('NUM GENERATIONS CRITERIA SATISFIED.')
                if max_evaluations is not None:
                    if evaluator.num_evaluations >= max_evaluations:
                        stop_reasons.append('MAX EVALUATIONS CRITERIA SATISFIED.')
                    # The count can no longer reach the budget: the search is probably exhausted.
                    if generation > 0 and evaluator.num_evaluations == evaluations_before:
                        stop_reasons.append('NO NEW SOLUTIONS TO EVALUATE.')
                if stop_reasons:
                    if self.verbose >= 1:
                        for message in stop_reasons + ['STOPPING OPTIMIZATION...']:
                            logger.info(message)
                    break

                generation += 1
                evaluations_before = evaluator.num_evaluations
                population = self._next_generation(population, direction, breeder, explorer, evaluator, rng,
                                                   generation, genealogy)

        execution_time = format_duration(time.time() - start_time)
        records = history.items()
        best_per_generation = [(record.generation, record.codes, record.fitness) for record in records]
        last_generation = [(generation, individual.codes, individual.fitness) for individual in population]
        best_solutions = None if top_solutions is None else top_solutions.solutions()
        results = build_results(self.space, best_per_generation, last_generation, direction, score_names,
                                execution_time, archive, weights, evaluator.num_evaluations, best_solutions)
        results.history_dataframe = history_dataframe(records, direction, score_names)
        results.genealogy = genealogy
        results.best_id = best.id
        results.log_params = [name for name, is_log in zip(self.space.names, self.space.log) if is_log]
        return results

    def _next_generation(self, population: List[Individual], direction: Direction, breeder: Breeder, explorer: Explorer,
                         evaluator: Evaluator, rng: np.random.Generator, generation: int,
                         genealogy: Genealogy) -> List[Individual]:
        """
        Elite + mutated children of the selected parents + the solutions the explorer finds with the other evaluations.
        """
        elite_size = math.ceil(len(population) * self.elite_rate)
        elite = population[:elite_size]
        number_of_pairs = int(len(population) * (1 - self.elite_rate) * self.selection_rate // 2)
        if self.verbose > 1:
            logger.info('Selecting parents and creating children...')
        children = breeder.offspring(population, number_of_pairs, explorer.directions, evaluator, rng)
        if self.verbose > 1:
            logger.info('Exploring...')
        count = self.num_population - len(children) - len(elite)
        explored = explorer.explore(population, children, count, evaluator, rng)
        new_population = children + elite + explored
        _register(new_population, generation, genealogy)
        if isinstance(direction, list):
            # NSGA-II survival: the best individuals of the previous and the new population survive.
            by_key = {individual.key: individual for individual in population + new_population}
            new_population = list(by_key.values())
        elif len(new_population) < self.num_population:
            # A local search returns few solutions: the best of the previous population keep the size.
            keys = {individual.key for individual in new_population}
            survivors = [individual for individual in population if individual.key not in keys]
            new_population += survivors[:self.num_population - len(new_population)]
        return self._sort(new_population, direction)[:self.num_population]

    @staticmethod
    def _sort(population: List[Individual], direction: Direction) -> List[Individual]:
        """From best to worst. Multiple objectives are sorted by Pareto front and crowding distance (NSGA-II)."""
        if isinstance(direction, str):
            for individual in population:
                if not isinstance(individual.fitness, numbers.Real):
                    raise ValueError('The objective must return a number for single objective optimization. '
                                     f'Got {individual.fitness!r}.')
            direction = [direction]
        else:
            for individual in population:
                is_sequence = isinstance(individual.fitness, (list, tuple, np.ndarray))
                if not is_sequence or len(individual.fitness) != len(direction):
                    raise ValueError('The objective must return one value per direction.')
        scores = scores_of(population, direction)  # NaN is the worst score.
        if len(direction) == 1:
            order = np.argsort(scores[:, 0], kind='stable')
        else:
            order = pareto_order(scores)
        return [population[i] for i in order]


def _register(individuals: List[Individual], generation: int, genealogy: Genealogy) -> None:
    """Adds the evaluated individuals born in this generation (the survivors are already registered)."""
    for individual in individuals:
        if individual.id == UNREGISTERED:
            individual.generation = generation
            genealogy.add(individual)


def _reaches(score, stop_score, direction: Direction) -> bool:
    """True if the score reaches the stop score in every objective."""
    if isinstance(direction, str):
        score = [score]
        stop_score = [stop_score]
        direction = [direction]
    for value, limit, single_direction in zip(score, stop_score, direction):
        reached = value <= limit if single_direction == 'minimize' else value >= limit
        if not reached:
            return False
    return True


def _validate_random_state(random_state) -> None:
    try:
        np.random.default_rng(random_state)
    except (TypeError, ValueError) as error:
        raise ValueError('random_state must be None, a non negative integer or a numpy Generator. '
                         f'Got {random_state!r}.') from error


def _is_positive_integer(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value >= 1


def _validate_optimize_arguments(direction: Direction, score_names, num_generations: Optional[int],
                                 timeout: Optional[float], stop_score, max_evaluations: Optional[int],
                                 n_jobs: int) -> None:
    if num_generations is None and timeout is None and stop_score is None and max_evaluations is None:
        raise ValueError('Stop criteria does not exist. Define num_generations, timeout, stop_score, max_evaluations '
                         'or all of them.')
    if num_generations is not None and not _is_positive_integer(num_generations):
        raise ValueError(f'num_generations must be a positive integer. Got {num_generations}.')
    if max_evaluations is not None and not _is_positive_integer(max_evaluations):
        raise ValueError(f'max_evaluations must be a positive integer. Got {max_evaluations}.')
    if timeout is not None and timeout < 0:
        raise ValueError(f'timeout must be a non negative number. Got {timeout}.')
    if n_jobs != -1 and not _is_positive_integer(n_jobs):
        raise ValueError(f'n_jobs must be -1 (every CPU core) or a positive integer. Got {n_jobs}.')

    if isinstance(direction, str):
        directions = [direction]
        if score_names is not None and not isinstance(score_names, str):
            raise ValueError('score_names must be a string for single objective optimization.')
        if isinstance(stop_score, (list, tuple)):
            raise ValueError('stop_score must be a number for single objective optimization.')
    elif isinstance(direction, list):
        directions = direction
        for name, value in [('score_names', score_names), ('stop_score', stop_score)]:
            if value is None:
                continue
            if not isinstance(value, (list, tuple)) or len(value) != len(direction):
                raise ValueError(f'{name} must be a list with a value per objective for multiple objective '
                                 'optimization.')
    else:
        raise ValueError(f'Direction {direction} not supported. Must be of type str or List[str].')
    for single_direction in directions:
        if single_direction not in DIRECTIONS:
            raise ValueError(f'Direction {single_direction} not supported. Must be one of {DIRECTIONS}.')
