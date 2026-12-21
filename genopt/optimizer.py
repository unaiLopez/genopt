import math
import numbers
import time
import numpy as np

from typing import Callable, List, Optional, Tuple, Union
from genopt.crossover import Crossover
from genopt.evaluation import EvaluationCache, Evaluator, cache_capacity
from genopt import memory
from genopt.genealogy import Genealogy
from genopt.history import history_dataframe, record_generation
from genopt.individual import UNREGISTERED, Individual
from genopt.memory import ThinnedHistory, TopSolutions
from genopt.mutation import Mutation
from genopt.pareto import ParetoArchive, pareto_order, to_minimization_space
from genopt.results import Results, build_results
from genopt.search_space import SearchSpace, validate_params
from genopt.selection import Selection
from genopt.utils import format_duration, get_logger, resolve_weights

MAX_ATTEMPTS_PER_INDIVIDUAL = 5
DIRECTIONS = ('minimize', 'maximize')
logger = get_logger('genopt')

Score = Union[int, float]
Direction = Union[str, List[str]]


class GeneticOptimizer:
    def __init__(self, params: dict, num_population: int = 100, selection_rate: float = 0.5, selection_type: str = 'roulette',
                 tournament_size: int = 5, crossover_type: str = 'sbx', mutation_type: str = 'single-gene',
                 prob_mutation: float = 0.1, elite_rate: float = 0.1, verbose: int = 1,
                 random_state: Union[int, np.random.Generator, None] = None, *, cache_size: int = 100_000):
        if not _is_positive_integer(num_population):
            raise ValueError(f'num_population must be a positive integer. Got {num_population}.')
        for name, rate in [('selection_rate', selection_rate), ('prob_mutation', prob_mutation), ('elite_rate', elite_rate)]:
            if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not 0 <= rate <= 1:
                raise ValueError(f'{name} must be a number between 0 and 1. Got {rate}.')

        if not isinstance(cache_size, (int, np.integer)) or isinstance(cache_size, bool) or cache_size < 0:
            raise ValueError(f'cache_size must be a non negative integer. Got {cache_size}.')

        validate_params(params)
        self.params = params
        self.space = SearchSpace(params)
        self.num_population = num_population
        self.selection_rate = selection_rate
        self.elite_rate = elite_rate
        self.verbose = verbose
        self.selection = Selection(selection_type, tournament_size)
        self.crossover = Crossover(crossover_type)
        self.mutation = Mutation(mutation_type, prob_mutation, self.space)
        if len(params) < self.crossover.min_genes:
            raise ValueError(f'Crossover {crossover_type} needs at least {self.crossover.min_genes} params. '
                             f'Got {len(params)}. Try a crossover with less points.')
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
        _validate_optimize_arguments(direction, score_names, num_generations, timeout, stop_score, max_evaluations, n_jobs)
        multiple_objectives = isinstance(direction, list)
        weights = resolve_weights(weights, len(direction)) if multiple_objectives else None
        archive = ParetoArchive(direction, max_size=self.num_population) if multiple_objectives else None
        rng = np.random.default_rng(self.random_state)
        start_time = time.time()
        history = ThinnedHistory(memory.history_size(len(self.params)))
        genealogy = Genealogy(memory.genealogy_size(len(self.params)))
        top_solutions = None if multiple_objectives else TopSolutions(memory.TOP_SOLUTIONS_SIZE, direction)

        with Evaluator(objective, n_jobs, EvaluationCache(cache_capacity(self.cache_size, len(self.space)))) as evaluator:
            # Generation 0 is the initial random population.
            generation = 0
            evaluations_before = 0
            population = evaluator.evaluate(self._random_individuals(self.num_population, rng, evaluator.cache))
            _register(population, generation, genealogy)
            population = self._sort(population, direction)
            while True:
                if archive is None:
                    best = population[0]
                    best_score = best.fitness
                else:
                    archive.update(population, generation)
                    best = archive.best(weights)
                    best_score = tuple(best.fitness)
                best_id = best.id
                history.append(record_generation(generation, evaluator.num_evaluations, best.codes, best_score, population))
                if top_solutions is not None:
                    top_solutions.update(population, generation)
                solution_ids = archive.ids if archive is not None else top_solutions.ids()
                genealogy.prune([individual.id for individual in population] + solution_ids + [best_id])
                if self.verbose >= 1:
                    logger.info(f'THE BEST SOLUTION IN GENERATION {generation} IS {best.as_dict()} WITH A SCORE OF {best_score}')

                stop_reasons = [reason for reason, is_satisfied in [
                    ('TIMEOUT STOP CRITERIA SATISFIED.', timeout is not None and time.time() - start_time >= timeout),
                    ('SCORE STOP CRITERIA SATISFIED.', stop_score is not None and _reaches(best_score, stop_score, direction)),
                    ('NUM GENERATIONS CRITERIA SATISFIED.', num_generations is not None and generation >= num_generations - 1),
                    ('MAX EVALUATIONS CRITERIA SATISFIED.', max_evaluations is not None and evaluator.num_evaluations >= max_evaluations),
                    # No new genome was evaluated, so the count can no longer reach the budget: the search is probably exhausted.
                    ('NO NEW SOLUTIONS TO EVALUATE.', max_evaluations is not None and generation > 0 and evaluator.num_evaluations == evaluations_before),
                ] if is_satisfied]
                if stop_reasons:
                    if self.verbose >= 1:
                        for message in stop_reasons + ['STOPPING OPTIMIZATION...']:
                            logger.info(message)
                    break

                generation += 1
                evaluations_before = evaluator.num_evaluations
                population = self._next_generation(population, direction, evaluator, rng, generation, genealogy)

        last_generation = [(generation, individual.as_dict(), individual.fitness) for individual in population]
        records = history.items()
        best_per_generation = [(record.generation, self.space.to_dict(record.codes), record.fitness) for record in records]
        results = build_results(best_per_generation, last_generation, direction, score_names,
                                     format_duration(time.time() - start_time), archive, weights, evaluator.num_evaluations,
                                     None if top_solutions is None else top_solutions.solutions())
        results.history_dataframe = history_dataframe(records, direction, score_names)
        results.genealogy, results.best_id = genealogy, best_id
        results.log_params = [name for name, param in self.params.items() if isinstance(param, dict) and param.get('log')]
        return results

    def _next_generation(self, population: List[Individual], direction: Direction, evaluator: Evaluator,
                         rng: np.random.Generator, generation: int, genealogy: Genealogy) -> List[Individual]:
        """Elite + mutated children of the selected parents + new random individuals up to num_population."""
        elite = population[:math.ceil(len(population) * self.elite_rate)]
        number_of_pairs = int(len(population) * (1 - self.elite_rate) * self.selection_rate // 2)
        if self.verbose > 1:
            logger.info('Selecting parents and creating children...')
        new_population = self._children(population, number_of_pairs, rng) + elite
        new_population += self._random_individuals(self.num_population - len(new_population), rng, evaluator.cache)
        if self.verbose > 1:
            logger.info('Calculating population fitness...')
        new_population = evaluator.evaluate(new_population)
        _register(new_population, generation, genealogy)
        if isinstance(direction, list):
            # NSGA-II survival: the best individuals of the previous and the new population survive.
            new_population = list({individual.key: individual for individual in population + new_population}.values())
        return self._sort(new_population, direction)[:self.num_population]

    def _children(self, population: List[Individual], number_of_pairs: int, rng: np.random.Generator) -> List[Individual]:
        """Two children per pair of selected parents, bred by crossover then mutated."""
        pairs = self.selection.select(len(population), number_of_pairs, rng)
        codes = np.stack([individual.codes for individual in population])
        children = self.crossover.crossover(codes[pairs[:, 0]], codes[pairs[:, 1]], self.space, rng)
        children, mutated = self.mutation.mutate(children, rng)
        parents = [(population[i].id, population[j].id) for i, j in pairs.tolist()]
        return [Individual(self.space, row, parents=parents[k // 2], origin='mutation' if mutated[k] else 'crossover')
                for k, row in enumerate(_own_rows(children))]

    def _random_individuals(self, count: int, rng: np.random.Generator, cache: EvaluationCache) -> List[Individual]:
        """Random individuals avoiding evaluated genomes (a few attempts, so small search spaces still work)."""
        codes = self.space.random(count, rng)
        for _ in range(MAX_ATTEMPTS_PER_INDIVIDUAL - 1):
            seen, duplicated = set(), list()
            for row, key in enumerate(map(SearchSpace.key, codes)):
                if key in cache or key in seen:
                    duplicated.append(row)
                seen.add(key)
            if not duplicated:
                break
            codes[duplicated] = self.space.random(len(duplicated), rng)
        return [Individual(self.space, row) for row in _own_rows(codes)]

    @staticmethod
    def _sort(population: List[Individual], direction: Direction) -> List[Individual]:
        """From best to worst. Multiple objectives are sorted by Pareto front and crowding distance (NSGA-II)."""
        if isinstance(direction, str):
            for individual in population:
                if not isinstance(individual.fitness, numbers.Real):
                    raise ValueError(f'The objective must return a number for single objective optimization. Got {individual.fitness!r}.')
            direction = [direction]
        elif any(not isinstance(individual.fitness, (list, tuple, np.ndarray)) or len(individual.fitness) != len(direction)
                 for individual in population):
            raise ValueError('The objective must return one value per direction.')
        scores = to_minimization_space([individual.fitness for individual in population], direction)  # NaN is the worst score.
        if scores.shape[1] == 1:
            return [population[i] for i in np.argsort(scores[:, 0], kind='stable')]
        return [population[i] for i in pareto_order(scores)]


def _own_rows(codes: np.ndarray) -> List[np.ndarray]:
    """One array per row: a row view would keep the whole matrix alive as long as the solution is stored."""
    return [row.copy() for row in codes]


def _register(individuals: List[Individual], generation: int, genealogy: Genealogy) -> None:
    """Adds the evaluated individuals born in this generation (the survivors are already registered)."""
    for individual in individuals:
        if individual.id == UNREGISTERED:
            individual.generation = generation
            genealogy.add(individual)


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
                                 timeout: Optional[float], stop_score, max_evaluations: Optional[int], n_jobs: int) -> None:
    if num_generations is None and timeout is None and stop_score is None and max_evaluations is None:
        raise ValueError('Stop criteria does not exist. Define num_generations, timeout, stop_score, max_evaluations or all of them.')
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
            if value is not None and (not isinstance(value, (list, tuple)) or len(value) != len(direction)):
                raise ValueError(f'{name} must be a list with a value per objective for multiple objective optimization.')
    else:
        raise ValueError(f'Direction {direction} not supported. Must be of type str or List[str].')
    for single_direction in directions:
        if single_direction not in DIRECTIONS:
            raise ValueError(f'Direction {single_direction} not supported. Must be one of {DIRECTIONS}.')
