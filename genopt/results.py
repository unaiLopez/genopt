import numpy as np
import pandas as pd

from typing import Union, List, Tuple
from genopt.individual import Individual
from genopt.utils import rename_best_score_name_by_index, define_weights_by_default_if_not_defined
from genopt.pareto import to_minimization_space, weighted_sum_scores

SCORE_COLUMN_DEFAULT_NAME = 'best_score'


def _is_multiple_fitness(fitness) -> bool:
    return isinstance(fitness, (list, tuple, np.ndarray))


class Results:
    def __init__(self):
        self._best_score = None
        self._best_individual = None
        self._execution_time = None
        self._last_generation_individuals_dataframe = pd.DataFrame()
        self._best_per_generation_dataframe = pd.DataFrame()
        self._pareto_front_dataframe = pd.DataFrame()

    @property
    def best_score(self):
        return self._best_score

    @property
    def execution_time(self):
        return self._execution_time

    @property
    def best_individual(self):
        return self._best_individual

    @property
    def last_generation_individuals_dataframe(self):
        return self._last_generation_individuals_dataframe

    @property
    def best_per_generation_dataframe(self):
        return self._best_per_generation_dataframe

    @property
    def pareto_front_dataframe(self):
        # Every non dominated solution found in a multiple objective optimization, from the best to the worst
        # compromise according to the weights. Empty for single objective optimizations.
        return self._pareto_front_dataframe

    @pareto_front_dataframe.setter
    def pareto_front_dataframe(self, pareto_front_dataframe):
        self._pareto_front_dataframe = pareto_front_dataframe

    @best_score.setter
    def best_score(self, best_score):
        self._best_score = best_score

    @execution_time.setter
    def execution_time(self, execution_time):
        # timedelta is not used for formatting because it renders durations longer than a day as 'X days, H:MM:SS'.
        hours, remainder = divmod(execution_time, 3600)
        minutes, seconds = divmod(remainder, 60)
        seconds_string = f'{seconds:09.6f}' if seconds != int(seconds) else f'{int(seconds):02d}'
        self._execution_time = f'{int(hours)} hours {int(minutes):02d} minutes {seconds_string} seconds'

    @best_individual.setter
    def best_individual(self, best_individual):
        self._best_individual = best_individual

    @last_generation_individuals_dataframe.setter
    def last_generation_individuals_dataframe(self, last_generation_individuals_dataframe):
        self._last_generation_individuals_dataframe = last_generation_individuals_dataframe

    @best_per_generation_dataframe.setter
    def best_per_generation_dataframe(self, best_per_generation_dataframe):
        self._best_per_generation_dataframe = best_per_generation_dataframe

    @staticmethod
    def _create_row(generation: int, score, genes: dict) -> dict:
        row = {'generation': generation, SCORE_COLUMN_DEFAULT_NAME: score}
        row.update(genes)
        return row

    @staticmethod
    def _append_rows(df: pd.DataFrame, rows: List[dict]) -> pd.DataFrame:
        df_rows = pd.DataFrame(rows)
        if df.empty:
            return df_rows.reset_index(drop=True)
        return pd.concat([df, df_rows], axis=0, ignore_index=True)

    def add_generation_results(self, generation: int, best_score: Union[int, float], best_individual: dict) -> None:
        row = self._create_row(generation, best_score, best_individual)
        self.best_per_generation_dataframe = self._append_rows(self.best_per_generation_dataframe, [row])

    def create_last_generation_individuals_dataframe(self, generation: int, last_generation_individuals: List[Individual], score_names: Union[None, str, List[str]]) -> None:
        rows = [self._create_row(generation, individual.fitness, individual.get_name_genome_genes()) for individual in last_generation_individuals]
        self.last_generation_individuals_dataframe = self._append_rows(pd.DataFrame(), rows)

        first_fitness = last_generation_individuals[0].fitness
        if _is_multiple_fitness(first_fitness):
            number_of_fitnesses = len(first_fitness)
            if score_names is not None and (not isinstance(score_names, list) or len(score_names) != number_of_fitnesses):
                raise Exception(f'Score_names does not match number of fitness values.')
            df = self.last_generation_individuals_dataframe
            for i in range(number_of_fitnesses):
                df[f'best_score_{i}'] = df[SCORE_COLUMN_DEFAULT_NAME].apply(lambda best_score: best_score[i])
                df = rename_best_score_name_by_index(df, score_names, i)
            df.drop(SCORE_COLUMN_DEFAULT_NAME, axis=1, inplace=True)
            self.last_generation_individuals_dataframe = df
        elif isinstance(score_names, str):
            self.last_generation_individuals_dataframe.rename(columns={
                SCORE_COLUMN_DEFAULT_NAME: score_names
            }, inplace=True)

    def _sort_best_per_generation_dataframe_by_single_objective(self, direction: str, score_names: Union[str, None]) -> None:
        if direction == 'maximize':
            self.best_per_generation_dataframe = self.best_per_generation_dataframe.sort_values(by=SCORE_COLUMN_DEFAULT_NAME, ascending=False, kind='stable')
        elif direction == 'minimize':
            self.best_per_generation_dataframe = self.best_per_generation_dataframe.sort_values(by=SCORE_COLUMN_DEFAULT_NAME, ascending=True, kind='stable')
        else:
            raise Exception(f'Direction {direction} is not supported.')

        if isinstance(score_names, str):
            self.best_per_generation_dataframe.rename(columns={
                SCORE_COLUMN_DEFAULT_NAME: score_names
            }, inplace=True)

    def _sort_best_per_generation_dataframe_by_multiple_objectives(self, direction: List[str], weights: Union[List[float], None], score_names: Union[List[str], None], reference: Union[Tuple[np.ndarray, np.ndarray], None] = None) -> None:
        weights = define_weights_by_default_if_not_defined(weights, direction)
        number_of_fitnesses = len(self.best_per_generation_dataframe[SCORE_COLUMN_DEFAULT_NAME].iloc[0])
        if number_of_fitnesses != len(direction):
            raise Exception(f'Direction and weights do not match number of fitness values.')
        if score_names is not None and number_of_fitnesses != len(score_names):
            raise Exception(f'Score_names does not match number of fitness values.')
        for single_direction in direction:
            if single_direction not in ('minimize', 'maximize'):
                raise Exception(f'Direction {single_direction} is not supported.')
        df = self.best_per_generation_dataframe
        scores = to_minimization_space(df[SCORE_COLUMN_DEFAULT_NAME].tolist(), direction)
        # The reference (ideal and nadir points) must be the same one used to choose the best solution so that
        # rows are comparable. Without reference, the rows of the dataframe are the reference.
        ideal, nadir = reference if reference is not None else (scores.min(axis=0), scores.max(axis=0))
        overall_best_score = weighted_sum_scores(scores, weights, np.asarray(ideal), np.asarray(nadir))
        for i in range(number_of_fitnesses):
            df[f'best_score_{i}'] = df[SCORE_COLUMN_DEFAULT_NAME].apply(lambda best_score: best_score[i])
            df = rename_best_score_name_by_index(df, score_names, i)
        df = df.iloc[np.argsort(-overall_best_score, kind='stable')]
        df.drop([SCORE_COLUMN_DEFAULT_NAME], axis=1, inplace=True)
        self.best_per_generation_dataframe = df

    def sort_best_per_generation_dataframe(self, direction: Union[str, List[str]], weights: Union[List[float], None] = None, score_names: Union[str, List[str]] = None, reference: Union[Tuple[np.ndarray, np.ndarray], None] = None) -> None:
        if isinstance(direction, str):
            if isinstance(score_names, str) or score_names is None:
                self._sort_best_per_generation_dataframe_by_single_objective(direction, score_names)
            else:
                raise Exception(f'Score_names must be string or None type for single objective optimization.')
        elif isinstance(direction, list):
            if (isinstance(weights, list) or weights is None) and (isinstance(score_names, list) or score_names is None):
                self._sort_best_per_generation_dataframe_by_multiple_objectives(direction, weights, score_names, reference)
            else:
                raise Exception(f'Weights and score_names must be list or None type for multiple objective optimization.')
        else:
            raise Exception(f'Direction {direction} not supported. Must be of type str or List[str]')
