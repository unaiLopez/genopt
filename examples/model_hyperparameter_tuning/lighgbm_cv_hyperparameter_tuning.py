"""
Hyperparameter tuning of a LightGBM regressor with 3-fold cross validation on the California housing dataset.
Requires lightgbm and scikit-learn.
"""
import os
import sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import cross_val_score

from genopt.environment import Environment  # pip install genopt
from genopt.parameters import Parameters

DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'datasets', 'california_housing.csv')
df = pd.get_dummies(pd.read_csv(DATASET_PATH), drop_first=True, dummy_na=True).dropna()
X, y = df.drop('median_house_value', axis=1), df['median_house_value']

# A flexible search space: integer, float and categorical hyperparameters.
params = {
    'num_leaves': Parameters.suggest_int(2, 256),
    'max_depth': Parameters.suggest_int(3, 20),
    'learning_rate': Parameters.suggest_float(0.0005, 0.1),
    'n_estimators': Parameters.suggest_int(50, 300),
    'objective': Parameters.suggest_categorical(['regression', 'regression_l1']),
}


def objective(individual):
    model = LGBMRegressor(**individual, n_jobs=2, verbosity=-1)
    return -float(np.mean(cross_val_score(model, X, y, cv=3, scoring='neg_mean_absolute_error')))


if __name__ == '__main__':
    environment = Environment(params=params, num_population=40, prob_mutation=0.25, random_state=42)
    results = environment.optimize(objective=objective, direction='minimize', score_names='mae', num_generations=15, n_jobs=-1)

    print(f'\nEXECUTION TIME={results.execution_time}')
    print(f'BEST MAE={results.best_score}')
    print(f'BEST HYPERPARAMETERS={results.best_individual}')
    print('BEST INDIVIDUALS PER GENERATION:')
    print(results.best_per_generation_dataframe)
