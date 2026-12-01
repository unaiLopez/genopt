"""
Multi-objective feature selection: maximize the accuracy of a decision tree while minimizing the number of
features it uses. Every gene is 1 (use the feature) or 0 (drop it).
Requires scikit-learn.
"""
import os
import sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

from genopt.environment import Environment  # pip install genopt

X, y = load_digits(return_X_y=True)

# One binary param per feature (8x8 pixel images: 64 features).
params = {f'pixel_{i}': [0, 1] for i in range(X.shape[1])}


def objective(individual):
    mask = np.array(list(individual.values()), dtype=bool)
    if not mask.any():
        return 0.0, 0
    accuracy = float(cross_val_score(DecisionTreeClassifier(random_state=0), X[:, mask], y, cv=3).mean())
    return accuracy, int(mask.sum())


if __name__ == '__main__':
    environment = Environment(params=params, num_population=50, crossover_type='uniform', prob_mutation=0.3, random_state=42)
    results = environment.optimize(
        objective=objective,
        direction=['maximize', 'minimize'],
        weights=[0.8, 0.2],
        score_names=['accuracy', 'number_of_features'],
        num_generations=20,
        n_jobs=-1,
    )

    print(f'\nEXECUTION TIME={results.execution_time}')
    print(f'BEST SCORE (accuracy, number of features)={results.best_score}')
    print('PARETO FRONT (best trade-offs between accuracy and number of features):')
    print(results.pareto_front_dataframe[['generation', 'accuracy', 'number_of_features']].sort_values('number_of_features').to_string(index=False))
