import os
import sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from tensorflow.keras.datasets import mnist
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
import numpy as np

from genopt.environment import Environment #pip install genopt

(X_train, y_train), (X_test, y_test) = mnist.load_data()

X_train = X_train.reshape(X_train.shape[0], X_train.shape[1] * X_train.shape[2])
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1] * X_test.shape[2])
num_columns = X_train.shape[1]

params = dict()
for i in range(num_columns):
    params[i] = [0, 1]

def objective(individual):
    (X_train, y_train), (X_test, y_test) = mnist.load_data()

    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1] * X_train.shape[2])
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1] * X_test.shape[2])
    #genes are 0/1 values, so they must be converted to a boolean mask (an int list would select columns 0 and 1)
    columns_mask = np.array([item[1] for item in individual.items()], dtype=bool)
    if not columns_mask.any():
        return 0.0
    X_train = X_train[:, columns_mask]
    X_test = X_test[:, columns_mask]

    model = DecisionTreeClassifier()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    return accuracy_score(y_test, predictions)

if __name__ == '__main__':
    environment = Environment(
        params=params,
        num_population=100,
        crossover_type='three-point',
        mutation_type='single-gene',
        prob_mutation=0.25,
        verbose=2
    )

    results = environment.optimize(objective=objective, direction='maximize', num_generations=25)

    print()
    print(f'EXECUTION TIME={results.execution_time}')
    print(f'BEST SCORE={results.best_score}')
    print(f'BEST INDIVIDUAL={results.best_individual}')
    print('BEST INDIVIDUALS PER GENERATION:')
    print(results.best_per_generation_dataframe)
    print('LAST GENERATION INDIVIDUALS:')
    print(results.last_generation_individuals_dataframe)