import os
import sys

import pytest

# Makes the local genopt package importable without installing it.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from genopt.crossover import Crossover
from genopt.mutation import Mutation
from genopt.selection import Selection


@pytest.fixture(autouse=True)
def reset_operator_instances():
    # Selection, Crossover and Mutation cache an instance at class level. Each test starts clean.
    Selection._Selection__instance = None
    Crossover._Crossover__instance = None
    Mutation._Mutation__instance = None
    yield
