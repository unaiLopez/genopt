from typing import Any

from genopt.optimizer import GeneticOptimizer
from genopt.parameters import Parameters
from genopt.results import Results

__version__ = '0.11.0'

__all__ = ['GeneticOptimizer', 'Parameters', 'Results', '__version__']


def __getattr__(name: str) -> Any:
    # PEP 562: the deprecated name is imported lazily so that `import genopt` itself never warns.
    if name == 'Environment':
        from genopt.environment import Environment
        return Environment
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
