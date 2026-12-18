import sys
from pathlib import Path

import pytest

import genopt


def test_public_api_is_exported():
    from genopt import GeneticOptimizer, Parameters, Results

    assert all([GeneticOptimizer, Parameters, Results])
    assert isinstance(genopt.__version__, str)


@pytest.mark.skipif(sys.version_info < (3, 11), reason='tomllib needs Python 3.11+')
def test_version_matches_pyproject():
    import tomllib

    pyproject = Path(__file__).resolve().parent.parent / 'pyproject.toml'
    metadata = tomllib.loads(pyproject.read_text())
    assert metadata['tool']['setuptools']['dynamic']['version'] == {'attr': 'genopt.__version__'}
    assert genopt.__version__ == '0.11.0'
