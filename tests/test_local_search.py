import numpy as np
import pytest

from genopt.local_search import bfgs, ma_es

pytestmark = pytest.mark.filterwarnings('error')


def refine(search, function, dims, budget, start=0.9, seed=0):
    """The best value found by the search, the evaluations it used and the points it asked for."""
    x = np.full(dims, start)
    values = []
    points = []
    searching = search(x, function(x), np.full(dims, 0.1), np.random.default_rng(seed))
    batch = next(searching)
    try:
        while len(values) < budget:
            new_values = np.array([function(point) for point in batch])
            values += new_values.tolist()
            points.append(batch)
            batch = searching.send(new_values)
    except StopIteration:
        pass
    return min(values), len(values), np.concatenate(points)


def sphere(x):
    return float(((x - 0.3) ** 2).sum())


def rotated_ellipsoid(x):
    rotation = np.linalg.qr(np.random.default_rng(1).normal(size=(len(x), len(x))))[0]
    return float((10.0 ** np.linspace(0, 3, len(x)) * (rotation @ (x - 0.3)) ** 2).sum())


def rosenbrock(x):
    z = 4 * x - 1.8
    return float((100 * (z[1:] - z[:-1] ** 2) ** 2 + (1 - z[:-1]) ** 2).sum())


@pytest.mark.parametrize('search, budget', [(bfgs, 1500), (ma_es, 6000)])
@pytest.mark.parametrize('function', [sphere, rotated_ellipsoid, rosenbrock])
def test_the_optimum_is_reached(search, budget, function):
    best, evaluations, _ = refine(search, function, 8, budget)
    assert best < 1e-9
    assert evaluations < budget  # It stops by itself when it converges.


def test_ma_es_with_a_diagonal_matrix():
    assert refine(ma_es, sphere, 80, 20_000)[0] < 1e-9


@pytest.mark.parametrize('search', [bfgs, ma_es])
def test_points_stay_in_bounds_when_the_optimum_is_a_corner(search):
    best, _, points = refine(search, lambda x: float(x.sum()), 5, 5000)
    assert points.min() >= 0 and points.max() <= 1
    assert best < 1e-6


@pytest.mark.parametrize('search', [bfgs, ma_es])
@pytest.mark.parametrize('function', [lambda x: 1.0, lambda x: 1.0 if (x == 0.9).all() else np.inf],
                         ids=['constant', 'infinite around the start'])
def test_a_search_without_progress_stops(search, function):
    assert refine(search, function, 5, 5000)[1] < 1000


@pytest.mark.parametrize('search', [bfgs, ma_es])
def test_one_parameter(search):
    assert refine(search, sphere, 1, 3000)[0] < 1e-9


def test_bfgs_ends_quietly_at_the_exact_optimum():
    for start in np.random.default_rng(0).random(200):
        assert refine(bfgs, lambda x: float((10 * x[0] - 6) ** 2), 1, 1000, start)[0] < 1e-15


@pytest.mark.parametrize('search', [bfgs, ma_es])
@pytest.mark.parametrize('scale', [1e-310, 1e100])
def test_objectives_of_extreme_scale(search, scale):
    assert refine(search, lambda x: scale * sphere(x), 3, 3000)[0] <= 1e-6 * scale * sphere(np.full(3, 0.9))


@pytest.mark.parametrize('dims', [1, 2, 3, 5])
def test_ma_es_does_not_get_stuck_near_a_bound(dims):
    for seed in range(20):
        assert refine(ma_es, sphere, dims, 5000, seed=seed)[0] < 1e-9
