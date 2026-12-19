import dataclasses
import itertools
import json
import re

import numpy as np
import pytest

from genopt.benchmark import __main__ as cli
from genopt.benchmark.catalog import all_problems, suite_problems
from genopt.benchmark.functions_discrete import Knapsack, MaxCut, NKLandscape
from genopt.benchmark.functions_multi_objective import BiObjectiveKnapsack
from genopt.benchmark.confidence import bootstrap_scores
from genopt.benchmark.metrics import hypervolume, non_dominated, quality, to_score
from genopt.benchmark.report import DEFAULT_TOLERANCE, build_report, passes, render_markdown, to_json
from genopt.benchmark.runner import run
from genopt.pareto import to_minimization_space

PROBLEMS = {problem.name: problem for problem in all_problems()}
SINGLE_OBJECTIVE = [name for name, problem in PROBLEMS.items() if not problem.is_multi_objective and problem.optimum_genes]
MULTI_OBJECTIVE = [name for name, problem in PROBLEMS.items() if problem.is_multi_objective]


def tiny_problems():
    """Two cheap problems (one single and one multiple objective) with tiny budgets."""
    return [dataclasses.replace(PROBLEMS[name], budget=300) for name in ['sphere-2d', 'schaffer-n1']]


@pytest.mark.parametrize('name', SINGLE_OBJECTIVE)
def test_objective_at_the_known_optimum(name):
    problem = PROBLEMS[name]
    assert problem.objective(problem.optimum_genes) == pytest.approx(problem.optimum, abs=1e-3 * max(1, abs(problem.optimum)))


@pytest.mark.parametrize('name', MULTI_OBJECTIVE)
def test_objective_at_a_point_of_the_true_front(name):
    problem = PROBLEMS[name]
    point = to_minimization_space([problem.objective(problem.optimum_genes)], problem.direction)[0]
    assert np.abs(problem.true_front - point).max(axis=1).min() < 1e-9


def test_catalog_is_broad_and_the_quick_suite_is_low_dimensional():
    assert len(PROBLEMS) >= 100
    assert {p.name for p in PROBLEMS.values() if p.category == 'log-scale'} == {
        'log-hyperparameter-surrogate', 'log-distance-10d', 'log-integer-distance-5d'}
    assert {problem.category for problem in PROBLEMS.values()} == {
        'unimodal', 'multimodal', 'low-dimensional', 'integer', 'mixed', 'combinatorial', 'multi-objective',
        'high-dimensional', 'log-scale'}
    assert all(problem.dims <= 10 for problem in suite_problems('quick'))
    assert {problem.budget for problem in PROBLEMS.values()} <= set(range(2000, 20001, 1000))


HIGH_DIMENSIONAL = [problem for problem in PROBLEMS.values() if problem.category == 'high-dimensional']


def test_high_dimensional_problems_use_three_seeds_and_only_run_in_the_full_suite():
    assert {problem.dims for problem in HIGH_DIMENSIONAL} == {100, 300, 1000}
    assert len(HIGH_DIMENSIONAL) == 18
    assert all(problem.seeds == 3 and problem.budget == 20_000 for problem in HIGH_DIMENSIONAL)
    assert PROBLEMS['sphere-30d'].seeds == 10
    assert not set(HIGH_DIMENSIONAL) & set(suite_problems('quick'))
    assert set(HIGH_DIMENSIONAL) <= set(suite_problems('full'))


@pytest.mark.parametrize('problem', HIGH_DIMENSIONAL, ids=lambda problem: problem.name)
def test_high_dimensional_objective_at_the_optimum(problem):
    assert problem.objective(problem.optimum_genes) == pytest.approx(problem.optimum, abs=1e-3 * max(1, abs(problem.optimum)))


def test_runner_uses_the_seeds_of_each_problem():
    problem = dataclasses.replace(PROBLEMS['sphere-2d'], budget=300, seeds=2)
    results = run('full', problems=[problem, dataclasses.replace(problem, name='other', seeds=1)])
    assert set(results['problems']) == {'sphere-2d', 'other'}


def test_exact_optima_agree_with_brute_force_on_small_instances():
    nk, knapsack, cut = NKLandscape(8, 2, seed=1), Knapsack(10, seed=1), MaxCut(8, seed=1)
    for instance, size in [(nk, 8), (knapsack, 10), (cut, 8)]:
        best = max(instance(np.array(bits)) for bits in itertools.product([0, 1], repeat=size))
        assert instance.maximum() == pytest.approx(best)
    small = BiObjectiveKnapsack(8, seed=1)
    points = np.array([[-small.values @ np.array(b), small.weights @ np.array(b)] for b in itertools.product([0, 1], repeat=8)])
    assert np.array_equal(small.front(), non_dominated(points))


def test_quality_is_the_digits_of_precision():
    assert quality(1.0) == 0
    assert quality(0.0) == 8
    assert quality(1e-3) == pytest.approx(3)
    assert quality(5.0) == 0 and quality(-1.0) == 8


def test_hypervolume_2d_and_3d_by_hand():
    reference = np.array([4.0, 4.0])
    assert hypervolume(np.array([[1.0, 3.0], [2.0, 2.0], [3.0, 1.0]]), reference) == pytest.approx(6.0)
    assert hypervolume(np.array([[1.0, 1.0], [2.0, 2.0]]), reference) == pytest.approx(9.0)  # The second point is dominated.
    assert hypervolume(np.array([[5.0, 1.0]]), reference) == 0  # Outside of the reference point.
    cube = hypervolume(np.array([[1.0, 1.0, 1.0]]), np.array([3.0, 3.0, 3.0]))
    assert cube == pytest.approx(8.0)
    two = hypervolume(np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0]]), np.array([2.0, 2.0, 2.0]))
    assert two == pytest.approx(3.0)  # Two boxes of volume 2 that share a unit cube.
    with pytest.raises(ValueError):
        hypervolume(np.zeros((1, 4)), np.ones(4))


def test_runner_is_deterministic_and_reports_every_metric():
    first, second = run('quick', 1, tiny_problems(), seeds=[0, 1]), run('quick', 1, tiny_problems(), seeds=[0, 1])
    assert to_json(first) == to_json(second)
    assert set(first['problems']) == {'sphere-2d', 'schaffer-n1'}
    assert set(first['problems']['sphere-2d']) == {'category', 'final', 'anytime', 'random_search', 'seeds'}
    assert first['score'] == pytest.approx(np.mean([c['final'] for c in first['categories'].values()]))
    seeds = first['problems']['sphere-2d']['seeds']
    assert set(seeds) == {'final', 'random_search'} and len(seeds['final']) == len(seeds['random_search']) == 2
    assert np.mean(seeds['final']) == pytest.approx(first['problems']['sphere-2d']['final'])


def test_runner_in_several_processes_gives_the_same_results():
    assert run('quick', 2, tiny_problems(), seeds=[0, 1]) == run('quick', 1, tiny_problems(), seeds=[0, 1])


def test_json_is_sorted_rounded_and_without_timestamps():
    text = to_json({'b': 1.123456789, 'a': {'z': 0.1, 'y': 2}})
    assert text == '{\n  "a": {\n    "y": 2,\n    "z": 0.1\n  },\n  "b": 1.123457\n}\n'


@pytest.fixture
def results():
    return run('quick', 1, tiny_problems(), seeds=[0])


def test_markdown_report_shows_deltas_and_the_verdict(results):
    better = json.loads(to_json(results))
    better['score'] += 0.2  # 2.5 points.
    report = render_markdown(results, better)
    assert 'FAIL' in report and 'PASS' not in report and 'vs baseline' in report and 'points' in report
    assert 'PASS' in render_markdown(results, json.loads(to_json(results)))
    assert 'baseline' not in render_markdown(results).split('Anytime score')[1].split('```')[0]
    assert passes(results, better, tolerance=3)


def test_cli_exit_code_follows_the_comparison(results, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, 'run', lambda suite, jobs: results)
    baseline = tmp_path / 'baseline.json'
    output, markdown = tmp_path / 'results.json', tmp_path / 'results.md'
    baseline.write_text(to_json(results))
    arguments = ['--suite', 'quick', '--compare', str(baseline), '--output', str(output), '--markdown', str(markdown), '--no-speed']
    assert cli.main(arguments) == 0
    assert json.loads(output.read_text())['score'] == pytest.approx(results['score'], abs=1e-6)
    assert 'PASS' in markdown.read_text()

    better = json.loads(baseline.read_text())
    better['score'] += 0.2
    baseline.write_text(json.dumps(better))
    assert cli.main(arguments) == 1
    assert 'FAIL' in markdown.read_text()
    assert cli.main(arguments[:2] + ['--compare', str(baseline), '--tolerance', '3']) == 0
    assert cli.main(['--suite', 'full', '--compare', str(baseline)]) == 2


def test_to_score_anchors():
    assert [to_score(digits) for digits in (0, 4, 8, 9, -1)] == [0, 50, 100, 100, 0]
    assert to_score(quality(1e-4)) == pytest.approx(50) and to_score(1) - to_score(0) == pytest.approx(12.5)


def seed_scores():
    return {'a': {'p': [10.0, 20.0, 30.0, 40.0], 'q': [50.0, 60.0, 70.0]}, 'b': {'r': [0.0, 100.0, 50.0, 25.0, 75.0]}}


def test_bootstrap_is_deterministic_and_contains_the_mean():
    first, second = bootstrap_scores(seed_scores()), bootstrap_scores(seed_scores())
    assert first == second
    assert first['problems']['p'][0] < 25 < first['problems']['p'][1]
    assert first['categories']['a'][0] < np.mean([25, 60]) < first['categories']['a'][1]
    assert first['suite'][0] < np.mean([np.mean([25, 60]), 50]) < first['suite'][1]
    assert set(first) == {'problems', 'categories', 'suite'}


def test_bootstrap_degenerate_inputs():
    constant = bootstrap_scores({'a': {'p': [30.0] * 4, 'q': [60.0] * 3}})
    assert constant['suite'] == pytest.approx((45.0, 45.0)) and constant['problems']['p'] == pytest.approx((30.0, 30.0))
    single = bootstrap_scores({'a': {'p': [30.0], 'q': [10.0, 20.0, 30.0]}})
    assert single['problems']['p'] is None and single['problems']['q'] is not None
    assert single['categories']['a'][0] < single['categories']['a'][1]
    assert bootstrap_scores({'a': {'p': [30.0]}})['suite'] is None


def test_json_has_per_seed_digits_and_old_baselines_still_compare(results):
    stored = json.loads(to_json(results))
    assert all(len(row['seeds']['final']) == 1 for row in stored['problems'].values())
    old = json.loads(to_json(results))
    for row in old['problems'].values():
        del row['seeds']
    report = render_markdown(results, old)
    assert 'PASS' in report and ' * |' not in report and '-0.00' not in report
    assert build_report(old)['suite']['final_interval'] is None
    assert '—' in render_markdown(old)  # One seed or no per-seed data: no interval.


def test_markdown_bars_are_sorted_with_intervals_and_the_total_apart():
    results = run('quick', 1, tiny_problems(), seeds=[0, 1, 2])
    report = render_markdown(results)
    assert report.startswith('# genopt benchmark') and '**Score: ' in report and ' / 100** [' in report
    block = report.split('```text\n')[1].split('```')[0].splitlines()
    assert block[-2] == '' and block[-1].startswith('TOTAL')
    scores = [float(re.search(r'░\s+(\d+\.\d)', line.replace('█', '░')).group(1)) for line in block[:-2]]
    assert scores == sorted(scores, reverse=True)
    assert all(line.count('█') + line.count('░') == 40 and '(random search ' in line for line in block if line)


def test_flags_a_baseline_outside_the_interval():
    results = run('quick', 1, tiny_problems(), seeds=[0, 1, 2])
    baseline = json.loads(to_json(results))
    assert '*' not in render_markdown(results, baseline).split('`*`')[0].split('```text')[1]
    for row in baseline['problems'].values():
        row['final'] = 0.0  # Far from the new intervals.
    assert ' *' in render_markdown(results, baseline)


def test_gate_tolerance_is_in_points():
    assert DEFAULT_TOLERANCE == 0.25
    base = {'score': 4.0}
    assert passes({'score': 4.0 - 0.02}, base) and not passes({'score': 4.0 - 0.03}, base)
    assert passes({'score': 3.0}, base, tolerance=12.5)


def test_figure_has_a_bar_per_category_and_the_total():
    pytest.importorskip('plotly')
    from genopt.benchmark.figure import figure
    results = run('quick', 1, tiny_problems(), seeds=[0, 1, 2])
    report = build_report(results)
    fig = figure(report)
    bars = [trace for trace in fig.data if trace.type == 'bar']
    assert sum(len(trace.y) for trace in bars) == len(report['categories']) + 1
    assert list(bars[-1].y) == ['TOTAL'] and list(fig.layout.xaxis.range)[0] == 0
    assert 'genopt benchmark' in fig.layout.title.text and 'random search' in fig.layout.title.text
