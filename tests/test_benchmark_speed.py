import dataclasses
import json
import math
import time

import pytest

from genopt.benchmark import __main__ as cli
from genopt.benchmark import speed
from genopt.benchmark.report import memory_passes, render_markdown, speed_passes, to_json
from genopt.benchmark.runner import run

from tests.test_benchmark import tiny_problems


def small_cases():
    return [case for case in speed.SPEED_CASES if case.name in ('float-10d', 'multi-objective-2')]


def test_speed_cases_cover_the_search_spaces():
    assert [case.name for case in speed.SPEED_CASES] == [
        'float-10d', 'float-30d', 'float-1000d', 'fixed-lists-50', 'mixed', 'multi-objective-2', 'multi-objective-3',
        'float-10000d', 'long-run']


def test_the_long_run_case_uses_its_own_population():
    cases = {case.name: case for case in speed.SPEED_CASES}
    assert cases['long-run'].num_population == 10 and cases['float-10d'].num_population == 100
    results = speed.run_case(cases['long-run'], 100, cases['long-run'].objective)
    assert len(results.last_generation_individuals_dataframe) == 10


def test_the_1000_dimensional_case_has_its_own_evaluation_count():
    cases = {case.name: case for case in speed.SPEED_CASES}
    assert cases['float-1000d'].max_evaluations == 2_000
    assert cases['float-10d'].max_evaluations is None


def test_calibration_is_a_positive_duration():
    assert 0 < speed.calibration_seconds() < 5


def test_measure_returns_positive_finite_numbers_for_every_case():
    cases = [dataclasses.replace(case, max_evaluations=None) for case in speed.SPEED_CASES]  # 300 evaluations each.
    result = speed.measure(repeats=1, cases=cases, max_evaluations=300)
    assert set(result['cases']) == {case.name for case in speed.SPEED_CASES}
    for numbers in [*result['cases'].values(), result]:
        assert all(math.isfinite(numbers[key]) and numbers[key] > 0 for key in ('overhead_us', 'relative'))
    geometric_mean = math.exp(sum(math.log(c['overhead_us']) for c in result['cases'].values()) / len(result['cases']))
    assert result['overhead_us'] == pytest.approx(geometric_mean)


def test_overhead_excludes_the_time_inside_the_objective():
    def slow(genes):
        time.sleep(0.001)
        return sum(genes.values())
    case = speed.SpeedCase('slow', small_cases()[0].params, 'minimize', slow)
    result = speed.measure(repeats=1, cases=[case], max_evaluations=100)
    assert result['cases']['slow']['overhead_us'] < 500


def test_measure_reports_the_peak_memory_of_every_case():
    result = speed.measure(repeats=1, cases=small_cases(), max_evaluations=300)
    peaks = [numbers['peak_mb'] for numbers in result['cases'].values()]
    assert all(peak > 0 for peak in peaks)
    assert min(peaks) <= result['peak_mb'] <= max(peaks)


def fake_speed(relative, peak_mb=None):
    memory = {} if peak_mb is None else {'peak_mb': peak_mb}
    return {'cases': {'a': {'overhead_us': relative, 'relative': relative, **memory}}, 'overhead_us': relative, 'relative': relative, **memory}


def test_memory_gate_allows_the_tolerance_and_passes_without_a_memory_baseline():
    results = {'speed': fake_speed(1.0, peak_mb=1.09)}
    assert memory_passes(results, {'speed': fake_speed(1.0, peak_mb=1.0)}, tolerance=0.10)
    assert not memory_passes({'speed': fake_speed(1.0, peak_mb=1.11)}, {'speed': fake_speed(1.0, peak_mb=1.0)}, tolerance=0.10)
    assert memory_passes(results, {'speed': fake_speed(1.0)}, tolerance=0.10)


def test_markdown_has_a_memory_table_with_the_change_against_the_baseline():
    results = {**run('quick', 1, tiny_problems(), seeds=[0]), 'speed': fake_speed(1.0, peak_mb=3.0)}
    baseline = json.loads(to_json({**results, 'speed': fake_speed(1.0, peak_mb=2.0)}))
    report = render_markdown(results, baseline)
    assert '## Memory' in report and '+50.0 %' in report


def test_speed_gate_fails_on_a_much_faster_baseline_and_passes_on_a_slightly_faster_one():
    results = {'speed': fake_speed(1.0)}
    assert not speed_passes(results, {'speed': fake_speed(0.5)}, tolerance=0.5)  # 2x faster baseline
    assert speed_passes(results, {'speed': fake_speed(1 / 1.2)}, tolerance=0.5)
    assert speed_passes(results, {}, tolerance=0.5) and speed_passes({}, {'speed': fake_speed(1.0)}, tolerance=0.5)


def test_markdown_has_a_speed_table_with_the_change_against_the_baseline():
    results = {**run('quick', 1, tiny_problems(), seeds=[0]), 'speed': fake_speed(1.0)}
    baseline = json.loads(to_json({**results, 'speed': fake_speed(0.8)}))
    report = render_markdown(results, baseline)
    assert '## Speed' in report and '+25.0 %' in report
    assert '## Speed' in render_markdown(results) and '## Speed' not in render_markdown({**results, 'speed': None})


def test_accuracy_is_identical_between_runs_while_speed_differs():
    first, second = run('quick', 1, tiny_problems(), seeds=[0]), run('quick', 1, tiny_problems(), seeds=[0])
    first['speed'] = speed.measure(repeats=1, cases=small_cases(), max_evaluations=200)
    second['speed'] = speed.measure(repeats=1, cases=small_cases(), max_evaluations=200)
    without_speed = lambda results: to_json({key: value for key, value in results.items() if key != 'speed'})
    assert without_speed(first) == without_speed(second)
    assert first['speed'] != second['speed']


def test_cli_gates_on_speed_unless_it_is_skipped(tmp_path, monkeypatch):
    accuracy = run('quick', 1, tiny_problems(), seeds=[0])
    monkeypatch.setattr(cli, 'run', lambda suite, jobs: dict(accuracy))
    monkeypatch.setattr(cli, 'measure', lambda: fake_speed(1.0))
    baseline = tmp_path / 'baseline.json'
    baseline.write_text(to_json({**accuracy, 'speed': fake_speed(0.5)}))
    arguments = ['--suite', 'quick', '--compare', str(baseline)]
    assert cli.main(arguments) == 1
    assert cli.main(arguments + ['--speed-tolerance', '1.5']) == 0
    assert cli.main(arguments + ['--no-speed']) == 0


def test_cli_gates_on_memory(tmp_path, monkeypatch):
    accuracy = run('quick', 1, tiny_problems(), seeds=[0])
    monkeypatch.setattr(cli, 'run', lambda suite, jobs: dict(accuracy))
    monkeypatch.setattr(cli, 'measure', lambda: fake_speed(1.0, peak_mb=2.0))
    baseline = tmp_path / 'baseline.json'
    baseline.write_text(to_json({**accuracy, 'speed': fake_speed(1.0, peak_mb=1.0)}))
    arguments = ['--suite', 'quick', '--compare', str(baseline)]
    assert cli.main(arguments) == 1
    assert cli.main(arguments + ['--memory-tolerance', '1.5']) == 0
