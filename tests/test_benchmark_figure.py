import copy
import json

import pytest

pytest.importorskip('plotly')

from genopt.benchmark.figure import figure, speed_figure
from genopt.benchmark.report import build_report


def results(seeds_by_category=None):
    seeds_by_category = seeds_by_category or {'a': 10, 'b': 3}
    problems = {}
    for category, seeds in seeds_by_category.items():
        for index in range(4 if category == 'a' else 2):
            problems[f'{category}{index}'] = {
                'category': category, 'final': 2.0 + index, 'anytime': 1.0, 'random_search': 1.0,
                'seeds': {'final': [2.0 + index + 0.1 * k for k in range(seeds)], 'random_search': [1.0] * seeds}}
    categories = {}
    for category in seeds_by_category:
        final = 3.0 if category == 'a' else 2.0
        categories[category] = {'final': final, 'anytime': 1.0, 'random_search': 1.0}
    overheads = {'float-30d': 60.0, 'float-10d': 28.0, 'float-1000d': 1600.0}
    cases = {name: {'overhead_us': overhead, 'relative': overhead * 20} for name, overhead in overheads.items()}
    speed = {'calibration_seconds': 0.05, 'overhead_us': 76.0, 'relative': 1500.0, 'cases': cases}
    return {'suite': 'quick', 'version': '0', 'score': 2.5, 'anytime_score': 1.0, 'random_search_score': 1.0,
            'categories': categories, 'problems': problems, 'speed': speed}


def texts(fig):
    return ' '.join(a.text for a in fig.layout.annotations)


def test_row_labels_carry_problem_and_seed_counts():
    fig = figure(build_report(results()))
    labels = ' '.join(fig.layout.yaxis.ticktext)
    assert '4 problems · 10 seeds' in labels and '2 problems · 3 seeds' in labels
    assert 'ALL' in labels and '6 problems · mean of 2 categories' in labels


def test_one_dot_per_problem():
    report = build_report(results())
    fig = figure(report)
    dots = [t for t in fig.data if t.type == 'scatter' and t.marker.size == 7.5][0]
    assert len(dots.x) == len(report['problems']) == 6


def test_top_axis_and_title():
    fig = figure(build_report(results()))
    assert list(fig.layout.xaxis2.ticktext) == ['×1', '×10⁻²', '×10⁻⁴', '×10⁻⁶', '×10⁻⁸']
    assert list(fig.layout.xaxis2.tickvals) == [0, 25, 50, 75, 100]
    assert 'Remaining error compared with a random point' in fig.layout.xaxis2.title.text
    assert 'genopt scores' in fig.layout.title.text and '/ 100' in fig.layout.title.text


def test_dagger_only_below_five_seeds():
    few = texts(figure(build_report(results())))
    assert few.count('†') == 2  # The value label and the footnote.
    assert 'only 3 seeds per problem' in few
    many = texts(figure(build_report(results({'a': 10, 'b': 5}))))
    assert '†' not in many


def test_speed_figure_one_point_per_case_sorted_with_and_without_baseline():
    data = results()
    fig = speed_figure(data)
    points = [t for t in fig.data if t.type == 'scatter']
    assert len(points) == 1 and len(points[0].x) == 3
    assert list(points[0].x) == sorted(points[0].x)
    assert 'typical: 76 µs' in texts(fig) and 'about 8 %' in texts(fig)
    assert 'baseline' not in texts(fig)
    old = copy.deepcopy(data)
    old['speed']['cases']['float-10d']['overhead_us'] = 14.0
    with_baseline = speed_figure(data, old)
    assert len([t for t in with_baseline.data if t.type == 'scatter']) == 2
    assert '+100 %' in texts(with_baseline)


def test_speed_figure_axis_covers_every_case():
    data = results()
    data['speed']['cases']['float-1000d']['overhead_us'] = 18_000.0  # e.g. a genome of 10 000 genes.
    data['speed']['cases']['float-10d']['overhead_us'] = 4.0
    fig = speed_figure(data)
    low, high = fig.layout.xaxis.range
    assert all(low <= x <= high for x in fig.data[0].x)
    assert 10 ** high >= 18_000 * 1.4  # Room for the value label.
    assert all(low <= tick <= high for tick in fig.layout.xaxis.tickvals)


def test_speed_figure_requires_speed_data():
    data = results()
    del data['speed']
    with pytest.raises(ValueError, match='speed'):
        speed_figure(data)


def test_figures_are_deterministic():
    data = results()
    assert figure(build_report(data)).to_json() == figure(build_report(data)).to_json()
    assert speed_figure(data).to_json() == speed_figure(copy.deepcopy(data)).to_json()
    json.loads(figure(build_report(data)).to_json())
