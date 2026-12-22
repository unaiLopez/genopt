"""Serialization of the results (deterministic JSON) and the markdown report with the comparison to a baseline."""
import json

from typing import Any, Dict, List, Optional

from genopt.benchmark.confidence import Interval, bootstrap_scores
from genopt.benchmark.metrics import to_score

DEFAULT_TOLERANCE = 0.25  # Points of the 0-100 score (0.02 digits).
BAR_WIDTH = 40
DECIMALS = 6
DEFAULT_SPEED_TOLERANCE = 0.5
DEFAULT_MEMORY_TOLERANCE = 0.10
GEOMETRIC_MEAN = 'geometric mean'


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, DECIMALS)
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rounded(item) for item in value]
    return value


def to_json(results: dict) -> str:
    """Sorted keys, rounded floats and no timestamps: the diff of two baselines only shows real changes."""
    return json.dumps(_rounded(results), indent=2, sort_keys=True) + '\n'


def passes(results: dict, baseline: dict, tolerance: float = DEFAULT_TOLERANCE) -> bool:
    """The gate: the suite score may not fall more than `tolerance` points (of 0-100) below the baseline score."""
    return to_score(results['score']) >= to_score(baseline['score']) - tolerance


def _speed(results: Optional[dict]) -> dict:
    """The speed section of the results. Empty without results or without speed data."""
    return (results or {}).get('speed') or {}


def speed_passes(results: dict, baseline: dict, tolerance: float = DEFAULT_SPEED_TOLERANCE) -> bool:
    """
    The speed gate: the relative overhead may be at most `tolerance` (a fraction) above the baseline. Without speed data
    it passes.
    """
    return _is_within(_speed(results).get('relative'), _speed(baseline).get('relative'), tolerance)


def memory_passes(results: dict, baseline: dict, tolerance: float = DEFAULT_MEMORY_TOLERANCE) -> bool:
    """
    The memory gate: the geometric mean of the peaks may be at most `tolerance` (a fraction) above the baseline. Without
    memory data it passes.
    """
    return _is_within(_speed(results).get('peak_mb'), _speed(baseline).get('peak_mb'), tolerance)


def _is_within(value: Optional[float], reference: Optional[float], tolerance: float) -> bool:
    if value is None or reference is None:
        return True
    return value <= reference * (1 + tolerance)


def _entry(means: dict) -> dict:
    return {metric: to_score(means[metric]) for metric in ('final', 'anytime', 'random_search')}


def build_report(results: dict) -> dict:
    """
    The 0-100 scores with their 95 % bootstrap intervals (see `confidence.py`), computed from the stored digits:
    `{'suite': entry, 'categories': {name: entry}, 'problems': {name: entry + 'category' + 'n_seeds'}}`. An entry has
    `final`, `anytime` and `random_search` (points) and `final_interval` / `random_search_interval`, `(low, high)` or
    None for a single seed.
    """
    problems = {}
    for name, row in results['problems'].items():
        problems[name] = _entry(row)
        problems[name]['category'] = row['category']
        problems[name]['n_seeds'] = len(row['seeds']['final'])
    categories = {name: _entry(means) for name, means in results['categories'].items()}
    suite = _entry({'final': results['score'], 'anytime': results['anytime_score'],
                    'random_search': results['random_search_score']})

    for metric in ('final', 'random_search'):
        intervals = bootstrap_scores(_seed_scores(results, metric))
        key = f'{metric}_interval'
        for name, interval in intervals['problems'].items():
            problems[name][key] = interval
        for name, interval in intervals['categories'].items():
            categories[name][key] = interval
        suite[key] = intervals['suite']
    return {'suite_name': results['suite'], 'version': results['version'], 'suite': suite, 'categories': categories,
            'problems': problems}


def _seed_scores(results: dict, metric: str) -> Dict[str, Dict[str, List[float]]]:
    """category -> problem -> the score of each seed."""
    scores: Dict[str, Dict[str, List[float]]] = {}
    for name, row in results['problems'].items():
        category_scores = scores.setdefault(row['category'], {})
        category_scores[name] = [to_score(digits) for digits in row['seeds'][metric]]
    return scores


def _interval_text(interval: Interval) -> str:
    if interval is None:
        return '—'
    low, high = interval
    return f'[{low:.1f}, {high:.1f}]'


def _score_text(entry: dict) -> str:
    return f"{entry['final']:.1f} {_interval_text(entry['final_interval'])}"


def _random_text(entry: dict) -> str:
    return f"(random search {entry['random_search']:.1f})"


def _points_change(score: float, old_score: float) -> str:
    change = round(score - old_score, 2) + 0.0  # + 0.0 turns -0.0 into 0.0.
    return f'{change:+.2f}'


def _outside(entry: dict, old: dict) -> bool:
    """True when the baseline score (mean) is outside the 95 % interval of the new one."""
    if entry['final_interval'] is None:
        return False
    low, high = entry['final_interval']
    return not low <= old['final'] <= high


def _change_text(entry: dict, old: Optional[dict]) -> str:
    if old is None:
        return 'new'
    mark = ' *' if _outside(entry, old) else ''
    return _points_change(entry['final'], old['final']) + mark


def _bar(score: float) -> str:
    filled = int(round(score / 100 * BAR_WIDTH))
    return '█' * filled + '░' * (BAR_WIDTH - filled)


def _bar_lines(report: dict, old: Optional[dict]) -> List[str]:
    """One text bar per category, highest score first, and the one of the suite."""
    categories = report['categories']
    names = sorted(categories, key=lambda name: -categories[name]['final'])
    entries = [categories[name] for name in names] + [report['suite']]
    labels = names + ['TOTAL']
    scores = [_score_text(entry) for entry in entries]
    randoms = [_random_text(entry) for entry in entries]
    label_width = max(map(len, labels))
    score_width = max(map(len, scores))
    random_width = max(map(len, randoms))

    lines = []
    for label, entry, score, random in zip(labels, entries, scores, randoms):
        line = f"{label:<{label_width}}  {_bar(entry['final'])}  {score:<{score_width}}   {random:<{random_width}}"
        if old is not None:
            previous = old['suite'] if label == 'TOTAL' else old['categories'].get(label)
            line += f'   {_change_text(entry, previous):>8}'
        lines.append(line.rstrip())
    return lines[:-1] + ['', lines[-1]]


def render_markdown(results: dict, baseline: Optional[dict] = None, tolerance: float = DEFAULT_TOLERANCE,
                    speed_tolerance: float = DEFAULT_SPEED_TOLERANCE,
                    memory_tolerance: float = DEFAULT_MEMORY_TOLERANCE) -> str:
    """
    Score out of 100 with its interval, a text barplot of the categories, one table per category and the PASS / FAIL
    line.
    """
    report = build_report(results)
    old = None if baseline is None else build_report(baseline)
    suite = report['suite']
    headline = f"**Score: {suite['final']:.1f} / 100**"
    if suite['final_interval'] is not None:
        headline += f" {_interval_text(suite['final_interval'])}"
    headline += f" — random search {suite['random_search']:.1f}"

    lines = [f"# genopt benchmark (suite `{results['suite']}`, genopt {results['version']})", '', headline, '',
             f"Anytime score {suite['anytime']:.1f}. $0$ = no better than a random point, every $+12.5$ points is "
             "an error $10\\times$ smaller, $100$ = solved. Brackets: 95 % bootstrap interval over the seeds."]
    if old is not None:
        verdict = _verdict(passes(results, baseline, tolerance))
        old_score = old['suite']['final']
        change = _points_change(suite['final'], old_score)
        lines += ['', f"{verdict}: score {suite['final']:.1f} vs baseline {old_score:.1f} "
                      f"({change} points, tolerance {tolerance} points)."]
    lines += ['', '```text', *_bar_lines(report, old), '```']
    if old is not None:
        lines += ['', '`*`: the baseline score lies outside the 95 % interval of this run.']
    for category in sorted(report['categories']):
        lines += _category_lines(category, report, old)
    if _speed(results):
        lines += _speed_lines(results, baseline, speed_tolerance)
    if _speed(results).get('peak_mb') is not None:
        lines += _memory_lines(results, baseline, memory_tolerance)
    return '\n'.join(lines) + '\n'


def _verdict(is_passed: bool) -> str:
    return '**PASS**' if is_passed else '**FAIL**'


def _category_lines(category: str, report: dict, old: Optional[dict]) -> List[str]:
    """Table of the problems of a category."""
    entry = report['categories'][category]
    title = f'score {_score_text(entry)}'
    header = '| Problem | genopt final | anytime | random search |'
    alignment = '|---|---:|---:|---:|'
    if old is not None:
        header += ' vs baseline |'
        alignment += '---:|'
        if category in old['categories']:
            title += f", change {_change_text(entry, old['categories'][category])}"

    lines = ['', f'## {category} ({title})', '', header, alignment]
    for name, row in sorted(report['problems'].items()):
        if row['category'] != category:
            continue
        line = f"| {name} | {_score_text(row)} | {row['anytime']:.1f} | {row['random_search']:.1f} |"
        if old is not None:
            line += f" {_change_text(row, old['problems'].get(name))} |"
        lines.append(line)
    return lines


def _percent_change(value: float, reference: Optional[float]) -> str:
    if reference is None:
        return 'new'
    change = value / reference - 1
    return f'{change * 100:+.1f} %'


def _speed_lines(results: dict, baseline: Optional[dict], tolerance: float) -> List[str]:
    """Table of the optimizer overhead per evaluation (excluding the objective); a positive change is slower."""
    speed = _speed(results)
    old = _speed(baseline)
    explanation = ('Time genopt spends per evaluation without the objective. `relative` is the overhead in '
                   'microseconds divided by the calibration time in seconds, comparable between machines: '
                   r'$\text{relative} = \dfrac{\text{overhead}\ (\mu\text{s})}{\text{calibration time}\ (\text{s})}$.')
    lines = ['', '## Speed', '', explanation]
    if old:
        verdict = _verdict(speed_passes(results, baseline, tolerance))
        change = _percent_change(speed['relative'], old['relative'])
        lines += ['', f"{verdict}: relative overhead {speed['relative']:.0f} vs baseline {old['relative']:.0f} "
                      f"({change}, tolerance {tolerance:.0%})."]
    rows = {}
    for name, row in _cases(speed).items():
        rows[name] = f"| {name} | {row['overhead_us']:.1f} | {row['relative']:.0f} |"
    header = '| Case | overhead µs / evaluation | relative |'
    return lines + _case_table(header, '|---|---:|---:|', rows, speed, old, 'relative')


def _memory_lines(results: dict, baseline: Optional[dict], tolerance: float) -> List[str]:
    """Table of the peak memory of one run of each case; a positive change uses more memory."""
    speed = _speed(results)
    old = _speed(baseline)
    lines = ['', '## Memory', '', 'Peak memory allocated during one run of each speed case (`tracemalloc`).']
    if old.get('peak_mb') is not None:
        verdict = _verdict(memory_passes(results, baseline, tolerance))
        change = _percent_change(speed['peak_mb'], old['peak_mb'])
        lines += ['', f"{verdict}: peak {speed['peak_mb']:.1f} MB vs baseline {old['peak_mb']:.1f} MB "
                      f"({change}, tolerance {tolerance:.0%})."]
    rows = {name: f"| {name} | {row['peak_mb']:.1f} |" for name, row in _cases(speed).items()}
    return lines + _case_table('| Case | peak MB |', '|---|---:|', rows, speed, old, 'peak_mb')


def _cases(speed: dict) -> Dict[str, dict]:
    """The speed cases and, last, their geometric mean."""
    return {**speed.get('cases', {}), GEOMETRIC_MEAN: speed}


def _case_table(header: str, alignment: str, rows: Dict[str, str], speed: dict, old: dict, metric: str) -> List[str]:
    """The rows (one per case) and, with a baseline, a column with the change of the metric."""
    if not old:
        return ['', header, alignment, *rows.values()]
    lines = ['', f'{header} change vs baseline |', f'{alignment}---:|']
    cases = _cases(speed)
    old_cases = _cases(old)
    for name, row in rows.items():
        previous = old_cases.get(name, {}).get(metric)
        lines.append(f'{row} {_percent_change(cases[name][metric], previous)} |')
    return lines
