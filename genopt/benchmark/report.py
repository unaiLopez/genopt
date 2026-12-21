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


def speed_passes(results: dict, baseline: dict, tolerance: float = DEFAULT_SPEED_TOLERANCE) -> bool:
    """The speed gate: the relative overhead may be at most `tolerance` (a fraction) above the baseline. Without speed data it passes."""
    if not results.get('speed') or not baseline.get('speed'):
        return True
    return results['speed']['relative'] <= baseline['speed']['relative'] * (1 + tolerance)


def memory_passes(results: dict, baseline: dict, tolerance: float = DEFAULT_MEMORY_TOLERANCE) -> bool:
    """The memory gate: the geometric mean of the peaks may be at most `tolerance` (a fraction) above the baseline. Without memory data it passes."""
    peak, old_peak = (results.get('speed') or {}).get('peak_mb'), (baseline.get('speed') or {}).get('peak_mb')
    if peak is None or old_peak is None:
        return True
    return peak <= old_peak * (1 + tolerance)


def _entry(means: dict) -> dict:
    return {metric: to_score(means[metric]) for metric in ('final', 'anytime', 'random_search')}


def build_report(results: dict) -> dict:
    """
    The 0-100 scores with their 95 % bootstrap intervals (see `confidence.py`), computed from the stored digits:
    `{'suite': entry, 'categories': {name: entry}, 'problems': {name: entry + 'category' + 'n_seeds'}}`. An entry has
    `final`, `anytime` and `random_search` (points) and `final_interval` / `random_search_interval`, `(low, high)` or
    None for a single seed.
    """
    problems = {name: {**_entry(row), 'category': row['category'], 'n_seeds': len(row['seeds']['final'])}
                for name, row in results['problems'].items()}
    categories = {name: _entry(means) for name, means in results['categories'].items()}
    suite = _entry({'final': results['score'], 'anytime': results['anytime_score'], 'random_search': results['random_search_score']})
    for metric in ('final', 'random_search'):
        grouped: Dict[str, Dict[str, list]] = {}
        for name, row in results['problems'].items():
            grouped.setdefault(row['category'], {})[name] = [to_score(value) for value in row['seeds'][metric]]
        intervals = bootstrap_scores(grouped)
        for name, interval in intervals['problems'].items():
            problems[name][f'{metric}_interval'] = interval
        for name, interval in intervals['categories'].items():
            categories[name][f'{metric}_interval'] = interval
        suite[f'{metric}_interval'] = intervals['suite']
    return {'suite_name': results['suite'], 'version': results['version'], 'suite': suite, 'categories': categories, 'problems': problems}


def _interval_text(interval: Interval) -> str:
    return '—' if interval is None else f'[{interval[0]:.1f}, {interval[1]:.1f}]'


def _score_text(entry: dict) -> str:
    return f"{entry['final']:.1f} {_interval_text(entry['final_interval'])}"


def _outside(entry: dict, old: Optional[dict]) -> bool:
    """True when the baseline score (mean) is outside the 95 % interval of the new one."""
    interval = entry['final_interval']
    return old is not None and interval is not None and not interval[0] <= old['final'] <= interval[1]


def _change_text(entry: dict, old: Optional[dict]) -> str:
    if old is None:
        return 'new'
    return f"{round(entry['final'] - old['final'], 2) + 0.0:+.2f}" + (' *' if _outside(entry, old) else '')


def _bar(score: float) -> str:
    filled = int(round(score / 100 * BAR_WIDTH))
    return '█' * filled + '░' * (BAR_WIDTH - filled)


def _bar_lines(report: dict, old: Optional[dict]) -> List[str]:
    names = sorted(report['categories'], key=lambda name: -report['categories'][name]['final'])
    width = max(len(name) for name in names + ['TOTAL'])
    texts = {name: _score_text(report['categories'][name]) for name in names}
    texts['TOTAL'] = _score_text(report['suite'])
    text_width = max(len(text) for text in texts.values())
    random_width = max(len(f"(random search {e['random_search']:.1f})") for e in [*report['categories'].values(), report['suite']])

    def line(name: str, entry: dict, previous: Optional[dict]) -> str:
        change = '' if old is None else f"   {_change_text(entry, previous):>8}"
        random_text = f"(random search {entry['random_search']:.1f})"
        return f"{name:<{width}}  {_bar(entry['final'])}  {texts[name]:<{text_width}}   {random_text:<{random_width}}{change}".rstrip()
    lines = [line(name, report['categories'][name], (old or {}).get('categories', {}).get(name)) for name in names]
    return lines + ['', line('TOTAL', report['suite'], (old or {}).get('suite'))]


def render_markdown(results: dict, baseline: Optional[dict] = None, tolerance: float = DEFAULT_TOLERANCE,
                    speed_tolerance: float = DEFAULT_SPEED_TOLERANCE, memory_tolerance: float = DEFAULT_MEMORY_TOLERANCE) -> str:
    """Score out of 100 with its interval, a text barplot of the categories, one table per category and the PASS / FAIL line."""
    report = build_report(results)
    old = build_report(baseline) if baseline is not None else None
    suite = report['suite']
    interval = suite['final_interval']
    lines = [f"# genopt benchmark (suite `{results['suite']}`, genopt {results['version']})", '',
             f"**Score: {suite['final']:.1f} / 100**" + ('' if interval is None else f" [{interval[0]:.1f}, {interval[1]:.1f}]")
             + f" — random search {suite['random_search']:.1f}", '',
             f"Anytime score {suite['anytime']:.1f}. $0$ = no better than a random point, every $+12.5$ points is an error $10\\times$ smaller, "
             "$100$ = solved. Brackets: 95 % bootstrap interval over the seeds."]
    if baseline is not None:
        verdict = 'PASS' if passes(results, baseline, tolerance) else 'FAIL'
        lines += ['', f"**{verdict}**: score {suite['final']:.1f} vs baseline {old['suite']['final']:.1f} "
                      f"({round(suite['final'] - old['suite']['final'], 2) + 0.0:+.2f} points, tolerance {tolerance} points)."]
    lines += ['', '```text', *_bar_lines(report, old), '```']
    if baseline is not None:
        lines += ['', '`*`: the baseline score lies outside the 95 % interval of this run.']
    for category in sorted(report['categories']):
        entry = report['categories'][category]
        previous = ((old or {}).get('categories') or {}).get(category)
        header_change = '' if previous is None else f', change {_change_text(entry, previous)}'
        lines += ['', f"## {category} (score {_score_text(entry)}{header_change})", '',
                  '| Problem | genopt final | anytime | random search |' + (' vs baseline |' if baseline else ''),
                  '|---|---:|---:|---:|' + ('---:|' if baseline else '')]
        for name in sorted(n for n, r in report['problems'].items() if r['category'] == category):
            row = report['problems'][name]
            delta = ' | ' + _change_text(row, ((old or {}).get('problems') or {}).get(name)) if baseline else ''
            lines.append(f"| {name} | {_score_text(row)} | {row['anytime']:.1f} | {row['random_search']:.1f}{delta} |")
    if results.get('speed'):
        lines += _speed_lines(results, baseline, speed_tolerance)
    if (results.get('speed') or {}).get('peak_mb') is not None:
        lines += _memory_lines(results, baseline, memory_tolerance)
    return '\n'.join(lines) + '\n'


def _percent_change(value: float, reference: Optional[float]) -> str:
    return 'new' if reference is None else f'{(value / reference - 1) * 100:+.1f} %'


def _speed_lines(results: dict, baseline: Optional[dict], tolerance: float) -> List[str]:
    """Table of the optimizer overhead per evaluation (excluding the objective); a positive change is slower."""
    speed, old = results['speed'], (baseline or {}).get('speed') or {}
    lines = ['', '## Speed', '', 'Time genopt spends per evaluation without the objective. `relative` is the overhead in '
             'microseconds divided by the calibration time in seconds, comparable between machines: '
             r'$\text{relative} = \dfrac{\text{overhead}\ (\mu\text{s})}{\text{calibration time}\ (\text{s})}$.']
    if old:
        verdict = 'PASS' if speed_passes(results, baseline, tolerance) else 'FAIL'
        lines += ['', f"**{verdict}**: relative overhead {speed['relative']:.0f} vs baseline {old['relative']:.0f} "
                      f"({_percent_change(speed['relative'], old['relative'])}, tolerance {tolerance:.0%})."]
    lines += ['', '| Case | overhead µs / evaluation | relative |' + (' change vs baseline |' if old else ''),
              '|---|---:|---:|' + ('---:|' if old else '')]
    rows = {**speed['cases'], 'geometric mean': speed}
    for name, row in rows.items():
        previous = (old.get('cases', {}) | {'geometric mean': old}).get(name, {}).get('relative') if old else None
        change = f" | {_percent_change(row['relative'], previous)}" if old else ''
        lines.append(f"| {name} | {row['overhead_us']:.1f} | {row['relative']:.0f}{change} |")
    return lines


def _memory_lines(results: dict, baseline: Optional[dict], tolerance: float) -> List[str]:
    """Table of the peak memory of one run of each case; a positive change uses more memory."""
    speed, old = results['speed'], (baseline or {}).get('speed') or {}
    lines = ['', '## Memory', '', 'Peak memory allocated during one run of each speed case (`tracemalloc`).']
    if old.get('peak_mb') is not None:
        verdict = 'PASS' if memory_passes(results, baseline, tolerance) else 'FAIL'
        lines += ['', f"**{verdict}**: peak {speed['peak_mb']:.1f} MB vs baseline {old['peak_mb']:.1f} MB "
                      f"({_percent_change(speed['peak_mb'], old['peak_mb'])}, tolerance {tolerance:.0%})."]
    lines += ['', '| Case | peak MB |' + (' change vs baseline |' if old else ''), '|---|---:|' + ('---:|' if old else '')]
    rows = {**speed['cases'], 'geometric mean': speed}
    for name, row in rows.items():
        previous = (old.get('cases', {}) | {'geometric mean': old}).get(name, {}).get('peak_mb') if old else None
        change = f" | {_percent_change(row['peak_mb'], previous)}" if old else ''
        lines.append(f"| {name} | {row['peak_mb']:.1f}{change} |")
    return lines
