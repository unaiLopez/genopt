"""Serialization of the results (deterministic JSON) and the markdown report with the comparison to a baseline."""
import json

from typing import Any, Optional

DEFAULT_TOLERANCE = 0.02
DECIMALS = 6


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, DECIMALS)
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    return value


def to_json(results: dict) -> str:
    """Sorted keys, rounded floats and no timestamps: the diff of two baselines only shows real changes."""
    return json.dumps(_rounded(results), indent=2, sort_keys=True) + '\n'


def passes(results: dict, baseline: dict, tolerance: float = DEFAULT_TOLERANCE) -> bool:
    """The gate: the suite score may not fall more than `tolerance` below the baseline score."""
    return results['score'] >= baseline['score'] - tolerance


def _delta(value: float, reference: Optional[float]) -> Optional[float]:
    return None if reference is None else value - reference


def render_markdown(results: dict, baseline: Optional[dict] = None, tolerance: float = DEFAULT_TOLERANCE) -> str:
    """Overall score, one table per category and, when a baseline is given, deltas and a PASS / FAIL line."""
    lines = [f"# genopt benchmark (suite `{results['suite']}`, genopt {results['version']})", '',
             f"**Score: {results['score']:.3f}** (anytime {results['anytime_score']:.3f}, "
             f"random search {results['random_search_score']:.3f}). Quality is the number of digits of precision, 0 to 8."]
    if baseline is not None:
        verdict = 'PASS' if passes(results, baseline, tolerance) else 'FAIL'
        lines += ['', f"**{verdict}**: score {results['score']:.3f} vs baseline {baseline['score']:.3f} "
                      f"({results['score'] - baseline['score']:+.3f}, tolerance {tolerance})."]
    for category in sorted(results['categories']):
        means = results['categories'][category]
        baseline_means = (baseline or {}).get('categories', {}).get(category, {})
        change = _delta(means['final'], baseline_means.get('final'))
        header_change = '' if change is None else f', change {change:+.2f}'
        lines += ['', f"## {category} (score {means['final']:.2f}{header_change})", '',
                  '| Problem | genopt final | anytime | random search |' + (' vs baseline |' if baseline else ''),
                  '|---|---:|---:|---:|' + ('---:|' if baseline else '')]
        for name in sorted(n for n, r in results['problems'].items() if r['category'] == category):
            row = results['problems'][name]
            old = ((baseline or {}).get('problems', {}).get(name) or {}).get('final')
            change = _delta(row['final'], old)
            delta = ' | ' + ('new' if change is None else f'{change:+.2f}') if baseline else ''
            lines.append(f"| {name} | {row['final']:.2f} | {row['anytime']:.2f} | {row['random_search']:.2f}{delta} |")
    return '\n'.join(lines) + '\n'
