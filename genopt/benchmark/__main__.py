"""Command line: `python -m genopt.benchmark --suite full --jobs 4 --compare docs/benchmark/baseline.json`."""
import argparse
import json
import sys

from pathlib import Path
from typing import List, Optional

from genopt.benchmark.catalog import SUITES
from genopt.benchmark.report import DEFAULT_TOLERANCE, passes, render_markdown, to_json
from genopt.benchmark.runner import run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='python -m genopt.benchmark', description='Reproducible benchmark of genopt.')
    parser.add_argument('--suite', choices=SUITES, default='full', help='quick: problems with up to 10 dimensions, 3 seeds.')
    parser.add_argument('--jobs', type=int, default=1, help='Processes used to run the problems in parallel.')
    parser.add_argument('--output', type=Path, help='Write the results as JSON (this is how a baseline is created).')
    parser.add_argument('--compare', type=Path, metavar='BASELINE', help='Compare with a baseline JSON; exit code 1 if the score drops.')
    parser.add_argument('--markdown', type=Path, help='Write the report (with the comparison) as markdown.')
    parser.add_argument('--tolerance', type=float, default=DEFAULT_TOLERANCE, help='Allowed drop of the suite score.')
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    baseline = json.loads(args.compare.read_text()) if args.compare else None
    if baseline is not None and baseline['suite'] != args.suite:
        print(f"The baseline was made with the {baseline['suite']!r} suite, not {args.suite!r}.", file=sys.stderr)
        return 2

    results = run(args.suite, args.jobs)
    report = render_markdown(results, baseline, args.tolerance)
    if args.output:
        args.output.write_text(to_json(results))
    if args.markdown:
        args.markdown.write_text(report)
    print(report)
    return 0 if baseline is None or passes(results, baseline, args.tolerance) else 1


if __name__ == '__main__':
    sys.exit(main())
