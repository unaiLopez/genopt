"""
Runs the example notebooks and saves them with their outputs, so they can be read on GitHub without running them.

    python scripts/run_notebooks.py                         # every notebook in examples/
    python scripts/run_notebooks.py examples/01_*.ipynb     # some of them
    python scripts/run_notebooks.py --check                 # run them but do not save (used in CI)

Figures are saved as static PNG images (plotly + kaleido; set BROWSER_PATH to a Chrome or Chromium binary if
kaleido cannot find one). When you run a notebook yourself, the figures stay interactive.
Needs: pip install -e ".[plot]" nbclient ipykernel scikit-learn, plus kaleido unless --check
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
# Runs in the kernel before the notebook: static, sharp figures that GitHub can display.
STATIC_FIGURES = """
import plotly.io as pio
pio.renderers.default = 'png'
pio.renderers['png'].width = 900
pio.renderers['png'].scale = 2
"""
NO_FIGURES = "import plotly.io as pio; pio.renderers.default = 'json'"  # --check: no browser needed


def run(path: Path, save: bool, timeout: int) -> None:
    notebook = nbformat.read(path, as_version=4)
    with tempfile.TemporaryDirectory() as ipython_dir:
        startup = Path(ipython_dir, 'profile_default', 'startup')
        startup.mkdir(parents=True)
        (startup / '00-figures.py').write_text(STATIC_FIGURES if save else NO_FIGURES)
        os.environ['IPYTHONDIR'] = ipython_dir
        resources = {'metadata': {'path': str(path.parent)}}
        client = NotebookClient(notebook, timeout=timeout, kernel_name='python3', resources=resources)
        client.execute()
    if save:
        nbformat.write(notebook, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('notebooks', nargs='*', type=Path, help='Notebooks to run (default: every one in examples/).')
    parser.add_argument('--check', action='store_true', help='Run the notebooks without saving them.')
    parser.add_argument('--timeout', type=int, default=600, help='Maximum seconds per cell.')
    args = parser.parse_args()
    notebooks = args.notebooks or sorted((ROOT / 'examples').glob('*.ipynb'))
    for path in notebooks:
        print(f'running {path.name}', flush=True)
        run(path, save=not args.check, timeout=args.timeout)
    return 0


if __name__ == '__main__':
    sys.exit(main())
