"""
Formulas in Markdown must survive GitHub's Markdown pass, which runs before MathJax and eats `\\,`, `\\!`, `\\%`...
"""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = sorted((ROOT / 'docs').rglob('*.md'))
NOTEBOOKS = sorted((ROOT / 'examples').glob('*.ipynb'))
FILES = [ROOT / 'README.md', ROOT / 'CLAUDE.md', *DOCS, *NOTEBOOKS]
# Backslash followed by ASCII punctuation is unescaped by Markdown (`\\` is fine: GitHub keeps it).
ESCAPED_PUNCTUATION = re.compile(r'\\[!"#%&\',:;<=>?@\]^_`{|}~]')


def formulas(text: str):
    text = re.sub(r'^```.*?^```', '', text, flags=re.S | re.M)
    for match in re.finditer(r'^([ \t]*)\$\$\n(.*?)\n[ \t]*\$\$[ \t]*$', text, flags=re.S | re.M):
        yield 'display', match.group(1), match.group(2)
    text = re.sub(r'^[ \t]*\$\$\n.*?\n[ \t]*\$\$[ \t]*$', '', text, flags=re.S | re.M)
    for match in re.finditer(r'(?<![\\$`])\$(?!\s)([^$\n`]+?)(?<!\s)\$', re.sub(r'`[^`\n]*`', '', text)):
        yield 'inline', '', match.group(1)


@pytest.mark.parametrize('path', FILES, ids=lambda path: str(path.relative_to(ROOT)))
def test_formulas_survive_github(path):
    text = path.read_text(encoding='utf-8')
    if path.suffix == '.ipynb':  # Only the Markdown cells of a notebook.
        cells = json.loads(text)['cells']
        text = '\n\n'.join(''.join(cell['source']) for cell in cells if cell['cell_type'] == 'markdown')
    for kind, indent, tex in formulas(text):
        assert not indent, f'display formula inside a list or quote is not rendered by GitHub: {tex[:60]}'
        assert '*' not in tex, f'GitHub reads * as Markdown emphasis, use \\star or \\cdot: {tex[:60]}'
        assert not ESCAPED_PUNCTUATION.search(tex), f'GitHub drops the backslash of this escape: {tex[:60]}'
