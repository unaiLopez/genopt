import os
import re
import unittest

README_PATH = os.path.join(os.path.dirname(__file__), '..', 'README.md')


class TestReadme(unittest.TestCase):

    def test_quickstart_runs_and_finds_the_optimum(self):
        readme = open(README_PATH).read()
        code = re.search(r'## Quickstart\n\n```python\n(.*?)```', readme, re.S).group(1)
        namespace = {'__name__': '__main__'}
        exec(code, namespace)
        self.assertLess(namespace['results'].best_score, 1e-3)
        self.assertEqual(namespace['results'].best_individual['kernel'], 'rbf')


if __name__ == '__main__':
    unittest.main()
