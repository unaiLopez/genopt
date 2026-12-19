# Releasing

Releases are automated by the [CI/CD workflow](https://github.com/unaiLopez/genopt/blob/master/.github/workflows/ci-cd.yml).

## How a release happens

```mermaid
flowchart LR
    A[Pull request to master] --> B[lint + tests on Python 3.10-3.14 + benchmark + docs + build]
    B -- merge --> C[Same checks on master]
    C --> D{Version already<br/>on PyPI?}
    D -- no --> E[Publish to PyPI]
    D -- yes --> F[Nothing to publish]
```

1. Bump `__version__` in [`genopt/__init__.py`](https://github.com/unaiLopez/genopt/blob/master/genopt/__init__.py) (`pyproject.toml` reads it) in your pull request, following [semantic versioning](https://semver.org):
   patch (`0.10.1`) for fixes, minor (`0.11.0`) for new features or behaviour changes, major for breaking changes.
2. The pull request checks run: lint, tests on every supported Python version (the oldest one also with the
   oldest supported numpy and pandas), the package build, `twine check` and a smoke test of the built package. If the
   version is already on PyPI, the build job shows a warning: merging will not publish anything.
3. Merge. The checks run again on `master` and, if they all pass and the version is new, the package is published
   to [PyPI](https://pypi.org/project/genopt/).

A failed check never publishes. A merge without a version bump (documentation, tests...) publishes nothing.

## One-time setup

The workflow uses PyPI [trusted publishing](https://docs.pypi.org/trusted-publishers/): PyPI trusts this
repository's workflow directly, so no API token is stored in GitHub.

1. On PyPI, open the `genopt` project > **Settings** > **Publishing** and add a GitHub publisher:
   - Owner: `unaiLopez`
   - Repository: `genopt`
   - Workflow: `ci-cd.yml`
   - Environment: `pypi`
2. On GitHub, open the repository **Settings** > **Environments** and create an environment named `pypi`.
   Optionally add required reviewers to approve every release manually.

## Documentation site

The `docs` job builds this site with `mkdocs build --strict` on every pull request and push (a warning fails the
build). On every push to `master`, the `deploy-docs` job publishes it to GitHub Pages. Once, in the repository
**Settings** > **Pages**, set **Source** to **GitHub Actions**.

To preview locally: `pip install -e ".[docs]"` and `mkdocs serve`.
