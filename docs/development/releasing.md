# Releasing

The [CI/CD workflow](https://github.com/unaiLopez/genopt/blob/master/.github/workflows/ci-cd.yml) publishes
releases.

!!! warning "Publishing is paused"
    The `publish` job is disabled (`if: false && ...` in `ci-cd.yml`) until the PyPI account is fixed. Merging to
    `master` runs every check and deploys the docs, but publishes nothing. To resume, remove `false &&`.

```mermaid
flowchart LR
    A[Pull request] --> B[lint, tests on Python 3.10-3.14,<br/>examples, benchmark, docs, build]
    B -- merge --> C[Same checks on master]
    C --> D{Version on PyPI?}
    D -- no --> E[Publish to PyPI]
    D -- yes --> F[Nothing to publish]
```

1. Bump `__version__` in `genopt/__init__.py` following [semantic versioning](https://semver.org): patch for fixes,
   minor for features or behaviour changes, major for breaking changes. Add the version to
   [what's new](../versions.md).
2. Open the pull request. If the version is already on PyPI, the build job warns that merging publishes nothing.
3. Merge. If every check passes on `master` and the version is new, the package goes to
   [PyPI](https://pypi.org/project/genopt/).

## One-time setup

- **PyPI** uses [trusted publishing](https://docs.pypi.org/trusted-publishers/), so no token is stored. In the
  `genopt` project, **Settings** > **Publishing**, add a GitHub publisher: owner `unaiLopez`, repository `genopt`,
  workflow `ci-cd.yml`, environment `pypi`. On GitHub, create an environment named `pypi` (optionally with required
  reviewers).
- **Documentation**: the `docs` job runs `mkdocs build --strict`, and `deploy-docs` publishes `master` to GitHub
  Pages (**Settings** > **Pages** > **Source**: **GitHub Actions**). Preview locally with `pip install -e ".[docs]"`
  and `mkdocs serve`.
