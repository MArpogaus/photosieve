# Contributing guidelines

## Set up

Install the package in editable mode with its development dependencies,
then install the pre-commit hooks for all three stages:

```
uv sync --extra develop --group hooks
pre-commit install --install-hooks -t pre-commit -t commit-msg -t pre-push
```

Plain `pre-commit install` wires up only the `pre-commit` stage. The
commit message checks (`commitizen`, `commitizen-branch`) then stay off.

## Test

The tests are in `test/` and use [pytest](https://docs.pytest.org):

```
uv run --no-sync pytest
uv run --no-sync pytest -m "not slow"
```

The tests use synthetic data only (`test/simulations.py`). CI
runs the fast tests on Python 3.12, 3.13 (the image) and 3.14 for each
push, and all tests on a schedule. The Nextcloud app and the host
scripts, with their tests, are in the
[rueckschau](https://github.com/MArpogaus/rueckschau) repository.

## Contract with the app

The golden files in `test/golden/` are the contract with the app in the
repository rueckschau. A change of a column, a key or a scope rule changes
the golden files and raises the number in `test/golden/contract.txt` in the
same commit. The app keeps a copy of these files. `docs/design.md`, section
3.1, has the details.

## Code conventions

Docstrings follow the numpy convention. The hooks in
`.pre-commit-config.yaml` guard the code. They check lint, format,
complexity, duplicate code and spelling. They check the shell scripts,
the workflows and the lock file. They refuse comments, bad error
messages, prose that breaks Simplified Technical English and agent
attribution. The limits live in that file and in `pyproject.toml`.

```
pre-commit run --all-files
```

## Branches and commits

- Work happens on `dev`. `main` holds the root commit and the merge
  commits of releases.
- Commit messages follow
  [Conventional Commits](https://www.conventionalcommits.org/). Keep the
  subject under 68 characters and body lines under 80 characters.
- A release is `cz bump` on `dev` (annotated tag `v<version>`), then
  `git merge --no-ff dev` on `main`. Commitizen writes the changelog.
