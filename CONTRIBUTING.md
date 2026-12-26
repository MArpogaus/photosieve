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
```

The tests use synthetic data only (`test/simulations.py`, `test/tables.py`).
CI runs them on Python 3.12, 3.13 (the image) and 3.14.

## Add a feature, a group or a grade

1. Write one file in `features/`, `groups/` or `grades/`. Its public function has
   the name of the file. Take a file beside it as the template.
2. Add it to the dictionary in the `__init__.py` of that folder, and its
   options to `config.yaml`.
3. Raise `VERSION` of a feature when its values change. `extract` then computes
   it again.

`test_style.py` checks the layout of the files. The tests "rules of every group"
and "rules of every grade" cover the new file at once. Add a test for its own rule.

## Code conventions

Docstrings follow the numpy convention. The hooks in
`.pre-commit-config.yaml` guard the code: lint, types, format, complexity,
duplicate code, spelling, the workflows and the lock file. They refuse comments,
bad error messages, prose that breaks Simplified Technical English and agent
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
