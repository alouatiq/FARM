# Releasing FARM

How a new version of FARM reaches GitHub and PyPI. Only the maintainer publishes releases.

## Version numbers

`MAJOR.MINOR.PATCH`, for example `0.3.1`.

| Change | Raise |
|---|---|
| bug fix, documentation, no change of results | PATCH (0.3.0 → 0.3.1) |
| new option or function, old code keeps working | MINOR (0.3.1 → 0.4.0) |
| change that breaks existing code or changes published results | MAJOR (after 1.0) |

PyPI never accepts the same version twice: every release needs a new number.

## Before a release

1. All changes are on `main` and the **tests** workflow is green.
2. `python -m pytest` passes locally.
3. If the benchmark changed: `python benchmarks/summarize.py` and `python assets/make_figures.py` were run and
   their outputs committed.
4. `CHANGELOG.md` has a section for the new version (what changed, in plain words).
5. The version is raised in **both** `pyproject.toml` and `src/farm/__init__.py`.
6. Only public data in the commit: no private datasets, paths, names or credentials.

## Release

1. Push the version change to `main`.
2. On GitHub: **Releases → Draft a new release**.
   - Tag: `v` + the version, for example `v0.3.1` (created on `main`).
   - Title: `FARM 0.3.1`.
   - Notes: the new `CHANGELOG.md` section.
3. **Publish release.**

The **publish** workflow then builds the package and uploads it to PyPI through trusted publishing (no
password or token). It stops with an error, and uploads nothing, if the tag does not match the version in
`pyproject.toml`.

## After the release

- Check https://pypi.org/project/farm-forecast/ shows the new version.
- Check that `pip install -U farm-forecast` installs it and `python -c "import farm; print(farm.__version__)"`
  prints it.
- If the release is linked to a paper (for example a revision), add the version to the paper's data
  availability statement and to `CITATION.cff`.

## If something goes wrong

- **publish failed because of the tag:** delete the release and the tag on GitHub, fix the version, release
  again with the same tag.
- **a broken version reached PyPI:** do not delete it; *yank* it on PyPI (Manage project → Releases → Yank) and
  publish a fixed PATCH version. Yanked versions are skipped by `pip install` but stay available for anyone who
  pinned them.
- **manual upload:** Actions → publish → Run workflow.
