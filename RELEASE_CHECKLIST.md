# Release checklist — public repository github.com/alouatiq/FARM

Publish only when the author says "ready". Until then this folder lives inside the private research workspace
(`Edu.FARM-ML/packages/FARM/`) and nothing here is pushed to a public place.

## Before the release
- [ ] Decision on a patent / intellectual property (and on what may be disclosed) — **blocks everything below**
- [ ] S1 results final; paper or arXiv preprint ready
- [ ] Licence chosen (MIT or Apache-2.0) and `LICENSE` added; `license` set in `pyproject.toml`
- [ ] No company data, names, plant terms or private paths anywhere (check against the private term list kept in the research workspace)
- [ ] README: architecture figure, results table, final citation
- [ ] Docs written: theory/formulation.md, theory/comparison.md, tutorials 01–04 with screenshots, benchmarks.md, api.md
- [ ] Examples run from a clean environment on public data only
- [ ] Tests pass on CI (Linux, Python 3.10–3.12)
- [ ] Version set (e.g. 1.0.0) and CHANGELOG updated

## Release steps (done by Claude when asked)
1. Split `packages/FARM/` out of the research repository with its history (`git subtree split`).
2. Create `github.com/alouatiq/FARM` (private first), push, check CI and the docs site.
3. Make it public; enable GitHub Pages for the docs; create the GitHub release v1.0.0.
4. Optional: archive the release on Zenodo for a DOI; publish to PyPI (`farm-forecast`).
5. Replace `packages/FARM/` in the research repository with a git submodule pointing to the public repository.
