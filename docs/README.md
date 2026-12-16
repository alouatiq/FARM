# docs

Documentation of FARM. Start with [index.md](index.md).

| Folder / file | Contents |
|---|---|
| [tutorials/](tutorials/) | step-by-step guides with runnable code |
| [theory/](theory/) | the model in equations and how it differs from other forecasters |
| [benchmarks.md](benchmarks.md) | protocol and results on nine public datasets |
| [api.md](api.md) | API reference (generated from the docstrings when the site is built with MkDocs) |

The pages are plain Markdown and read directly on GitHub. `mkdocs.yml` in the repository root can also build
them into a website: `pip install -e ".[docs]"` and `mkdocs serve`.
