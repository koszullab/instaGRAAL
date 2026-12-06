# Working on instaGRAAL

The instructions for coding agents, here and nowhere else (CONVENTIONS.md
§ 21): Copilot and Claude Code read this file. Do not add a `CLAUDE.md`, which
would switch Claude Code off reading it; a personal one holding the line
`@AGENTS.md` is ignored by git.

Large genome reassembly based on Hi-C data. Read [README.md](README.md) and
the [documentation](https://koszullab.github.io/instaGRAAL/) first; the
project's conventions are
[koszullab/.github's CONVENTIONS.md](https://github.com/koszullab/.github/blob/main/CONVENTIONS.md).

## Commands

```bash
uv sync                                         # the environment
uv sync --extra gpu                             # with pycuda: needs the CUDA toolkit
uv run pytest                                   # the tests, with coverage; the GPU tests skip without a GPU
uv run ruff check . && uv run ruff format .     # lint and format
uv run ty check src                             # types
uv run pre-commit install                       # the hooks
uv run --only-group docs zensical serve         # the documentation, at http://localhost:8000
uv run bump-my-version bump minor               # a release (docs/contributing.md)
```

## Layout

```text
src/instagraal/                 the package
src/instagraal/cli/             the console scripts: instagraal is main.py, instagraal-<name> <name>.py
src/instagraal/kernels/         the CUDA kernels of the MCMC scaffolder
src/instagraal/_report/         chromokit's report kit: never edited (chromokit sync replaces it)
src/instagraal/templates/       the page of the report of a run (report.py, instagraal-report), on the kit
tests/                          pytest; tests/data/ holds the test data
tests/test_instagraal_gpu.py    the GPU tests, which test-gpu.yml runs on rented GPUs
docs/                           the site's pages; docs/cli.md is the command line's reference
Makefile                        the steps one by one on the test data (make all, with a GPU)
```

## Rules

- **A pull request is reviewed as a whole, and tested at its head**: the
  maintainer squash-merges it. A review says how the whole change affects the
  package: its behaviour, outputs, command line, Python API and docs. This
  applies to the brief given to an independent reviewer too.
- **A change a user can notice carries its changelog entry**, under
  `## Unreleased` in `docs/changelog.md`.
- **Every commit is a Conventional Commit:** `type(scope): summary`, and a body
  that says why.
- **Coverage stays at 80 %**, overall and on the lines a pull request changes:
  `uv run diff-cover coverage.xml --compare-branch=origin/master --fail-under=80`.
  Neither figure counts the MCMC scaffolder's modules, which
  `[tool.coverage.run]` in `pyproject.toml` lists.
- **The command line is tested in-process**, with click's `CliRunner`; a
  subprocess is for third-party programs only.
- **Diagnostics go through logging** (`logging.getLogger("instagraal")`),
  never `print`.
- **Only `instagraal-endtoend` writes a log file**, in its output directory,
  and its steps' output goes into it; every other command logs to stderr
  only, and importing instaGRAAL attaches no handler (CONVENTIONS.md § 11).
  The log's name and header are interface: they change with a changelog entry.
- **Nothing a user calls is renamed** (commands, options, output files,
  modules): an alias is added instead.
- **chromokit's files are never edited**: `overrides/`,
  `docs/stylesheets/chromokit.css`, `docs/javascripts/chromokit.js` and
  `src/instagraal/_report/`, which `chromokit.json` lists and `npx
  github:js2264/chromokit check` verifies. The template's files take their
  changes from `uvx copier update`.
- **GPU runs cost money**: ask before starting one. The GPU tests sit in
  their own module, and skip themselves without a GPU. test-gpu.yml rents a
  pod per Python and CUDA version: on a pull request once it is ready for
  review (a draft starts none), on a push to `master` whose message holds the
  GPU marker (see `docs/contributing.md`), or by hand. Never write that marker
  in a commit message or a pull request's title or description unless a GPU
  run is wanted.
- **pycuda is imported lazily**, inside the code that runs on the GPU: every
  command's `--help`, and everything but the MCMC scaffolder, works without
  it (release.yml checks the `--help` of each command).
- **The MCMC scaffolder** (`instagraal.py`, `cuda_lib_gl_single.py`,
  `gpustruct.py`, `kernels/`) runs only on a GPU, and only the GPU tests cover
  it: a change there needs a GPU run, so ask first.

## Procedures

- **Adding a command:** its code, its tests (in-process), its section in
  `docs/cli.md` (`tests/test_docs.py` fails without it), and its changelog
  entry.
- **Reviewing a pull request:** as a whole, against these rules; run the tests
  at its head.
