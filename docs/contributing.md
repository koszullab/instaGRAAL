# Contributing

Bug reports, suggestions, documentation and pull requests are welcome on
[GitHub](https://github.com/koszullab/instaGRAAL). We follow the
[fork and pull model](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/getting-started/about-collaborative-development-models),
[conventional commits](https://www.conventionalcommits.org/en/v1.0.0/) and
[semantic versioning](https://semver.org).

## Development set-up

The environment is managed by [uv](https://docs.astral.sh/uv/). Install uv,
then, from a clone of your fork:

```bash
git clone https://github.com/koszullab/instaGRAAL.git
cd instaGRAAL
# instaGRAAL in editable mode, with the dev group (the test, lint and
# release tools)
uv sync
# or, with the CUDA toolkit, pycuda too
uv sync --extra gpu
# optional: the pre-commit hooks, on every commit
uv run pre-commit install
```

`uv run instagraal-endtoend --version` runs the version in the repository.
Without the `gpu` extra, everything but the MCMC scaffolder works.

## Tests, lint and format

```bash
uv run pytest                                   # the tests, with coverage; the GPU tests skip without a GPU
uv run pytest --no-gpu                          # skip the GPU tests explicitly
uv run ruff check . && uv run ruff format .     # lint and format (line length 130)
uv run ty check src                             # types (advisory: CI reports, and does not fail)
uv run pre-commit install                       # the hooks, on every commit
```

- New functions come with tests in `tests/`. The test data, in `tests/data/`,
  is an assembly of 146 contigs cut from the yeast genome and 1.3 million
  Hi-C pairs on it: `scripts/generate_test_data.sh` makes them, and they are
  archived on Zenodo ([10.5281/zenodo.19813387](https://doi.org/10.5281/zenodo.19813387)).
  The `Makefile` runs the steps one by one on them (`make all`, with a GPU).
- Coverage stays at 80 %, for the package as a whole and for the lines a pull
  request changes, the GPU tests' included: Codecov checks both. Before
  pushing, `uv run pytest` reports the first, and
  `uv run diff-cover coverage.xml --compare-branch=origin/master --fail-under=80`
  the second. Neither counts the MCMC scaffolder's modules, which need a GPU
  and which only the GPU tests run (`[tool.coverage.run]` in `pyproject.toml`
  lists them).
- [ci.yml](https://github.com/koszullab/instaGRAAL/blob/master/.github/workflows/ci.yml)
  runs on pushes to `master`, on every pull request, by hand and every week:
  the lint (`uv lock --check`, ruff, ty, actionlint and zizmor); the tests on
  Python 3.10 to 3.14, and 3.14 on macOS, without pycuda; the next Python,
  allowed to fail; the tests at the oldest versions the dependency floors
  allow, and at the newest (`bounds`); and the wheel installed as a user
  installs it, on Linux and macOS, x86-64 and arm64, with a short run of
  `instagraal-endtoend --mode cpu`.
- [test-gpu.yml](https://github.com/koszullab/instaGRAAL/blob/master/.github/workflows/test-gpu.yml)
  runs `tests/test_instagraal_gpu.py` on GPU pods rented from RunPod, for each
  Python version and CUDA 12.1 and 12.4: on pull requests that change the
  sources, the GPU tests, `conftest.py` or the test data, once they are ready
  for review (a draft starts no pods); on pushes to `master` whose commit
  message holds `[gpu]`; and by hand, on any branch. Pods are billed until
  they stop: the workflow and `gpu-pod-reaper.yml` terminate them.
- [changelog.yml](https://github.com/koszullab/instaGRAAL/blob/master/.github/workflows/changelog.yml)
  fails a pull request that changes `src/` without an entry in
  `docs/changelog.md`, unless it is labelled `no-changelog`.
- Dependabot updates `uv.lock` and the workflows' actions every week. Its
  grouped pull request of uv's minor and patch updates merges itself once the
  required checks pass; the others wait for a review. The CUDA versions of the
  Docker images are chosen by hand, in the matrices of `release.yml` and
  `docker.yml`: each names its images' tags.
- Docstrings follow the [numpydoc standard](https://numpydoc.readthedocs.io/en/latest/format.html):
  they make the [Python API reference](api/pre.md).

## Documentation

The site is built from `docs/` by [Zensical](https://zensical.org) and served
at <https://koszullab.github.io/instaGRAAL/>.

```bash
uv run --only-group docs zensical serve    # preview: localhost:8000
uv run --only-group docs zensical build    # the site, in site/
```

The `docs` dependency group installs Zensical and mkdocstrings alone, without
instaGRAAL or pycuda.

- **Pages**: the Markdown files of `docs/`, listed in order by `nav` in
  `zensical.toml`. A new page goes in both.
- **Python API reference**: the pages of `docs/api/` hold
  `::: instagraal.<module>` directives, which
  [mkdocstrings](https://mkdocstrings.github.io) expands from the docstrings,
  read from `src/` without importing them.
- **CLI reference**: `docs/cli.md`, written by hand. `tests/test_docs.py`
  fails when it misses a command or option of the CLI, or documents one the
  CLI lacks.
- **Diagrams**: [Mermaid](https://mermaid.js.org) code blocks. **Images**:
  `docs/images/`.
- **Look**: [chromokit](https://github.com/js2264/chromokit), the UI kit of
  metaTOR's and metacooler's documentation. Do not edit its files
  (`overrides/`, `docs/stylesheets/chromokit.css`,
  `docs/javascripts/chromokit.js`, listed in `chromokit.json`); put
  instaGRAAL's own styles in `docs/stylesheets/site.css`. To update the kit,
  and check that no kit file was edited:

    ```bash
    npx github:js2264/chromokit sync
    npx github:js2264/chromokit check
    ```

Every push to `master` builds and deploys the site
([docs.yml](https://github.com/koszullab/instaGRAAL/blob/master/.github/workflows/docs.yml));
pull requests build it without deploying. The build is strict: any warning,
such as a broken link, fails it.

## Changelog

Every user-visible change gets an entry under `## Unreleased` in
`docs/changelog.md`, in *Breaking changes*, *Added*, *Changed*, *Deprecated*,
*Removed* or *Fixed*.

## Releasing

Releases use [bump-my-version](https://github.com/callowayproject/bump-my-version),
configured in `pyproject.toml`. From an up-to-date `master` with green CI:

```bash
uv run bump-my-version bump minor   # or patch / major
git push --follow-tags
```

The bump sets the version in `pyproject.toml` (its single source) and
`uv.lock`, `release` in `zensical.toml` (the version the site shows), and
`version` and `date-released` in `CITATION.cff`; turns `## Unreleased` in
`docs/changelog.md` into the version's dated section; commits as
`chore(release): vX.Y.Z` and tags `vX.Y.Z`. Preview it with
`uv run bump-my-version bump minor --dry-run -vv`.

Pushing the tag starts
[release.yml](https://github.com/koszullab/instaGRAAL/blob/master/.github/workflows/release.yml).
It does not run CI again: the release is cut from a `master` whose CI is
green, and the tagged tree differs from it by the version alone.

1. **The sdist and the wheel**, built and checked: `twine check`; the tag is
   `v` and the wheel's version; the changelog has a section for it; the sdist
   ships the test data; the wheel, installed without pycuda, runs
   `instagraal --version` and every command's `--help`.
2. **PyPI**, by trusted publishing: no token is stored.
3. **The GitHub release** `vX.Y.Z`, its notes the changelog's section, with
   the sdist and the wheel.
4. **The Docker images**, built from the released wheel with its `gpu` extra,
   one per CUDA version, each checked to run `instagraal --version`, then
   pushed to [ghcr.io/koszullab/instagraal](https://ghcr.io/koszullab/instagraal)
   as `X.Y.Z-cuda<cuda>` and `latest-cuda<cuda>`; the CUDA 11.8.0 image is
   also `X.Y.Z` and `latest`.

Run by hand on an existing tag (*Actions*, *Release*, *Run workflow*), it
builds and checks the sdist and the wheel again, and publishes nothing.

Every push to `master` builds the images of the development version from its
wheel, `master-cuda<cuda>` and `sha-<commit>-cuda<cuda>`
([docker.yml](https://github.com/koszullab/instaGRAAL/blob/master/.github/workflows/docker.yml)),
and deploys the site: the release commit, with the new version.

### A release candidate

A release can have candidates first, to try what it changes from PyPI or as
an image before everyone gets it:

```bash
uv run bump-my-version bump --new-version X.Y.Zrc1   # the first candidate for X.Y.Z
git push --follow-tags
```

`uv run bump-my-version bump pre_n` makes the next candidate (X.Y.Zrc2), and
`uv run bump-my-version bump pre_l` the release (X.Y.Z), each pushed the same
way. A candidate sets the version everywhere a release does, but leaves
`## Unreleased` to the release, which is the section `release.yml` checks for
it. PyPI has it, and pip and uv install it only when asked
(`pip install --pre instagraal`, or `instagraal==X.Y.Zrc1`). Its images are
`X.Y.Zrc1-cuda<cuda>`, and the CUDA 11.8.0 one is also `X.Y.Zrc1`; none is
`latest`. It makes no GitHub release: Zenodo archives every published one,
pre-releases too, for good.
