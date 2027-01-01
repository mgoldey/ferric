# Releasing

For maintainers. A release is a `vX.Y.Z` tag; everything after the tag is done
by `.github/workflows/wheels.yml`.

## Versions

The tag is a canonical Python version with a `v`: `v0.1.0`, `v0.1.0rc13`. The
workflow writes the version into the build, so no commit changes a version
number. A build from a checkout reports a `.devN` version.

## Changelog

`CHANGELOG.md` follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

- A pull request that changes a result, a default, an input key or the Python
  API adds an entry under `## [Unreleased]`, in the section `Added`, `Changed`,
  `Fixed` or `Removed`. Say what the user will notice.
- Before a release, moving the entries under `## [X.Y.Z] - YYYY-MM-DD` puts them
  at the top of the GitHub release. A release without such a section is
  accepted; its notes are then the file list and GitHub's list of merged pull
  requests.

## Checklist

1. `ci.yml` and the latest nightly `wheels.yml` and `platform-tests.yml` runs on
   `main` are green. The nightly `wheels.yml` run does not build the macOS wheel:
   start one that does with `gh workflow run wheels.yml --ref main`, and wait
   for it to pass.
2. The latest weekly `validation` run is green.
3. `CHANGELOG.md` has a dated section, if you want one in the notes.
4. [Installation](../using/installation.md) names the right platforms and
   Python versions.
5. Tag the commit on `main` and push the tag:

   ```bash
   git tag -a vX.Y.Z -m "ferric X.Y.Z"
   git push origin vX.Y.Z
   ```

6. Watch `wheels.yml`. It builds the wheels and the sdist, runs the smoke tests
   and the macOS and Windows tests, checks the files, uploads to PyPI, and then
   creates the GitHub release.
7. Install the release in a clean environment and check it:

   ```bash
   pip install "ferric==X.Y.Z"
   python -c "import ferric; print(ferric.build_info())"
   ```

A file on PyPI cannot be replaced. If a release is wrong, yank it on PyPI and
tag a new version.

The terfc table package `ferric-terf-tables` has its own version, in
`terf-tables/pyproject.toml`. To release it, run the `terf-tables-publish.yml`
workflow by hand on `main` with `publish` ticked. The `pypi` environment accepts
only `main` and `v*` tags, so a `terf-tables-v*` tag builds the package but its
upload is refused.
