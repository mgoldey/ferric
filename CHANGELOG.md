# Changelog

Notable changes to ferric, by release. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). A release's section
is headed `## [<version>] - YYYY-MM-DD`, with the version exactly as in its
tag without the `v` (`0.1.0rc13` for `v0.1.0rc13`). That section becomes the
"Changes" part of the tag's GitHub release, and the release build refuses a
tag whose section is missing, empty or undated (`scripts/release_notes.py`),
so move the Unreleased entries under a dated heading before tagging.

Releases up to 0.1.0rc12 predate this file; their GitHub release pages list
the files only.

## [Unreleased]

### Changed

- **A GitHub release carries the tag's changelog section.** The release
  notes gain a "Changes" part, taken from this file by
  `scripts/release_notes.py`, ahead of the file list and the libint2 source
  links. The sdist and Linux wheel builds run the same script first on a tag,
  so a release with no dated section fails before anything is published.
