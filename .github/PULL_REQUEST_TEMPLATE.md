## What and why

<!-- What changes for a user? Link the issue if there is one. -->

## Evidence

<!-- For a number: method, basis, reference program and version, difference.
     For speed or memory: system, basis, threads, before and after. -->

## Checklist

Delete the lines that do not apply.

- [ ] `cargo fmt --all`, `uvx ruff@0.15.8 format .` and clippy are clean
- [ ] I ran the tests of the crates I changed: <!-- which command -->
- [ ] New tests compare with a reference outside ferric, and I saw them fail on broken code
- [ ] No existing test or tolerance was loosened, or the reason is given above
- [ ] New or changed method: book section, sympy proof and `testdata/derivations/registry.json`
- [ ] New input key or argument: `site/src/reference/input.md`, `ferric.pyi`
- [ ] Changed result, default, input key or Python API: entry in `CHANGELOG.md`
- [ ] Copied data or code: source and licence recorded
- [ ] Platform-specific code: `platform-tests.yml` run linked, or requested
