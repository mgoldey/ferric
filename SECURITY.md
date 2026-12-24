# Security policy

## Supported versions

| Version | Security fixes |
|---|---|
| The latest release on PyPI | yes |
| `main` | yes |
| Older releases | no; please upgrade |

## Reporting a vulnerability

Do not open a public issue with the details. Use GitHub's private reporting:
[report a vulnerability](https://github.com/mgoldey/ferric/security/advisories/new).
Include the version (`ferric --version` or `ferric.build_info()`), an input that
shows the problem and what an attacker gains.

If that page says private reporting is not available, open an issue that says
only that you have a security report, and the maintainer will arrange a private
channel.

ferric has one maintainer and no guaranteed response time. A confirmed problem
is fixed on `main`, released, and described in a GitHub security advisory that
credits you unless you ask otherwise.

## What counts

ferric is a program you run on your own machine on your own input. Useful
reports include:

- memory corruption or code execution from an input file: a TOML, XYZ, basis
  set, checkpoint, cube or QCSchema file;
- files written outside the requested output locations;
- a problem in the published wheels or in the release workflow;
- a vulnerable dependency that ferric uses in an affected way.

A large calculation that uses much memory or time is expected behaviour. A wrong
energy is a bug: please use the
[wrong number form](https://github.com/mgoldey/ferric/issues/new/choose).
