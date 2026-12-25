# ferric's terf patches for libint 2.7.2

Four unified diffs add `Operator::terf` (tempered-erf attenuated Coulomb, params `{omega, r0}`, evaluated from
2D interpolation tables) to a stock libint 2.7.2 install. A `FERRIC_LIBINT2_TERF=1` build of ferric-integrals needs a
2.7.2 prefix with all four applied. CI and the published wheels do not use them: no workflow builds or fetches such a
prefix, and `terf-tables-wheel.yml` ships only the tables.

| Patch | Changes | patch sha256 | stock sha256 | patched sha256 |
|-------|---------|--------------|--------------|----------------|
| `libint2-terf-boys_fwd.h.patch` | forward-declares `terf_gm_eval` | `edd0891d88927640781d8f20f7a45adb58c5f06fc6e42cc78509905302df655d` | `0e5b0efff5886de9d3a335094449f2be07900e78b9c6808161b8097593bc9ac3` | `3038faa49cbfbd8989da854d292000623c0cb75cdce3d1be7746e0280b6ab71e` |
| `libint2-terf-boys.h.patch` | `os_core_ints::terf_gm_eval` and its hook into ferric's `terf_aux` | `551cbf66892cacdea0ad22a0e3f15e447a5bccca521885af413eb6d7790caabf` | `880592b9026352c871c96877a43788edd22edb0b1057ab5a73657c40b3a61505` | `fd1748b349c1d3b41924d11f5c85cdcf6c6bba2c004881645bb138a463e0dafd` |
| `libint2-terf-engine.h.patch` | `Operator::terf` enumerator and its parameter type | `7ac857d926386d64dc5434e2a2a83452c01edb283b0c8428c145c3ff7a631e35` | `ea8739246b35bedf1aea4f8856f4b3fa83565e5726bd1ed5a21ae7603309299d` | `9b5ef194a4a0ac4bc3ab4f657787eede3ac72f2828fad84804d9182ffb61b52b` |
| `libint2-terf-engine.impl.h.patch` | dispatch of `terf` to `terf_gm_eval` | `26b6211949bcdc7541c81ccc6e26b8b4a081b980a795b4cb8556689242647007` | `00a6a4646fd7faf32e49dfad6b9f0020b26d6ca4fd1468db592f440e66ab7fff` | `d5b11e8f93490ab5661acb72ba9822d7e0bfdf76bf3f3cf8da0069cc1549c1cc` |

The stock headers are those of the `libint-2.7.2-mpqc4` export. The patched `boys.h` hash is the one
`build_support/boys_policy.rs` recognises as a terf prefix.

## Order

Each patch edits its own file, so the order does not matter. Apply from `include/libint2/` of the prefix, one file at a
time, for example `patch include/libint2/boys.h < libint2-terf-boys.h.patch`. The headers name the file without a
directory (`--- boys.h.stock`, `+++ boys.h`). Then build ferric with `LIBINT2_PREFIX=<prefix> FERRIC_LIBINT2_TERF=1`.
These patches do not apply to libint 2.13.1 (3 of 3 `boys.h` hunks fail).

## Check

    python3 scripts/check_libint_terf_patches.py <unpatched libint 2.7.2 tree or prefix>

It checks every hash in the table and runs `patch --dry-run`; it changes nothing in the tree it is given.

## Licence and provenance

The patches are derived from libint (Edward F. Valeev and contributors), so they are under the same licence,
LGPL-3.0 (`COPYING`, `COPYING.LESSER` of libint). The terf operator is Matthew Goldey's, after the
Dutoi/Goldey attenuation; the patches were written on 2026-09-15. See `THIRD_PARTY_NOTICES.md`.
