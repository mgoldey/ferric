# A component of ferric-qc

This crate is part of [ferric](https://github.com/mgoldey/ferric), a quantum
chemistry engine in Rust. Most users want the
[`ferric-qc`](https://crates.io/crates/ferric-qc) crate, which re-exports the
library crates, and not this one directly.

## Native libraries are needed

Building needs libint2, libxc, OpenBLAS, Eigen 3, Boost headers, CMake, Python 3 and a C++
compiler. Cargo does not install them. See
[Building from source](https://matthew.thegoldeys.com/ferric/using/installation.html#building-from-source).

The package name on crates.io starts with `ferric-qc`; the library name does
not. For example `ferric-qc-core` is used as `ferric_core`.

Licensed under MIT or Apache-2.0, unless the crate's `license` field names
more.
