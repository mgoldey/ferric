# ferric-qc

A quantum chemistry engine in Rust: Hartree-Fock and Kohn-Sham DFT, MP2, RPA,
GW, coupled cluster, multireference and excited-state methods, and periodic
calculations. The project and its documentation are at
[github.com/mgoldey/ferric](https://github.com/mgoldey/ferric).

## Native libraries are needed

Building needs libint2, libxc, OpenBLAS, Eigen 3, Boost headers, CMake, Python 3 and a C++
compiler. Cargo does not install them. See
[Building from source](https://matthew.thegoldeys.com/ferric/using/installation.html#building-from-source).

## Use

```bash
cargo add ferric-qc
```

The package is `ferric-qc` and the library is `ferric`, so code reads
`use ferric::prelude::*;`. The `ferric` command line program is in
`ferric-qc-cli`.

The crates `ferric` and `ferric-core` on crates.io belong to other projects.

Licensed under MIT or Apache-2.0.
