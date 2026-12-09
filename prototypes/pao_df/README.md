# Frozen polarized atomic orbitals with density fitting: a Python prototype

A frozen-PAO SCF, the dual-basis correction back to the full basis, and
attenuated MP2 on the corrected orbitals, written in numpy on
`ferric.AoIntegrals`. It answers one question before any Rust is written: how
much accuracy does a fixed, atom-blocked, minimal-size orbital space cost, and
how much of it does one full-basis Fock build recover?

The timings here are numpy's and say nothing about ferric's speed. The
operation counts are what carries over.

## What you need

- A release build of the ferric Python bindings (`cargo build --release -p
  ferric-python`, see CONTRIBUTING.md), numpy, scipy, pytest.
- `AoIntegrals.overlap_with(other_basis)`, added for this prototype: the cross
  overlap between the large basis and STO-3G, which the minimal-basis PAO
  builders project through.

```
cd prototypes/pao_df
OPENBLAS_NUM_THREADS=1 python -m pytest -q test_pao_df.py
OPENBLAS_NUM_THREADS=1 python pao_df.py                  # the tables below
OPENBLAS_NUM_THREADS=1 python pao_df.py --extra 3        # +3 PAOs per atom
```

## The method

1. **Freeze the PAOs.** For each atom A, solve `M_A v = λ S_AA v` on A's own
   AO block and keep the `n_A` largest (`n_A` = 1 for H, 5 for C–Ne, 9 for
   Na–Ar, plus `--extra`). The coefficient matrix A (N × M) is block-diagonal
   by atom. `M_A` comes from one of three sources:
   - `projected`: atom A's own STO-3G functions projected into the large
     basis. No SCF at all.
   - `minimal`: the STO-3G RHF density as A's functions see it,
     `S_A,min P_min S_min,A`.
   - `oracle`: the converged full-basis density, `S_A P S_A`. Not a method,
     since it needs the answer: it bounds what any frozen PAO set of that size
     can do.
2. **Transform the fit once.** `B^P_pq = Σ A_μp A_νq B^P_μν` is
   `ints.df_mo(aux, A, A)`. Every exchange build after that costs
   `2 naux M² nocc` multiply-adds, against `2 naux N² nocc` in the AO basis.
3. **SCF in the PAO space** with DIIS (`df_rhf`, the same code that runs the
   full-basis reference).
4. **Correct to the full basis.** One full-basis Fock build of the PAO
   density, one diagonalization:
   `E_db = E[P0] + Tr[(P1 − P0) F[P0]]`. `E[P1]` costs one more Fock build and
   is variational.
5. **Attenuated MP2** (erfc(ωr)/r, ω = 0.42 Å⁻¹, correlation only) on the
   eigenvectors of `F[P0]`, without counterpoise.

## What the tests pin

- The numpy DF-RHF equals `ferric.run_rhf(scf_jk="rijk")` with the same
  fitting basis to 1e-8 Ha.
- With every AO kept as a PAO, the PAO SCF and the corrected energy equal the
  reference to 1e-8 Ha.
- `E[P0]` evaluated in the full basis equals the PAO-SCF energy to 1e-9 Ha,
  because the fit is linear in the orbital pair. `E[P1]` lies above the
  reference, and the correction lowers the energy.
- `att_mp2_correlation` on canonical orbitals equals
  `ferric.run_attenuated_rimp2` to 1e-8 Ha.

## Results

RESULTS_PLACEHOLDER
