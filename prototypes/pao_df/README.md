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
     since it needs the answer. It was meant as a bound, and it is not one:
     the density's dominant directions on an atom are not the
     energy-optimal PAOs (see the results).

   `M_A` has rank about the minimal count for all three, so PAOs added with
   `--extra` are null-space directions of `M_A`, whatever `eigh` returns.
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

Measured 2026-12-09 with `python pao_df.py [--extra k]`, aug-cc-pVDZ,
def2-universal-jkfit for J/K, aug-cc-pVDZ-RIFIT for attenuated MP2. Errors
are against the full-basis DF-RHF with the same fit, in mEh. N is the AO
count, M the PAO count; (N/M)² is the factor one exchange build shrinks by.

### Minimal PAOs (`--extra 0`)

| molecule | N | M | (N/M)² | source | PAO | +DB | E[P1] | iterations (ref) |
|---|---|---|---|---|---|---|---|---|
| water | 41 | 7 | 34.3 | projected | 190.3 | 31.1 | 25.5 | 9 (15) |
| | | | | minimal | 355.2 | 71.8 | 26.8 | 8 |
| | | | | oracle | 182.3 | 24.3 | 5.2 | 7 |
| methane | 59 | 9 | 43.0 | projected | 44.0 | 7.6 | 1.6 | 11 (12) |
| | | | | minimal | 338.8 | 50.2 | 12.6 | 10 |
| | | | | oracle | 364.0 | 53.1 | 12.4 | 10 |
| h2co | 64 | 12 | 28.4 | projected | 226.0 | 33.2 | 21.0 | 16 (17) |
| benzene | 192 | 36 | 28.4 | projected | 315.7 | 67.0 | 20.2 | 12 (15) |
| | | | | minimal | 1609.7 | 67.7 | 66.6 | 11 |
| | | | | oracle | 1755.9 | 68.3 | 70.2 | 10 |

### Larger PAO sets, `projected` source

| molecule | extra | M | (N/M)² | PAO | +DB | E[P1] |
|---|---|---|---|---|---|---|
| water | 1 | 10 | 16.8 | 129.4 | 29.1 | 15.2 |
| | 2 | 13 | 9.9 | 105.6 | 23.9 | 10.6 |
| | 4 | 19 | 4.7 | 56.3 | 9.5 | 2.5 |
| | 6 | 25 | 2.7 | 41.7 | 7.8 | 2.0 |
| methane | 4 | 29 | 4.1 | 24.3 | 4.0 | 0.8 |
| | 6 | 39 | 2.3 | 10.7 | 1.7 | 0.4 |
| benzene | 2 | 60 | 10.2 | 256.1 | 53.3 | 16.8 |
| | 4 | 84 | 5.2 | 122.7 | 19.4 | 6.0 |
| | 6 | 108 | 3.2 | 74.4 | 7.6 | 2.2 |

### S22 water dimer interaction energy, kcal/mol, no counterpoise

| route | extra | E_int HF | E_int HF + attMP2 |
|---|---|---|---|
| full basis | | −3.811 | −5.052 |
| projected + DB | 0 | −4.793 | −6.757 |
| projected + DB | 2 | −4.283 | −5.894 |
| projected + DB | 4 | −5.205 | −6.827 |
| projected + DB | 6 | −5.444 | −6.745 |
| oracle + DB | 6 | −3.661 | −4.967 |

## Findings

1. **Frozen PAOs of minimal size are far too crude.** The PAO-space energy is
   0.04–1.8 Eh above the full-basis energy. The dual-basis step recovers most
   of that, but 8–70 mEh remain, and `E[P1]` (one more full Fock build) still
   leaves 2–70 mEh.
2. **The interaction energy does not survive.** `projected + DB` misses the
   water dimer by 0.8–1.8 kcal/mol at the HF + attMP2 level, against an
   attenuated-MP2 target accuracy of a few tenths, and the other sources swing
   wider (oracle at extra = 4: +4.6; minimal at extra = 6: −5.7). The error is
   not monotone in the PAO size (extra = 4 is worse than extra = 2): the dimer
   and its monomers get differently bad PAO spaces. Oracle at extra = 6 lands
   within 0.1 kcal/mol, but with 11 mEh left in the water monomer's total
   energy that is cancellation, not accuracy.
3. **The source with no SCF beats both density-shaped ones.** `projected` (STO-3G functions
   projected into the large basis) is the best source almost everywhere;
   shaping the PAOs by a density, even the exact one, makes them worse,
   because the occupied density says nothing about the virtual-valence and
   polarization directions the SCF needs.
4. **The full-basis step caps the speedup, not (N/M)².** The correction needs
   one full-basis Fock build (two for `E[P1]`), the PAO SCF takes about as many
   iterations as the full one (7–18 against 12–17), and the full-basis SCF
   needs ~15 builds. With exchange dominant, the best case is about
   15 / (1 + 15/(N/M)²) ≈ 10× for `+DB` and ≈ 6× for `E[P1]` at minimal size,
   at an accuracy no one would accept; at extra = 6, where the errors approach
   a few mEh, (N/M)² is only 2–3.

So the frozen, density-shaped PAO route does not work as built. What the data
points to next:

- **Optimize the PAOs** (the actual PAO-SCF of Lee and Head-Gordon), at least
  once per geometry, to learn whether energy-optimal PAOs of minimal size reach
  mEh accuracy. If they do not, no frozen choice will.
- **Choose PAO spaces with virtual information**, e.g. from the Fock or a
  response of the minimal-basis SCF, not only from its occupied density.
- **Iterate the correction cheaply** (a few full-basis Newton steps with an
  RI-K whose cost tracks nocc, such as occ-RI-K) rather than asking one step
  to recover 30–300 mEh.
