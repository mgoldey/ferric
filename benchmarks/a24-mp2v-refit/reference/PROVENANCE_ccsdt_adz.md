# Provenance: `ccsdt_adz.json` (Addendum G same-basis reference)

**Source.** L. A. Burns, M. S. Marshall, C. D. Sherrill, "Comparing
counterpoise-corrected, uncorrected, and averaged binding energies for
benchmarking noncovalent interactions", J. Chem. Theory Comput. 10, 49 (2014),
doi:10.1021/ct400149j. Supporting information file `ct400149j_si_002`
(`electronic_energies.tar`), files `A24-SCFtot-{CP,unCP}-adz`,
`A24-CCSDTcorl-{CP,unCP}-adz`, `A24-MP2corl-{CP,unCP}-adz`: Hartree energies of
dimer, monomer A and monomer B per A24 system. The SI PDF (`ct400149j_si_001`)
holds only plots and the README; no numbers were read off plots.

**Built by** `build_ccsdt_adz.py <tar>`: dE_int = (SCFtot + CCSDTcorl) of the
dimer minus both monomers, times 627.509474. The archive itself is not
committed (journal SI); rebuild from it with the script.

**Not included.** S22 at aDZ: the archive has CCSDTcorl and MP2corl but no
SCFtot at aDZ for S22. Not needed: Addendum G scores S22 against CBS only.

**Acceptance checks (Addendum G), 2026-12-09, ferric 0.1.0rc12:**

| condition | test | result |
|---|---|---|
| 1 geometry | HF/aDZ dE_int, ferric vs table, A24 #1-#6, CP and unCP | max diff 0.0079 kcal/mol (< 0.02) on 6 systems; ferric's exact-integral RHF on #2 agrees to 1e-4 (CP -3.6418 both), so the 0.000-0.008 offset in the sweep is its DF-JK SCF, not geometry |
| 2 frozen core, Ar | Ar monomer of #20, ferric RI-CCSD(T)/aDZ correlation with fc=5 vs fc=1 vs table | table -0.168712 Ha; fc=5 -0.169165 (diff 4.5e-4, the same order as RI vs conventional on water, 2.7e-4); fc=1 -0.174651 (diff 5.9e-3). Table is [Ne]-core frozen, matching `harness.n_frozen_core`; #20/#21 kept |
| 3 completeness | CP and unCP for all 24 | present |
| 4 anchor | ferric RI-CCSD(T)/aDZ FC, A24 #2 (`results/anchor_ccsdt_adz_a24-02.json`) | CP -4.3755 vs -4.3755 (diff < 1e-4); unCP -5.2708 vs -5.2735 (diff 0.0027); tolerance 0.01 |

**Verdict: accepted.** Per Addendum G, the aDZ screening ranks arms against
this table.

**Known offset for the screening.** The sweep's HF component comes from a
DF-JK SCF (def2-universal-jkfit) and sits +0.000 to +0.008 kcal/mol above this
table's conventional HF on #1-#6. It is common to every arm (same SCF), so it
shifts all arms' errors equally and does not change their ranking, but it
enters each arm's RMSD. Below the 0.02 kcal/mol interpretation floor.
