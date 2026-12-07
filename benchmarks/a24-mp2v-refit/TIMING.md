# Cost measurement for the Phase D refit (2026-12-07)

Measured before any production run, to size the compute request. Wheel
`ferric 0.1.0rc12` (PyPI), 4 cores (Intel Xeon @ 2.10 GHz, 15 GB),
`OPENBLAS_NUM_THREADS=4`, `FERRIC_TERF_TABLE_DIR=terf-tables/`, aug-cc-pVTZ /
aug-cc-pvtz-rifit, NLC (50,50), the full 61-point `bgrid.json`, dimer fragment
only (`harness.py --fragments dimer`).

| system | atoms | 1 arm (s) | 2 arms (s) | fixed (SCF, DF, NLC grid) | per extra arm |
|---|---|---|---|---|---|
| A24 #2 water dimer | 6 | 28.5 | 35.4 | ~22 s | ~7 s |
| A24 #17 methane-propane | 13 | 137.3 | 194.5 | ~80 s | ~57 s |

Arms: linked (r0 = 1.00, omega = None) and r0*omega = 4. The b scan is free
(the 61 b values share one VV10 pair sum), confirmed: wall time does not depend
on the b-grid length beyond noise. #17 is the largest A24 dimer, so it bounds
the per-fragment cost.

## Extrapolation (estimates, not measurements; treat as +-2x)

Per A24 system: 3 fragments in the full dimer basis (dimer, mA_cp, mB_cp) and
2 smaller ones (mA, mB, non-CP). Taking a mid-size dimer as ~50 s fixed +
~25 s/arm:

| plan | arms at aTZ | A24 aTZ wall time (4 cores) |
|---|---|---|
| all 36 arms at aTZ | 36 | ~20-25 h |
| staged: 36 arms at aDZ, top ~6 at aTZ | 6 | aDZ a few h + aTZ ~5 h |

The S22 hold-out is the expensive part: its benzene dimers have 24 atoms, and
at ~N^4 scaling from #17 one arm costs on the order of 10 min per
dimer-basis fragment. With ~6 arms, S22 at aTZ is roughly 10-20 h on 4 cores.

## Reading

The compute this refit needs is modest: about one to two days of a 4-core
machine for A24 + S22 with staged screening, or a few hours on a 32-core spot
instance. The harness is resumable (atomic write per fragment), so
interruptible instances are fine. The earlier compute wall came from the
canonical O(N^5) noise probe on a contended shared box, not from the refit
itself; `aux_probe.py` replaces that probe with an RI-vs-larger-RI comparison
on CP interaction energies.
