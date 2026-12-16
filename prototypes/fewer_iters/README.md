# Fewer full-accuracy Fock builds per SCF

wB97X/def2-SVP (ω = 0.3) closed-shell SCF. Earlier prototypes attacked the cost of
one Fock build; this one attacks how MANY full-accuracy builds an SCF needs.
`../few_builds` showed two levers on alkanes: a dual-level short-range (SR) exchange
schedule (9 → 2 exact SR-K builds) and a translation-stitched Fock guess (9 → 6
iterations). Here both are generalized and measured on chains, a drug-like molecule
and 3D water, judged on:

- **extensive / consistent**: every choice is atom- or fragment-local, so A···B far
  apart behaves as A plus B;
- **one parameter whose limit is the exact SCF**;
- **asymptotics**: the build count must not grow with system size (raw timings
  second).

## Verdict (details below)

**Anchored defect correction (DC) pins the number of full-accuracy Fock builds at 2
— an anchor and a verification, the floor of any verified SCF in this harness —
at every size tested (C8, C12, C20, sulfamethoxazole, 8 and 16 waters), against
9–12 for ferric's default guess, with the exact SCF's energy (|ΔE| ≤ 0.0001 µEh).**
Every iteration runs on a cheap but complete Fock model corrected by the exact Fock
at one anchor density. The number of exact builds is set by how well the cheap
model reproduces the Fock RESPONSE (a relative error q, a ratio of local
quantities), and q did not change with size: ~1e-4 for the "lite" model gives 2
builds everywhere; freezing SR exchange in the model (q ≈ 0.035–0.048) gives 4–5,
also flat in size.

The catch is the price of the cheap builds, not their number: total builds stay at
the default iteration count (+1), and a cheap build costs r = 0.3 (C8) to 0.6 (W16)
of an exact one with the lite model, because its SR-exchange fit is a dense N⁴
contraction. In exact-build equivalents DC gives 4.6–5.7 vs 9–10 on the small
systems and 8.6 vs 11 on 16 waters. The scalable model (SR exchange frozen, r ≈ 0.2–0.3)
saves little (8–12 vs 9–12). So **the build-count problem is solved; what remains is
the cheap-builder problem `few_builds` already named** — a near-linear-scaling SR
exchange RESPONSE accurate to ~3% of itself (it is only 3–5% of the total Fock
response, so that is all it needs).

Guesses help less than expected. A general overlapping-fragment density (radius R,
any molecule, size-consistent by construction) cuts 9 → 7 iterations on chains at
both C8 and C12 (and 10 → 8 on 8 waters), the same at every size, but its fragment
SCFs cost 2–5 exact builds at these sizes. A superposition of isolated-water
densities (R = 0) is nearly free (0.2 builds) and saves 1 iteration. A minimal-basis
SCF projected up saves 0–1. ferric's own AURORA accelerator saves 1–2 iterations
(10 → 9 C8, 11 → 9 W8).

(tables and the ranking follow; the numbers above are filled from them)
