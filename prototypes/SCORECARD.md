# SCF scaling ideas: scorecard

Judged on what matters for scaling, not raw timings:

- **Extensive**: the per-atom energy error stays flat as the system grows.
- **Consistent**: the error for A···B at infinite separation equals A's plus B's. Practically: the method's
  choices are made per atom or per element, never from the whole molecule.
- **Limit**: the method has a tunable parameter whose limit recovers the exact answer.
- **Scaling**: the asymptotic time/memory exponent of the step it replaces.

All tests: wB97X/def2-SVP (ω = 0.3 bohr⁻¹) unless noted; "LR" = the erf part of exchange,
"SR" = the erfc part. Details and logs are in each directory's README.

| Idea (dir) | Status | Extensive? | Consistent? | Parameter → limit | Scaling of the replaced step | Notes |
|---|---|---|---|---|---|---|
| ω_J-split electrostatics on a coarse grid (beyond_k, grid_scf) | **in ferric (PR #795)**: compiled build N^1.05–1.2, C96 1.1–1.9 s vs split RI-J 38 s (N^1.7); compiled HF SCF = Python grid to 8e-11 at C8; SR part via fused CSB jk (N^1.4 with PR #796, ~1.2x LinK K) | yes: 3e-5 µEh/atom flat C4→C8 at h=1.0, ω_J=0.3 | dimer = 2×monomer to the egg-box amplitude (9e-5 µEh at h=1.0) | h → 0; smaller ω_J allows h=2.0 (0.004 µEh/atom at ω_J=0.15) | replaces split RI-J (~N^2.1), V_ne, metric Cholesky; iterations unchanged | SR J: global erfc fit not local; local robust fit extensive but domains large; best: ω_J = ω_K so one CSB-screened erfc pass gives SR J+K (J = 1.85× K quartets, flat per pair to C32); raising ω_J is a bad trade (grid cost per pair ~ω^2.3), multigrid can't help |
| Anchored defect correction + fragment guess (fewer_iters) | partial: build count fixed, no net saving yet | yes (q, the cheap model's response error, flat in size) | n/a | converges to exact SCF (|dE| <= 1e-4 uEh); one parameter q | exact builds 9-12 -> 2 at every size (C8-C20, sulfamethoxazole, 8/16 waters); fragment guess -2 iterations | the cheap model's fitted SR exchange is N^4 (C20: 50.7 s vs LinK 49.1 s), so 2 exact + cheap = 10.6 vs 9; frozen SR-K variant: 4 exact builds, 7.5 vs 9 at C20; needs a near-linear SR-K response to ~3% |
| Exact SR exchange, LinK + CSB (merged ferric #787/#789) | in ferric | exact | exact | threshold → 0 | → O(N) quartets for gapped systems; SR/Coulomb quartet ratio 0.35 in alkanes, < 0.56 in water clusters and still falling | the CSB bound is what makes SR cheaper than Coulomb K |
| Exponent cut of jkfit for LR fit (pao_df) | superseded | yes in chains (C4 0.17, C20 0.25 µEh) | yes (per element) | cut → ∞ | same as global DF | hand-tuned; element-dependent error (HBr 6.9 µEh) |
| erf-metric atomic Cholesky selection (pao_df/lr_aux_cd.py) | works, not smaller | yes | yes | tol → 0 | same as global DF | keeps 42–77% at tol 1e-7 |
| ω-derived LR basis (lr_grid/lr_basis.py) | **promising** | grows mildly (C4 0.21 → C20 0.49 µEh) — needs C40 | yes (per element) | denser exponent ratio / more shells → complete in the smoothed space (not yet shown as a clean series) | global DF, but 17–39% of jkfit | exponents follow from ω (2ω²·0.9/1.2^k); 2 global constants chosen once |
| ω-basis convergent family (lr_family/family.py) | **works** (accuracy, extensivity, consistency); scaling unsolved | yes: level 1 +0.0004 µEh/CH2, C40 0.0097 µEh total vs exact | yes (dimer at 50 Å = 2× monomer to 8e-5 µEh) | single level n → exact (≤0.25 µEh at n=1, ≤0.003 at n=2 on 18 molecules; numerical floor ~5e-4) | still a GLOBAL fit: K ~N^3.1–3.8 vs exact erf LinK N^2.5→1.9; level 1 loses to exact near C40; tensor 19 GB at C40 | per-element input = AO l_max only; spacing constants fixed once; fixed-density only; non-nested levels; wB97X SCF at C40 OOM on 15 GB |
| Coarse-grid FFT LR exchange (lr_grid/lrgrid.py) | refuted on cost | yes (C4 0.12, C20 0.27 µEh at h = 1.2) | yes | spacing → 0 | ~N^2.5, 6× slower than exact at C20 | spacing predicted from ω; memory is its only edge |
| Small-r moment expansion of LR exchange (lr_multipole) | refuted | – | – | order → ∞ diverges at ω = 0.3 | would be cheap | converges only for ω ≲ 0.1 |
| Stochastic LR with control variate (lr_stochastic) | refuted as speedup | yes per atom with CV | yes in expectation | vectors → ∞ | O(N_s · ...) | ~10⁴ vectors for 1 µEh at C20 |
| Crude-fit SCF + one-shot fine LR correction (lr_stochastic) | **works** | yes (C4 0.05, C20 0.04 µEh) | yes | fine fit → exact | removes the fine fit from every iteration but one | energy not variational: forces need a Z-vector |
| ISDF / interpolation points for LR (lr_isdf) | **refuted** | no (C4→C10: −10→−66 µEh at 160 pts/atom) | partly | points → ∞, but ~1 µEh needs ~160 pts/atom (5–10× jkfit aux); Gram cond ~1e25 | K/iter O(N_ao² N_pts) ~10× cheaper than exact, but setup (selection+W+V) dominates | point count is set by sharp AO products, not the smooth erf kernel; LS-THC untested |
| Block-diagonal local LR fit (lr_local_fit) | **partial**: extended-domain robust fit holds accuracy; pure PARI refuted | extensive per CH2 (~0.01 µEh/CH2 at R6) | yes (distance domains) | domain radius R → ∞ recovers global ω fit; robust error ≥0, quadratic in residual | domain bounded (232 aux/pair C20, 240 C40) but large (35%/17% of basis); 3D larger | PARI robust goes indefinite (−1.1e-3); no SCF/timings yet; next: residual-chosen domains |
| Linear-cost robust local LR fit (lr_local_k) | **works in 1D incl. SCF; fails in 3D** | 1D: per-LMO-domain fit = global ω fit to ≤0.005 µEh through C20, 0.77 µEh vs exact at C40 (t_m = 1e-5); 3D water (STO-3G-projected D; real D has ~20% larger domains; t_m = 1e-5): −0.10/−0.79/−2.79 µEh at 16/32/64 waters, superlinear until domains saturate (≥~370 waters); t_m = 1e-4: −31.5 µEh at 64 | **exact**: separated fragments additive to 1e-8 µEh (water 50 Å, C8 30 Å); dimer curve smooth at t_m 1e-5, kinked ±0.02 µEh at 1e-4 | t_m → 0, R → ∞ recover the global ω fit (32 waters: 1e-6 → −0.010 µEh) | 1D: ~N^1.1 (C40→C64), 5–14× faster than exact erf LinK; 3D: domains ~10 000 aux/LMO in bulk (13× 1D), not saturated at 128 waters; 64 waters 1726 s (4 GB peak) vs LinK 746 s; fits ~100 s/water in bulk | SCF (C8, C20): same iterations as global/exact (gate 9, 1e-8 at 12), error = fixed-density error (+0.010 µEh C20), domain flips stop by rms(ΔD)~1e-5, noise ~1 nEh; 3D needs a cheap tail treatment beyond ~10 bohr before it can compete |
| Fewer exact SR K builds per SCF (few_builds) | **schedule works; no cheap builder yet** | n/a (converges to the exact SCF) | n/a | exact builds → every iteration; gate = ferric rms(ΔD)<1e-6 re-checked by an exact build | 9 → 2 exact SR builds at C8 and C20, same iterations, <0.001 µEh, with either the dense erfc fit or COSX erfc (cached-difference form) as the cheap level; stitched Fock guess cuts iterations 9 → 6 | dense fit is N⁴ (breaks even ~C40); COSX erfc is linear in D but 1.8–2.8× the cost of exact LinK erfc per build (g1 grid; ~1× on a grid that adds 1–2 iterations), exponent 1.14 vs LinK 1.25 at C20→C40, so no crossover; loose LinK makes SCF wander; next: domain-local erfc fit |
| Frozen-PAO / local-correction routes (pao_df) | shelved | per-atom errors grew with aug | yes | – | – | see pao_df README |

## Open questions for the next iterations

1. Does the ω-derived basis stay under 1 µEh at C40, and does adding one d shell (the knob the agent
   found) make its error extensive rather than slowly growing?
2. Can the ω-derived basis be written as a convergent family (exponent ratio, l_max) with a clean
   limit, so it is a method with an error control rather than a recipe?
3. Combined: ω-basis SCF + one-shot fine correction — expected near-exact, untested.
4. Survivor-count scaling in 3D (water 375 atoms) is still unmeasured; that is where the SR split
   should pay most.
