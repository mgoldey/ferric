# Long-range exchange from a small-r moment expansion of erf(ωr)/r

Moonshot: wB97X long-range exchange (erf, ω = 0.3 bohr⁻¹, def2-SVP) from moments of
localized exchange pair densities instead of a fitted or exact 4-index build.
**Verdict: refuted.** The series diverges in practice at ω = 0.3 and converges too slowly
even in the best case. Measured 2026-12-16, single thread.

## Idea and derivation

Closed shell, D = 2CCᵀ (ferric's `jk` convention): E_LR = −¼ tr(D K) = −Σ_ij (ij|erf|ij),
and K_μν = 2 Σ_j (μj|erf|νj). The orbitals are Boys LMOs (`ferric.boys_localize`), with
centroids R_j. Then

    erf(ωr)/r = (2ω/√π) Σ_n c_n r^{2n},   c_n = (−ω²)^n / (n!(2n+1))

and |r1−r2|^{2n} is a polynomial in (r1−R_j) and (r2−R_j). So the order-N truncation is

    K_N = 2(2ω/√π) Σ_j A_jᵀ W_N A_j,   A_j[a,μ] = ∫ χ_μ φ_j (r−R_j)^a,  |a| ≤ 2N.

Orthonormality gives q_ij = δ_ij. So N=0 is K = (2ω/√π) S D S and E = −(2ω/√π)·n_occ. N=1
adds the Boys spread, (ii|ii) ≈ (2ω/√π)(1 − ⅔ω²σ_i²), and the off-diagonal (4ω³/3√π)|d_ij|²
terms. AO moments up to degree 18 are analytic: 1D Obara–Saika overlaps with raised bra
angular momentum about each AO's own atom, shifted to R_j by the binomial theorem. They are
checked against S and `dipole()` to 1e-15, and the series is checked by converging to the
exact value at ω = 0.05.

**Radius of usefulness (analytic).** For two Gaussian charge distributions with reduced
exponent a, the erf integral depends on ω²a/(a+ω²). It is a power series in ω²/a with
radius 1. The most diffuse def2-SVP primitives (C s 0.131, C p 0.153, H s 0.122) give
a = 0.12–0.15, so ω²/a = 0.6–0.74 at ω = 0.3: geometric convergence, at best slow. A
component of the pair density at distance d from R_j needs n ≳ ω²d² terms before it
converges at all. LMO orthogonalization tails at d ≈ 8 bohr (C4) or 40 bohr (C20) make the
series grow first.

## Results (`run.py`, `diag_tails.py`; logs c4.log, c20.log, diag_tails.log)

E_N − E_exact in µEh. Exact is ferric `jk` erf. E_LR = −5.279 (C4), −25.196 (C20).

| N (max r12 power) | C4 total | C4 /atom | C20 total | C20 /atom |
|---|---|---|---|---|
| 0 (charge) | −475 626 | −33 973 | −2 223 241 | −35 859 |
| 1 (+r², spread/dipole) | 148 058 | 10 576 | 719 720 | 11 608 |
| 2 | −90 205 | −6 443 | −488 781 | −7 884 |
| 3 | 82 205 | 5 872 | 555 163 | 8 954 |
| 4 | −95 497 | −6 821 | −1 038 357 | −16 748 |
| 6 | −198 809 | −14 201 | | |

The best order (N=2–3) is still 6–9 mEh/atom off, against 0.0002 µEh for DF jkfit
(lr_grid README). Of the C4 energy, the diagonal (ii|ii) terms carry 99.1%; the
off-diagonal pairs carry 46 mEh in total.

Per-pair series for one C4 valence LMO and one core LMO (`diag_tails.py`), as error after
N=9 and the late term ratio:

| orbital | full Boys LMO | truncated to atoms < 2.2 bohr from R_j |
|---|---|---|
| valence (exact 0.299) | −104 000 µEh, terms GROW ×1.7/order from n=3 | −84 µEh, ratio 0.70 ≈ ω²/a(C s 0.131) = 0.69 |
| core (exact 0.336) | −10.5 µEh, growing slowly | −0.009 µEh, ratio ~0.5 |

So the fallback set is not a few pairs: it is every valence pair. Even with the tails cut
off, a valence diagonal pair needs N ≈ 22 (degree 44, ~17k monomials) to reach 1 µEh. A
scan over ω on C4 (N ≤ 6) puts the useful range at ω ≲ 0.1: 1.1 µEh total at N=4 for ω=0.1,
0.02 µEh at N=3 for ω=0.05. At ω = 0.2 it fails: −689 µEh at N=6.

Cost (Python prototype, C20, nao 490): moments to degree 8 take 18 s, the shift 1.6 s, and
the K contraction 0.18 s. Exact erf: `jk` 56 s, `link_k` (csb, 1e-11) 39 s. The method
would be cheap; its accuracy is the problem. DF was not re-timed here; lr_grid's README
has it.

## Verdict

Refuted for ω = 0.3 with def2-SVP. The small-r Taylor series of erf(ωr)/r converges only
when ω² ≪ the reduced exponent of the pair density and ω·(pair extent) ≲ 1. Valence
diffuse primitives violate the first condition (ω²/a ≈ 0.7) and LMO tails violate the
second. Basis sets with diffuse functions (aug, def2-SVPD) would put ω²/a > 1, where the
series diverges outright.

## Next experiment

Keep the spatial idea but expand about the separation instead of r = 0: a CFMM-style
near-field/far-field split of AO-pair (or atom-partitioned pair-density) distributions.
Interactions between distant pieces get a multipole expansion of erf(ω|R+s|)/|R+s| about
R, and the near field is computed exactly. Alternatively, cover only erf_{ω0≈0.1} with
moments and leave erf_ω − erf_{ω0} to LinK; that remainder kernel dies beyond ~1/ω0, but
exchange is already local through D, so the gain is doubtful.
