//! Laplace SOS-MP2, `local` formulation: Boys LMOs on the occupied side,
//! VV-HV orthonormal localized virtuals (LVOs, [`crate::lmp2_amplitude::build_vvhv`])
//! on the virtual side, per-LMO orbital domains, and the global Coulomb metric.
//!
//! # Why this exists
//!
//! The `ao-sparse` path ([`crate::laplace::LaplaceMp2::compute_sos_ao`] with a
//! cutoff) applies its domain cutoff to the VALUES of the occupied
//! pseudo-density only. Every loop and tensor stays `naux·nao²`, so the cutoff
//! changes the energy but never the cost. Here the cutoff sets the INNER index
//! of the dense Gram GEMM.
//!
//! # Why the virtual side is NOT in AOs
//!
//! The first version of this module kept the virtual index in AOs, with the
//! AO virtual pseudo-density `Q(t) = C_v e^{-tε} C_vᵀ`, and truncated that AO
//! index to a sphere around each LMO. Measured on C12H26/6-31G (2026-11-07,
//! wiki/notes/laplace-aosparse-2026-11-07/): E_OS = -8.01 / -0.940 / -0.924 /
//! -0.871 Ha at r = 4 / 6 / 8 / 10 Bohr, against the exact -0.8654 (STO-3G
//! hid this). The cause is the AO cut itself (see TA below): it breaks the
//! orthogonality of the virtual side to LMO i. With localized virtuals the
//! cost-setting truncation drops whole `(i,a)` pairs instead, and each of
//! those is a chargeless density. lmp2_direct makes the same choice.
//!
//! # Algebra
//!
//! `L = C_o U` (Boys, `U = C_oᵀ S L`) and `Cvl = C_v R` (VV-HV,
//! `R = C_vᵀ S Cvl`), both orthogonal rotations. Exactly,
//! ```text
//! E(t) = Uᵀ diag(e^{+t ε_o}) U,   Q(t) = Rᵀ diag(e^{-t ε_v}) R
//! Z̃_PQ(t) = Σ_ij Σ_ab E_ij(t) (P|ia) Q_ab(t) (Q|jb)
//! E_OS    = -Σ_k w_k ‖L_V⁻¹ Z̃(t_k) L_V⁻ᵀ‖²_F
//! ```
//! which is the canonical MO expression rotated, so nothing is approximated
//! before the truncations below.
//!
//! # Truncations (Bohr). Each is EXACT as its radius → ∞
//!
//! * T1 `occ`: LMO coefficient support, `L_{μi}` for AO shells within `occ` of
//!   centroid i.
//! * TA `pair_tau`: the virtual-side AO index of the half transform
//!   `X^P_{iλ} = Σ_μ L_{μi}(P|μλ)` is kept for shells λ that are Schwarz-
//!   significant (`Q_{μλ} ≥ pair_tau`) with some μ shell of the LMO support.
//!   It is an integral-significance rule and deliberately not a radius. A
//!   radius cut on λ was measured on C12H26/6-31G at 6/8/10/12/14 Bohr to give
//!   +8.6/+6.8/+0.63/+0.10/+0.016% overestimates of |E_OS|. Cutting an
//!   orbital's AO expansion breaks `⟨i|a⟩ = 0`, and the charged `(ia)` density
//!   couples through the 1/R tail. The same numbers reproduce the AO-virtual
//!   failure above, which was this effect, not `Q(t)`.
//! * T2 `vir`: virtual domain `V_i` = LVOs whose centroid lies within `vir` of
//!   centroid i; `(P|ia) = Σ_λ X^P_{iλ} Cvl_{λa}` is kept for `a ∈ V_i` only.
//!   This one sets the cost.
//! * T3 `pair`: `E_ij` is kept when `V_i` and `V_j` share an LVO.
//!
//! # Cost
//!
//! With `T = {(i,a): a ∈ V_i}`, the per-point Gram is one `naux × |T| × naux`
//! GEMM and the whitening is one `naux × naux × |T|` triangular solve
//! (Cholesky of the metric, then BLAS3 `trsm`). `|T| = Σ_i |V_i|`
//! grows linearly with system size at fixed radius, against `no·nv` (MO path)
//! or `nao²` (AO paths). The `naux²` factor stays: with the Coulomb metric the
//! aux Gram is dense (1/R tails), and removing it needs a local metric or
//! local robust fits, which this path does not attempt. Memory is
//! `naux·|T|`, with no `naux·nao²` and no `naux·no·nv` tensor. The VV-HV build
//! and Boys localization are dense `nao³`-class steps.

use ferric_core::layout::{rows_as_points, submatrix, IndexRuns};
use ferric_integrals::engine_pool::DF_ERI_PRECISION;
use ferric_integrals::shell_pairs::packed_len;
use std::time::Instant;

use ferric_core::basis::BasisSet;
use ferric_core::linalg::gemm;
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::engine::Engine;
use ferric_integrals::engine_pool::for_each_with_engine;
use ferric_integrals::operator::Operator;
use ferric_scf::ScfResult;
use ndarray::{s, Array2};
use rayon::prelude::*;

use crate::lmp2_amplitude::{checked_vvhv, column_expectations};
use ferric_core::worker_width::{ordered_waves, WorkerWidth};

/// Thresholds of the truncations; see the module doc.
#[derive(Debug, Clone, Copy)]
pub struct LocalRadii {
    /// T2: virtual domain radius, Bohr (LVO centroid to LMO centroid). Sets `|T|`.
    pub vir: f64,
    /// TA: shell `λ` joins `N_i` when `max_{μ-shell ∈ D1_i} Q_{μλ} ≥ pair_tau`
    /// (Schwarz). NOT a radius: a distance cut on an orbital's AO expansion
    /// breaks `⟨i|a⟩ = 0`, gives the `(ia)` density a spurious charge, and the
    /// 1/R tail turns that into a large overestimate (measured, module doc).
    /// `0.0` is vacuous. Costs integrals only.
    pub pair_tau: f64,
    /// T1: LMO coefficient support radius, Bohr. Costs integrals only.
    pub occ: f64,
    /// TE (optional energy cut, applied AFTER T2 and the whitening): keep
    /// `(i,a)` only when `s_ia = (ia|ia)/(f_aa - f_ii) ≥ energy_tau` (Hartree),
    /// with `(ia|ia) = Σ_P (B̂^P_ia)²` and the diagonal localized Fock
    /// elements. Selects per LMO by a pair-energy-like score instead of
    /// distance. `0.0` is vacuous.
    pub energy_tau: f64,
}

impl LocalRadii {
    /// The single user radius `r` drives T2. T1 and TA cost only `O(N²)`
    /// integral work, so they are held at `max(r, OCC_FLOOR)` and
    /// [`Self::PAIR_TAU`] and never become the leading error at small `r`.
    pub fn from_cutoff(r: f64) -> Self {
        Self {
            vir: r,
            pair_tau: Self::PAIR_TAU,
            occ: r.max(Self::OCC_FLOOR),
            energy_tau: 0.0,
        }
    }

    /// Floor (Bohr) of the T1 radius in [`Self::from_cutoff`].
    pub const OCC_FLOOR: f64 = 12.0;
    /// Schwarz threshold of TA in [`Self::from_cutoff`].
    pub const PAIR_TAU: f64 = 1e-10;
}

/// Structural counters and stage timings of one `local` evaluation.
#[derive(Debug, Clone, Default)]
pub struct LocalStats {
    /// Active (localized) occupied orbitals.
    pub n_lmo: usize,
    /// Localized virtual orbitals.
    pub n_lvo: usize,
    /// `|T| = Σ_i |V_i|`, the inner GEMM dimension (MO path: `n_lmo·n_lvo`),
    /// after the energy cut.
    pub t_size: usize,
    /// The geometric `|T|`, before the energy cut.
    pub t_size_geom: usize,
    /// Mean virtual-domain size `|V_i|`.
    pub vdom_mean: f64,
    /// Largest virtual-domain size `|V_i|`.
    pub vdom_max: usize,
    /// Mean AO neighbourhood `|N_i|` (TA).
    pub ao_mean: f64,
    /// Kept ordered `(i, j)` occupied pairs (T3), including `i = j`.
    pub n_pairs: usize,
    /// Distinct shell pairs whose 3-index integrals are evaluated.
    pub n_shell_pairs: usize,
    /// All unique orbital-basis shell pairs, `nsh·(nsh+1)/2`.
    pub n_shell_pairs_total: usize,
    /// Convergence flag of the Boys occupied localization.
    pub boys_converged: bool,
    /// Wall seconds in Boys + VV-HV + domain construction.
    pub t_spaces: f64,
    /// Wall seconds in 3-index integrals + half transform.
    pub t_eri3: f64,
    /// Wall seconds in the RI whitening.
    pub t_whiten: f64,
    /// Wall seconds over the Laplace quadrature points.
    pub t_points: f64,
}

impl std::fmt::Display for LocalStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "sos-local: n_lmo={} n_lvo={} t_size={} t_geom={} t_full={} vdom_mean={:.1} vdom_max={} \
             ao_mean={:.1} pairs={} shell_pairs={}/{} boys_conv={} t_spaces={:.3} \
             t_eri3={:.3} t_whiten={:.3} t_points={:.3}",
            self.n_lmo,
            self.n_lvo,
            self.t_size,
            self.t_size_geom,
            self.n_lmo * self.n_lvo,
            self.vdom_mean,
            self.vdom_max,
            self.ao_mean,
            self.n_pairs,
            self.n_shell_pairs,
            self.n_shell_pairs_total,
            self.boys_converged,
            self.t_spaces,
            self.t_eri3,
            self.t_whiten,
            self.t_points
        )
    }
}

/// Per-LMO domains and the derived index sets.
struct LocalDomains {
    /// Per LMO: AOs of the neighbourhood `N_i` (whole shells).
    ao: Vec<IndexRuns>,
    /// Column offsets of each LMO's block of `X` (over `N_i`); length `n_lmo + 1`.
    x_off: Vec<usize>,
    /// Per LMO: the LVOs of `V_i`.
    vir: Vec<IndexRuns>,
    /// Column offsets of each LMO's block of `T`; length `n_lmo + 1`.
    t_off: Vec<usize>,
    /// Per LMO: kept partners `j` (T3), sorted, including `i`.
    nbrs: Vec<Vec<usize>>,
    /// Shell pairs `(s1, s2)`, `s1 ≥ s2`, with the LMOs they feed and how
    /// (bit 1: μ ∈ s1 ⊂ D1_i, λ ∈ s2 ⊂ N_i; bit 2: μ ∈ s2 ⊂ D1_i, λ ∈ s1 ⊂ N_i).
    pair_owners: Vec<((usize, usize), Vec<(u32, u8)>)>,
}

/// Start of each block when blocks of `sets[i].len()` are laid end to end;
/// length `sets.len() + 1`.
fn block_offsets(sets: &[IndexRuns]) -> Vec<usize> {
    let mut off = vec![0usize; sets.len() + 1];
    for (i, v) in sets.iter().enumerate() {
        off[i + 1] = off[i] + v.len();
    }
    off
}

fn build_local_domains(
    occ_c: &Array2<f64>,
    vir_c: &Array2<f64>,
    obs: &PreparedBasis,
    q_sh: &Array2<f64>,
    radii: LocalRadii,
) -> LocalDomains {
    let n_lmo = occ_c.nrows();
    let n_lvo = vir_c.nrows();
    let nsh = obs.nshells();
    let offs = obs.shell_offsets();
    let lmo_centres = rows_as_points(occ_c.view());
    let within = |points: &[[f64; 3]], r: f64| -> Vec<IndexRuns> {
        lmo_centres
            .iter()
            .map(|&c| IndexRuns::within(points, c, r))
            .collect()
    };
    let occ_shells = within(&obs.shell_centers(), radii.occ);
    // TA: Schwarz-significant partners of the LMO support.
    let nshells: Vec<IndexRuns> = occ_shells
        .iter()
        .map(|d1| {
            let near: Vec<bool> = (0..nsh)
                .map(|y| d1.iter().any(|x| q_sh[(x, y)] >= radii.pair_tau))
                .collect();
            IndexRuns::from_mask(&near)
        })
        .collect();

    let ao: Vec<IndexRuns> = nshells
        .iter()
        .map(|dom| {
            let list: Vec<usize> = dom.iter().flat_map(|s| offs[s]..offs[s + 1]).collect();
            IndexRuns::from_sorted(&list, obs.nbasis())
        })
        .collect();
    let x_off = block_offsets(&ao);

    let vir = within(&rows_as_points(vir_c.view()), radii.vir);
    let t_off = block_offsets(&vir);

    let nbrs = partners(&vir, n_lvo);

    let mut owners: std::collections::BTreeMap<(usize, usize), Vec<(u32, u8)>> = Default::default();
    for i in 0..n_lmo {
        let mut bits: std::collections::BTreeMap<(usize, usize), u8> = Default::default();
        for x in occ_shells[i].iter() {
            for y in nshells[i].iter() {
                if x >= y {
                    *bits.entry((x, y)).or_default() |= 1;
                } else {
                    *bits.entry((y, x)).or_default() |= 2;
                }
            }
        }
        for (k, b) in bits {
            owners.entry(k).or_default().push((i as u32, b));
        }
    }

    LocalDomains {
        ao,
        x_off,
        vir,
        t_off,
        nbrs,
        pair_owners: owners.into_iter().collect(),
    }
}

/// T3: `j` is a partner of `i` when `V_i` and `V_j` share an LVO.
fn partners(vir: &[IndexRuns], n_lvo: usize) -> Vec<Vec<usize>> {
    let n_lmo = vir.len();
    let mut lmos_of_lvo: Vec<Vec<usize>> = vec![Vec::new(); n_lvo];
    for (i, v) in vir.iter().enumerate() {
        for a in v.iter() {
            lmos_of_lvo[a].push(i);
        }
    }
    vir.iter()
        .map(|v| {
            let mut seen = vec![false; n_lmo];
            for a in v.iter() {
                for &j in &lmos_of_lvo[a] {
                    seen[j] = true;
                }
            }
            (0..n_lmo).filter(|&j| seen[j]).collect()
        })
        .collect()
}

/// TE: keep the `(i,a)` columns of `Ĥ` whose score `(ia|ia)/(f_aa - f_ii)`
/// reaches `tau`; rebuild `V_i`, the `T` offsets and the T3 partners.
fn energy_cut(
    h_hat: Array2<f64>,
    dom: &mut LocalDomains,
    f_occ: &[f64],
    f_vir: &[f64],
    tau: f64,
    n_lvo: usize,
) -> Array2<f64> {
    let mut keep_cols = Vec::new();
    let mut new_vir = Vec::with_capacity(dom.vir.len());
    for (i, v) in dom.vir.iter().enumerate() {
        let mut kept = Vec::new();
        for (q, a) in v.iter().enumerate() {
            let col = dom.t_off[i] + q;
            let norm2: f64 = h_hat.column(col).iter().map(|x| x * x).sum();
            if norm2 / (f_vir[a] - f_occ[i]) >= tau {
                kept.push(a);
                keep_cols.push(col);
            }
        }
        new_vir.push(IndexRuns::from_sorted(&kept, n_lvo));
    }
    dom.nbrs = partners(&new_vir, n_lvo);
    dom.t_off = block_offsets(&new_vir);
    dom.vir = new_vir;
    h_hat.select(ndarray::Axis(1), &keep_cols)
}

/// Occupied half transform `X^P_{iλ} = Σ_{μ∈D1_i} L_{μi}(P|μλ)`, `λ ∈ N_i`,
/// shape `(naux, Σ_i |N_i|)`.
///
/// Parallel over aux shells: each aux shell owns a disjoint band of rows, so the
/// raw-pointer accumulation below never races (same argument as
/// `threeindex::eri3_tensor`).
fn occ_half_transform(
    op: Operator,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    l: &Array2<f64>,
    dom: &LocalDomains,
) -> Result<Array2<f64>, FerricError> {
    let naux = dfbs.nbasis();
    let ntot = *dom.x_off.last().unwrap();
    let dims_obs = obs.shell_dims();
    let offs_obs = obs.shell_offsets();
    let dims_df = dfbs.shell_dims();
    let offs_df = dfbs.shell_offsets();
    let mut x = Array2::<f64>::zeros((naux, ntot));
    let x_ptr = x.as_mut_ptr() as usize;
    for_each_with_engine(
        true,
        dfbs.nshells(),
        || Engine::new_3center(op, obs, dfbs, DF_ERI_PRECISION),
        |eng, sp| -> Result<(), FerricError> {
            let np = dims_df[sp];
            let p0 = offs_df[sp];
            for ((s1, s2), owners) in &dom.pair_owners {
                let (s1, s2) = (*s1, *s2);
                let Some(block) = eng.compute_eri3(obs, dfbs, sp, s1, s2) else {
                    continue;
                };
                let (n1, n2) = (dims_obs[s1], dims_obs[s2]);
                let (m0, n0) = (offs_obs[s1], offs_obs[s2]);
                for &(i, bits) in owners {
                    let i = i as usize;
                    let ci = dom.x_off[i];
                    let fwd = bits & 1 != 0;
                    let rev = bits & 2 != 0 && s1 != s2;
                    // Column of a shell's first AO in this LMO's block; only the
                    // shell on the N_i side of a term is in N_i.
                    let col = |s: usize| dom.ao[i].local_of(offs_obs[s]).expect("shell in N_i");
                    let pos1 = if rev { col(s1) } else { 0 };
                    let pos2 = if fwd { col(s2) } else { 0 };
                    for p in 0..np {
                        // SAFETY: row p0+p belongs to aux shell sp, which only this
                        // worker touches; columns stay inside [0, ntot).
                        let row = unsafe {
                            std::slice::from_raw_parts_mut(
                                (x_ptr as *mut f64).add((p0 + p) * ntot),
                                ntot,
                            )
                        };
                        for a in 0..n1 {
                            let l_mu = l[(m0 + a, i)];
                            for b in 0..n2 {
                                let v = block[(p * n1 + a) * n2 + b];
                                if fwd {
                                    // μ in s1 (D1_i), λ in s2 (N_i).
                                    row[ci + pos2 + b] += l_mu * v;
                                }
                                if rev {
                                    // μ in s2 (D1_i), λ in s1 (N_i): (P|λμ) = (P|μλ).
                                    row[ci + pos1 + a] += l[(n0 + b, i)] * v;
                                }
                            }
                        }
                    }
                }
            }
            Ok(())
        },
    )?;
    Ok(x)
}

/// Virtual transform `(P|ia) = Σ_{λ∈N_i} X^P_{iλ} Cvl_{λa}`, `a ∈ V_i`, laid out
/// over `T`, shape `(naux, |T|)`.
fn vir_transform(x: &Array2<f64>, c_vl: &Array2<f64>, dom: &LocalDomains) -> Array2<f64> {
    let naux = x.nrows();
    let blocks: Vec<Array2<f64>> = (0..dom.vir.len())
        .into_par_iter()
        .map(|i| {
            let c = submatrix(c_vl.view(), &dom.ao[i], &dom.vir[i]);
            x.slice(s![.., dom.x_off[i]..dom.x_off[i + 1]]).dot(&c)
        })
        .collect();
    let mut h = Array2::<f64>::zeros((naux, *dom.t_off.last().unwrap()));
    for (i, b) in blocks.into_iter().enumerate() {
        h.slice_mut(s![.., dom.t_off[i]..dom.t_off[i + 1]])
            .assign(&b);
    }
    h
}

/// One quadrature point: `‖Ĥ Wᵀ‖²_F` with `W_i = Σ_{j∈nbrs(i)} Ĥ_j (E_ij Q[V_j, V_i])`.
fn point_energy(h_hat: &Array2<f64>, dom: &LocalDomains, e: &Array2<f64>, q: &Array2<f64>) -> f64 {
    let mut w = Array2::<f64>::zeros(h_hat.dim());
    for (i, vi) in dom.vir.iter().enumerate() {
        let (ci0, ci1) = (dom.t_off[i], dom.t_off[i + 1]);
        for &j in &dom.nbrs[i] {
            let eij = e[(i, j)];
            let mut g = submatrix(q.view(), &dom.vir[j], vi);
            g.mapv_inplace(|x| eij * x);
            let hj = h_hat.slice(s![.., dom.t_off[j]..dom.t_off[j + 1]]);
            let mut wi = w.slice_mut(s![.., ci0..ci1]);
            gemm(1.0, &hj, &g, 1.0, &mut wi);
        }
    }
    let z = h_hat.dot(&w.t());
    z.iter().map(|&x| x * x).sum()
}

/// `exp(scale·ε)`-weighted rotation `Mᵀ diag(e^{scale·ε}) M`.
fn rotated_exp(m: &Array2<f64>, eps: &[f64], scale: f64) -> Array2<f64> {
    let wm = Array2::from_shape_fn(m.dim(), |(k, i)| (scale * eps[k]).exp() * m[(k, i)]);
    m.t().dot(&wm)
}

/// `E_OS` (unscaled) of the `local` formulation at the given radii, on the
/// given Laplace grid. See the module doc for the algebra and the truncations.
#[allow(clippy::too_many_arguments)]
pub fn sos_local_energy(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &BasisSet,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    frozen_core: usize,
    radii: LocalRadii,
    points: &[f64],
    weights: &[f64],
    memory_budget_bytes: Option<usize>,
) -> Result<(f64, LocalStats), FerricError> {
    let nocc_total = mol.nelec() as usize / 2;
    let naux = dfbs.nbasis();
    let rhf = &*rhf.retained()?;
    let eps = rhf.eps_r();
    let c = rhf.mos_r();
    let c_occ = c.slice(s![.., frozen_core..nocc_total]).to_owned();
    let c_vir = c.slice(s![.., nocc_total..]).to_owned();
    let eps_o: Vec<f64> = eps[frozen_core..nocc_total].to_vec();
    let eps_v: Vec<f64> = eps[nocc_total..].to_vec();
    let mut st = LocalStats::default();

    let t0 = Instant::now();
    let dip = ferric_integrals::oneelectron::dipole(obs, [0.0, 0.0, 0.0])?;
    let boys = crate::boys::boys_localize_checked(&c_occ, &dip, 200)?;
    let (vvhv, _) = checked_vvhv(mol, obs, obs_bs, rhf, "laplace-sos-mp2 local")?;
    let c_vl = vvhv.c_vloc;
    let s_ao = ferric_integrals::oneelectron::overlap(obs);
    // L = C_o U and Cvl = C_v R exactly (both spaces are rotated, not
    // truncated), so E(t), Q(t) below are the canonical exponentials rotated,
    // with no dependence on how well the SCF diagonalised F.
    let u = c_occ.t().dot(&s_ao.dot(&boys.c_loc));
    let r = c_vir.t().dot(&s_ao.dot(&c_vl));
    drop(s_ao);
    let mut vir_c = Array2::<f64>::zeros((c_vl.ncols(), 3));
    for (k, dm) in dip.iter().enumerate() {
        for (a, v) in column_expectations(dm, &c_vl).into_iter().enumerate() {
            vir_c[(a, k)] = v;
        }
    }
    let q_sh = ferric_integrals::schwarz::schwarz(op, obs)?;
    let mut dom = build_local_domains(&boys.centers, &vir_c, obs, &q_sh, radii);
    st.n_lmo = c_occ.ncols();
    st.n_lvo = c_vl.ncols();
    st.t_size = *dom.t_off.last().unwrap();
    st.vdom_max = dom.vir.iter().map(IndexRuns::len).max().unwrap_or(0);
    st.vdom_mean = st.t_size as f64 / st.n_lmo.max(1) as f64;
    st.ao_mean = *dom.x_off.last().unwrap() as f64 / st.n_lmo.max(1) as f64;
    st.n_pairs = dom.nbrs.iter().map(Vec::len).sum();
    st.n_shell_pairs = dom.pair_owners.len();
    st.n_shell_pairs_total = packed_len(obs.nshells());
    st.boys_converged = boys.converged;
    st.t_spaces = t0.elapsed().as_secs_f64();

    // Resident: X, then H and Ĥ during whitening, plus the metric and its
    // factor. Each running point holds one W and one Z.
    let nx = *dom.x_off.last().unwrap();
    let width = WorkerWidth::admit(
        &format!("laplace-SOS-MP2 local (naux={naux}, |T|={})", st.t_size),
        8 * (naux * nx.max(2 * st.t_size) + 2 * naux * naux),
        8 * (naux * st.t_size + naux * naux),
        ferric_core::memory::resolve_budget_bytes(memory_budget_bytes),
    )
    .map_err(|e| FerricError::General(format!("{e}, or reduce domain_cutoff_bohr")))?;

    ferric_tensors::store::memory_only_notice(
        "laplace-SOS-MP2 local (every point reads the whole local factor)",
        8 * naux * nx.max(2 * st.t_size),
    )?;

    let t1 = Instant::now();
    let x = occ_half_transform(op, obs, dfbs, &boys.c_loc, &dom)?;
    let h = vir_transform(&x, &c_vl, &dom);
    drop(x);
    st.t_eri3 = t1.elapsed().as_secs_f64();

    let t2 = Instant::now();
    let v2c = ferric_integrals::threeindex::coulomb_metric_2c(op, dfbs)?;
    let h_hat = crate::rimp2::cholesky_whiten(&v2c, h)?;
    drop(v2c);
    st.t_whiten = t2.elapsed().as_secs_f64();

    st.t_size_geom = st.t_size;
    let h_hat = if radii.energy_tau > 0.0 {
        // Diagonal localized Fock elements from the exact rotations:
        // f_ii = Σ_k U_ki² ε_k, f_aa = Σ_b R_ba² ε_b.
        let f_occ: Vec<f64> = (0..u.ncols())
            .map(|i| (0..u.nrows()).map(|k| u[(k, i)].powi(2) * eps_o[k]).sum())
            .collect();
        let f_vir: Vec<f64> = (0..r.ncols())
            .map(|a| (0..r.nrows()).map(|b| r[(b, a)].powi(2) * eps_v[b]).sum())
            .collect();
        let cut = energy_cut(h_hat, &mut dom, &f_occ, &f_vir, radii.energy_tau, st.n_lvo);
        st.t_size = *dom.t_off.last().unwrap();
        st.vdom_max = dom.vir.iter().map(IndexRuns::len).max().unwrap_or(0);
        st.vdom_mean = st.t_size as f64 / st.n_lmo.max(1) as f64;
        st.n_pairs = dom.nbrs.iter().map(Vec::len).sum();
        cut
    } else {
        h_hat
    };

    let t3 = Instant::now();
    let mut e_os = 0.0;
    ordered_waves(
        points.len(),
        width.wave_len("local Laplace points", points.len()),
        |k| {
            let e = rotated_exp(&u, &eps_o, points[k]);
            let q = rotated_exp(&r, &eps_v, -points[k]);
            -weights[k] * point_energy(&h_hat, &dom, &e, &q)
        },
        // Ascending point order, so the energy's bits do not depend on how
        // rayon splits the points.
        |_, e_k| e_os += e_k,
    );
    st.t_points = t3.elapsed().as_secs_f64();
    Ok((e_os, st))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::basis;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;

    struct Fixture {
        mol: Molecule,
        bs: BasisSet,
        obs: PreparedBasis,
        dfbs: PreparedBasis,
        rhf: ScfResult,
    }

    fn water() -> Fixture {
        let mol = ferric_testkit::molecules::water_xyz();
        let bs = basis::bundled("6-31g").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let ctx = ferric_core::parallel::ParallelContext::default();
        let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
        Fixture {
            mol,
            bs,
            obs,
            dfbs,
            rhf,
        }
    }

    fn energy(f: &Fixture, points: &[f64], weights: &[f64], budget: Option<usize>) -> f64 {
        sos_local_energy(
            &f.mol,
            &f.obs,
            &f.bs,
            &f.dfbs,
            Operator::coulomb(),
            &f.rhf,
            0,
            LocalRadii::from_cutoff(1e6),
            points,
            weights,
            budget,
        )
        .unwrap()
        .0
    }

    /// Catches: one point's scratch charged per thread, which refused at eight
    /// threads a budget that ran at one.
    #[test]
    fn the_budget_verdict_does_not_read_the_thread_count() {
        let f = water();
        let points: Vec<f64> = (0..8).map(|k| 0.02 * 2f64.powi(k)).collect();
        let weights: Vec<f64> = points.iter().map(|t| 0.4 * t).collect();
        // At an infinite cutoff every block is full: 5 occupied and 8 virtual
        // orbitals over 13 functions.
        let (naux, nao, no, nv) = (f.dfbs.nbasis(), f.obs.nbasis(), 5, 8);
        assert_eq!(nao, no + nv);
        let one = 8 * (naux * no * nv + naux * naux);
        let resident = 8 * (naux * (no * nao).max(2 * no * nv) + 2 * naux * naux);
        let refused = |threads: usize, budget: usize| {
            in_pool(threads, || {
                sos_local_energy(
                    &f.mol,
                    &f.obs,
                    &f.bs,
                    &f.dfbs,
                    Operator::coulomb(),
                    &f.rhf,
                    0,
                    LocalRadii::from_cutoff(1e6),
                    &points,
                    &weights,
                    Some(budget),
                )
                .is_err()
            })
        };
        let ample = energy(&f, &points, &weights, None);
        for threads in [1, 8] {
            assert!(refused(threads, resident + one - 1), "{threads} threads");
            // Room for one or three of the eight points.
            for budget in [resident + one, resident + 3 * one] {
                let e = in_pool(threads, || energy(&f, &points, &weights, Some(budget)));
                assert_eq!(e.to_bits(), ample.to_bits(), "{threads} threads, {budget}");
            }
        }
    }

    fn in_pool<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(f)
    }

    /// Catches: the quadrature points summed by a rayon reduction, whose
    /// grouping follows the pool size and the timing. Reference: the energies
    /// of the points one at a time, added in point order.
    #[test]
    fn the_energy_is_the_point_order_sum_at_every_pool_size() {
        let f = water();
        let points: Vec<f64> = (0..11).map(|k| 0.013 * 1.9f64.powi(k)).collect();
        let serial = |r: &[f64]| r.iter().fold(0.0, |a, b| a + b);
        // Some split into two or three groups must have other bits, or the
        // comparison below shows nothing. The last bits of the terms vary with
        // the CPU, so the weights are the first of 40 sets with such a split.
        let tells_groupings_apart = |terms: &[f64]| {
            let (n, want) = (terms.len(), serial(terms));
            (1..n).any(|j| {
                (j + 1..=n).any(|k| {
                    let tail = serial(&terms[j..k]) + serial(&terms[k..]);
                    (serial(&terms[..j]) + tail).to_bits() != want.to_bits()
                })
            })
        };
        let (weights, want) = (0..40)
            .find_map(|trial| {
                let scale = 0.37 + 0.01 * f64::from(trial);
                let weights: Vec<f64> = points.iter().map(|t| scale * t).collect();
                let terms: Vec<f64> = (0..points.len())
                    .map(|k| energy(&f, &points[k..=k], &weights[k..=k], None))
                    .collect();
                tells_groupings_apart(&terms).then(|| (weights, serial(&terms)))
            })
            .expect("no set of weights tells one grouping from another");
        assert!(want < -1e-3, "vacuous energy {want:e}");
        for threads in [1, 2, 3, 8] {
            for _ in 0..5 {
                let got = in_pool(threads, || energy(&f, &points, &weights, None));
                assert_eq!(got.to_bits(), want.to_bits(), "{threads} threads");
            }
        }
    }
}
