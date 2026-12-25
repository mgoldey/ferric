//! RI-MP2-F12 with fixed amplitudes (the SP ansatz): the explicitly correlated
//! correction to a conventional MP2 energy.
//!
//! The correction is built from the exact Slater geminal `F = exp(-γ r12)`
//! (libint2's `stg` and `stg_x_coulomb` kernels; no Gaussian fit), the
//! complementary auxiliary basis of [`crate::f12`], and amplitudes fixed by the
//! electron-electron cusp (singlet 1/2, triplet 1/4). Book section:
//! `book/src/10-mp2/12-mp2-f12.md`.
//!
//! The module forms four families of integrals, `G_op[P,i,Q,j] = (P i|op|Q j)`
//! with `P,Q` over the RIBS orbitals (OBS molecular orbitals then CABS) and
//! `i,j` over the occupied orbitals, for `op` = Coulomb, `F`, `F²` and `F/r12`.
//! Everything else is matrix algebra on those.

use crate::f12::{build_cabs, Cabs};
use crate::f12_memory::f12_shapes;
use ferric_core::basis::BasisSet;
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::engine::Engine;
use ferric_integrals::gaussian_geminal::{stg6g_terms, GeminalEngine, GeminalTerm};
use ferric_integrals::oneelectron;
use ferric_integrals::operator::Operator;
use ndarray::{s, Array2, Array3, Array4};
use ndarray_linalg::{Eigh, Solve, UPLO};
use rayon::prelude::*;

/// The correlation factor of the F12 pair functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Geminal {
    /// The exact Slater geminal `-exp(-γ r)/γ` (libint2 `stg`, `stg_x_coulomb`).
    #[default]
    Slater,
    /// Tew and Klopper's six-Gaussian fit of the Slater geminal, scaled to `γ` (the
    /// geminal of Psi4 and MPQC): `-exp(-γ r)/γ ≈ Σ c_i exp(-γ² a_i r²)/γ`.
    Stg6g,
}

impl Geminal {
    /// The input spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Geminal::Slater => "slater",
            Geminal::Stg6g => "stg-6g",
        }
    }

    /// Parse the input spelling (case-insensitive).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "slater" => Ok(Geminal::Slater),
            "stg-6g" | "stg6g" => Ok(Geminal::Stg6g),
            other => Err(format!(
                "unknown geminal {other:?}: expected \"slater\" or \"stg-6g\""
            )),
        }
    }
}

/// Settings of an MP2-F12 correction.
#[derive(Debug, Clone)]
pub struct F12Config {
    /// Slater exponent `γ` (Bohr⁻¹) of the geminal `f12 = -exp(-γ r12)/γ`.
    pub gamma: f64,
    /// Lowest occupied orbitals left uncorrelated (they stay in the `Q12` projector).
    pub frozen_core: usize,
    /// libint2 integral precision; the default is the SCF's
    /// ([`ferric_integrals::engine_pool::eri_precision`]).
    pub precision: f64,
    /// The correlation factor: the exact Slater geminal or its six-Gaussian fit.
    pub geminal: Geminal,
    /// Density-fit the geminal integrals with this auxiliary basis (robust fit:
    /// the Coulomb-metric fit of every orbital product, the operator's own
    /// 3- and 2-index integrals; see the book section). `None` evaluates the
    /// exact four-index integrals, the anchor of the fitted path.
    pub fit_aux: Option<BasisSet>,
    /// Memory budget in bytes; `None` resolves it the shared way. The dense
    /// F12 arrays are checked against it (and charged to the memory pool when
    /// one is installed) before any two-electron integral.
    pub memory_budget_bytes: Option<usize>,
}

impl Default for F12Config {
    fn default() -> Self {
        Self {
            gamma: 1.0,
            frozen_core: 0,
            precision: ferric_integrals::engine_pool::eri_precision(),
            geminal: Geminal::Slater,
            fit_aux: None,
            memory_budget_bytes: None,
        }
    }
}

/// The MP2-F12 correction and what it was built from.
#[derive(Debug, Clone)]
pub struct F12Result {
    /// The fixed-amplitude pair functional (V, X, B; Hartree, negative).
    pub e_f12: f64,
    /// The coupling of the F12 pair functions to the conventional doubles
    /// (the `C` intermediate): the first-order term and the second-order
    /// `-C D^-1 C` that eliminating the conventional amplitudes adds, Hartree.
    pub e_coupling: f64,
    /// The part of `e_coupling` that is second order in `C`.
    pub e_coupling_second: f64,
    /// The CABS singles correction (Hartree, negative): the response of the
    /// occupied orbitals to the Fock-matrix elements to the virtual space
    /// (OBS virtuals and CABS) that the finite orbital basis leaves nonzero.
    pub e_singles: f64,
    /// Slater exponent used.
    pub gamma: f64,
    /// Number of CABS functions.
    pub ncabs: usize,
    /// Number of RIBS (OBS ∪ auxiliary) AO functions.
    pub nri: usize,
    /// Correlated occupied orbitals.
    pub n_active: usize,
}

impl F12Result {
    /// The F12 doubles correction: pair functional plus the coupling to the
    /// conventional doubles.
    pub fn doubles(&self) -> f64 {
        self.e_f12 + self.e_coupling
    }

    /// The whole correction added to the conventional MP2 energy: doubles plus
    /// the CABS singles.
    pub fn total(&self) -> f64 {
        self.doubles() + self.e_singles
    }
}

/// The integral families of the F12 intermediates (chemists' notation,
/// `P,Q` over RIBS orbitals, `i,j` over occupied orbitals).
#[derive(Debug, Clone)]
pub struct F12Tensors {
    /// `(P i|Q j)` Coulomb.
    pub coul: Array4<f64>,
    /// `(P i|Q j)` with `exp(-γ r12)`.
    pub stg: Array4<f64>,
    /// `(P i|n j)` with `exp(-2γ r12)`: shape `(np, nocc, nocc, nocc)` (the second pair
    /// is occupied-only, which is all the intermediates need).
    pub stg2: Array4<f64>,
    /// `(m i|n j)` with `(dF/dr12)²`, the double commutator: shape `(nocc, nocc, nocc, nocc)`.
    /// `γ² (m i|F²|n j)` for the Slater geminal.
    pub tau: Array4<f64>,
    /// `(m i|n j)` with `exp(-γ r12)/r12`: shape `(nocc, nocc, nocc, nocc)`.
    pub yuk: Array4<f64>,
    /// Fock matrix over the RIBS orbitals.
    pub fock: Array2<f64>,
    /// Exchange matrix over the RIBS orbitals.
    pub kmat: Array2<f64>,
    /// Kinetic-energy matrix over the RIBS orbitals.
    pub kin: Array2<f64>,
    /// Number of occupied orbitals.
    pub nocc: usize,
    /// Number of OBS orbitals.
    pub nmo: usize,
    /// Number of CABS orbitals.
    pub ncabs: usize,
    /// Number of RIBS (OBS ∪ auxiliary) AO functions, the union basis the integrals ran over.
    pub nri: usize,
}

impl F12Tensors {
    /// Number of RIBS orbitals (`nmo + ncabs`).
    pub fn np(&self) -> usize {
        self.nmo + self.ncabs
    }
}

/// Shells of `prep` whose first function is flagged in the function mask.
fn shells_where(prep: &PreparedBasis, mask: &[bool], want: bool) -> Vec<usize> {
    let offs = prep.shell_offsets();
    (0..prep.nshells())
        .filter(|&s| mask[offs[s]] == want)
        .collect()
}

/// A two-electron operator evaluated shell quartet by shell quartet.
#[derive(Clone)]
enum Kernel {
    /// A libint2 operator.
    Libint(Operator),
    /// A weighted sum of Gaussian-geminal kernels.
    Geminal(Vec<GeminalTerm>),
}

/// The per-thread evaluator of a [`Kernel`].
enum QEngine {
    Libint(Engine),
    Geminal(GeminalEngine),
}

impl Kernel {
    fn engine(&self, prep: &PreparedBasis, precision: f64) -> Result<QEngine, FerricError> {
        Ok(match self {
            Kernel::Libint(op) => QEngine::Libint(Engine::new_2e(*op, prep, precision)?),
            Kernel::Geminal(terms) => QEngine::Geminal(GeminalEngine::new(prep, terms.clone())?),
        })
    }
}

impl QEngine {
    fn quartet(&mut self, prep: &PreparedBasis, s: [usize; 4]) -> Option<&[f64]> {
        match self {
            QEngine::Libint(e) => e.compute_quartet(prep, s[0], s[1], s[2], s[3]),
            QEngine::Geminal(e) => e.compute_quartet(s[0], s[1], s[2], s[3]),
        }
    }
}

/// Which shells the third index `λ` of [`half_transform`] runs over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lambda {
    /// Every union shell: the result is symmetric under `(μ,i) <-> (λ,j)`,
    /// so only `λ >= μ` shell pairs are computed.
    All,
    /// The OBS shells only (the second pair is then occupied-only too).
    Obs,
}

/// `H[μ,i,λ,j] = Σ_{νσ} (μν|λσ) C[ν,i] C[σ,j]`, with `ν,σ` restricted to the
/// OBS shells (the occupied orbitals have no weight on the auxiliary
/// functions), `μ` over every union function and `λ` over `lambda`. Flat,
/// row-major `[nri][nocc][nlam][nocc]` where `nlam` is `nri` for
/// [`Lambda::All`] and the number of OBS functions for [`Lambda::Obs`]
/// (`λ` then indexes the OBS functions in union order).
fn half_transform(
    kernel: &Kernel,
    prep: &PreparedBasis,
    obs_shells: &[usize],
    c_occ: &Array2<f64>,
    lambda: Lambda,
    mu_obs: bool,
    precision: f64,
) -> Result<Vec<f64>, FerricError> {
    let nri = prep.nbasis();
    let nocc = c_occ.ncols();
    let nsh = prep.nshells();
    let dims = prep.shell_dims().to_vec();
    let offs = prep.shell_offsets().to_vec();
    // position of each OBS shell's first function within the OBS-only index
    let mut obs_pos = vec![usize::MAX; nsh];
    let mut nobs_fn = 0;
    for &s in obs_shells {
        obs_pos[s] = nobs_fn;
        nobs_fn += dims[s];
    }
    let nlam = if lambda == Lambda::All { nri } else { nobs_fn };
    // row-major copy of the coefficients for the contiguous inner loops
    let c_rows: Vec<f64> = c_occ.iter().copied().collect();
    let nmu = if mu_obs { nobs_fn } else { nri };
    let s1_list: Vec<usize> = if mu_obs {
        obs_shells.to_vec()
    } else {
        (0..nsh).collect()
    };
    let parts: Result<Vec<(usize, usize, Vec<f64>)>, FerricError> = s1_list
        .into_par_iter()
        .map_init(
            || kernel.engine(prep, precision),
            |eng, s1| {
                let eng = eng
                    .as_mut()
                    .map_err(|e| FerricError::General(e.to_string()))?;
                let d1 = dims[s1];
                let mut out = vec![0.0; d1 * nocc * nlam * nocc];
                let mut t1: Vec<f64> = Vec::new();
                let s3_list: Vec<usize> = match lambda {
                    Lambda::All => (s1..nsh).collect(),
                    Lambda::Obs => obs_shells.to_vec(),
                };
                for &s2 in obs_shells {
                    for &s3 in &s3_list {
                        for &s4 in obs_shells {
                            let Some(blk) = eng.quartet(prep, [s1, s2, s3, s4]) else {
                                continue;
                            };
                            let (d2, d3, d4) = (dims[s2], dims[s3], dims[s4]);
                            let o3 = if lambda == Lambda::All {
                                offs[s3]
                            } else {
                                obs_pos[s3]
                            };
                            let (o2, o4) = (offs[s2], offs[s4]);
                            // step 1: t1[a,b,c,j] = sum_d blk[a,b,c,d] C[o4+d, j]
                            t1.clear();
                            t1.resize(d1 * d2 * d3 * nocc, 0.0);
                            for (row, tr) in blk.chunks_exact(d4).zip(t1.chunks_exact_mut(nocc)) {
                                for (d, &v) in row.iter().enumerate() {
                                    let cj = &c_rows[(o4 + d) * nocc..(o4 + d + 1) * nocc];
                                    for (t, &cv) in tr.iter_mut().zip(cj) {
                                        *t += v * cv;
                                    }
                                }
                            }
                            // step 2: out[a,i,o3+c,j] += sum_b C[o2+b, i] t1[a,b,c,j]
                            for a in 0..d1 {
                                for b in 0..d2 {
                                    let ci = &c_rows[(o2 + b) * nocc..(o2 + b + 1) * nocc];
                                    for c in 0..d3 {
                                        let tj = &t1[((a * d2 + b) * d3 + c) * nocc..][..nocc];
                                        for (i, &civ) in ci.iter().enumerate() {
                                            let base = ((a * nocc + i) * nlam + o3 + c) * nocc;
                                            for (o, &tv) in
                                                out[base..base + nocc].iter_mut().zip(tj)
                                            {
                                                *o += civ * tv;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Ok((if mu_obs { obs_pos[s1] } else { offs[s1] }, d1, out))
            },
        )
        .collect();
    let mut h = vec![0.0; nmu * nocc * nlam * nocc];
    for (o1, d1, part) in parts? {
        for a in 0..d1 {
            for i in 0..nocc {
                for l in 0..nlam {
                    for j in 0..nocc {
                        let v = part[((a * nocc + i) * nlam + l) * nocc + j];
                        if v == 0.0 {
                            continue;
                        }
                        let mu = o1 + a;
                        h[((mu * nocc + i) * nlam + l) * nocc + j] += v;
                        if lambda == Lambda::All && !(l >= o1 && l < o1 + d1) {
                            // (μ i|λ j) = (λ j|μ i): the mirror entry
                            h[((l * nocc + j) * nlam + mu) * nocc + i] += v;
                        }
                    }
                }
            }
        }
    }
    Ok(h)
}

/// `J[μ,ν] = Σ_{λσ ∈ OBS} (μν|λσ) D[λσ]` over the union basis.
fn coulomb_matrix(
    prep: &PreparedBasis,
    obs_shells: &[usize],
    dens: &Array2<f64>,
    precision: f64,
) -> Result<Array2<f64>, FerricError> {
    let nri = prep.nbasis();
    let nsh = prep.nshells();
    let dims = prep.shell_dims().to_vec();
    let offs = prep.shell_offsets().to_vec();
    let parts: Result<Vec<(usize, Vec<f64>)>, FerricError> = (0..nsh)
        .into_par_iter()
        .map_init(
            || Engine::new_2e(Operator::coulomb(), prep, precision),
            |eng, s1| {
                let eng = eng
                    .as_mut()
                    .map_err(|e| FerricError::General(e.to_string()))?;
                let d1 = dims[s1];
                let mut out = vec![0.0; d1 * nri];
                for s2 in 0..nsh {
                    for &s3 in obs_shells {
                        for &s4 in obs_shells {
                            let Some(blk) = eng.compute_quartet(prep, s1, s2, s3, s4) else {
                                continue;
                            };
                            let (d2, d3, d4) = (dims[s2], dims[s3], dims[s4]);
                            let (o2, o3, o4) = (offs[s2], offs[s3], offs[s4]);
                            for a in 0..d1 {
                                for b in 0..d2 {
                                    let mut acc = 0.0;
                                    for c in 0..d3 {
                                        for d in 0..d4 {
                                            acc += blk[((a * d2 + b) * d3 + c) * d4 + d]
                                                * dens[(o3 + c, o4 + d)];
                                        }
                                    }
                                    out[a * nri + o2 + b] += acc;
                                }
                            }
                        }
                    }
                }
                Ok((offs[s1], out))
            },
        )
        .collect();
    let mut j = Array2::zeros((nri, nri));
    for (o1, part) in parts? {
        for (k, v) in part.iter().enumerate() {
            j[(o1 + k / nri, k % nri)] = *v;
        }
    }
    Ok(j)
}

/// `G[P,i,Q,j] = Σ_{μλ} C_P[μ,P] H[μ,i,λ,j] C_Q[λ,Q]`, `H` flat `[nri][nocc][nlam][nocc]`.
fn to_orbitals(h: &[f64], c_p: &Array2<f64>, c_q: &Array2<f64>, nocc: usize) -> Array4<f64> {
    let nri = c_p.nrows();
    let nlam = c_q.nrows();
    let (np, nq) = (c_p.ncols(), c_q.ncols());
    let mut g = Array4::zeros((np, nocc, nq, nocc));
    for i in 0..nocc {
        for j in 0..nocc {
            let mut m = Array2::zeros((nri, nlam));
            for mu in 0..nri {
                for la in 0..nlam {
                    m[(mu, la)] = h[((mu * nocc + i) * nlam + la) * nocc + j];
                }
            }
            let t = c_p.t().dot(&m).dot(c_q);
            g.slice_mut(s![.., i, .., j]).assign(&t);
        }
    }
    g
}

/// `(coulomb, F, F^2, F/r12, (F')^2, J)` over the RIBS orbitals.
type Families = (
    Array4<f64>,
    Array4<f64>,
    Array4<f64>,
    Array4<f64>,
    Array4<f64>,
    Array2<f64>,
);

/// Inputs of the exact four-index families.
struct ExactInputs<'a> {
    prep: &'a PreparedBasis,
    obs_shells: &'a [usize],
    c_p: &'a Array2<f64>,
    c_occ: &'a Array2<f64>,
    c_q_occ: &'a Array2<f64>,
    gamma: f64,
    geminal: Geminal,
    precision: f64,
}

/// The exact four-index families and the exact Coulomb matrix.
fn exact_families(
    inp: &ExactInputs<'_>,
    timing: bool,
    t0: std::time::Instant,
) -> Result<Families, FerricError> {
    let ExactInputs {
        prep,
        obs_shells,
        c_p,
        c_occ,
        c_q_occ,
        gamma: g,
        geminal,
        precision,
    } = *inp;
    let nocc = c_occ.ncols();
    let (k_f, k_f2, k_y, k_tau) = match geminal {
        Geminal::Slater => (
            Kernel::Libint(Operator::slater_geminal(g)),
            Kernel::Libint(Operator::slater_geminal(2.0 * g)),
            Kernel::Libint(Operator::yukawa(g)),
            None,
        ),
        Geminal::Stg6g => {
            let t = stg6g_terms(g);
            (
                Kernel::Geminal(t.f),
                Kernel::Geminal(t.f_squared),
                Kernel::Geminal(t.f_over_r),
                Some(Kernel::Geminal(t.grad_squared)),
            )
        }
    };
    let k_coul = Kernel::Libint(Operator::coulomb());
    // One family at a time: its half-transformed integrals (n^2 o^2, twice
    // while the shell blocks are merged) are freed before the next begins.
    let all = |k: &Kernel| -> Result<Array4<f64>, FerricError> {
        let h = half_transform(k, prep, obs_shells, c_occ, Lambda::All, false, precision)?;
        Ok(to_orbitals(&h, c_p, c_p, nocc))
    };
    let occupied = |k: &Kernel| -> Result<Array4<f64>, FerricError> {
        let h = half_transform(k, prep, obs_shells, c_occ, Lambda::Obs, true, precision)?;
        Ok(to_orbitals(&h, c_q_occ, c_q_occ, nocc))
    };
    let coul = all(&k_coul)?;
    let stg = all(&k_f)?;
    if timing {
        eprintln!(
            "[f12] coulomb + F transforms: {:.2}s",
            t0.elapsed().as_secs_f64()
        );
    }
    let stg2 = {
        let h = half_transform(
            &k_f2,
            prep,
            obs_shells,
            c_occ,
            Lambda::Obs,
            false,
            precision,
        )?;
        to_orbitals(&h, c_p, c_q_occ, nocc)
    };
    let yuk = occupied(&k_y)?;
    let tau = match k_tau {
        Some(k) => occupied(&k)?,
        None => slater_tau(&stg2, g, nocc),
    };
    let dens = c_occ.dot(&c_occ.t());
    let jao = coulomb_matrix(prep, obs_shells, &dens, precision)?;
    Ok((coul, stg, stg2, yuk, tau, jao))
}

/// `(F')² = γ² F²` for the Slater geminal, over the occupied orbitals.
fn slater_tau(stg2: &Array4<f64>, gamma: f64, nocc: usize) -> Array4<f64> {
    stg2.slice(s![..nocc, .., .., ..]).to_owned() * (gamma * gamma)
}

/// Inputs of the density-fitted families.
struct DfInputs<'a> {
    prep: &'a PreparedBasis,
    fitp: &'a PreparedBasis,
    all_shells: &'a [usize],
    obs_shells: &'a [usize],
    c_p: &'a Array2<f64>,
    c_occ: &'a Array2<f64>,
    c_occ_obs: &'a Array2<f64>,
    gamma: f64,
    precision: f64,
}

/// `(A|op|P Q)` 2-index matrix over the fitting basis.
fn two_index(
    op: Operator,
    fitp: &PreparedBasis,
    precision: f64,
) -> Result<Array2<f64>, FerricError> {
    let n = fitp.nbasis();
    let nsh = fitp.nshells();
    let dims = fitp.shell_dims().to_vec();
    let offs = fitp.shell_offsets().to_vec();
    let mut eng = Engine::new_2center(op, fitp, precision)?;
    let mut m = Array2::<f64>::zeros((n, n));
    for p in 0..nsh {
        for q in 0..nsh {
            let blk = eng.compute_eri2(fitp, p, q);
            for a in 0..dims[p] {
                for b in 0..dims[q] {
                    m[(offs[p] + a, offs[q] + b)] = blk[a * dims[q] + b];
                }
            }
        }
    }
    Ok(m)
}

/// `E[A, mu, i] = sum_nu (A|op|mu nu) C[nu, i]` with `nu` over the OBS shells and
/// `mu` over every union shell. Flat `[naux][nri][nocc]`.
fn three_index_occ(
    op: Operator,
    inp: &DfInputs<'_>,
    c_occ: &Array2<f64>,
) -> Result<Array3<f64>, FerricError> {
    let (prep, fitp) = (inp.prep, inp.fitp);
    let (nri, naux, nocc) = (prep.nbasis(), fitp.nbasis(), c_occ.ncols());
    let dims = prep.shell_dims().to_vec();
    let offs = prep.shell_offsets().to_vec();
    let fdims = fitp.shell_dims().to_vec();
    let foffs = fitp.shell_offsets().to_vec();
    let parts: Result<Vec<(usize, Vec<f64>)>, FerricError> = (0..fitp.nshells())
        .into_par_iter()
        .map_init(
            || Engine::new_3center(op, prep, fitp, inp.precision),
            |eng, sa| {
                let eng = eng
                    .as_mut()
                    .map_err(|e| FerricError::General(e.to_string()))?;
                let da = fdims[sa];
                let mut out = vec![0.0; da * nri * nocc];
                for &s1 in inp.all_shells {
                    for &s2 in inp.obs_shells {
                        let Some(blk) = eng.compute_eri3(prep, fitp, sa, s1, s2) else {
                            continue;
                        };
                        let (d1, d2) = (dims[s1], dims[s2]);
                        for a in 0..da {
                            for m in 0..d1 {
                                for n in 0..d2 {
                                    let v = blk[(a * d1 + m) * d2 + n];
                                    let base = (a * nri + offs[s1] + m) * nocc;
                                    for i in 0..nocc {
                                        out[base + i] += v * c_occ[(offs[s2] + n, i)];
                                    }
                                }
                            }
                        }
                    }
                }
                Ok((foffs[sa], out))
            },
        )
        .collect();
    let mut e = Array3::<f64>::zeros((naux, nri, nocc));
    for (oa, part) in parts? {
        for (k, v) in part.iter().enumerate() {
            let a = oa + k / (nri * nocc);
            let r = k % (nri * nocc);
            e[(a, r / nocc, r % nocc)] = *v;
        }
    }
    Ok(e)
}

/// Fitting shells whose `n x n` contributions [`coulomb_from_vector`] holds at
/// once. Fixed, so neither the memory nor the result depends on the thread count.
pub(crate) const COULOMB_BATCH_SHELLS: usize = 32;

/// `J[mu, lambda] = sum_A x_A (A|mu lambda)` over every union pair, the fitting
/// shells summed in order.
fn coulomb_from_vector(inp: &DfInputs<'_>, x: &[f64]) -> Result<Array2<f64>, FerricError> {
    let (prep, fitp) = (inp.prep, inp.fitp);
    let nri = prep.nbasis();
    let nsh = prep.nshells();
    let dims = prep.shell_dims().to_vec();
    let offs = prep.shell_offsets().to_vec();
    let fdims = fitp.shell_dims().to_vec();
    let foffs = fitp.shell_offsets().to_vec();
    let nfit = fitp.nshells();
    let mut j = Array2::<f64>::zeros((nri, nri));
    for start in (0..nfit).step_by(COULOMB_BATCH_SHELLS) {
        let shells = start..(start + COULOMB_BATCH_SHELLS).min(nfit);
        let parts: Result<Vec<Array2<f64>>, FerricError> = shells
            .into_par_iter()
            .map_init(
                || Engine::new_3center(Operator::coulomb(), prep, fitp, inp.precision),
                |eng, sa| {
                    let eng = eng
                        .as_mut()
                        .map_err(|e| FerricError::General(e.to_string()))?;
                    let mut j = Array2::<f64>::zeros((nri, nri));
                    for s1 in 0..nsh {
                        for s2 in 0..=s1 {
                            let Some(blk) = eng.compute_eri3(prep, fitp, sa, s1, s2) else {
                                continue;
                            };
                            let (d1, d2) = (dims[s1], dims[s2]);
                            for m in 0..d1 {
                                for n in 0..d2 {
                                    let mut acc = 0.0;
                                    for a in 0..fdims[sa] {
                                        acc += x[foffs[sa] + a] * blk[(a * d1 + m) * d2 + n];
                                    }
                                    j[(offs[s1] + m, offs[s2] + n)] += acc;
                                    if s1 != s2 {
                                        j[(offs[s2] + n, offs[s1] + m)] += acc;
                                    }
                                }
                            }
                        }
                    }
                    Ok(j)
                },
            )
            .collect();
        for p in parts? {
            j += &p;
        }
    }
    Ok(j)
}

/// Pseudo-inverse of a symmetric matrix, eigenvalues below `1e-10 * max` dropped.
fn sym_pinv(a: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
    let (w, v) = a
        .eigh(UPLO::Upper)
        .map_err(|e| FerricError::General(format!("fitting metric eigh failed: {e}")))?;
    let wmax = w.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
    let mut scaled = v.clone();
    for (k, &wk) in w.iter().enumerate() {
        let f = if wk > 1e-10 * wmax { 1.0 / wk } else { 0.0 };
        for r in 0..v.nrows() {
            scaled[(r, k)] *= f;
        }
    }
    Ok(scaled.dot(&v.t()))
}

/// `E[A, P, i] = sum_mu C_P[mu, P] E[A, mu, i]`, flat `(naux, np*nocc)`.
fn to_orbital_rows(e: &Array3<f64>, c_p: &Array2<f64>) -> Array2<f64> {
    let (naux, _, nocc) = e.dim();
    let np = c_p.ncols();
    let mut out = Array2::<f64>::zeros((naux, np * nocc));
    for a in 0..naux {
        let m = c_p.t().dot(&e.slice(s![a, .., ..]));
        out.row_mut(a)
            .assign(&m.into_shape_with_order(np * nocc).expect("contiguous"));
    }
    out
}

/// Robust-fit matrix `G = D^T E + E^T D - D^T W D` with the pair index `(P,i)` on
/// the rows and `(Q,j)` on the columns (`dq`, `eq` already restricted in `Q`).
fn robust(
    d: &Array2<f64>,
    e: &Array2<f64>,
    dq: &Array2<f64>,
    eq: &Array2<f64>,
    w: &Array2<f64>,
) -> Array2<f64> {
    d.t().dot(eq) + e.t().dot(dq) - d.t().dot(&w.dot(dq))
}

/// Restrict the orbital index of a `(naux, np*nocc)` matrix to its first `nq` values.
fn first_orbitals(m: &Array2<f64>, np: usize, nocc: usize, nq: usize) -> Array2<f64> {
    let naux = m.nrows();
    let mut out = Array2::<f64>::zeros((naux, nq * nocc));
    for a in 0..naux {
        for q in 0..nq {
            for i in 0..nocc {
                out[(a, q * nocc + i)] = m[(a, q * nocc + i)];
            }
        }
    }
    let _ = np;
    out
}

/// The metric `(A|op|B)` and the orbital rows `(A|op|P i)` of one operator.
fn fit_rows(op: Operator, inp: &DfInputs<'_>) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
    let w = two_index(op, inp.fitp, inp.precision)?;
    let e = three_index_occ(op, inp, inp.c_occ)?;
    Ok((w, to_orbital_rows(&e, inp.c_p)))
}

/// The density-fitted families (robust fit with the Coulomb-metric densities).
/// Each operator's metric and 3-index rows are freed before the next begins.
fn df_families(inp: &DfInputs<'_>) -> Result<Families, FerricError> {
    let g = inp.gamma;
    let (np, nocc) = (inp.c_p.ncols(), inp.c_occ.ncols());
    let shape = |m: Array2<f64>, np1: usize, np2: usize| {
        m.into_shape_with_order((np1, nocc, np2, nocc))
            .expect("contiguous")
    };
    let v2 = two_index(Operator::coulomb(), inp.fitp, inp.precision)?;
    let vinv = sym_pinv(&v2)?;
    let e_c = three_index_occ(Operator::coulomb(), inp, inp.c_occ)?;
    let (naux, nri, _) = e_c.dim();
    // fit coefficients d[A, mu, i] = sum_B Vinv[A,B] (B|mu nu) C[nu,i]
    let d = {
        let flat = e_c
            .view()
            .into_shape_with_order((naux, nri * nocc))
            .expect("contiguous");
        let d3 = vinv
            .dot(&flat)
            .into_shape_with_order((naux, nri, nocc))
            .expect("contiguous");
        to_orbital_rows(&d3, inp.c_p)
    };
    // Coulomb-matrix fit x = Vinv (A|D), contracted with (A|mu lambda) at the end
    let mut x0 = vec![0.0; naux];
    for (a, xa) in x0.iter_mut().enumerate() {
        for mu in 0..nri {
            for i in 0..nocc {
                *xa += inp.c_occ[(mu, i)] * e_c[(a, mu, i)];
            }
        }
    }
    let x = vinv.dot(&ndarray::Array1::from(x0));
    drop(vinv);
    // Coulomb family: G = D^T V D (robust fit reduces to the plain fit)
    let coul = {
        let e_cp = to_orbital_rows(&e_c, inp.c_p);
        drop(e_c);
        shape(robust(&d, &e_cp, &d, &e_cp, &v2), np, np)
    };
    drop(v2);
    // Slater F family, both pair indices over the RIBS
    let stg = {
        let (w, e) = fit_rows(Operator::slater_geminal(g), inp)?;
        shape(robust(&d, &e, &d, &e, &w), np, np)
    };
    let d_occ = first_orbitals(&d, np, nocc, nocc);
    // F^2: second pair occupied only
    let stg2 = {
        let (w, e) = fit_rows(Operator::slater_geminal(2.0 * g), inp)?;
        let e_occ = first_orbitals(&e, np, nocc, nocc);
        shape(robust(&d, &e, &d_occ, &e_occ, &w), np, nocc)
    };
    drop(d);
    // F/r12: both pairs occupied only
    let yuk = {
        let (w, e) = fit_rows(Operator::yukawa(g), inp)?;
        let e_occ = first_orbitals(&e, np, nocc, nocc);
        shape(robust(&d_occ, &e_occ, &d_occ, &e_occ, &w), nocc, nocc)
    };
    let jao = coulomb_from_vector(inp, x.as_slice().expect("contiguous"))?;
    let _ = inp.c_occ_obs;
    let tau = slater_tau(&stg2, g, nocc);
    Ok((coul, stg, stg2, yuk, tau, jao))
}

/// Build the integral families for an RHF reference.
///
/// `mo_coeff` is `nobs × nmo` in the OBS AO order of `PreparedBasis::new(mol, obs)`
/// and must span the whole OBS (`nmo == nobs`).
pub fn build_tensors(
    mol: &Molecule,
    obs: &BasisSet,
    cabs_aux: &BasisSet,
    mo_coeff: &Array2<f64>,
    nocc: usize,
    cfg: &F12Config,
) -> Result<F12Tensors, FerricError> {
    check_request(mo_coeff, cfg)?;
    let cabs = build_cabs(mol, obs, cabs_aux)?;
    build_tensors_on(mol, (obs, cabs_aux), cabs, mo_coeff, nocc, cfg)
}

/// The refusals of [`build_tensors`] that need no integral.
fn check_request(mo_coeff: &Array2<f64>, cfg: &F12Config) -> Result<(), FerricError> {
    if !(cfg.gamma.is_finite() && cfg.gamma > 0.0) {
        return Err(FerricError::General(format!(
            "F12 geminal exponent must be finite and > 0 (got {})",
            cfg.gamma
        )));
    }
    let nobs = mo_coeff.nrows();
    let nmo = mo_coeff.ncols();
    if nmo != nobs {
        return Err(FerricError::General(format!(
            "MP2-F12 needs the orbitals to span the whole orbital basis ({nmo} orbitals for \
             {nobs} functions: linear dependencies were removed); the CABS is the complement of \
             the full OBS span"
        )));
    }
    if cfg.geminal == Geminal::Stg6g && cfg.fit_aux.is_some() {
        return Err(FerricError::General(
            "the Gaussian-fitted geminal (stg-6g) has exact four-index integrals only: \
             leave the density-fitting set out"
                .into(),
        ));
    }
    Ok(())
}

/// [`build_tensors`] on the CABS of `(obs, cabs_aux)`, which it consumes.
fn build_tensors_on(
    mol: &Molecule,
    (obs, cabs_aux): (&BasisSet, &BasisSet),
    cabs: Cabs,
    mo_coeff: &Array2<f64>,
    nocc: usize,
    cfg: &F12Config,
) -> Result<F12Tensors, FerricError> {
    let (nobs, nmo) = mo_coeff.dim();
    // The union basis of `build_cabs`; mask: true = OBS-origin function.
    let (prep, mask) = PreparedBasis::union(mol, obs, cabs_aux)?;
    let nri = prep.nbasis();
    let obs_idx: Vec<usize> = (0..nri).filter(|&i| mask[i]).collect();
    if obs_idx.len() != nobs {
        return Err(FerricError::General(
            "internal: union basis does not contain the orbital basis".into(),
        ));
    }
    let ncabs = cabs.ncabs;
    let np = nmo + ncabs;
    let mut c_p = Array2::<f64>::zeros((nri, np));
    for (a, &gi) in obs_idx.iter().enumerate() {
        for p in 0..nmo {
            c_p[(gi, p)] = mo_coeff[(a, p)];
        }
    }
    for c in 0..ncabs {
        for mu in 0..nri {
            c_p[(mu, nmo + c)] = cabs.coeffs[(mu, c)];
        }
    }
    drop(cabs);
    let c_occ = c_p.slice(s![.., ..nocc]).to_owned();
    let obs_shells = shells_where(&prep, &mask, true);
    let g = cfg.gamma;
    let t0 = std::time::Instant::now();
    let timing = std::env::var("F12_TIMING").is_ok();
    // Occupied orbitals of the second pair live on the OBS functions only.
    let c_occ_obs = c_occ.select(ndarray::Axis(0), &obs_idx);
    let all_shells: Vec<usize> = (0..prep.nshells()).collect();
    let (coul, stg, stg2, yuk, tau, jao) = if let Some(fit) = cfg.fit_aux.as_ref() {
        let fitp = PreparedBasis::new(mol, fit)?;
        let inp = DfInputs {
            prep: &prep,
            fitp: &fitp,
            all_shells: &all_shells,
            obs_shells: &obs_shells,
            c_p: &c_p,
            c_occ: &c_occ,
            c_occ_obs: &c_occ_obs,
            gamma: g,
            precision: cfg.precision,
        };
        df_families(&inp)?
    } else {
        let inp = ExactInputs {
            prep: &prep,
            obs_shells: &obs_shells,
            c_p: &c_p,
            c_occ: &c_occ,
            c_q_occ: &c_occ_obs,
            gamma: g,
            geminal: cfg.geminal,
            precision: cfg.precision,
        };
        exact_families(&inp, timing, t0)?
    };
    if timing {
        eprintln!(
            "[f12] integral families done: {:.2}s",
            t0.elapsed().as_secs_f64()
        );
    }
    // Fock matrix over the RIBS orbitals: h + 2J - K from the occupied density.
    let kin_ao = oneelectron::kinetic(&prep);
    let hcore = &kin_ao + &oneelectron::nuclear(&prep);
    let j_mo = c_p.t().dot(&jao).dot(&c_p);
    let h_mo = c_p.t().dot(&hcore).dot(&c_p);
    let mut kmat = Array2::<f64>::zeros((np, np));
    for k in 0..nocc {
        // K_PQ = sum_k (P k|k Q) = sum_k G[P,k,Q,k]  ((P k|Q k) = (P k|k Q))
        kmat += &coul.slice(s![.., k, .., k]);
    }
    let kin = c_p.t().dot(&kin_ao).dot(&c_p);
    let fock = &h_mo + &(2.0 * &j_mo) - &kmat;
    Ok(F12Tensors {
        coul,
        stg,
        stg2,
        yuk,
        tau,
        fock,
        kmat,
        kin,
        nocc,
        nmo,
        ncabs,
        nri,
    })
}

/// The V, X and B intermediates in the pair layout `[m*nocc + n, i*nocc + j]`
/// (`⟨mn|..|ij⟩`, every occupied orbital), the 3C approximation.
#[derive(Debug, Clone)]
pub struct F12Intermediates {
    /// `V = ⟨mn| F Q12 r12⁻¹ |ij⟩`.
    pub v: Array2<f64>,
    /// `X = ⟨mn| F Q12 F |ij⟩`.
    pub x: Array2<f64>,
    /// `B = ⟨mn| F Q12 (f1+f2) Q12 F |ij⟩`.
    pub b: Array2<f64>,
}

/// `true` where the pair `(P,Q)` of RIBS orbitals lies in the space `Q12` removes:
/// OBS×OBS, occupied×CABS and CABS×occupied.
fn removed_pair(p: usize, q: usize, nocc: usize, nmo: usize) -> bool {
    (p < nmo && q < nmo) || (p < nocc && q >= nmo) || (p >= nmo && q < nocc)
}

/// Apply `f ⊗ 1 + 1 ⊗ f` to the RIBS pair index of every row of `m`
/// (rows: pair index of `m`, columns: `P*np + Q`).
fn apply_fock_pair(m: &Array2<f64>, fock: &Array2<f64>, np: usize) -> Array2<f64> {
    let rows = m.nrows();
    let mut out = Array2::<f64>::zeros((rows, np * np));
    for r in 0..rows {
        let a = m
            .row(r)
            .to_owned()
            .into_shape_with_order((np, np))
            .expect("row length is np*np");
        // (f ⊗ 1) a = f a ;  (1 ⊗ f) a = a f  (f symmetric)
        let z = fock.dot(&a) + a.dot(fock);
        out.row_mut(r)
            .assign(&z.into_shape_with_order(np * np).expect("contiguous"));
    }
    out
}

/// Form V, X and B (approximation 3C, Fock-matrix form; see the book section).
pub fn intermediates(t: &F12Tensors, eps: &[f64], gamma: f64) -> F12Intermediates {
    intermediates_impl(t, eps, gamma, Omit::Nothing)
}

/// A term of the 3C intermediates left out, so the mutation tests can show the
/// anchors catch each one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Omit {
    /// Nothing: the production intermediates.
    Nothing,
    /// The exchange terms `1/2 {K, F^2} - F K F` of `B`.
    ExchangeTerms,
    /// The commutator term `(F')^2 = gamma^2 F^2` of `B`.
    Commutator,
    /// The occupied x CABS projector terms of `V` and `X`.
    OccCabsProjector,
    /// The CABS components `f_ci` of `f|i>` in the unprojected term of `B`.
    CabsFock,
}

// `_gamma` is kept for the public signature: the geminal already sits in the tensors.
fn intermediates_impl(t: &F12Tensors, eps: &[f64], _gamma: f64, omit: Omit) -> F12Intermediates {
    let (no, nmo, np) = (t.nocc, t.nmo, t.np());
    let npair = no * no;
    // Rfull[(m,n),(P,Q)] = <mn|F|PQ> = (m P|F|n Q) = stg[P,m,Q,n]
    let mut rfull = Array2::<f64>::zeros((npair, np * np));
    let mut rw = Array2::<f64>::zeros((npair, np * np));
    // Vm[(i,j),(P,Q)] = <PQ|1/r|ij> = (P i|Q j) = coul[P,i,Q,j]
    let mut vm = Array2::<f64>::zeros((npair, np * np));
    for m in 0..no {
        for n in 0..no {
            for p in 0..np {
                for q in 0..np {
                    let val = t.stg[(p, m, q, n)];
                    rfull[(m * no + n, p * np + q)] = val;
                    let occ_cabs = (p < no && q >= nmo) || (p >= nmo && q < no);
                    if removed_pair(p, q, no, nmo) && !(omit == Omit::OccCabsProjector && occ_cabs)
                    {
                        rw[(m * no + n, p * np + q)] = val;
                        vm[(m * no + n, p * np + q)] = t.coul[(p, m, q, n)];
                    }
                }
            }
        }
    }
    // Direct (exact) integrals over the occupied orbitals.
    let mut y = Array2::<f64>::zeros((npair, npair));
    let mut x0 = Array2::<f64>::zeros((npair, npair));
    for m in 0..no {
        for n in 0..no {
            for i in 0..no {
                for j in 0..no {
                    y[(m * no + n, i * no + j)] = t.yuk[(m, i, n, j)];
                    x0[(m * no + n, i * no + j)] = t.stg2[(m, i, n, j)];
                }
            }
        }
    }
    let v = &y - &rw.dot(&vm.t());
    let x = &x0 - &rw.dot(&rw.t());
    drop(vm);

    // B = U - (ii) - (ii)^T + (iv)
    // U: exact part, with the kinetic energy eliminated through the Fock equation.
    let mut u = Array2::<f64>::zeros((npair, npair));
    for m in 0..no {
        for n in 0..no {
            for i in 0..no {
                for j in 0..no {
                    let (r, c) = (m * no + n, i * no + j);
                    let e4 = eps[m] + eps[n] + eps[i] + eps[j];
                    let tau = if omit == Omit::Commutator {
                        0.0
                    } else {
                        t.tau[(m, i, n, j)]
                    };
                    u[(r, c)] = 0.5 * e4 * x0[(r, c)] + tau;
                    // 1/2 {K, F^2}: K on each of the four orbital slots
                    let mut kf = 0.0;
                    for p in 0..np {
                        kf += t.kmat[(m, p)] * t.stg2[(p, i, n, j)];
                        kf += t.kmat[(n, p)] * t.stg2[(p, j, m, i)];
                        kf += t.kmat[(i, p)] * t.stg2[(p, m, n, j)];
                        kf += t.kmat[(j, p)] * t.stg2[(p, n, m, i)];
                    }
                    if omit != Omit::ExchangeTerms {
                        u[(r, c)] += 0.5 * kf;
                    }
                    // Brillouin violation of the finite orbital basis: f|i> has the
                    // CABS components f_ci that the Fock equation f|i> = e_i|i> drops.
                    let mut fc = 0.0;
                    for cc in t.nmo..np {
                        fc += t.fock[(cc, i)] * t.stg2[(cc, m, n, j)];
                        fc += t.fock[(cc, j)] * t.stg2[(cc, n, m, i)];
                        fc += t.fock[(cc, m)] * t.stg2[(cc, i, n, j)];
                        fc += t.fock[(cc, n)] * t.stg2[(cc, j, m, i)];
                    }
                    if omit != Omit::CabsFock {
                        u[(r, c)] += 0.5 * fc;
                    }
                }
            }
        }
    }
    // - F K F, both electrons: sum_{PRQ} R[mn,PQ] K[P,R] R[ij,RQ] + sum R[mn,PQ] K[Q,S] R[ij,PS]
    if omit != Omit::ExchangeTerms {
        let kr = apply_pair_one_body(&rfull, &t.kmat, np);
        u = u - rfull.dot(&kr.t());
    }
    // projector terms
    let ii = {
        let fr = apply_fock_pair(&rfull, &t.fock, np);
        rw.dot(&fr.t())
    };
    drop(rfull);
    let frw = apply_fock_pair(&rw, &t.fock, np);
    let iv = rw.dot(&frw.t());
    let b = &u - &ii - &ii.t() + &iv;
    F12Intermediates { v, x, b }
}

/// Apply `k ⊗ 1 + 1 ⊗ k` to each row's pair index (same as [`apply_fock_pair`]).
fn apply_pair_one_body(m: &Array2<f64>, k: &Array2<f64>, np: usize) -> Array2<f64> {
    apply_fock_pair(m, k, np)
}

/// The fixed-amplitude (SP ansatz) closed-shell energy from V, X, B.
///
/// Amplitudes `T^{kl}_{ij} = -(3/8 δ_ik δ_jl + 1/8 δ_il δ_jk)/γ` over the
/// `active` occupied orbitals (the cusp conditions: singlet 1/2, triplet 1/4).
pub fn energy_from_intermediates(
    im: &F12Intermediates,
    eps: &[f64],
    gamma: f64,
    nocc: usize,
    frozen: usize,
) -> f64 {
    pair_energies(im, eps, gamma, nocc, frozen).sum()
}

/// The contribution of every ordered active pair `(m, n)` to
/// [`energy_from_intermediates`] (rows `m`, columns `n`; zero for frozen
/// orbitals). The energy of the unordered pair `m < n` is `E[m,n] + E[n,m]`.
pub fn pair_energies(
    im: &F12Intermediates,
    eps: &[f64],
    gamma: f64,
    nocc: usize,
    frozen: usize,
) -> Array2<f64> {
    let no = nocc;
    let f = -1.0 / gamma;
    let idx = |a: usize, b: usize| a * no + b;
    // t[(m,n),(k,l)]
    let t_el = |m: usize, n: usize, k: usize, l: usize| -> f64 {
        f * (0.375 * f64::from(m == k && n == l) + 0.125 * f64::from(m == l && n == k))
    };
    let mut e = Array2::<f64>::zeros((no, no));
    for m in frozen..no {
        for n in frozen..no {
            for i in frozen..no {
                for j in frozen..no {
                    let cs = 2.0 * t_el(m, n, i, j) - t_el(n, m, i, j);
                    if cs == 0.0 {
                        continue;
                    }
                    let mut tb = 0.0;
                    let mut tx = 0.0;
                    for k in frozen..no {
                        for l in frozen..no {
                            let tk = t_el(m, n, k, l);
                            if tk != 0.0 {
                                tb += tk * im.b[(idx(k, l), idx(i, j))];
                                tx += tk * im.x[(idx(k, l), idx(i, j))];
                            }
                        }
                    }
                    e[(m, n)] +=
                        cs * (2.0 * im.v[(idx(m, n), idx(i, j))] + tb - (eps[m] + eps[n]) * tx);
                }
            }
        }
    }
    e
}

/// The coupling of the F12 pair functions to the conventional doubles, first
/// order in the MP2 amplitudes: `2 sum_ij sum_ab (2T - T^T)^ab_ij sum_kl t^kl_ij C^ab_kl`
/// with `C^ab_kl = <ab| (f1+f2) Q F12 |kl> = sum_c f_ca (kc|F|lb) + f_cb (ka|F|lc)`
/// (the `e_a` parts vanish because `Q` removes virtual pairs) and `T^ab_ij = -(ia|jb)/D`.
pub fn conventional_coupling(
    t: &F12Tensors,
    eps: &[f64],
    gamma: f64,
    nocc: usize,
    frozen: usize,
) -> f64 {
    coupling_pairs(t, eps, gamma, nocc, frozen).sum()
}

/// [`coupling_parts`] summed: the first- plus the second-order coupling per ordered pair.
pub fn coupling_pairs(
    t: &F12Tensors,
    eps: &[f64],
    gamma: f64,
    nocc: usize,
    frozen: usize,
) -> Array2<f64> {
    let (first, second) = coupling_parts(t, eps, gamma, nocc, frozen);
    first + second
}

/// The contribution of every ordered active pair `(i, j)` to
/// [`conventional_coupling`] (zero for frozen orbitals), laid out like
/// [`pair_energies`] (the unordered pair `i < j` is `E[i,j] + E[j,i]`), split into the
/// first-order term and the second-order `-C D^-1 C` term.
pub fn coupling_parts(
    t: &F12Tensors,
    eps: &[f64],
    gamma: f64,
    nocc: usize,
    frozen: usize,
) -> (Array2<f64>, Array2<f64>) {
    let (no, nmo) = (nocc, t.nmo);
    let f = -1.0 / gamma;
    // C[a,b] for the pair (k,l): sum_c f_ca (c k|F|b l) + f_cb (a k|F|c l)
    let c_of = |k: usize, l: usize, a: usize, b: usize| -> f64 {
        let mut x = 0.0;
        for c in nmo..t.np() {
            x += t.fock[(c, a)] * t.stg[(c, k, b, l)];
            x += t.fock[(c, b)] * t.stg[(a, k, c, l)];
        }
        x
    };
    let mut e = Array2::<f64>::zeros((no, no));
    let mut e2 = Array2::<f64>::zeros((no, no));
    for i in frozen..no {
        for j in frozen..no {
            for a in no..nmo {
                for b in no..nmo {
                    let d = eps[a] + eps[b] - eps[i] - eps[j];
                    let amp = |x: usize, y: usize| -t.coul[(x, i, y, j)] / d;
                    let singlet = 2.0 * amp(a, b) - amp(b, a);
                    let ct = f * (0.375 * c_of(i, j, a, b) + 0.125 * c_of(j, i, a, b));
                    e[(i, j)] += 2.0 * singlet * ct;
                }
            }
        }
    }
    // Second order in C: eliminating the relaxation of the conventional doubles amplitudes
    // lowers B by `sum_ab C^ab_kl C^ab_ij / D^ab_mn` (the pair `(m, n)` owns the
    // denominator), contracted with the fixed amplitudes like B itself.
    let nv = nmo - no;
    let mut cmat = std::collections::HashMap::new();
    for k in frozen..no {
        for l in frozen..no {
            let mut c = Array2::<f64>::zeros((nv, nv));
            for a in 0..nv {
                for b in 0..nv {
                    c[(a, b)] = c_of(k, l, no + a, no + b);
                }
            }
            cmat.insert((k, l), c);
        }
    }
    let t_el = |m: usize, n: usize, k: usize, l: usize| -> f64 {
        f * (0.375 * f64::from(m == k && n == l) + 0.125 * f64::from(m == l && n == k))
    };
    for m in frozen..no {
        for n in frozen..no {
            let mut dinv = Array2::<f64>::zeros((nv, nv));
            for a in 0..nv {
                for b in 0..nv {
                    dinv[(a, b)] = 1.0 / (eps[no + a] + eps[no + b] - eps[m] - eps[n]);
                }
            }
            for i in frozen..no {
                for j in frozen..no {
                    let cs = 2.0 * t_el(m, n, i, j) - t_el(n, m, i, j);
                    if cs == 0.0 {
                        continue;
                    }
                    for k in frozen..no {
                        for l in frozen..no {
                            let tk = t_el(m, n, k, l);
                            if tk == 0.0 {
                                continue;
                            }
                            let (ckl, cij) = (&cmat[&(k, l)], &cmat[&(i, j)]);
                            let q: f64 = (ckl * cij * &dinv).sum();
                            e2[(m, n)] -= cs * tk * q;
                        }
                    }
                }
            }
        }
    }
    (e, e2)
}

/// The CABS singles correction: for each occupied orbital `i`, the first-order
/// response `t = -(F_vv - e_i)^-1 f_vi` in the virtual space `v` = OBS virtuals
/// plus CABS, and `E = 2 sum_i f_iv t_v`. The Brillouin condition makes `f_ai`
/// vanish in the orbital basis; `f_ci` does not, because `f|i>` leaves the span
/// of the orbital basis.
pub fn cabs_singles(t: &F12Tensors, eps: &[f64]) -> Result<f64, FerricError> {
    let (no, np) = (t.nocc, t.np());
    let nv = np - no;
    let fvv = t.fock.slice(s![no.., no..]).to_owned();
    let mut e = 0.0;
    for i in 0..no {
        let rhs = t.fock.slice(s![no.., i]).to_owned();
        let mut m = fvv.clone();
        for k in 0..nv {
            m[(k, k)] -= eps[i];
        }
        let x = m.solve(&rhs).map_err(|err| {
            FerricError::General(format!(
                "CABS singles: the virtual-space Fock matrix shifted by the orbital energy of \
                 occupied orbital {i} is singular ({err}); the singles correction cannot be \
                 formed"
            ))
        })?;
        e -= 2.0 * rhs.dot(&x);
    }
    Ok(e)
}

/// MP2-F12 correction for an RHF reference (see [`build_tensors`] for the
/// requirements on `mo_coeff`). `mo_energy` holds the orbital energies.
pub fn mp2_f12_correction(
    mol: &Molecule,
    obs: &BasisSet,
    cabs_aux: &BasisSet,
    mo_coeff: &Array2<f64>,
    mo_energy: &[f64],
    nocc: usize,
    cfg: &F12Config,
) -> Result<F12Result, FerricError> {
    if cfg.frozen_core >= nocc {
        return Err(FerricError::General(format!(
            "frozen_core = {} leaves no correlated occupied orbital (nocc = {nocc})",
            cfg.frozen_core
        )));
    }
    check_request(mo_coeff, cfg)?;
    let cabs = build_cabs(mol, obs, cabs_aux)?;
    // Held to the end: the peak of the whole correction, checked before the integrals.
    let _charge = f12_shapes(mol, &cabs, nocc, cfg)?
        .plan(cfg.memory_budget_bytes)
        .commit()?;
    let t = build_tensors_on(mol, (obs, cabs_aux), cabs, mo_coeff, nocc, cfg)?;
    let t1 = std::time::Instant::now();
    let im = intermediates(&t, mo_energy, cfg.gamma);
    if std::env::var("F12_TIMING").is_ok() {
        eprintln!("[f12] intermediates: {:.2}s", t1.elapsed().as_secs_f64());
    }
    let (c1, c2) = coupling_parts(&t, mo_energy, cfg.gamma, nocc, cfg.frozen_core);
    let (e_coupling, e_coupling_second) = (c1.sum() + c2.sum(), c2.sum());
    let e = energy_from_intermediates(&im, mo_energy, cfg.gamma, nocc, cfg.frozen_core);
    let e_singles = cabs_singles(&t, mo_energy)?;
    let nri = t.nri;
    Ok(F12Result {
        e_f12: e,
        e_coupling,
        e_coupling_second,
        e_singles,
        gamma: cfg.gamma,
        ncabs: t.ncabs,
        nri,
        n_active: nocc - cfg.frozen_core,
    })
}

/// The certificate grade ceiling of an MP2-F12 run and the reason for it.
///
/// Rule: Proven (narrow) needs the exact configuration asserted against an independent code to
/// a tight tolerance in a committed test. That is the STG-6G geminal with exact four-index
/// integrals (water against Psi4 `mp2f12-1`, 1e-8 Ha). The exact Slater geminal and the
/// density-fitted integrals are the same code with other integrals and stay at Smoke.
pub fn certificate_grade(
    geminal: Geminal,
    density_fitted: bool,
) -> (ferric_core::certificate::Grade, &'static str) {
    use ferric_core::certificate::Grade;
    match (geminal, density_fitted) {
        (Geminal::Stg6g, false) => (
            Grade::ProvenNarrow,
            "MP2-F12 with the STG-6G geminal and exact integrals: water (cc-pVDZ-F12, one frozen \
             core, gamma 1) matches Psi4 mp2f12-1 in every pair to 1e-9 Ha and in the doubles \
             and singles to 1e-8 Ha; one molecule and basis, so narrow",
        ),
        (Geminal::Slater, false) => (
            Grade::Smoke,
            "MP2-F12 with the exact Slater geminal: it differs from Psi4's STG-6G by 4e-5 Ha, the \
             size of the fit, but no independent code is tied to that value to a tight tolerance",
        ),
        (_, true) => (
            Grade::Smoke,
            "MP2-F12 with density-fitted geminal integrals: the robust fit is measured against \
             ferric's exact path, not against an independent code",
        ),
    }
}

/// The published Slater exponent `γ` (Bohr⁻¹) of an F12 orbital basis:
/// 0.9, 1.0 and 1.1 for cc-pVDZ-F12, cc-pVTZ-F12 and cc-pVQZ-F12 (Peterson,
/// Adler and Werner, J. Chem. Phys. 128, 084102 (2008), Table I). `None` for
/// any other basis: the exponent then has to be written.
pub fn default_gamma(basis_name: &str) -> Option<f64> {
    match basis_name.to_ascii_lowercase().as_str() {
        "cc-pvdz-f12" => Some(0.9),
        "cc-pvtz-f12" => Some(1.0),
        "cc-pvqz-f12" => Some(1.1),
        _ => None,
    }
}

/// The RI-limit reference for [`intermediates`]: every integral over the RIBS
/// pair space, `Q12` applied as an explicit diagonal projector (the pairs
/// OBS x OBS, occupied x CABS and CABS x occupied removed). No exact
/// (non-RI) integral enters, so it converges to the 3C intermediates only as
/// the RIBS approaches completeness. Memory `nocc^2 * np^2`; a validation
/// tool, not a production path.
pub fn dense_intermediates(t: &F12Tensors) -> F12Intermediates {
    let (no, nmo, np) = (t.nocc, t.nmo, t.np());
    let npair = no * no;
    let mut rk = Array2::<f64>::zeros((npair, np * np));
    let mut vk = Array2::<f64>::zeros((npair, np * np));
    for m in 0..no {
        for n in 0..no {
            for p in 0..np {
                for q in 0..np {
                    if !removed_pair(p, q, no, nmo) {
                        rk[(m * no + n, p * np + q)] = t.stg[(p, m, q, n)];
                        vk[(m * no + n, p * np + q)] = t.coul[(p, m, q, n)];
                    }
                }
            }
        }
    }
    let v = rk.dot(&vk.t());
    let x = rk.dot(&rk.t());
    let mut z = apply_fock_pair(&rk, &t.fock, np);
    for r in 0..npair {
        for p in 0..np {
            for q in 0..np {
                if removed_pair(p, q, no, nmo) {
                    z[(r, p * np + q)] = 0.0;
                }
            }
        }
    }
    let b = rk.dot(&z.t());
    F12Intermediates { v, x, b }
}

#[cfg(test)]
mod tests {
    //! Anchors of the MP2-F12 correction.
    //!
    //! The reference system is the helium atom: it has one occupied orbital, so
    //! every pair index is 0 and the intermediates are 1x1, and it is cheap
    //! enough to run in every `cargo test`. The F12 integral kernels are
    //! libint2's exact `stg` / `stg_x_coulomb`, checked against independent
    //! quadrature in `ferric-integrals` (`engine.rs` tests) and in
    //! `scripts/mp2_f12_sympy.py`.
    //!
    //! Reference energies marked "numpy port" come from an independent numpy
    //! implementation of the same working equations (`scripts/mp2_f12_sympy.py`
    //! carries the algebra it was written from), fed with the same integral
    //! tensors; they pin the Rust contraction layout to 1e-10. PySCF's
    //! `mp2f12_slow` (marked "under testing" upstream) could not be used: the
    //! PySCF wheel's libcint lacks the `int2e_stg` / `int2e_yp` kernels it calls.
    use super::*;
    use ferric_core::basis;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;

    struct He {
        mol: Molecule,
        obs: BasisSet,
        rhf: ferric_scf::ScfResult,
    }

    fn he() -> He {
        let mol = Molecule::load_xyz("../../testdata/molecules/he_atom.xyz").unwrap();
        let obs = basis::bundled("cc-pvdz").unwrap();
        let prep = PreparedBasis::new(&mol, &obs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &prep,
            op,
            &bounds,
            &RhfConfig::default()
                .with_energy_conv(1e-12)
                .with_density_conv(1e-10),
        )
        .unwrap();
        He { mol, obs, rhf }
    }

    fn tensors(h: &He, aux: &str, gamma: f64) -> F12Tensors {
        let aux = basis::bundled(aux).unwrap();
        let cfg = F12Config {
            gamma,
            ..Default::default()
        };
        build_tensors(&h.mol, &h.obs, &aux, h.rhf.mos_r(), 1, &cfg).unwrap()
    }

    fn energy(t: &F12Tensors, eps: &[f64], gamma: f64, omit: Omit) -> f64 {
        let im = intermediates_impl(t, eps, gamma, omit);
        energy_from_intermediates(&im, eps, gamma, t.nocc, 0)
    }

    /// (aux set, numpy-port E_F12) for gamma = 0.9 on He/cc-pVDZ.
    const NUMPY_PORT: [(&str, f64); 3] = [
        ("cc-pvdz-ri", -0.011_746_755_136_7),
        ("cc-pvtz-rifit", -0.011_463_188_997_6),
        ("cc-pvqz-rifit", -0.011_382_845_954_0),
    ];

    #[test]
    fn he_energy_matches_numpy_port() {
        let h = he();
        for (aux, want) in NUMPY_PORT {
            let t = tensors(&h, aux, 0.9);
            let e = energy(&t, h.rhf.eps_r(), 0.9, Omit::Nothing);
            assert!(
                (e - want).abs() < 1e-10,
                "{aux}: E_F12 = {e:.12} vs numpy port {want:.12}"
            );
        }
    }

    #[test]
    fn mutations_fail_the_numpy_anchor() {
        // Each broken variant must leave the pinned energy by far more than the
        // 1e-10 the genuine one meets.
        let h = he();
        let (aux, want) = NUMPY_PORT[2];
        let t = tensors(&h, aux, 0.9);
        let eps = h.rhf.eps_r();
        for (name, omit) in [
            ("exchange terms of B dropped", Omit::ExchangeTerms),
            ("commutator term of B dropped", Omit::Commutator),
            ("occupied x CABS projector dropped", Omit::OccCabsProjector),
        ] {
            let e = energy(&t, eps, 0.9, omit);
            assert!(
                (e - want).abs() > 1e-6,
                "{name}: E_F12 = {e:.10} still matches the anchor {want:.10}"
            );
        }
        // sign flips of V, X and B
        let im = intermediates(&t, eps, 0.9);
        for (name, v, x, b) in [
            ("V sign flipped", -1.0, 1.0, 1.0),
            ("X sign flipped", 1.0, -1.0, 1.0),
            ("B sign flipped", 1.0, 1.0, -1.0),
        ] {
            let bad = F12Intermediates {
                v: &im.v * v,
                x: &im.x * x,
                b: &im.b * b,
            };
            let e = energy_from_intermediates(&bad, eps, 0.9, 1, 0);
            assert!((e - want).abs() > 1e-6, "{name}: still {e:.10}");
        }
        // the amplitudes use another gamma than the integrals
        let im = intermediates(&t, eps, 0.9);
        let e = energy_from_intermediates(&im, eps, 1.0, 1, 0);
        assert!(
            (e - want).abs() > 1e-6,
            "wrong gamma in the amplitudes: {e}"
        );
        // the commutator uses another gamma than the integrals
        let e = energy(&t, eps, 1.0, Omit::Nothing);
        assert!((e - want).abs() > 1e-6, "wrong gamma in B: {e}");
    }

    #[test]
    fn intermediates_approach_the_dense_ri_limit() {
        // 3C replaces the RI of the full-space integrals by exact integrals, so it
        // differs from the all-RI dense reference by the RI error of the RIBS,
        // which shrinks as the auxiliary set gains angular momentum.
        let h = he();
        let eps = h.rhf.eps_r();
        let mut prev = [f64::INFINITY; 3];
        for (aux, _) in NUMPY_PORT {
            let t = tensors(&h, aux, 0.9);
            let a = intermediates(&t, eps, 0.9);
            let d = dense_intermediates(&t);
            let gap = |p: &Array2<f64>, q: &Array2<f64>| {
                (p - q).iter().fold(0.0_f64, |m, v| m.max(v.abs()))
            };
            let now = [gap(&a.v, &d.v), gap(&a.x, &d.x), gap(&a.b, &d.b)];
            for k in 0..3 {
                assert!(
                    now[k] < prev[k],
                    "{aux}: gap {k} did not shrink ({} -> {})",
                    prev[k],
                    now[k]
                );
            }
            prev = now;
        }
        // numbers the dense comparison gives for cc-pvqz-rifit (the last row)
        assert!(prev[2] < 3.0e-3, "B gap {}", prev[2]);
    }

    #[test]
    fn intermediates_are_symmetric_and_x_is_positive() {
        let h = he();
        let t = tensors(&h, "cc-pvqz-rifit", 0.9);
        let im = intermediates(&t, h.rhf.eps_r(), 0.9);
        assert!((&im.b - &im.b.t()).iter().all(|v| v.abs() < 1e-10));
        assert!((&im.x - &im.x.t()).iter().all(|v| v.abs() < 1e-12));
        assert!(im.x[(0, 0)] > 0.0, "X = <F Q F> is a norm");
    }

    #[test]
    fn large_gamma_recovers_mp2() {
        // f12 = -exp(-gamma r)/gamma -> 0: the correction vanishes and the energy is plain MP2.
        let h = he();
        let eps = h.rhf.eps_r();
        let e1 = energy(&tensors(&h, "cc-pvqz-rifit", 0.9), eps, 0.9, Omit::Nothing);
        let e50 = energy(
            &tensors(&h, "cc-pvqz-rifit", 50.0),
            eps,
            50.0,
            Omit::Nothing,
        );
        let e200 = energy(
            &tensors(&h, "cc-pvqz-rifit", 200.0),
            eps,
            200.0,
            Omit::Nothing,
        );
        assert!(e1 < -1.0e-2);
        assert!(e50.abs() < 5.0e-3 * e1.abs(), "gamma = 50: {e50:e}");
        assert!(
            e200.abs() < e50.abs() / 10.0,
            "gamma = 200: {e200:e} vs {e50:e}"
        );
        assert!(e200.abs() < 1.0e-6, "gamma = 200: {e200:e}");
    }

    #[test]
    fn zero_amplitudes_give_zero() {
        // with every correlated orbital frozen out the correction is refused
        let h = he();
        let aux = basis::bundled("cc-pvqz-rifit").unwrap();
        let cfg = F12Config {
            frozen_core: 1,
            ..Default::default()
        };
        let r = mp2_f12_correction(&h.mol, &h.obs, &aux, h.rhf.mos_r(), h.rhf.eps_r(), 1, &cfg);
        assert!(r.is_err());
    }

    fn et_aux(sym: &str, lmax: usize) -> BasisSet {
        let mut text = String::from("****\n");
        text += &format!("{sym} 0\n");
        for (l, ch) in "SPDFG".chars().enumerate().take(lmax + 1) {
            let _ = l;
            for k in 0..12 {
                text += &format!("{ch} 1 1.00\n   {:.8} 1.0\n", 0.05 * 2.2f64.powi(k));
            }
        }
        text += "****\n";
        let path = std::env::temp_dir().join(format!("f12_et_{sym}_{lmax}.g94"));
        std::fs::write(&path, text).unwrap();
        basis::load_g94(path.to_str().unwrap()).unwrap()
    }

    #[test]
    fn multi_orbital_3c_approaches_the_dense_ri_limit() {
        // Beryllium has two occupied orbitals, so the exchange couplings between
        // orbitals and the pair indices are exercised (helium has one). An
        // even-tempered CABS source of growing angular momentum (s..d, s..f, s..g,
        // 12 functions per l) closes the gap to the dense reference at each step.
        let mol = Molecule::load_xyz("../../testdata/molecules/be_atom.xyz").unwrap();
        let obs = basis::bundled("cc-pvdz").unwrap();
        let prep = PreparedBasis::new(&mol, &obs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &prep,
            op,
            &bounds,
            &RhfConfig::default()
                .with_energy_conv(1e-12)
                .with_density_conv(1e-10),
        )
        .unwrap();
        let eps = rhf.eps_r().to_vec();
        let gap =
            |p: &Array2<f64>, q: &Array2<f64>| (p - q).iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let mut prev = [f64::INFINITY; 3];
        for lmax in [2usize, 3, 4] {
            let aux = et_aux("BE", lmax);
            let cfg = F12Config {
                gamma: 1.0,
                ..Default::default()
            };
            let t = build_tensors(&mol, &obs, &aux, rhf.mos_r(), 2, &cfg).unwrap();
            let a = intermediates(&t, &eps, 1.0);
            let d = dense_intermediates(&t);
            let now = [gap(&a.v, &d.v), gap(&a.x, &d.x), gap(&a.b, &d.b)];
            for k in 0..3 {
                assert!(
                    now[k] < prev[k],
                    "lmax {lmax}: gap {k}: {now:?} after {prev:?}"
                );
            }
            prev = now;
        }
        // measured at lmax 4: V 1.0e-3, X 1.8e-4, B 1.5e-3
        assert!(prev[2] < 2.5e-3, "B gap {}", prev[2]);
    }

    #[test]
    fn density_fitted_families_approach_the_exact_ones() {
        // The robust fit error is second order in the fit residuals: for helium the
        // F12 pair functional moves by under 3e-5 Ha (of 1.1e-2) with a triple-zeta
        // or quadruple-zeta RIFIT, and by about 5e-4 with the cc-pVDZ-RI set that
        // cannot represent the CABS products.
        let h = he();
        let aux = basis::bundled("cc-pvqz-rifit").unwrap();
        let eps = h.rhf.eps_r().to_vec();
        let exact = build_tensors(
            &h.mol,
            &h.obs,
            &aux,
            h.rhf.mos_r(),
            1,
            &F12Config {
                gamma: 0.9,
                ..Default::default()
            },
        )
        .unwrap();
        let e_exact = energy_from_intermediates(&intermediates(&exact, &eps, 0.9), &eps, 0.9, 1, 0);
        let mut errs = Vec::new();
        for fit in ["cc-pvdz-ri", "cc-pvtz-rifit", "cc-pvqz-rifit"] {
            let cfg = F12Config {
                gamma: 0.9,
                fit_aux: Some(basis::bundled(fit).unwrap()),
                ..Default::default()
            };
            let t = build_tensors(&h.mol, &h.obs, &aux, h.rhf.mos_r(), 1, &cfg).unwrap();
            let e = energy_from_intermediates(&intermediates(&t, &eps, 0.9), &eps, 0.9, 1, 0);
            errs.push((e - e_exact).abs());
        }
        assert!(errs[0] > 1e-4 && errs[0] < 1e-3, "{errs:?}");
        assert!(errs[1] < 3e-5 && errs[2] < 3e-5, "{errs:?}");
    }

    #[test]
    fn singles_are_negative_and_vanish_without_the_cabs_fock_couplings() {
        let h = he();
        let aux = basis::bundled("cc-pvqz-rifit").unwrap();
        let t = build_tensors(
            &h.mol,
            &h.obs,
            &aux,
            h.rhf.mos_r(),
            1,
            &F12Config {
                gamma: 0.9,
                ..Default::default()
            },
        )
        .unwrap();
        let e = cabs_singles(&t, h.rhf.eps_r()).unwrap();
        assert!(e < -1e-6 && e > -1e-2, "singles {e}");
        let mut z = t.clone();
        for c in z.nmo..z.np() {
            z.fock[(c, 0)] = 0.0;
            z.fock[(0, c)] = 0.0;
        }
        assert!(cabs_singles(&z, h.rhf.eps_r()).unwrap().abs() < 1e-12);
    }

    /// One occupied orbital: the coupling to the conventional doubles equals the energy change of
    /// minimising the Hylleraas functional over the conventional amplitudes directly,
    /// `-sum (g + tC)^2 / D + sum g^2 / D` with `g = (ia|jb)`. Dropping the second-order
    /// `-C D^-1 C` term misses it by far more than the tolerance.
    #[test]
    fn coupling_equals_direct_minimisation_over_the_conventional_amplitudes() {
        let h = he();
        let gamma = 0.9;
        let t = tensors(&h, "cc-pvtz-rifit", gamma);
        let eps = h.rhf.eps_r();
        let (no, nmo) = (1, t.nmo);
        let amp = -1.0 / gamma * 0.5; // t^{11}_{11} = -(3/8 + 1/8)/gamma
        let (mut direct, mut mp2) = (0.0, 0.0);
        for a in no..nmo {
            for b in no..nmo {
                let d = eps[a] + eps[b] - 2.0 * eps[0];
                let g = t.coul[(a, 0, b, 0)];
                let mut c = 0.0;
                for k in nmo..t.np() {
                    c += t.fock[(k, a)] * t.stg[(k, 0, b, 0)];
                    c += t.fock[(k, b)] * t.stg[(a, 0, k, 0)];
                }
                let x = g + amp * c;
                direct -= x * x / d;
                mp2 -= g * g / d;
            }
        }
        let (first, second) = coupling_parts(&t, eps, gamma, no, 0);
        let (first, second) = (first.sum(), second.sum());
        assert!(
            (direct - mp2 - (first + second)).abs() < 1e-12,
            "{direct} {mp2} {first} {second}"
        );
        assert!(second < -1e-7, "second-order term {second}");
        assert!(
            (direct - mp2 - first).abs() > 1e-7,
            "the mutation must be visible"
        );
    }

    /// The six-Gaussian fit is a few tenths of a percent from the Slater geminal in the pair
    /// functional, and the 4-index Gaussian-geminal path runs end to end.
    #[test]
    fn stg6g_pair_functional_is_close_to_the_slater_one() {
        let h = he();
        let aux = basis::bundled("cc-pvtz-rifit").unwrap();
        let build = |geminal| {
            let cfg = F12Config {
                gamma: 0.9,
                geminal,
                ..Default::default()
            };
            let t = build_tensors(&h.mol, &h.obs, &aux, h.rhf.mos_r(), 1, &cfg).unwrap();
            energy(&t, h.rhf.eps_r(), 0.9, Omit::Nothing)
        };
        let (slater, fit) = (build(Geminal::Slater), build(Geminal::Stg6g));
        assert!(slater != fit);
        assert!(((fit - slater) / slater).abs() < 0.02, "{slater} {fit}");
    }

    #[test]
    fn published_gamma_table() {
        assert_eq!(default_gamma("cc-pVDZ-F12"), Some(0.9));
        assert_eq!(default_gamma("cc-pvtz-f12"), Some(1.0));
        assert_eq!(default_gamma("cc-pvqz-f12"), Some(1.1));
        assert_eq!(default_gamma("cc-pvdz"), None);
    }
}
