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

use crate::f12::{build_cabs, union_basis_sets, union_obs_mask};
use ferric_core::basis::BasisSet;
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::engine::Engine;
use ferric_integrals::oneelectron;
use ferric_integrals::operator::Operator;
use ndarray::{s, Array2, Array4};
use rayon::prelude::*;

/// Settings of an MP2-F12 correction.
#[derive(Debug, Clone)]
pub struct F12Config {
    /// Slater exponent `γ` (Bohr⁻¹) of the geminal `f12 = -exp(-γ r12)/γ`.
    pub gamma: f64,
    /// Lowest occupied orbitals left uncorrelated (they stay in the `Q12` projector).
    pub frozen_core: usize,
    /// libint2 integral precision.
    pub precision: f64,
}

impl Default for F12Config {
    fn default() -> Self {
        Self {
            gamma: 1.0,
            frozen_core: 0,
            precision: 1e-14,
        }
    }
}

/// The MP2-F12 correction and what it was built from.
#[derive(Debug, Clone)]
pub struct F12Result {
    /// The F12 correction to the correlation energy (Hartree, negative).
    pub e_f12: f64,
    /// Slater exponent used.
    pub gamma: f64,
    /// Number of CABS functions.
    pub ncabs: usize,
    /// Number of RIBS (OBS ∪ auxiliary) AO functions.
    pub nri: usize,
    /// Correlated occupied orbitals.
    pub n_active: usize,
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
    op: Operator,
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
            || Engine::new_2e(op, prep, precision),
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
                            let Some(blk) = eng.compute_quartet(prep, s1, s2, s3, s4) else {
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
    let cabs = build_cabs(mol, obs, cabs_aux)?;
    let ribs = union_basis_sets(obs, cabs_aux);
    let prep = PreparedBasis::new(mol, &ribs)?;
    let nri = prep.nbasis();
    let mask = union_obs_mask(mol, obs, cabs_aux);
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
    let c_occ = c_p.slice(s![.., ..nocc]).to_owned();
    let obs_shells = shells_where(&prep, &mask, true);
    let g = cfg.gamma;
    let t0 = std::time::Instant::now();
    let timing = std::env::var("F12_TIMING").is_ok();
    // Occupied orbitals of the second pair live on the OBS functions only.
    let c_occ_obs = c_occ.select(ndarray::Axis(0), &obs_idx);
    let h_coul = half_transform(
        Operator::coulomb(),
        &prep,
        &obs_shells,
        &c_occ,
        Lambda::All,
        false,
        cfg.precision,
    )?;
    let h_stg = half_transform(
        Operator::slater_geminal(g),
        &prep,
        &obs_shells,
        &c_occ,
        Lambda::All,
        false,
        cfg.precision,
    )?;
    if timing {
        eprintln!(
            "[f12] coulomb + F half-transforms: {:.2}s (nri {nri}, nobs shells {})",
            t0.elapsed().as_secs_f64(),
            obs_shells.len()
        );
    }
    let h_stg2 = half_transform(
        Operator::slater_geminal(2.0 * g),
        &prep,
        &obs_shells,
        &c_occ,
        Lambda::Obs,
        false,
        cfg.precision,
    )?;
    let h_yuk = half_transform(
        Operator::yukawa(g),
        &prep,
        &obs_shells,
        &c_occ,
        Lambda::Obs,
        true,
        cfg.precision,
    )?;
    if timing {
        eprintln!(
            "[f12] F^2 and F/r12 half-transforms: {:.2}s",
            t0.elapsed().as_secs_f64()
        );
    }
    let c_q_occ = c_occ_obs.clone(); // (nobs x nocc): the occupied orbitals on the OBS functions
    let coul = to_orbitals(&h_coul, &c_p, &c_p, nocc);
    let stg = to_orbitals(&h_stg, &c_p, &c_p, nocc);
    let stg2 = to_orbitals(&h_stg2, &c_p, &c_q_occ, nocc);
    let yuk = to_orbitals(&h_yuk, &c_q_occ, &c_q_occ, nocc);

    // Fock matrix over the RIBS orbitals: h + 2J - K from the occupied density.
    let dens = c_occ.dot(&c_occ.t());
    let jao = coulomb_matrix(&prep, &obs_shells, &dens, cfg.precision)?;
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
        fock,
        kmat,
        kin,
        nocc,
        nmo,
        ncabs,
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
}

fn intermediates_impl(t: &F12Tensors, eps: &[f64], gamma: f64, omit: Omit) -> F12Intermediates {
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
                        gamma * gamma
                    };
                    u[(r, c)] = (0.5 * e4 + tau) * x0[(r, c)];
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
                }
            }
        }
    }
    // - F K F, both electrons: sum_{PRQ} R[mn,PQ] K[P,R] R[ij,RQ] + sum R[mn,PQ] K[Q,S] R[ij,PS]
    let kr = apply_pair_one_body(&rfull, &t.kmat, np);
    if omit != Omit::ExchangeTerms {
        u = u - rfull.dot(&kr.t());
    }
    // projector terms
    let fr = apply_fock_pair(&rfull, &t.fock, np);
    let ii = rw.dot(&fr.t());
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
    let no = nocc;
    let f = -1.0 / gamma;
    let idx = |a: usize, b: usize| a * no + b;
    // t[(m,n),(k,l)]
    let t_el = |m: usize, n: usize, k: usize, l: usize| -> f64 {
        f * (0.375 * f64::from(m == k && n == l) + 0.125 * f64::from(m == l && n == k))
    };
    let mut e = 0.0;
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
                    e += cs * (2.0 * im.v[(idx(m, n), idx(i, j))] + tb - (eps[m] + eps[n]) * tx);
                }
            }
        }
    }
    e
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
    let t = build_tensors(mol, obs, cabs_aux, mo_coeff, nocc, cfg)?;
    let t1 = std::time::Instant::now();
    let im = intermediates(&t, mo_energy, cfg.gamma);
    if std::env::var("F12_TIMING").is_ok() {
        eprintln!("[f12] intermediates: {:.2}s", t1.elapsed().as_secs_f64());
    }
    let e = energy_from_intermediates(&im, mo_energy, cfg.gamma, nocc, cfg.frozen_core);
    let nri = t.np() - t.nmo + obs_function_count(mo_coeff);
    Ok(F12Result {
        e_f12: e,
        gamma: cfg.gamma,
        ncabs: t.ncabs,
        nri,
        n_active: nocc - cfg.frozen_core,
    })
}

fn obs_function_count(mo_coeff: &Array2<f64>) -> usize {
    mo_coeff.nrows()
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
        ("cc-pvdz-ri", -0.011_645_867_970_5),
        ("cc-pvtz-rifit", -0.011_475_792_764_0),
        ("cc-pvqz-rifit", -0.011_324_526_780_0),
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

    #[test]
    fn published_gamma_table() {
        assert_eq!(default_gamma("cc-pVDZ-F12"), Some(0.9));
        assert_eq!(default_gamma("cc-pvtz-f12"), Some(1.0));
        assert_eq!(default_gamma("cc-pvqz-f12"), Some(1.1));
        assert_eq!(default_gamma("cc-pvdz"), None);
    }
}
