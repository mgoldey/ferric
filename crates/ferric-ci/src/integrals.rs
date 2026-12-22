//! One-time active-space MO integral transform for CAS-CI.
//!
//! Given converged RHF MO coefficients, this builds the active-space
//! one-electron Hamiltonian `h_pq`, the active-space two-electron integrals
//! `(pq|rs)` (chemist's notation), and the *core* (inactive + nuclear) energy
//! constant `E_core`. The CAS-CI Hamiltonian acts only within the active space;
//! the fully-occupied inactive (frozen-core) orbitals contribute a constant
//! plus an effective one-electron potential folded into `h_pq`.
//!
//! The AO ERIs are built densely (`nbas^4`; unique shell quartets under
//! 8-fold symmetry, in parallel, by [`ferric_integrals::dense_eri::dense_ao_eri`]),
//! then transformed to MOs `0 .. active_start + n_active` (the inactive block
//! is needed for the core energy and the effective potential) by four BLAS3
//! quarter transforms (`transform_eri_quarter_gemm`), O(n_needed·nbas^4)
//! flops for the first.
//! The dense AO block limits this to small bases.

use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::oneelectron::hcore_ecp;
use ferric_integrals::operator::Operator;
use ferric_scf::ScfResult;
use ndarray::Array2;

/// Active-space integrals in the MO basis, plus the closed-shell core energy.
#[derive(Debug, Clone)]
pub struct ActiveSpaceIntegrals {
    /// Number of active spatial orbitals.
    pub n_active: usize,
    /// Effective one-electron integrals `h_pq` (n_active x n_active), including
    /// the mean-field potential of the inactive (doubly-occupied core)
    /// orbitals. Symmetric.
    pub h: Array2<f64>,
    /// Two-electron integrals `(pq|rs)` in chemist's notation over the active
    /// orbitals, flat-indexed `[((p*n+q)*n+r)*n+s]`, length `n_active^4`.
    pub eri: Vec<f64>,
    /// Constant energy: nuclear repulsion + inactive-core electronic energy.
    pub e_core: f64,
}

impl ActiveSpaceIntegrals {
    /// `(pq|rs)` chemist-notation active two-electron integral.
    #[inline]
    pub fn g(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        let n = self.n_active;
        self.eri[((p * n + q) * n + r) * n + s]
    }
}

/// Peak elements held by [`build_active_space_integrals`].
///
/// The dense AO block and the first quarter-transform output are the largest
/// pair ever co-resident:
///
/// ```text
///   ao_eri               nbas^4
///   first quarter out    n_needed·nbas^3
/// ```
///
/// `transform_eri_quarter_gemm` consumes `ao_eri` and drops each quarter's
/// input once its output exists, so the later pairs
/// (`n·nbas^3 + n²·nbas²`, `n²·nbas² + n³·nbas`, `n³·nbas + n^4`) are never
/// larger than the first when `n_needed <= nbas`. `n_needed = active_start +
/// n_active` includes the inactive core: 1.21x the AO block at
/// benzene/cc-pVDZ CAS(6,6) with an 18-orbital core, and exactly 2x in the
/// limit `n_needed == nbas`.
pub fn active_space_integral_elems(nbas: usize, n_needed: usize) -> usize {
    nbas.saturating_pow(4)
        .saturating_add(n_needed.saturating_mul(nbas.saturating_pow(3)))
}

/// Dense chemist-notation AO ERIs `(mu nu|la sg)`, flat-indexed
/// `[((mu*nbas+nu)*nbas+la)*nbas+sg]`.
///
/// Delegates to [`ferric_integrals::dense_eri::dense_ao_eri`]: unique shell quartets
/// only (8-fold permutational symmetry, each scattered to its images),
/// parallel over shell pairs with per-thread libint engines. No Schwarz
/// screening. The caller charges the `nbas^4` allocation to a memory plan.
pub(crate) fn dense_ao_eri(prep: &PreparedBasis) -> Result<Vec<f64>, FerricError> {
    ferric_integrals::dense_eri::dense_ao_eri(prep, Operator::coulomb())
}

/// One quarter transform: contract the LAST index of `x` (viewed as an
/// `(m, nbas)` row-major matrix) with `C`, and put the new MO index FIRST.
///
/// `out[s, m] = Σ_k C[k, s] x[m, k]`, i.e. `out = Cᵀ · xᵀ`, one dgemm.
/// Index order `[a, b, c, k]` becomes `[s, a, b, c]`, so four calls rotate
/// `[mu, nu, la, sg]` round to `[p, q, r, s]`. `x` is dropped as soon as the
/// product exists.
fn quarter_transform_rotate(
    x: Vec<f64>,
    nbas: usize,
    ct: &Array2<f64>,
) -> Result<Vec<f64>, FerricError> {
    let m = x.len() / nbas;
    let xm = Array2::from_shape_vec((m, nbas), x)
        .map_err(|e| FerricError::General(format!("CAS-CI quarter transform shape: {e}")))?;
    let out = ct.dot(&xm.t());
    drop(xm);
    // `dot` can return a column-major result for degenerate shapes
    // (CLAUDE.md, "ndarray dot layout"); never flat-read it unnormalized.
    let out = if out.is_standard_layout() {
        out
    } else {
        out.as_standard_layout().into_owned()
    };
    let (v, off) = out.into_raw_vec_and_offset();
    if off.unwrap_or(0) != 0 {
        return Err(FerricError::General(
            "CAS-CI quarter transform: unexpected non-zero array offset".to_string(),
        ));
    }
    Ok(v)
}

/// AO→MO four-index transform
/// `(pq|rs) = Σ C[mu,p] C[nu,q] C[la,r] C[sg,s] (mu nu|la sg)` as four BLAS3
/// quarter transforms: O(n·nbas^4) for the first, less for each later one.
///
/// * `ao_eri` – dense AO ERIs laid out as by [`dense_ao_eri`] (consumed).
/// * `c` – `nbas x n` MO coefficient columns to transform to.
///
/// Returns `(pq|rs)` flat-indexed `[((p*n+q)*n+r)*n+s]`. At most two of the
/// chain's buffers are alive at once (see [`active_space_integral_elems`]).
pub(crate) fn transform_eri_quarter_gemm(
    ao_eri: Vec<f64>,
    nbas: usize,
    c: ndarray::ArrayView2<'_, f64>,
) -> Result<Vec<f64>, FerricError> {
    if ao_eri.len() != nbas.pow(4) || c.nrows() != nbas {
        return Err(FerricError::General(format!(
            "CAS-CI transform: ao_eri len {} / C rows {} inconsistent with nbas {nbas}",
            ao_eri.len(),
            c.nrows()
        )));
    }
    let ct = c.t().as_standard_layout().into_owned();
    let mut x = ao_eri;
    for _ in 0..4 {
        x = quarter_transform_rotate(x, nbas, &ct)?;
    }
    Ok(x)
}

/// AO→MO transform with a different coefficient block on each index:
/// `(pq|rs) = Σ C1[mu,p] C2[nu,q] C3[la,r] C4[sg,s] (mu nu|la sg)`.
///
/// `ao_eri` is borrowed (laid out as by [`dense_ao_eri`]), so a caller can
/// keep one AO block and transform it to new orbitals repeatedly, as two-step
/// CASSCF does. Returns `(pq|rs)` flat-indexed
/// `[((p*n2+q)*n3+r)*n4+s]` with `n_k = c_k.ncols()`. The first quarter
/// contracts `sg` with `C4`, so pass the narrowest block last: its output is
/// `n4·nbas^3`.
pub(crate) fn transform_eri_mixed(
    ao_eri: &[f64],
    nbas: usize,
    c: [ndarray::ArrayView2<'_, f64>; 4],
) -> Result<Vec<f64>, FerricError> {
    check_mixed(ao_eri, nbas, &c)?;
    let first = first_quarter(ao_eri, nbas, c[3])?;
    finish_mixed(first, nbas, [c[0], c[1], c[2]])
}

/// `(pq|vw)` flat `[((p n + q) n_a + v) n_a + w]` and `(pu|qv)` flat
/// `[((p n_a + u) n + q) n_a + v]` (`n = c.ncols()`, `n_a = ca.ncols()`)
/// from one first quarter `T[w, mu, nu, la] = (mu nu|la w)`. `(pq|vw)` is
/// [`transform_eri_mixed`]`([c, c, ca, ca])` bitwise. For `(pu|qv)` the
/// stored block's symmetry `(mu nu|la sg) = (mu nu|sg la)` lets the second
/// quarter contract `nu` with `ca` (`T` with its last two axes swapped)
/// rather than `la` with `c`, so the chain costs `O(n_a nbas^4 + n_a² n
/// nbas³)` instead of adding `O(n_a n nbas⁴)`; the result is
/// `transform_eri_mixed([c, ca, c, ca])` to rounding, permuted from
/// `[p, q, u, v]` order.
pub(crate) fn transform_ppaa_papa<'c>(
    ao_eri: &[f64],
    nbas: usize,
    c: ndarray::ArrayView2<'c, f64>,
    ca: ndarray::ArrayView2<'c, f64>,
) -> Result<(Vec<f64>, Vec<f64>), FerricError> {
    use crate::granularity::{self, Region};
    use rayon::prelude::*;
    check_mixed(ao_eri, nbas, &[c, ca])?;
    let (n, na) = (c.ncols(), ca.ncols());
    let first = first_quarter(ao_eri, nbas, ca)?;
    let ppaa = finish_mixed(first.clone(), nbas, [c, c, ca])?;
    // [w, mu, nu, la] -> [w, mu, la, nu].
    let n2 = nbas * nbas;
    let mut swapped = vec![0.0f64; first.len()];
    granularity::run(Region::Permute, first.len(), |split| {
        split
            .apply(swapped.par_chunks_mut(n2).zip(first.par_chunks(n2)))
            .for_each(|(dst, src)| {
                for nu in 0..nbas {
                    for la in 0..nbas {
                        dst[la * nbas + nu] = src[nu * nbas + la];
                    }
                }
            })
    });
    drop(first);
    // nu (ca) -> [u, w, mu, la]; la (c) -> [q, u, w, mu]; mu (c) -> [p, q, u, w].
    let mut x = swapped;
    for ck in [ca, c, c] {
        let ct = ck.t().as_standard_layout().into_owned();
        x = quarter_transform_rotate(x, nbas, &ct)?;
    }
    // [p, q, u, v] -> [p, u, q, v].
    let mut papa = vec![0.0f64; x.len()];
    granularity::run(Region::Permute, x.len(), |split| {
        split
            .apply(
                papa.par_chunks_mut(na * n * na)
                    .zip(x.par_chunks(n * na * na)),
            )
            .for_each(|(dst, src)| {
                for q in 0..n {
                    for u in 0..na {
                        let from = &src[(q * na + u) * na..(q * na + u + 1) * na];
                        dst[(u * n + q) * na..(u * n + q + 1) * na].copy_from_slice(from);
                    }
                }
            })
    });
    Ok((ppaa, papa))
}

fn check_mixed(
    ao_eri: &[f64],
    nbas: usize,
    c: &[ndarray::ArrayView2<'_, f64>],
) -> Result<(), FerricError> {
    if ao_eri.len() != nbas.pow(4) || c.iter().any(|ck| ck.nrows() != nbas) {
        return Err(FerricError::General(format!(
            "CAS transform: ao_eri len {} or a C block row count inconsistent with nbas {nbas}",
            ao_eri.len()
        )));
    }
    Ok(())
}

/// First quarter from the borrowed block: `out[s, (mu nu la)] = Σ_sg
/// C4[sg,s] x[(mu nu la), sg]`.
fn first_quarter(
    ao_eri: &[f64],
    nbas: usize,
    c4: ndarray::ArrayView2<'_, f64>,
) -> Result<Vec<f64>, FerricError> {
    let ct = c4.t().as_standard_layout().into_owned();
    let xm = ndarray::ArrayView2::from_shape((nbas.pow(3), nbas), ao_eri)
        .map_err(|e| FerricError::General(format!("CAS transform shape: {e}")))?;
    let first = ct.dot(&xm.t());
    let first = if first.is_standard_layout() {
        first
    } else {
        first.as_standard_layout().into_owned()
    };
    let (x, off) = first.into_raw_vec_and_offset();
    if off.unwrap_or(0) != 0 {
        return Err(FerricError::General(
            "CAS transform: unexpected non-zero array offset".to_string(),
        ));
    }
    Ok(x)
}

/// The last three quarters: index order `[s, mu, nu, la]` contracts `la`
/// (`c[2]`), `nu` (`c[1]`) and `mu` (`c[0]`), each putting its new index
/// first.
fn finish_mixed(
    mut x: Vec<f64>,
    nbas: usize,
    c: [ndarray::ArrayView2<'_, f64>; 3],
) -> Result<Vec<f64>, FerricError> {
    for k in [2usize, 1, 0] {
        let ct = c[k].t().as_standard_layout().into_owned();
        x = quarter_transform_rotate(x, nbas, &ct)?;
    }
    Ok(x)
}

/// Build the active-space MO integrals from a converged restricted RHF result.
///
/// * `mol`  – molecule (for nuclear repulsion).
/// * `prep` – prepared AO basis (for the AO integrals).
/// * `rhf`  – converged restricted SCF result (MO coefficients).
/// * `active_start` – index of the first active MO. MOs `0..active_start` are
///   the doubly-occupied *inactive* (frozen-core) orbitals.
/// * `n_active` – number of active spatial orbitals.
///
/// Validates the active window against the total MO count up front and returns
/// a clean `Err` (never panics deep inside the transform).
pub fn build_active_space_integrals(
    mol: &Molecule,
    prep: &PreparedBasis,
    rhf: &ScfResult,
    active_start: usize,
    n_active: usize,
    memory_budget_bytes: Option<usize>,
) -> Result<ActiveSpaceIntegrals, FerricError> {
    let nbas = prep.nbasis();
    let c = rhf.mos_r();
    let nmo = ferric_core::orbitals::retained_mo_count(c)?;

    // ---- Up-front validation (no panics past this point) ---------------
    if n_active == 0 {
        return Err(FerricError::General(
            "CAS-CI: n_active must be >= 1".to_string(),
        ));
    }
    if active_start + n_active > nmo {
        return Err(FerricError::General(format!(
            "CAS-CI: active window active_start({active_start}) + n_active({n_active}) \
             = {} exceeds the number of MOs ({nmo})",
            active_start + n_active
        )));
    }

    let n_inactive = active_start; // doubly-occupied core orbitals

    // ---- AO core Hamiltonian ------------------------------------------
    let h_ao = hcore_ecp(prep, mol, prep.basis_set());

    // ---- Dense AO ERI tensor + transform chain, charged up front -------
    // `memory_budget_bytes` is the caller's `CasCiConfig::memory_budget_bytes`
    // (None resolves the env / cgroup / RAM ceiling). The charge is the
    // co-resident peak of the AO block plus the transform chain, ao_eri + the
    // first quarter output (see `active_space_integral_elems`).
    let n4 = nbas * nbas * nbas * nbas;
    let peak_elems = active_space_integral_elems(nbas, active_start + n_active);
    let mut plan = MemoryPlan::from_global_pool(
        memory_budget_bytes,
        format!(
            "CAS-CI dense AO ERIs + MO transform chain (nbas={nbas}, \
             n_needed={}; ao nbas^4 = {n4} f64, peak = {peak_elems} f64)",
            active_start + n_active,
        ),
    );
    plan.reserve(
        "ao_eri + first quarter-transform output (co-resident peak)",
        peak_elems,
        Lifetime::Resident,
    );
    // Held for the rest of this function; the transform's buffers are all
    // allocated and released inside it.
    let _mem = plan.commit()?;
    let ao_eri = dense_ao_eri(prep)?;

    // ---- Transform to the MO subset we need ----------------------------
    // We need MOs 0..(active_start + n_active): the inactive block (for the
    // core energy + effective potential) and the active block.
    let n_needed = active_start + n_active;
    let c_needed = c.slice(ndarray::s![.., 0..n_needed]);
    // Four BLAS3 quarter transforms; `ao_eri` is consumed (dropped after the
    // first quarter) so the chain never holds more than two buffers.
    let mo_eri = transform_eri_quarter_gemm(ao_eri, nbas, c_needed)?;
    let midx = |p: usize, q: usize, r: usize, s: usize| -> usize {
        ((p * n_needed + q) * n_needed + r) * n_needed + s
    };

    // ---- One-electron h in the MO basis (full needed block) ------------
    // h_mo[p,q] = sum_{mu,nu} C[mu,p] h_ao[mu,nu] C[nu,q]
    let mut h_mo = Array2::<f64>::zeros((n_needed, n_needed));
    for p in 0..n_needed {
        for q in 0..n_needed {
            let mut acc = 0.0;
            for mu in 0..nbas {
                let cmp = c[(mu, p)];
                if cmp == 0.0 {
                    continue;
                }
                for nu in 0..nbas {
                    acc += cmp * h_ao[(mu, nu)] * c[(nu, q)];
                }
            }
            h_mo[(p, q)] = acc;
        }
    }

    // ---- Core energy: nuclear repulsion + inactive electronic energy ---
    // Inactive orbitals i in 0..n_inactive are doubly occupied. The closed-shell
    // core energy is
    //   E_core = E_nuc + sum_i 2 h_ii + sum_{ij} [ 2 (ii|jj) - (ij|ji) ].
    let e_nuc = mol.nuclear_repulsion();
    let mut e_core = e_nuc;
    for i in 0..n_inactive {
        e_core += 2.0 * h_mo[(i, i)];
    }
    for i in 0..n_inactive {
        for j in 0..n_inactive {
            e_core += 2.0 * mo_eri[midx(i, i, j, j)] - mo_eri[midx(i, j, j, i)];
        }
    }

    // ---- Effective one-electron h in the active space -------------------
    // The doubly-occupied inactive orbitals contribute an effective potential
    //   h_eff[p,q] = h[p,q] + sum_i [ 2 (pq|ii) - (pi|iq) ]
    // for active p,q (indices shifted by active_start).
    let mut h_act = Array2::<f64>::zeros((n_active, n_active));
    for pa in 0..n_active {
        let p = active_start + pa;
        for qa in 0..n_active {
            let q = active_start + qa;
            let mut val = h_mo[(p, q)];
            for i in 0..n_inactive {
                val += 2.0 * mo_eri[midx(p, q, i, i)] - mo_eri[midx(p, i, i, q)];
            }
            h_act[(pa, qa)] = val;
        }
    }

    // ---- Active two-electron integrals (pq|rs) -------------------------
    let mut eri_act = vec![0.0f64; n_active * n_active * n_active * n_active];
    for pa in 0..n_active {
        let p = active_start + pa;
        for qa in 0..n_active {
            let q = active_start + qa;
            for ra in 0..n_active {
                let r = active_start + ra;
                for sa in 0..n_active {
                    let s = active_start + sa;
                    eri_act[((pa * n_active + qa) * n_active + ra) * n_active + sa] =
                        mo_eri[midx(p, q, r, s)];
                }
            }
        }
    }

    Ok(ActiveSpaceIntegrals {
        n_active,
        h: h_act,
        eri: eri_act,
        e_core,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::basis;
    use ferric_integrals::engine::Engine;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;
    use std::time::Instant;

    /// The scalar-loop quarter transform this module used before the GEMM
    /// version, kept verbatim (only lifted into a function) as the
    /// independent construction the anchor compares against.
    fn transform_eri_loops(
        ao_eri: &[f64],
        nbas: usize,
        c: &Array2<f64>,
        n_needed: usize,
    ) -> Vec<f64> {
        let idx4 = |mu: usize, nu: usize, la: usize, sg: usize| -> usize {
            ((mu * nbas + nu) * nbas + la) * nbas + sg
        };
        let mut mo_eri = vec![0.0f64; n_needed * n_needed * n_needed * n_needed];
        let midx = |p: usize, q: usize, r: usize, s: usize| -> usize {
            ((p * n_needed + q) * n_needed + r) * n_needed + s
        };
        let mut t1 = vec![0.0f64; n_needed * nbas * nbas * nbas];
        let t1idx =
            |p: usize, nu: usize, la: usize, sg: usize| ((p * nbas + nu) * nbas + la) * nbas + sg;
        for mu in 0..nbas {
            for nu in 0..nbas {
                for la in 0..nbas {
                    for sg in 0..nbas {
                        let v = ao_eri[idx4(mu, nu, la, sg)];
                        if v == 0.0 {
                            continue;
                        }
                        for p in 0..n_needed {
                            let cmp = c[(mu, p)];
                            if cmp != 0.0 {
                                t1[t1idx(p, nu, la, sg)] += cmp * v;
                            }
                        }
                    }
                }
            }
        }
        let mut t2 = vec![0.0f64; n_needed * n_needed * nbas * nbas];
        let t2idx =
            |p: usize, q: usize, la: usize, sg: usize| ((p * n_needed + q) * nbas + la) * nbas + sg;
        for p in 0..n_needed {
            for nu in 0..nbas {
                for la in 0..nbas {
                    for sg in 0..nbas {
                        let v = t1[t1idx(p, nu, la, sg)];
                        if v == 0.0 {
                            continue;
                        }
                        for q in 0..n_needed {
                            let cnq = c[(nu, q)];
                            if cnq != 0.0 {
                                t2[t2idx(p, q, la, sg)] += cnq * v;
                            }
                        }
                    }
                }
            }
        }
        let mut t3 = vec![0.0f64; n_needed * n_needed * n_needed * nbas];
        let t3idx = |p: usize, q: usize, r: usize, sg: usize| {
            ((p * n_needed + q) * n_needed + r) * nbas + sg
        };
        for p in 0..n_needed {
            for q in 0..n_needed {
                for la in 0..nbas {
                    for sg in 0..nbas {
                        let v = t2[t2idx(p, q, la, sg)];
                        if v == 0.0 {
                            continue;
                        }
                        for r in 0..n_needed {
                            let clr = c[(la, r)];
                            if clr != 0.0 {
                                t3[t3idx(p, q, r, sg)] += clr * v;
                            }
                        }
                    }
                }
            }
        }
        for p in 0..n_needed {
            for q in 0..n_needed {
                for r in 0..n_needed {
                    for sg in 0..nbas {
                        let v = t3[t3idx(p, q, r, sg)];
                        if v == 0.0 {
                            continue;
                        }
                        for s in 0..n_needed {
                            let csg = c[(sg, s)];
                            if csg != 0.0 {
                                mo_eri[midx(p, q, r, s)] += csg * v;
                            }
                        }
                    }
                }
            }
        }
        mo_eri
    }

    /// The serial all-quartets AO ERI fill this module used before delegating
    /// to the 8-fold-symmetric parallel builder, kept verbatim (only renamed) as
    /// the independent construction the fill anchor compares against.
    fn dense_ao_eri_all_quartets(prep: &PreparedBasis) -> Result<Vec<f64>, FerricError> {
        let nbas = prep.nbasis();
        let nsh = prep.nshells();
        let dims = prep.shell_dims();
        let offs = prep.shell_offsets();
        let mut eng = Engine::new_2e(Operator::coulomb(), prep, 1e-14)?;
        let mut ao_eri = vec![0.0f64; nbas * nbas * nbas * nbas];
        let idx4 = |mu: usize, nu: usize, la: usize, sg: usize| -> usize {
            ((mu * nbas + nu) * nbas + la) * nbas + sg
        };
        for s1 in 0..nsh {
            for s2 in 0..nsh {
                for s3 in 0..nsh {
                    for s4 in 0..nsh {
                        if let Some(q) = eng.compute_quartet(prep, s1, s2, s3, s4) {
                            let (n1, n2, n3, nn4) = (dims[s1], dims[s2], dims[s3], dims[s4]);
                            let (o1, o2, o3, o4) = (offs[s1], offs[s2], offs[s3], offs[s4]);
                            for a in 0..n1 {
                                let mu = o1 + a;
                                for b in 0..n2 {
                                    let nu = o2 + b;
                                    for cc in 0..n3 {
                                        let la = o3 + cc;
                                        for dd in 0..nn4 {
                                            let sg = o4 + dd;
                                            ao_eri[idx4(mu, nu, la, sg)] =
                                                q[((a * n2 + b) * n3 + cc) * nn4 + dd];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(ao_eri)
    }

    fn rhf_on(mol: Molecule, basis_name: &str) -> (Molecule, PreparedBasis, ScfResult) {
        let bs = basis::bundled(basis_name).unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &prep,
            op,
            &bounds,
            &RhfConfig::default()
                .with_energy_conv(1e-10)
                .with_density_conv(1e-9),
        )
        .unwrap();
        (mol, prep, rhf)
    }

    const WATER: &str = "3\nH2O\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n";

    fn water(basis_name: &str) -> (Molecule, PreparedBasis, ScfResult) {
        rhf_on(Molecule::parse_xyz(WATER, 0, 1).unwrap(), basis_name)
    }

    fn benzene(basis_name: &str) -> (Molecule, PreparedBasis, ScfResult) {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../testdata/molecules/benzene.xyz"
        );
        rhf_on(Molecule::load_xyz(path).unwrap(), basis_name)
    }

    fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    }

    /// Old loop transform vs new GEMM transform on the same AO ERIs and C.
    fn gemm_vs_loops(prep: &PreparedBasis, rhf: &ScfResult, n_needed: usize) -> (f64, f64) {
        let nbas = prep.nbasis();
        let c = rhf.mos_r();
        let ao = dense_ao_eri(prep).unwrap();
        let old = transform_eri_loops(&ao, nbas, c, n_needed);
        let new =
            transform_eri_quarter_gemm(ao, nbas, c.slice(ndarray::s![.., 0..n_needed])).unwrap();
        let scale = old.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        (max_abs_diff(&old, &new), scale)
    }

    /// EXACTNESS ANCHOR: the GEMM transform reproduces the scalar-loop
    /// transform element for element. Cases cover the full MO space
    /// (n_needed == nbas), a strict subset in a larger basis, and the
    /// degenerate n_needed == 1 shape (where `dot` layout can flip).
    #[test]
    fn gemm_transform_matches_loop_transform() {
        let (_, prep, rhf) = water("sto-3g");
        let nbas = prep.nbasis();
        for n_needed in [1, 5, nbas] {
            let (d, scale) = gemm_vs_loops(&prep, &rhf, n_needed);
            eprintln!("H2O/STO-3G nbas={nbas} n={n_needed}: max|d|={d:.2e} (max|g|={scale:.2})");
            assert!(d < 1e-12, "H2O/STO-3G n={n_needed}: max|d| = {d:.3e}");
        }
        let (_, prep, rhf) = water("cc-pvdz");
        let nbas = prep.nbasis();
        for n_needed in [9, 17] {
            let (d, scale) = gemm_vs_loops(&prep, &rhf, n_needed);
            eprintln!("H2O/cc-pVDZ nbas={nbas} n={n_needed}: max|d|={d:.2e} (max|g|={scale:.2})");
            assert!(d < 1e-12, "H2O/cc-pVDZ n={n_needed}: max|d| = {d:.3e}");
        }
    }

    /// EXACTNESS ANCHOR for the fill: the 8-fold-symmetric parallel AO ERI
    /// build equals the serial every-quartet build element for element.
    /// H2O/cc-pVDZ carries pure d shells (the scatter must permute within
    /// non-trivial shell blocks); benzene/STO-3G has many equal-dimension
    /// shells, so a transposed scatter index cannot hide behind shape.
    /// `transform_ppaa_papa` against two [`transform_eri_mixed`] chains:
    /// `(pq|vw)` bitwise (same GEMMs), `(pu|qv)` to rounding. Each side is
    /// four chained sums of `nbas` terms, so `|δ| <= 2 · 4 nbas ε e_max c1²
    /// ca1²` with `e_max` the largest AO integral and `c1`, `ca1` the
    /// largest column 1-norms of `c` and `ca`.
    #[test]
    fn ppaa_papa_transform_matches_the_mixed_transforms() {
        let (_mol, prep, rhf) = water("6-31g");
        let nbas = prep.nbasis();
        let eri = dense_ao_eri(&prep).unwrap();
        let c = rhf.mos_r().view();
        let ca = c.slice(ndarray::s![.., 1..6]);
        let (a, b) = transform_ppaa_papa(&eri, nbas, c, ca).unwrap();
        assert_eq!(a, transform_eri_mixed(&eri, nbas, [c, c, ca, ca]).unwrap());
        let b0 = transform_eri_mixed(&eri, nbas, [c, ca, c, ca]).unwrap();
        let col1 = |m: ndarray::ArrayView2<'_, f64>| {
            m.columns()
                .into_iter()
                .map(|v| v.iter().map(|x| x.abs()).sum::<f64>())
                .fold(0.0, f64::max)
        };
        let e_max = eri.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let bar = 2.0 * 4.0 * nbas as f64 * f64::EPSILON * e_max * (col1(c) * col1(ca)).powi(2);
        let d = max_abs_diff(&b, &b0);
        eprintln!("(pu|qv): max |δ| {d:.2e} (bar {bar:.1e})");
        assert!(b0.iter().any(|x| x.abs() > 1e-2));
        assert!(d <= bar, "(pu|qv) |δ| {d:e} > {bar:e}");
    }

    #[test]
    fn symmetric_fill_matches_all_quartet_fill() {
        type Fixture = fn(&str) -> (Molecule, PreparedBasis, ScfResult);
        let cases: [(&str, Fixture, &str); 3] = [
            ("H2O", water, "sto-3g"),
            ("H2O", water, "cc-pvdz"),
            ("benzene", benzene, "sto-3g"),
        ];
        for (name, fixture, basis_name) in cases {
            let (_, prep, _) = fixture(basis_name);
            let old = dense_ao_eri_all_quartets(&prep).unwrap();
            let new = dense_ao_eri(&prep).unwrap();
            let d = max_abs_diff(&old, &new);
            let scale = old.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            let nonzero = old.iter().filter(|x| **x != 0.0).count();
            eprintln!(
                "CIFILL {name}/{basis_name} nbas={} max|d|={d:.2e} max|g|={scale:.3} \
                 nonzero={nonzero}/{}",
                prep.nbasis(),
                old.len()
            );
            assert!(
                scale > 0.1 && nonzero > old.len() / 10,
                "{name}: vacuous fill"
            );
            assert!(d <= 1e-14, "{name}/{basis_name}: fill max|d| = {d:.3e}");
        }
    }

    fn median_range(t: &mut [f64]) -> (f64, f64, f64) {
        t.sort_by(|a, b| a.total_cmp(b));
        (t[t.len() / 2], t[0], t[t.len() - 1])
    }

    /// Old (serial, every quartet) vs new (8-fold, parallel) AO ERI fill,
    /// `reps` times each, per case, plus the fraction of unique shell
    /// quartets a Schwarz bound would drop at 1e-12 / 1e-10.
    ///
    /// Release, OPENBLAS_NUM_THREADS=1, RAYON_NUM_THREADS set by the caller:
    /// `cargo test --release -p ferric-ci --lib timing_fill -- --ignored --nocapture`
    #[test]
    #[ignore = "quiet box: timing"]
    fn timing_fill_old_vs_new() {
        let reps = 3;
        type Fixture = fn(&str) -> (Molecule, PreparedBasis, ScfResult);
        let cases: [(&str, Fixture, &str); 4] = [
            ("H2O", water, "cc-pvdz"),
            ("benzene", benzene, "sto-3g"),
            ("benzene", benzene, "6-31g"),
            ("benzene", benzene, "cc-pvdz"),
        ];
        for (name, fixture, basis_name) in cases {
            let (_, prep, _) = fixture(basis_name);
            let nsh = prep.nshells();
            let sb = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
            let (mut n_unique, mut below12, mut below10) = (0usize, 0usize, 0usize);
            for s1 in 0..nsh {
                for s2 in 0..=s1 {
                    for s3 in 0..=s1 {
                        let s4_max = if s3 == s1 { s2 } else { s3 };
                        for s4 in 0..=s4_max {
                            n_unique += 1;
                            let b = sb.estimate(s1, s2, s3, s4);
                            below12 += usize::from(b < 1e-12);
                            below10 += usize::from(b < 1e-10);
                        }
                    }
                }
            }
            let mut t_old = Vec::new();
            let mut t_new = Vec::new();
            let mut d = 0.0f64;
            for _ in 0..reps {
                let t = Instant::now();
                let old = dense_ao_eri_all_quartets(&prep).unwrap();
                t_old.push(t.elapsed().as_secs_f64());
                let t = Instant::now();
                let new = dense_ao_eri(&prep).unwrap();
                t_new.push(t.elapsed().as_secs_f64());
                d = d.max(max_abs_diff(&old, &new));
            }
            let (om, olo, ohi) = median_range(&mut t_old);
            let (nm, nlo, nhi) = median_range(&mut t_new);
            eprintln!(
                "CIFILLT {name}/{basis_name} nbas={} rayon={} old median={om:.3}s \
                 [{olo:.3},{ohi:.3}] new median={nm:.3}s [{nlo:.3},{nhi:.3}] \
                 speedup={:.1}x max|d|={d:.2e} schwarz<1e-12 {below12}/{n_unique} \
                 <1e-10 {below10}/{n_unique}",
                prep.nbasis(),
                rayon_threads(),
                om / nm
            );
        }
    }

    fn rayon_threads() -> String {
        std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "unset".to_string())
    }

    /// Peak-RSS rise of ONE fill path (VmHWM never resets, so one path per
    /// process): `CIFILL_PATH=old|new`, benzene/cc-pVDZ.
    #[test]
    #[ignore = "quiet box: timing"]
    fn memory_fill_one_path() {
        let path = std::env::var("CIFILL_PATH").unwrap_or_else(|_| "new".to_string());
        let (_, prep, _) = benzene("cc-pvdz");
        let before = vm_hwm_kib();
        let ao = if path == "old" {
            dense_ao_eri_all_quartets(&prep).unwrap()
        } else {
            dense_ao_eri(&prep).unwrap()
        };
        let after = vm_hwm_kib();
        eprintln!(
            "CIFILL-MEM path={path} rayon={} nbas={} VmHWM before={before} kB after={after} kB \
             rise={} kB (nbas^4 f64 = {} kB)",
            rayon_threads(),
            prep.nbasis(),
            after.saturating_sub(before),
            ao.len() * 8 / 1024
        );
    }

    /// Old vs new transform on the same AO ERIs, `reps` times each, per case.
    /// The dense AO ERI build is timed once per case for context.
    ///
    /// Run on a quiet box (release, OPENBLAS_NUM_THREADS=1):
    /// `cargo test --release -p ferric-ci --lib timing_transform -- --ignored --nocapture`
    #[test]
    #[ignore = "quiet box: timing"]
    fn timing_transform_old_vs_new() {
        let reps = 3;
        type Fixture = fn(&str) -> (Molecule, PreparedBasis, ScfResult);
        let cases: [(&str, Fixture, &str, usize); 4] = [
            ("H2O", water, "cc-pvdz", 9),
            ("benzene", benzene, "sto-3g", 24),
            ("benzene", benzene, "6-31g", 24),
            ("benzene", benzene, "cc-pvdz", 24),
        ];
        for (name, fixture, basis_name, n_needed) in cases {
            let (_, prep, rhf) = fixture(basis_name);
            let nbas = prep.nbasis();
            let c = rhf.mos_r();
            let t = Instant::now();
            let ao = dense_ao_eri(&prep).unwrap();
            let t_ao = t.elapsed().as_secs_f64();
            let mut t_old = Vec::new();
            let mut t_new = Vec::new();
            let mut d = 0.0f64;
            for _ in 0..reps {
                let t = Instant::now();
                let old = transform_eri_loops(&ao, nbas, c, n_needed);
                t_old.push(t.elapsed().as_secs_f64());
                let ao_copy = ao.clone();
                let t = Instant::now();
                let new = transform_eri_quarter_gemm(
                    ao_copy,
                    nbas,
                    c.slice(ndarray::s![.., 0..n_needed]),
                )
                .unwrap();
                t_new.push(t.elapsed().as_secs_f64());
                d = d.max(max_abs_diff(&old, &new));
            }
            eprintln!(
                "CITX {name}/{basis_name} nbas={nbas} n_needed={n_needed} \
                 ao_eri_build={t_ao:.3}s old={t_old:.4?} new={t_new:.4?} max|d|={d:.2e}"
            );
        }
    }

    /// Peak RSS in KiB (VmHWM on Linux; the platform peak elsewhere), 0 if
    /// unreadable.
    fn vm_hwm_kib() -> u64 {
        ferric_core::memory::sys::own_peak_rss_bytes().map_or(0, |b| b as u64 / 1024)
    }

    /// Peak-RSS rise over the resident AO block for ONE path (VmHWM never
    /// resets, so one path per process): `CITX_PATH=old|new`,
    /// benzene/cc-pVDZ, n_needed = 24.
    #[test]
    #[ignore = "quiet box: timing"]
    fn memory_transform_one_path() {
        let path = std::env::var("CITX_PATH").unwrap_or_else(|_| "new".to_string());
        let (_, prep, rhf) = benzene("cc-pvdz");
        let nbas = prep.nbasis();
        let c = rhf.mos_r();
        let n_needed = 24;
        let ao = dense_ao_eri(&prep).unwrap();
        let before = vm_hwm_kib();
        let out = if path == "old" {
            transform_eri_loops(&ao, nbas, c, n_needed)
        } else {
            transform_eri_quarter_gemm(ao, nbas, c.slice(ndarray::s![.., 0..n_needed])).unwrap()
        };
        let after = vm_hwm_kib();
        eprintln!(
            "CITX-MEM path={path} nbas={nbas} n_needed={n_needed} VmHWM before={before} kB \
             after={after} kB rise={} kB (out len {})",
            after.saturating_sub(before),
            out.len()
        );
    }
}
