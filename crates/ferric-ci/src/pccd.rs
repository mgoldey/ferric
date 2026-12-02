//! pCCD (AP1roG) and orbital-optimised pCCD for closed-shell molecules.
//!
//! Pair coupled-cluster doubles (Limacher et al., JCTC 9, 1394 (2013); Stein,
//! Henderson, Scuseria, JCP 140, 214113 (2014)) is coupled cluster restricted
//! to electron pairs: `|pCCD> = exp(T)|HF>`, `T = sum_ia t_ia P_a^+ P_i` with
//! the pair creator `P_p^+ = a^+_{p alpha} a^+_{p beta}`. Orbital optimisation
//! (oo-pCCD, Boguslawski et al., JCP 140, 214114 (2014) and PRB 89, 201106
//! (2014)) rotates the orbitals until the energy is stationary, which is what
//! makes the method usable for bond breaking: the frozen-RHF seniority-zero
//! space is far too poor on its own.
//!
//! # What the Hamiltonian is
//!
//! Only the seniority-zero projection of `H` is ever applied (DOCI space, one
//! pair-occupation `n_p in {0,1}` per orbital):
//!
//! ```text
//! H = E_nuc + sum_p (2 h_pp + J_pp) N_p
//!           + sum_{p!=q} (2 J_pq - K_pq) N_p N_q  +  sum_{p!=q} K_pq P_p^+ P_q
//! J_pq = (pp|qq),  K_pq = (pq|pq)    (chemists' notation, J_pp = K_pp = (pp|pp))
//! ```
//!
//! so the method needs `h_pp`, `J_pq` and `K_pq` and nothing else
//! ([`PairInts`]). The orbital gradient needs two more `n^3` blocks
//! ([`GradBlocks`]).
//!
//! # Amplitude equations (derived here, checked against a determinant-space oracle)
//!
//! `e^T|0>` has the coefficient `t_ia` on `|Phi_i^a>` and
//! `t_ia t_jb + t_ib t_ja` on the pair-double `i,j -> a,b`. Projecting
//! `H e^T|0> = E e^T|0>` on `<Phi_i^a|` gives (sums over occupied `j`, virtual
//! `b`; the hard-core `P^2 = 0` is why `j != i`, `b != a` appear)
//!
//! ```text
//! R_ia = K_ia + Delta_ia t_ia + sum_{b!=a} K_ab t_ib + sum_{j!=i} K_ij t_ja
//!        + sum_{j!=i, b!=a} K_jb t_ib t_ja
//!        - t_ia [ K_ia t_ia + sum_{b!=a} K_ib t_ib + sum_{j!=i} K_ja t_ja ]
//! Delta_ia = 2h_aa + J_aa - 2h_ii - J_ii
//!          + sum_{k!=i occ} [ 4J_ak - 2K_ak - 4J_ik + 2K_ik ]
//! E = E_ref + sum_ia K_ia t_ia
//! ```
//!
//! The Jacobian is analytic and dense (`no*nv` square, tiny: 147 for N2/cc-pVDZ),
//! so the amplitudes are solved by damped Newton and the Lambda equations are
//! one linear solve `J^T lambda = -K`.
//!
//! # RDMs are derivatives of the Lagrangian
//!
//! `L = E + sum_ia lambda_ia R_ia` is linear in `h_pp`, `J_pq`, `K_pq`, so its
//! derivatives with respect to them ARE the seniority-zero 1- and 2-RDM
//! ([`PairRdm`]); the closed forms are in [`pccd_rdm`]. Only the diagonal
//! `gamma_pp`, the density-density block `Gamma_ppqq` and the pair block
//! `Gamma_pqpq + Gamma_pqqp` are nonzero. Since `L` is stationary in `t` and
//! `lambda`, `dE/dkappa = dL/dkappa` at fixed `t, lambda`, which gives the
//! orbital gradient `g_tp = 2 (F_tp - F_pt)` with the generalised Fock
//! matrix of those RDMs ([`orbital_gradient`]).
//!
//! # Orbital optimisation
//!
//! All `n(n-1)/2` rotations are nonredundant (the pCCD energy is invariant to
//! nothing but a phase, in particular NOT to occupied-occupied or
//! virtual-virtual rotations). [`optimize_orbitals`] takes BFGS steps in
//! `kappa`, starting from an analytic diagonal Hessian ([`approx_hessian_diag`]),
//! rotates `C <- C exp(kappa)` and backtracks on the (re-solved) energy.
//! The same driver optimises DOCI orbitals (oo-DOCI, the exact seniority-zero
//! reference for oo-pCCD) with the DOCI RDMs.
//!
//! # What this is not
//!
//! pCCD is not variational and not size-consistent in general beyond what its
//! pair structure gives; it has no dynamic correlation (no seniority-2 and
//! higher). Energies are for comparison with DOCI/CAS references of bond
//! breaking, not chemical accuracy. All electrons are correlated (no frozen
//! core), orbitals are real, the reference is closed-shell RHF-like (the first
//! `no` orbitals are occupied).

use crate::casscf::expm_antisymmetric;
use crate::strings::enumerate_strings;
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::oneelectron::hcore_ecp;
use ndarray::{Array1, Array2};
use ndarray_linalg::{Eigh, Solve, UPLO};

/// Deliberate bugs for the negative controls in `tests/pccd.rs`. Never used
/// outside the `*_mutated` entry points.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mutation {
    /// The real code.
    None,
    /// Drop the quadratic `K_jb t_ib t_ja` term.
    DropQuadratic,
    /// Flip the sign of the virtual-virtual hopping `K_ab t_ib`.
    FlipHopping,
    /// Double the disconnected `t_ia S_ia` term.
    DoubleDisconnected,
    /// Drop the exchange part (`-2K`) of the diagonal `Delta_ia`.
    DropExchangeInDelta,
    /// Orbital gradient without the `K`-block term of the generalised Fock.
    GradDropK,
    /// Orbital gradient `2 F_tp` instead of `2 (F_tp - F_pt)`.
    GradNoTranspose,
    /// Orbital gradient with the overall factor 2 missing.
    GradHalve,
    /// Drop the `sum' lambda t t` term of the pair RDM block `dK_ia`.
    RdmDropCross,
}

// ----------------------------------------------------------------------
// Integrals
// ----------------------------------------------------------------------

/// AO-basis one-electron Hamiltonian and the dense AO ERI block `(mn|ls)`
/// (row-major `nbas^4`), plus the nuclear repulsion. Memory: one `nbas^4`
/// block, held for the life of the struct.
pub struct AoIntegrals {
    nbas: usize,
    h: Array2<f64>,
    eri: Vec<f64>,
    e_nuc: f64,
}

impl AoIntegrals {
    /// Build `h = T + V_nuc (+ ECP)` and the exact dense ERIs of `prep`.
    /// Refuses (does not allocate) when `nbas^4` exceeds the memory budget.
    pub fn build(
        mol: &Molecule,
        prep: &PreparedBasis,
        memory_budget_bytes: Option<usize>,
    ) -> Result<Self, FerricError> {
        let nbas = prep.nbasis();
        ferric_core::memory::check_alloc(
            &format!("pCCD dense AO ERIs (nbas={nbas}, nbas^4 f64)"),
            nbas.saturating_pow(4).saturating_mul(8),
            ferric_core::memory::resolve_budget_bytes(memory_budget_bytes),
        )?;
        let h = hcore_ecp(prep, mol, prep.basis_set());
        let eri = crate::integrals::dense_ao_eri(prep)?;
        Self::from_parts(h, eri, mol.nuclear_repulsion())
    }

    /// From explicit arrays (`eri` is `nbas^4`, `(mn|ls)` row-major).
    pub fn from_parts(h: Array2<f64>, eri: Vec<f64>, e_nuc: f64) -> Result<Self, FerricError> {
        let nbas = h.nrows();
        if h.ncols() != nbas || eri.len() != nbas.pow(4) {
            return Err(FerricError::General(format!(
                "pCCD: h is {:?} and eri has {} elements, need square h and nbas^4",
                h.dim(),
                eri.len()
            )));
        }
        Ok(AoIntegrals {
            nbas,
            h,
            eri,
            e_nuc,
        })
    }

    /// Number of AOs.
    pub fn nbas(&self) -> usize {
        self.nbas
    }

    /// Nuclear repulsion energy (Ha).
    pub fn e_nuc(&self) -> f64 {
        self.e_nuc
    }

    /// AO core Hamiltonian.
    pub fn h(&self) -> &Array2<f64> {
        &self.h
    }

    /// Dense AO ERI block `(mn|ls)` as a flat `nbas^4` slice.
    pub fn eri(&self) -> &[f64] {
        &self.eri
    }
}

/// The only integrals the pair energy and amplitude equations read.
#[derive(Debug, Clone)]
pub struct PairInts {
    /// Number of orbitals.
    pub n: usize,
    /// Nuclear repulsion (Ha).
    pub e_nuc: f64,
    /// `h_pp`.
    pub h: Vec<f64>,
    /// `J_pq = (pp|qq)`.
    pub j: Array2<f64>,
    /// `K_pq = (pq|pq)`; the diagonal is `(pp|pp)`.
    pub k: Array2<f64>,
}

/// The extra `n^3` blocks and the full `h` the orbital gradient reads.
#[derive(Debug, Clone)]
pub struct GradBlocks {
    /// `h_pq` over all MOs.
    pub h_mo: Array2<f64>,
    /// `(tp|uu)` at `[(t*n+p)*n+u]`.
    pub a: Vec<f64>,
    /// `(tq|pq)` at `[(t*n+p)*n+q]`.
    pub b: Vec<f64>,
}

/// Transform to the MO basis `c` (`nbas x n`, orthonormal in the AO metric):
/// the pair integrals and the gradient blocks, in `O(n nbas^4)`.
pub fn transform(ao: &AoIntegrals, c: &Array2<f64>) -> (PairInts, GradBlocks) {
    let nb = ao.nbas;
    let n = c.ncols();
    assert_eq!(c.nrows(), nb, "orbital matrix must be nbas x n");
    let nb2 = nb * nb;
    let g = ndarray::ArrayView2::from_shape((nb2, nb2), &ao.eri).expect("nbas^4 block");

    // D[u, mn] = C[m,u] C[n,u]; W[u, mn] = (mn|uu).
    let mut d = Array2::<f64>::zeros((n, nb2));
    for u in 0..n {
        for m in 0..nb {
            for nn in 0..nb {
                d[(u, m * nb + nn)] = c[(m, u)] * c[(nn, u)];
            }
        }
    }
    let w = d.dot(&g);
    let mut a = vec![0.0; n * n * n];
    for u in 0..n {
        let wu = w
            .row(u)
            .to_owned()
            .into_shape_with_order((nb, nb))
            .expect("reshape");
        let x = c.t().dot(&wu).dot(c);
        for t in 0..n {
            for p in 0..n {
                a[(t * n + p) * n + u] = x[(t, p)];
            }
        }
    }

    // T1[(m n l), q] = sum_s (mn|ls) C[s,q]; M_q[m,l] = sum_n T1[(m n l),q] C[n,q].
    let g3 = ndarray::ArrayView2::from_shape((nb2 * nb, nb), &ao.eri).expect("nbas^4 block");
    let t1 = g3.dot(c);
    let mut b = vec![0.0; n * n * n];
    for q in 0..n {
        let mut mq = Array2::<f64>::zeros((nb, nb));
        for m in 0..nb {
            for nn in 0..nb {
                let cnq = c[(nn, q)];
                for l in 0..nb {
                    mq[(m, l)] += t1[((m * nb + nn) * nb + l, q)] * cnq;
                }
            }
        }
        let x = c.t().dot(&mq).dot(c);
        for t in 0..n {
            for p in 0..n {
                b[(t * n + p) * n + q] = x[(t, p)];
            }
        }
    }

    let h_mo = c.t().dot(&ao.h).dot(c);
    let mut j = Array2::<f64>::zeros((n, n));
    let mut k = Array2::<f64>::zeros((n, n));
    for p in 0..n {
        for q in 0..n {
            j[(p, q)] = a[(p * n + p) * n + q];
            k[(p, q)] = b[(p * n + p) * n + q];
        }
    }
    let h = (0..n).map(|p| h_mo[(p, p)]).collect();
    (
        PairInts {
            n,
            e_nuc: ao.e_nuc,
            h,
            j,
            k,
        },
        GradBlocks { h_mo, a, b },
    )
}

/// Reference (RHF-determinant) energy of the first `no` orbitals.
pub fn reference_energy(ints: &PairInts, no: usize) -> f64 {
    let mut e = ints.e_nuc;
    for i in 0..no {
        e += 2.0 * ints.h[i] + ints.k[(i, i)];
        for j in 0..i {
            e += 4.0 * ints.j[(i, j)] - 2.0 * ints.k[(i, j)];
        }
    }
    e
}

// ----------------------------------------------------------------------
// Amplitude and Lambda equations
// ----------------------------------------------------------------------

/// Diagonal energy `Delta_ia` of moving the pair `i -> a`.
fn delta(ints: &PairInts, no: usize, i: usize, a: usize, mu: Mutation) -> f64 {
    let (j, k) = (&ints.j, &ints.k);
    let mut d = 2.0 * ints.h[a] + k[(a, a)] - 2.0 * ints.h[i] - k[(i, i)];
    let x = if mu == Mutation::DropExchangeInDelta {
        0.0
    } else {
        1.0
    };
    for kk in 0..no {
        if kk != i {
            d += 4.0 * j[(a, kk)] - 2.0 * x * k[(a, kk)] - 4.0 * j[(i, kk)] + 2.0 * x * k[(i, kk)];
        }
    }
    d
}

/// `r_i = sum_b K_ib t_ib`, `c_a = sum_j K_ja t_ja`.
fn row_col_sums(ints: &PairInts, no: usize, t: &Array2<f64>) -> (Vec<f64>, Vec<f64>) {
    let nv = t.ncols();
    let mut r = vec![0.0; no];
    let mut c = vec![0.0; nv];
    for i in 0..no {
        for a in 0..nv {
            let v = ints.k[(i, no + a)] * t[(i, a)];
            r[i] += v;
            c[a] += v;
        }
    }
    (r, c)
}

fn residual_impl(ints: &PairInts, no: usize, t: &Array2<f64>, mu: Mutation) -> Array2<f64> {
    let nv = ints.n - no;
    let k = &ints.k;
    let (r, c) = row_col_sums(ints, no, t);
    // m[b][a] = sum_j K_jb t_ja
    let mut m = Array2::<f64>::zeros((nv, nv));
    for b in 0..nv {
        for a in 0..nv {
            for j in 0..no {
                m[(b, a)] += k[(j, no + b)] * t[(j, a)];
            }
        }
    }
    let mut res = Array2::<f64>::zeros((no, nv));
    for i in 0..no {
        for a in 0..nv {
            let tia = t[(i, a)];
            let kia = k[(i, no + a)];
            let mut v = kia + delta(ints, no, i, no + a, mu) * tia;
            // sum_{b != a} K_ab t_ib
            let mut hop_v = 0.0;
            for b in 0..nv {
                if b != a {
                    hop_v += k[(no + a, no + b)] * t[(i, b)];
                }
            }
            v += if mu == Mutation::FlipHopping {
                -hop_v
            } else {
                hop_v
            };
            // sum_{j != i} K_ij t_ja
            for j in 0..no {
                if j != i {
                    v += k[(i, j)] * t[(j, a)];
                }
            }
            // sum_{j != i, b != a} K_jb t_ib t_ja = full - t r_i - t c_a + K_ia t^2
            if mu != Mutation::DropQuadratic {
                let mut full = 0.0;
                for b in 0..nv {
                    full += t[(i, b)] * m[(b, a)];
                }
                v += full - tia * r[i] - tia * c[a] + kia * tia * tia;
            }
            let s = r[i] + c[a] - kia * tia;
            let disc = tia * s;
            v -= if mu == Mutation::DoubleDisconnected {
                2.0 * disc
            } else {
                disc
            };
            res[(i, a)] = v;
        }
    }
    res
}

/// The pCCD residual `R_ia` (zero at the amplitudes).
pub fn residual(ints: &PairInts, no: usize, t: &Array2<f64>) -> Array2<f64> {
    residual_impl(ints, no, t, Mutation::None)
}

/// [`residual`] with a deliberate bug, for the negative controls.
#[doc(hidden)]
pub fn residual_mutated(ints: &PairInts, no: usize, t: &Array2<f64>, mu: Mutation) -> Array2<f64> {
    residual_impl(ints, no, t, mu)
}

/// Analytic Jacobian `dR_ia / dt_jb` as a `(no*nv)` square matrix, row
/// `i*nv + a`, column `j*nv + b`.
pub fn jacobian(ints: &PairInts, no: usize, t: &Array2<f64>) -> Array2<f64> {
    let nv = ints.n - no;
    let k = &ints.k;
    let (r, c) = row_col_sums(ints, no, t);
    let mut m = Array2::<f64>::zeros((nv, nv)); // m[b][a] = sum_j K_jb t_ja
    let mut nn = Array2::<f64>::zeros((no, no)); // nn[j][i] = sum_b K_jb t_ib
    for b in 0..nv {
        for a in 0..nv {
            for j in 0..no {
                m[(b, a)] += k[(j, no + b)] * t[(j, a)];
            }
        }
    }
    for j in 0..no {
        for i in 0..no {
            for b in 0..nv {
                nn[(j, i)] += k[(j, no + b)] * t[(i, b)];
            }
        }
    }
    let dim = no * nv;
    let mut jac = Array2::<f64>::zeros((dim, dim));
    for i in 0..no {
        for a in 0..nv {
            let row = i * nv + a;
            let tia = t[(i, a)];
            let kia = k[(i, no + a)];
            let s = r[i] + c[a] - kia * tia;
            jac[(row, row)] = delta(ints, no, i, no + a, Mutation::None) - s - tia * kia;
            for b in 0..nv {
                if b != a {
                    jac[(row, i * nv + b)] =
                        k[(no + a, no + b)] + m[(b, a)] - 2.0 * k[(i, no + b)] * tia;
                }
            }
            for j in 0..no {
                if j != i {
                    jac[(row, j * nv + a)] = k[(i, j)] + nn[(j, i)] - 2.0 * k[(j, no + a)] * tia;
                }
            }
        }
    }
    jac
}

fn flat(x: &Array2<f64>) -> Array1<f64> {
    Array1::from_iter(x.iter().copied())
}

fn unflat(x: &Array1<f64>, no: usize, nv: usize) -> Array2<f64> {
    Array2::from_shape_vec((no, nv), x.to_vec()).expect("shape")
}

/// Converged amplitudes and how they were reached.
#[derive(Debug, Clone)]
pub struct Amplitudes {
    /// `t_ia`, `no x nv`.
    pub t: Array2<f64>,
    /// Newton iterations taken.
    pub iterations: usize,
    /// `max |R_ia|` at exit.
    pub residual: f64,
}

/// Solve `R(t) = 0` by Newton with backtracking on `|R|`. `guess` is used
/// as given (a warm start); otherwise `t = -K/Delta` with `|Delta|` floored
/// at 0.2 Ha (the MP2-like start, safe for near-degenerate pairs).
pub fn solve_amplitudes(
    ints: &PairInts,
    no: usize,
    guess: Option<&Array2<f64>>,
    conv: f64,
    max_iter: usize,
) -> Result<Amplitudes, FerricError> {
    let nv = ints.n - no;
    if no == 0 || nv == 0 {
        return Ok(Amplitudes {
            t: Array2::zeros((no, nv)),
            iterations: 0,
            residual: 0.0,
        });
    }
    let mut t = match guess {
        Some(g) => g.clone(),
        None => {
            let mut t0 = Array2::<f64>::zeros((no, nv));
            for i in 0..no {
                for a in 0..nv {
                    let d = delta(ints, no, i, no + a, Mutation::None).max(0.2);
                    t0[(i, a)] = -ints.k[(i, no + a)] / d;
                }
            }
            t0
        }
    };
    let maxabs = |x: &Array2<f64>| x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let mut res = residual(ints, no, &t);
    let mut rn = maxabs(&res);
    for it in 0..max_iter {
        if rn < conv {
            return Ok(Amplitudes {
                t,
                iterations: it,
                residual: rn,
            });
        }
        let jac = jacobian(ints, no, &t);
        let step = jac
            .solve(&(-flat(&res)))
            .map_err(|e| FerricError::General(format!("pCCD: Jacobian solve failed: {e}")))?;
        let step = unflat(&step, no, nv);
        let mut alpha = 1.0;
        let mut accepted = false;
        for _ in 0..8 {
            let trial = &t + &(alpha * &step);
            let rt = residual(ints, no, &trial);
            let rtn = maxabs(&rt);
            if rtn < rn * (1.0 - 1e-4 * alpha) || rtn < conv {
                t = trial;
                res = rt;
                rn = rtn;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            // Newton stalled in a non-descent region: take the full step once
            // (a quadratically convergent step may need to climb first).
            t = &t + &step;
            res = residual(ints, no, &t);
            rn = maxabs(&res);
        }
        if !rn.is_finite() {
            return Err(FerricError::Convergence(
                "pCCD: amplitudes diverged (non-finite residual)".into(),
            ));
        }
    }
    if rn < conv {
        return Ok(Amplitudes {
            t,
            iterations: max_iter,
            residual: rn,
        });
    }
    Err(FerricError::Convergence(format!(
        "pCCD amplitudes: max |R| = {rn:.2e} after {max_iter} Newton iterations"
    )))
}

/// pCCD energy `E_ref + sum_ia K_ia t_ia`.
pub fn pccd_energy(ints: &PairInts, no: usize, t: &Array2<f64>) -> f64 {
    let mut e = reference_energy(ints, no);
    for i in 0..no {
        for a in 0..t.ncols() {
            e += ints.k[(i, no + a)] * t[(i, a)];
        }
    }
    e
}

/// Solve the Lambda equations `J^T lambda = -K_ov` at converged `t`.
pub fn solve_lambda(
    ints: &PairInts,
    no: usize,
    t: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    let nv = ints.n - no;
    if no == 0 || nv == 0 {
        return Ok(Array2::zeros((no, nv)));
    }
    let jac = jacobian(ints, no, t);
    let mut rhs = Array1::<f64>::zeros(no * nv);
    for i in 0..no {
        for a in 0..nv {
            rhs[i * nv + a] = -ints.k[(i, no + a)];
        }
    }
    let lam = jac
        .t()
        .to_owned()
        .solve(&rhs)
        .map_err(|e| FerricError::General(format!("pCCD: Lambda solve failed: {e}")))?;
    Ok(unflat(&lam, no, nv))
}

/// The explicit Lagrangian `E + sum lambda R` (any `t`, `lambda`).
pub fn lagrangian(ints: &PairInts, no: usize, t: &Array2<f64>, lam: &Array2<f64>) -> f64 {
    let r = residual(ints, no, t);
    pccd_energy(ints, no, t) + (lam * &r).sum()
}

// ----------------------------------------------------------------------
// RDMs
// ----------------------------------------------------------------------

/// Seniority-zero reduced density matrices as derivatives of the energy
/// functional with respect to the integrals it reads.
///
/// `E = e_nuc + sum_p gamma_p h_pp + sum_p d_jpp_p (pp|pp)
///        + sum_{p<q} (d_j_pq (pp|qq) + d_k_pq (pq|pq))`.
///
/// In terms of spin-summed `Gamma_pqrs = sum <a^+_{p s} a^+_{r s'} a_{s' s} a_{q s}>`:
/// `gamma_pp` is the 1-RDM diagonal, `Gamma_pppp = 2 d_jpp_p`,
/// `Gamma_ppqq = d_j_pq` and `Gamma_pqpq + Gamma_pqqp = d_k_pq`.
#[derive(Debug, Clone)]
pub struct PairRdm {
    /// 1-RDM diagonal (electron occupation of each orbital, spin-summed).
    pub gamma: Vec<f64>,
    /// Weight of `(pp|pp)`.
    pub d_jpp: Vec<f64>,
    /// Symmetric, zero diagonal: weight of `(pp|qq)` per unordered pair.
    pub d_j: Array2<f64>,
    /// Symmetric, zero diagonal: weight of `(pq|pq)` per unordered pair.
    pub d_k: Array2<f64>,
}

impl PairRdm {
    /// `sum_p gamma_p`: the electron count (exact for any `lambda`).
    pub fn trace_1(&self) -> f64 {
        self.gamma.iter().sum()
    }

    /// `sum_{pq} Gamma_ppqq` = `N(N-1)` for an N-electron state.
    pub fn trace_2(&self) -> f64 {
        let n = self.gamma.len();
        let mut s = 0.0;
        for p in 0..n {
            s += 2.0 * self.d_jpp[p];
            for q in 0..n {
                if q != p {
                    s += self.d_j[(p, q)];
                }
            }
        }
        s
    }

    /// `E = L` read from the RDMs and `ints`.
    pub fn energy(&self, ints: &PairInts) -> f64 {
        let n = ints.n;
        let mut e = ints.e_nuc;
        for p in 0..n {
            e += self.gamma[p] * ints.h[p] + self.d_jpp[p] * ints.k[(p, p)];
            for q in 0..p {
                e += self.d_j[(p, q)] * ints.j[(p, q)] + self.d_k[(p, q)] * ints.k[(p, q)];
            }
        }
        e
    }
}

/// pCCD 1- and 2-RDM (Lagrangian form) from `t` and `lambda`.
pub fn pccd_rdm(no: usize, t: &Array2<f64>, lam: &Array2<f64>) -> PairRdm {
    pccd_rdm_impl(no, t, lam, Mutation::None)
}

/// [`pccd_rdm`] with a deliberate bug, for the negative controls.
#[doc(hidden)]
pub fn pccd_rdm_mutated(no: usize, t: &Array2<f64>, lam: &Array2<f64>, mu: Mutation) -> PairRdm {
    pccd_rdm_impl(no, t, lam, mu)
}

fn pccd_rdm_impl(no: usize, t: &Array2<f64>, lam: &Array2<f64>, mu: Mutation) -> PairRdm {
    let nv = t.ncols();
    let n = no + nv;
    let mut xo = vec![0.0; no]; // x_i = sum_a lambda_ia t_ia
    let mut xv = vec![0.0; nv]; // x_a = sum_i lambda_ia t_ia
    for i in 0..no {
        for a in 0..nv {
            let m = lam[(i, a)] * t[(i, a)];
            xo[i] += m;
            xv[a] += m;
        }
    }
    let mut gamma = vec![0.0; n];
    let mut d_jpp = vec![0.0; n];
    for i in 0..no {
        gamma[i] = 2.0 * (1.0 - xo[i]);
        d_jpp[i] = 1.0 - xo[i];
    }
    for a in 0..nv {
        gamma[no + a] = 2.0 * xv[a];
        d_jpp[no + a] = xv[a];
    }
    let mut d_j = Array2::<f64>::zeros((n, n));
    let mut d_k = Array2::<f64>::zeros((n, n));
    let set = |m: &mut Array2<f64>, p: usize, q: usize, v: f64| {
        m[(p, q)] = v;
        m[(q, p)] = v;
    };
    // lt[i][j] = sum_a lambda_ia t_ja ; tl[a][b] = sum_i t_ia lambda_ib
    let mut lt = Array2::<f64>::zeros((no, no));
    let mut lam_t_vv = Array2::<f64>::zeros((nv, nv)); // sum_i lambda_ia t_ib
    for i in 0..no {
        for j in 0..no {
            for a in 0..nv {
                lt[(i, j)] += lam[(i, a)] * t[(j, a)];
            }
        }
        for a in 0..nv {
            for b in 0..nv {
                lam_t_vv[(a, b)] += lam[(i, a)] * t[(i, b)];
            }
        }
    }
    for i in 0..no {
        for j in 0..i {
            set(&mut d_j, i, j, 4.0 * (1.0 - xo[i] - xo[j]));
            set(
                &mut d_k,
                i,
                j,
                -2.0 + 2.0 * (xo[i] + xo[j]) + lt[(i, j)] + lt[(j, i)],
            );
        }
    }
    for a in 0..nv {
        for b in 0..a {
            set(
                &mut d_k,
                no + a,
                no + b,
                lam_t_vv[(a, b)] + lam_t_vv[(b, a)],
            );
        }
    }
    // P[a][a'] = sum_i' t_i'a lambda_i'a'
    let mut p = Array2::<f64>::zeros((nv, nv));
    for a in 0..nv {
        for a2 in 0..nv {
            for i in 0..no {
                p[(a, a2)] += t[(i, a)] * lam[(i, a2)];
            }
        }
    }
    for i in 0..no {
        for a in 0..nv {
            let tia = t[(i, a)];
            let mut full = 0.0;
            for a2 in 0..nv {
                full += p[(a, a2)] * t[(i, a2)];
            }
            let m = lam[(i, a)] * tia;
            let cross = full - tia * xo[i] - tia * xv[a] + m * tia;
            set(&mut d_j, i, no + a, 4.0 * (xv[a] - m));
            let mut v = tia + lam[(i, a)] - 2.0 * (xv[a] - m) - tia * xo[i] - tia * (xv[a] - m);
            if mu != Mutation::RdmDropCross {
                v += cross;
            }
            set(&mut d_k, i, no + a, v);
        }
    }
    PairRdm {
        gamma,
        d_jpp,
        d_j,
        d_k,
    }
}

// ----------------------------------------------------------------------
// Orbital gradient and Hessian
// ----------------------------------------------------------------------

/// Index pairs `(t, p)` with `t > p` of the rotation vector, in the order
/// `(1,0), (2,0), (2,1), (3,0) ...`.
pub fn rotation_pairs(n: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::with_capacity(n * (n.saturating_sub(1)) / 2);
    for t in 1..n {
        for p in 0..t {
            v.push((t, p));
        }
    }
    v
}

/// Generalised Fock matrix `F_tp = h_tp gamma_p + sum_u (tp|uu) Gamma_ppuu
/// + sum_{q!=p} (tq|pq) d_k_pq` of the pair RDMs.
pub fn generalized_fock(blocks: &GradBlocks, rdm: &PairRdm, mu: Mutation) -> Array2<f64> {
    let n = rdm.gamma.len();
    let mut f = Array2::<f64>::zeros((n, n));
    for t in 0..n {
        for p in 0..n {
            let mut v = blocks.h_mo[(t, p)] * rdm.gamma[p];
            for u in 0..n {
                let g = if u == p {
                    2.0 * rdm.d_jpp[p]
                } else {
                    rdm.d_j[(p, u)]
                };
                v += blocks.a[(t * n + p) * n + u] * g;
            }
            if mu != Mutation::GradDropK {
                for q in 0..n {
                    if q != p {
                        v += blocks.b[(t * n + p) * n + q] * rdm.d_k[(p, q)];
                    }
                }
            }
            f[(t, p)] = v;
        }
    }
    f
}

/// Orbital gradient `dE/dkappa_tp = 2 (F_tp - F_pt)` for `C <- C exp(kappa)`,
/// over [`rotation_pairs`].
pub fn orbital_gradient(blocks: &GradBlocks, rdm: &PairRdm) -> Vec<f64> {
    orbital_gradient_impl(blocks, rdm, Mutation::None)
}

/// [`orbital_gradient`] with a deliberate bug, for the negative controls.
#[doc(hidden)]
pub fn orbital_gradient_mutated(blocks: &GradBlocks, rdm: &PairRdm, mu: Mutation) -> Vec<f64> {
    orbital_gradient_impl(blocks, rdm, mu)
}

fn orbital_gradient_impl(blocks: &GradBlocks, rdm: &PairRdm, mu: Mutation) -> Vec<f64> {
    let f = generalized_fock(blocks, rdm, mu);
    rotation_pairs(rdm.gamma.len())
        .into_iter()
        .map(|(t, p)| match mu {
            Mutation::GradNoTranspose => 2.0 * f[(t, p)],
            Mutation::GradHalve => f[(t, p)] - f[(p, t)],
            _ => 2.0 * (f[(t, p)] - f[(p, t)]),
        })
        .collect()
}

/// Approximate diagonal orbital Hessian (analytic, positive): for a rotation
/// `(t, p)` the RHF form `2 |gamma_t - gamma_p| |f_tt - f_pp|` with `f` the
/// occupied-orbital Fock diagonal `h_pp + sum_k (2J_pk - K_pk)`, floored at
/// `floor`. Exact for RHF o-v rotations to the two-electron response; a
/// scaling for the BFGS start, not a Hessian.
pub fn approx_hessian_diag(ints: &PairInts, no: usize, rdm: &PairRdm, floor: f64) -> Vec<f64> {
    let n = ints.n;
    let f: Vec<f64> = (0..n)
        .map(|p| {
            let mut v = ints.h[p];
            for k in 0..no {
                v += 2.0 * ints.j[(p, k)] - ints.k[(p, k)];
            }
            v
        })
        .collect();
    rotation_pairs(n)
        .into_iter()
        .map(|(t, p)| {
            let h = 2.0 * (rdm.gamma[t] - rdm.gamma[p]).abs() * (f[t] - f[p]).abs();
            h.max(floor)
        })
        .collect()
}

/// Orbitals `c` made orthonormal in the metric `s` by Loewdin
/// orthogonalisation, `c (c^T s c)^(-1/2)`: the starting orbitals of the
/// next point of a potential-energy curve from the previous point's optimised
/// ones (same AO basis, new geometry).
pub fn orthonormalize(c: &Array2<f64>, s: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
    let m = c.t().dot(s).dot(c);
    let (w, v) = m
        .eigh(UPLO::Lower)
        .map_err(|e| FerricError::General(format!("pCCD: overlap eigensolve failed: {e}")))?;
    if w[0] < 1e-8 {
        return Err(FerricError::General(format!(
            "pCCD: orbitals are linearly dependent in the new metric (smallest overlap eigenvalue {:.1e})",
            w[0]
        )));
    }
    let inv_sqrt = Array2::from_diag(&w.mapv(|x| 1.0 / x.sqrt()));
    Ok(c.dot(&v.dot(&inv_sqrt).dot(&v.t())))
}

/// `C exp(kappa)` for the rotation vector `kappa` over [`rotation_pairs`]
/// (`kappa_tp` rotates orbital `p` towards `t`).
pub fn rotate(c: &Array2<f64>, kappa: &[f64]) -> Array2<f64> {
    let n = c.ncols();
    let mut k = Array2::<f64>::zeros((n, n));
    for (&(t, p), &v) in rotation_pairs(n).iter().zip(kappa) {
        k[(t, p)] = v;
        k[(p, t)] = -v;
    }
    c.dot(&expm_antisymmetric(&k))
}

// ----------------------------------------------------------------------
// DOCI (the seniority-zero CI that pCCD approximates)
// ----------------------------------------------------------------------

/// Dense seniority-zero CI over the `C(n, no)` pair configurations, in the
/// order of [`enumerate_strings`]`(n, no)` (bit `p` set = orbital `p` doubly
/// occupied).
pub struct DociResult {
    /// Total energy (Ha), nuclear repulsion included.
    pub energy: f64,
    /// Normalised ground-state coefficients over [`Self::configs`].
    pub vector: Vec<f64>,
    /// Occupation bitmasks.
    pub configs: Vec<u64>,
}

/// Largest DOCI dimension solved densely.
pub const MAX_DOCI_DIM: usize = 4000;

/// The DOCI Hamiltonian matrix (nuclear repulsion on the diagonal).
pub fn doci_hamiltonian(ints: &PairInts, no: usize) -> (Vec<u64>, Array2<f64>) {
    let n = ints.n;
    let configs = enumerate_strings(n, no);
    let dim = configs.len();
    let mut h = Array2::<f64>::zeros((dim, dim));
    for (x, &s) in configs.iter().enumerate() {
        let occ: Vec<usize> = (0..n).filter(|p| s >> p & 1 == 1).collect();
        let mut e = ints.e_nuc;
        for &p in &occ {
            e += 2.0 * ints.h[p] + ints.k[(p, p)];
            for &q in &occ {
                if q != p {
                    // ordered sum: (2J - K) per ordered pair
                    e += 2.0 * ints.j[(p, q)] - ints.k[(p, q)];
                }
            }
        }
        h[(x, x)] = e;
        for (y, &s2) in configs.iter().enumerate() {
            let d = s ^ s2;
            if d.count_ones() == 2 && (s & d).count_ones() == 1 {
                let p = d.trailing_zeros() as usize;
                let q = 63 - d.leading_zeros() as usize;
                h[(x, y)] = ints.k[(p, q)];
            }
        }
    }
    (configs, h)
}

/// Lowest DOCI state by dense diagonalisation.
pub fn doci_solve(ints: &PairInts, no: usize) -> Result<DociResult, FerricError> {
    let (configs, h) = doci_hamiltonian(ints, no);
    if configs.len() > MAX_DOCI_DIM {
        return Err(FerricError::General(format!(
            "DOCI: {} configurations exceed the dense limit {MAX_DOCI_DIM}",
            configs.len()
        )));
    }
    let (w, v) = h
        .eigh(UPLO::Lower)
        .map_err(|e| FerricError::General(format!("DOCI eigensolve failed: {e}")))?;
    let vec: Vec<f64> = v.column(0).to_vec();
    Ok(DociResult {
        energy: w[0],
        vector: vec,
        configs,
    })
}

/// DOCI RDMs in the same [`PairRdm`] form.
pub fn doci_rdm(res: &DociResult, n: usize) -> PairRdm {
    let mut np1 = vec![0.0; n];
    let mut npq = Array2::<f64>::zeros((n, n));
    let mut hop = Array2::<f64>::zeros((n, n)); // <P_p^+ P_q>
    let index: std::collections::HashMap<u64, usize> = res
        .configs
        .iter()
        .enumerate()
        .map(|(i, &s)| (s, i))
        .collect();
    for (x, &s) in res.configs.iter().enumerate() {
        let w = res.vector[x] * res.vector[x];
        for p in 0..n {
            if s >> p & 1 == 1 {
                np1[p] += w;
                for q in 0..n {
                    if q != p && s >> q & 1 == 1 {
                        npq[(p, q)] += w;
                    }
                }
            } else {
                for q in 0..n {
                    if s >> q & 1 == 1 {
                        // P_p^+ P_q moves the pair q -> p
                        let s2 = (s & !(1u64 << q)) | (1u64 << p);
                        hop[(p, q)] += res.vector[index[&s2]] * res.vector[x];
                    }
                }
            }
        }
    }
    let mut d_j = Array2::<f64>::zeros((n, n));
    let mut d_k = Array2::<f64>::zeros((n, n));
    for p in 0..n {
        for q in 0..n {
            if p != q {
                d_j[(p, q)] = 4.0 * npq[(p, q)];
                d_k[(p, q)] = hop[(p, q)] + hop[(q, p)] - 2.0 * npq[(p, q)];
            }
        }
    }
    PairRdm {
        gamma: np1.iter().map(|x| 2.0 * x).collect(),
        d_jpp: np1,
        d_j,
        d_k,
    }
}

// ----------------------------------------------------------------------
// Orbital optimisation
// ----------------------------------------------------------------------

/// Which seniority-zero wavefunction the orbitals are optimised for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairMethod {
    /// Pair coupled-cluster doubles.
    Pccd,
    /// Seniority-zero CI (dense; at most [`MAX_DOCI_DIM`] configurations).
    Doci,
}

/// Everything computed at one set of orbitals.
#[derive(Clone)]
pub struct PairPoint {
    /// Energy (Ha).
    pub energy: f64,
    /// Reference-determinant energy in these orbitals (Ha).
    pub e_ref: f64,
    /// Amplitudes (pCCD only; zeros for DOCI).
    pub t: Array2<f64>,
    /// Lambda (pCCD only).
    pub lambda: Array2<f64>,
    /// Newton iterations of the amplitude solve.
    pub amp_iterations: usize,
    /// The RDMs.
    pub rdm: PairRdm,
    /// Orbital gradient over [`rotation_pairs`].
    pub gradient: Vec<f64>,
    /// Integrals.
    pub ints: PairInts,
    /// Gradient blocks.
    pub blocks: GradBlocks,
}

/// Solve the method at orbitals `c` (`no` doubly occupied reference orbitals).
pub fn evaluate(
    ao: &AoIntegrals,
    c: &Array2<f64>,
    no: usize,
    method: PairMethod,
    guess: Option<&Array2<f64>>,
) -> Result<PairPoint, FerricError> {
    let (ints, blocks) = transform(ao, c);
    let nv = ints.n - no;
    let e_ref = reference_energy(&ints, no);
    let (energy, t, lambda, it, rdm) = match method {
        PairMethod::Pccd => {
            let amp = solve_amplitudes(&ints, no, guess, 1e-11, 100)?;
            let lam = solve_lambda(&ints, no, &amp.t)?;
            let rdm = pccd_rdm(no, &amp.t, &lam);
            (
                pccd_energy(&ints, no, &amp.t),
                amp.t,
                lam,
                amp.iterations,
                rdm,
            )
        }
        PairMethod::Doci => {
            let r = doci_solve(&ints, no)?;
            let rdm = doci_rdm(&r, ints.n);
            (
                r.energy,
                Array2::zeros((no, nv)),
                Array2::zeros((no, nv)),
                0,
                rdm,
            )
        }
    };
    let gradient = orbital_gradient(&blocks, &rdm);
    Ok(PairPoint {
        energy,
        e_ref,
        t,
        lambda,
        amp_iterations: it,
        rdm,
        gradient,
        ints,
        blocks,
    })
}

/// Settings of [`optimize_orbitals`].
#[derive(Debug, Clone)]
pub struct OoConfig {
    /// pCCD or DOCI.
    pub method: PairMethod,
    /// Maximum macro iterations.
    pub max_iter: usize,
    /// Converged when `max |g| < grad_tol`.
    pub grad_tol: f64,
    /// Largest `|kappa|` element of a step (rad).
    pub max_step: f64,
    /// Floor of the diagonal Hessian guess.
    pub hessian_floor: f64,
    /// A trial point whose amplitudes moved by more than this (max element)
    /// from the previous point's is on another branch of the amplitude
    /// equations and is rejected (pCCD only).
    pub max_t_jump: f64,
    /// pCCD only: fall back from BFGS descent to Newton steps on the gradient
    /// (finite-difference Hessian of the analytic gradient) from the best
    /// point seen if that point has `max |g|` below this and the descent then
    /// runs away (an amplitude above [`Self::t_alarm`]) or stalls; `0` =
    /// never. The pair energy is not variational, so its stationary points
    /// need not be minima and a descent method can leave one for an
    /// unphysical runaway (N2/cc-pVDZ at 2.8 A, measured); Newton on `g`
    /// converges to the stationary point whatever its index. Never used for
    /// DOCI, whose energy is variational and whose minimum is wanted.
    pub newton_switch: f64,
    /// `max |t_ia|` above which a pCCD descent is treated as a runaway.
    pub t_alarm: f64,
    /// Step of the finite-difference Hessian columns (rad).
    pub hessian_fd_step: f64,
    /// Start in Newton mode (a polish of orbitals that are already close).
    pub start_newton: bool,
    /// Energy-stability threshold of [`OoResult::energy_stable`] (Ha).
    pub energy_tol: f64,
}

impl Default for OoConfig {
    fn default() -> Self {
        OoConfig {
            method: PairMethod::Pccd,
            max_iter: 200,
            grad_tol: 1e-6,
            max_step: 0.2,
            hessian_floor: 0.1,
            max_t_jump: 2.0,
            newton_switch: 5e-2,
            t_alarm: 1.25,
            hessian_fd_step: 1e-4,
            start_newton: false,
            energy_tol: 1e-9,
        }
    }
}

/// Result of [`optimize_orbitals`].
#[derive(Clone)]
pub struct OoResult {
    /// Final energy (Ha).
    pub energy: f64,
    /// Energy at the starting orbitals (Ha).
    pub energy_start: f64,
    /// Optimised orbitals.
    pub c: Array2<f64>,
    /// Converged point.
    pub point: PairPoint,
    /// Macro iterations (gradient evaluations).
    pub iterations: usize,
    /// Energy evaluations including line-search trials.
    pub energy_evals: usize,
    /// Whether `max |g| < grad_tol` was reached.
    pub converged: bool,
    /// The energy changed by less than [`OoConfig::energy_tol`] over three
    /// consecutive iterations with `max |g| < 1e-2` (a flat valley: the
    /// energy is settled but the gradient criterion is not met).
    pub energy_stable: bool,
    /// `max |g|` at exit.
    pub grad_max: f64,
    /// One entry per macro iteration.
    pub history: Vec<OoIter>,
}

/// State at the start of one macro iteration of [`optimize_orbitals`].
#[derive(Debug, Clone, Copy)]
pub struct OoIter {
    /// Energy (Ha).
    pub energy: f64,
    /// `max |g|`.
    pub grad_max: f64,
    /// `max |t_ia|` (0 for DOCI).
    pub t_max: f64,
    /// Reference-determinant energy (Ha).
    pub e_ref: f64,
    /// Newton iterations of this point's amplitude solve.
    pub newton_iterations: usize,
}

/// Jacobian of the gradient map `kappa -> g(C exp(kappa))` at `kappa = 0`:
/// forward differences of the analytic total gradient (amplitudes and Lambda
/// re-solved at each displaced point). Its symmetric part is the orbital
/// Hessian (exactly, at a stationary point); the full matrix is what a Newton
/// iteration on `g = 0` needs, because away from stationarity the gradient
/// taken in the rotated frame differs from the fixed-frame one by a term
/// first order in `g`.
fn fd_jacobian(
    ao: &AoIntegrals,
    c: &Array2<f64>,
    no: usize,
    cfg: &OoConfig,
    pt: &PairPoint,
) -> Result<Array2<f64>, FerricError> {
    let nrot = pt.gradient.len();
    let h = cfg.hessian_fd_step;
    let mut jac = Array2::<f64>::zeros((nrot, nrot));
    for k in 0..nrot {
        let mut kap = vec![0.0; nrot];
        kap[k] = h;
        let p = evaluate(ao, &rotate(c, &kap), no, cfg.method, Some(&pt.t))?;
        for l in 0..nrot {
            jac[(l, k)] = (p.gradient[l] - pt.gradient[l]) / h;
        }
    }
    Ok(jac)
}

/// Levenberg-Marquardt Newton step for `g(kappa) = 0`:
/// `-(J^T J + mu)^-1 J^T g` with `mu = 1e-8`, which is the Newton step where
/// `J` is well conditioned and a bounded descent step on `|g|` where it is not
/// (a flat or exactly redundant direction), so the step cap and the `|g|`
/// merit test of the caller always have a descent direction to work with.
fn newton_step(jac: &Array2<f64>, g: &Array1<f64>) -> Result<Array1<f64>, FerricError> {
    let jtj = jac.t().dot(jac);
    let (w, v) = jtj
        .eigh(UPLO::Lower)
        .map_err(|e| FerricError::General(format!("pCCD: Jacobian eigensolve failed: {e}")))?;
    let proj = v.t().dot(&jac.t().dot(g));
    let mut c = Array1::<f64>::zeros(w.len());
    for k in 0..w.len() {
        c[k] = -proj[k] / (w[k].max(0.0) + 1e-8);
    }
    Ok(v.dot(&c))
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Orbital optimisation of pCCD or DOCI from the orbitals `c0` (columns:
/// the `no` occupied first). BFGS in `kappa` from [`approx_hessian_diag`],
/// step cap `max_step`, Armijo backtracking on the re-solved energy.
pub fn optimize_orbitals(
    ao: &AoIntegrals,
    c0: &Array2<f64>,
    no: usize,
    cfg: &OoConfig,
) -> Result<OoResult, FerricError> {
    optimize_orbitals_from(ao, c0, no, cfg, None)
}

/// [`optimize_orbitals`] with a starting amplitude guess `t0` for the first
/// point (a neighbouring geometry's amplitudes: it pins the branch of the
/// amplitude equations along a potential-energy curve).
pub fn optimize_orbitals_from(
    ao: &AoIntegrals,
    c0: &Array2<f64>,
    no: usize,
    cfg: &OoConfig,
    t0: Option<&Array2<f64>>,
) -> Result<OoResult, FerricError> {
    let mut c = c0.clone();
    let mut pt = evaluate(ao, &c, no, cfg.method, t0)?;
    let energy_start = pt.energy;
    let nrot = pt.gradient.len();
    let mut evals = 1usize;
    let mut history = Vec::new();
    let init_inv = |pt: &PairPoint| -> Array2<f64> {
        let hd = approx_hessian_diag(&pt.ints, no, &pt.rdm, cfg.hessian_floor);
        let mut m = Array2::<f64>::zeros((nrot, nrot));
        for (k, h) in hd.iter().enumerate() {
            m[(k, k)] = 1.0 / h;
        }
        m
    };
    let mut hinv = init_inv(&pt);
    let mut hinv_fresh = true;
    let gmax = |g: &[f64]| g.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let mut iterations = 0;
    let mut converged = false;
    let mut prev: Option<(Vec<f64>, Vec<f64>)> = None; // (step, gradient)
    let mut newton = cfg.start_newton;
    let mut stable_count = 0usize;
    let mut energy_stable = false;
    let mut best = (f64::INFINITY, c.clone(), pt.clone());
    for it in 0..cfg.max_iter {
        iterations = it + 1;
        let gm = gmax(&pt.gradient);
        history.push(OoIter {
            energy: pt.energy,
            grad_max: gm,
            t_max: pt.t.iter().fold(0.0f64, |m, x| m.max(x.abs())),
            e_ref: pt.e_ref,
            newton_iterations: pt.amp_iterations,
        });
        if gm < cfg.grad_tol {
            converged = true;
            break;
        }
        if history.len() >= 2 {
            let de = (history[history.len() - 1].energy - history[history.len() - 2].energy).abs();
            if de < cfg.energy_tol && gm < 1e-2 {
                stable_count += 1;
            } else {
                stable_count = 0;
            }
            if stable_count >= 3 {
                energy_stable = true;
                break;
            }
        }
        if let Some((s, g_old)) = prev.take() {
            let y: Vec<f64> = pt.gradient.iter().zip(&g_old).map(|(a, b)| a - b).collect();
            let sy: f64 = s.iter().zip(&y).map(|(a, b)| a * b).sum();
            let (sn, yn) = (norm(&s), norm(&y));
            // Scale-free curvature condition: a flat valley has tiny s and y.
            if sy > 1e-8 * sn * yn {
                // BFGS inverse-Hessian update.
                let hy = hinv.dot(&Array1::from(y.clone()));
                let yhy: f64 = y.iter().zip(hy.iter()).map(|(a, b)| a * b).sum();
                for r in 0..nrot {
                    for q in 0..nrot {
                        hinv[(r, q)] += (1.0 + yhy / sy) * s[r] * s[q] / sy
                            - (hy[r] * s[q] + s[r] * hy[q]) / sy;
                    }
                }
                hinv_fresh = false;
            }
        }
        if !newton && cfg.method == PairMethod::Pccd {
            let t_max = pt.t.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            if t_max <= cfg.t_alarm {
                if gm < best.0 {
                    best = (gm, c.clone(), pt.clone());
                }
            } else if best.0 < cfg.newton_switch {
                // Runaway: an amplitude above 1 means the reference determinant no
                // longer dominates that pair, the unphysical side of the amplitude
                // equations. Go back to the best near-stationary point.
                newton = true;
                c = best.1.clone();
                pt = best.2.clone();
                prev = None;
            }
        }
        let gm = gmax(&pt.gradient);
        let g = Array1::from(pt.gradient.clone());
        let mut step = if newton {
            let jac = fd_jacobian(ao, &c, no, cfg, &pt)?;
            evals += nrot;
            newton_step(&jac, &g)?
        } else {
            let mut st = -hinv.dot(&g);
            // Descent guard: reset to the diagonal guess if the BFGS direction climbs.
            if st.dot(&g) >= 0.0 {
                hinv = init_inv(&pt);
                hinv_fresh = true;
                st = -hinv.dot(&g);
            }
            st
        };
        let smax = step.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        if smax > cfg.max_step {
            step *= cfg.max_step / smax;
        }
        let slope = step.dot(&g);
        let mut alpha = 1.0;
        let mut next: Option<(Array2<f64>, PairPoint)> = None;
        for _ in 0..12 {
            let kap: Vec<f64> = step.iter().map(|v| alpha * v).collect();
            let ctry = rotate(&c, &kap);
            evals += 1;
            // Follow the amplitude branch: warm start only (a cold restart can
            // land on a distant root of the non-linear equations whose energy
            // is lower and unphysical), and refuse a point whose amplitudes
            // jumped.
            if let Ok(p) = evaluate(ao, &ctry, no, cfg.method, Some(&pt.t)) {
                let jump = (&p.t - &pt.t).iter().fold(0.0f64, |m, x| m.max(x.abs()));
                let ok = if newton {
                    // Stationary-point search: the merit function is |g|.
                    gmax(&p.gradient) < gm * (1.0 - 1e-4 * alpha)
                } else {
                    // 1e-13 Ha of slack: near convergence the decrease is below the
                    // energy's rounding and an exact Armijo test would reject good steps.
                    p.energy <= pt.energy + 1e-4 * alpha * slope + 1e-13
                };
                if jump <= cfg.max_t_jump && ok {
                    prev = if newton {
                        None
                    } else {
                        Some((kap, pt.gradient.clone()))
                    };
                    next = Some((ctry, p));
                    break;
                }
            }
            alpha *= 0.5;
        }
        match next {
            Some((cn, p)) => {
                c = cn;
                pt = p;
            }
            None => {
                if newton {
                    break;
                }
                if hinv_fresh {
                    // BFGS stalled from the diagonal guess: Newton from the best point
                    // if it was near-stationary, else stop.
                    if cfg.method == PairMethod::Pccd && best.0 < cfg.newton_switch {
                        newton = true;
                        c = best.1.clone();
                        pt = best.2.clone();
                        prev = None;
                        continue;
                    }
                    break;
                }
                hinv = init_inv(&pt);
                hinv_fresh = true;
            }
        }
    }
    let grad_max = gmax(&pt.gradient);
    if !converged && grad_max < cfg.grad_tol {
        converged = true;
    }
    Ok(OoResult {
        energy: pt.energy,
        energy_start,
        c,
        point: pt,
        iterations,
        energy_evals: evals,
        converged,
        energy_stable,
        grad_max,
        history,
    })
}
