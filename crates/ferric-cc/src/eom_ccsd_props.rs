//! Ground-to-excited transition properties of closed-shell EOM-CCSD singlets:
//! the CCSD Lambda equations, the left eigenvectors and the transition
//! dipoles.
//!
//! In the packed singlet coordinates of [`crate::eom_ccsd`], with
//! `A = H̄ − E_CC` and `η = ∂E_CC/∂t`:
//!
//! ```text
//! Lambda      Aᵀ λ = −η
//! left        Aᵀ l_k = ω_k l_k,    l_k · r_m = δ_km
//! <0~|V|k>    ∂(E_V + λ·Ω_V)/∂t · r_k + z·Ω_V1 − (λ·r_k)(λ·Ω_V)
//! <k~|V|0>    l_k · Ω_V
//! ```
//!
//! `<0~| = <0|(1+Λ)e^{−T}` and `<k~| = <0|L_k e^{−T}`. `E_V` and `Ω_V` are the
//! CC energy and residual of a one-electron operator `V`, both linear in `V`
//! (`omega_v`). `z_ia = <0|Λ₂R₁|Φ_i^a>` (`z_singles`). The last term of
//! `<0~|V|k>` is what is left of the reference component `r0 = −λ·r_k` of
//! `R_k`. Every dot is over the packed vectors.
//!
//! The oscillator strength is
//! `f_k = (2/3) ω_k Σ_x <0~|x|k> <k~|x|0>`. The two moments differ, since
//! EOM-CCSD is not Hermitian, and each depends on the normalisation of the
//! vectors; only their product is physical. In a degenerate set the single
//! vectors are arbitrary and only the summed `f` is determined.
//!
//! The Lambda density is unrelaxed: the orbitals do not respond to `V`.
//! `scripts/prototypes/eom_ccsd_props_proto.py` checks these formulas against
//! an operator construction in the determinant space, and against full CI for
//! two electrons.

use crate::eom_ccsd::{
    ein, pack, perm, theta_of, unconverged, unpack, vector_by_vector, EomCcsdOperator,
};
use crate::eom_ccsd_left::pack_adjoint;
use ferric_core::davidson::{guess_indices, guess_vectors, DavidsonSettings, POSITIVE_ROOT};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::oneelectron;
use ferric_solve::{
    davidson_nonsymmetric_from, gmres, nonsymmetric_space, GmresOptions, NonsymmetricOptions,
    Olsen, Outcome,
};
use ferric_tensors::store::Tier;
use ndarray::{Array1, Array2, Array4, ArrayD, ArrayView1, Ix2, Ix4, IxDyn};
use ndarray_linalg::Inverse;

/// Roots solved beyond those asked for when properties are on, so that a
/// degenerate set cut by `n_roots` is complete for the biorthonormalisation.
pub(crate) const PROPERTY_PAD: usize = 4;

/// Right roots closer than this (Hartree) form one degenerate set.
const DEGENERATE: f64 = 1e-5;

/// Krylov vectors between restarts of the Lambda solve.
const LAMBDA_RESTART: usize = 30;

/// Relative residual `‖Aᵀλ + η‖ / ‖η‖` of the Lambda solve.
const LAMBDA_RTOL: f64 = 1e-10;

/// Krylov vectors of the Lambda solve in total.
const LAMBDA_MAX_ITER: usize = 300;

/// Packed vectors the property solve holds beside the operator: the right and
/// left roots with the padding, the left solve's extra start block, the Lambda
/// Krylov basis, `λ`, `η` and the diagonal.
pub(crate) fn property_vectors(n_solve: usize) -> usize {
    n_solve.saturating_mul(6).saturating_add(LAMBDA_RESTART + 6)
}

/// The transition properties of the roots of an EOM-CCSD singlet solve, in the
/// order of its excitation energies. Dipoles are in atomic units about the
/// origin `(0, 0, 0)`, and are those of the electron position `r`.
#[derive(Debug, Clone)]
pub struct EomCcsdProperties {
    /// `f = (2/3) ω Σ_x <0~|x|n><n~|x|0>` per root (length gauge).
    pub oscillator_strengths: Vec<f64>,
    /// `<0~|r|n>` per root: the Lambda ground state bra, the excited ket.
    pub transition_dipoles: Vec<[f64; 3]>,
    /// `<n~|r|0>` per root: the left excited bra, the CC ground state ket.
    pub transition_dipoles_left: Vec<[f64; 3]>,
    /// Singles part of each left vector, with `Σ l1 r1 + Σ l2 r2 = 1` against
    /// the right vector of the same root.
    pub l1: Vec<Array2<f64>>,
    /// Doubles part of each left vector, `l2[i,j,a,b] = l2[j,i,b,a]`.
    pub l2: Vec<Array4<f64>>,
    /// Excitation energies of the left solve (Hartree); equal to the right
    /// ones within the solver tolerance.
    pub left_excitation_energies: Vec<f64>,
    /// Residual norm of each left root (packed vector, unit norm).
    pub left_residuals: Vec<f64>,
    /// Lambda singles, in the same pairing as `l1`.
    pub lambda1: Array2<f64>,
    /// Lambda doubles, in the same pairing as `l2`.
    pub lambda2: Array4<f64>,
    /// `‖Aᵀλ + η‖ / ‖η‖` of the Lambda solve.
    pub lambda_residual: f64,
    /// Unrelaxed CCSD dipole moment of the ground state (a.u.), nuclear plus
    /// electronic, `Σ Z R − <r>`.
    pub ground_state_dipole: [f64; 3],
}

/// One Cartesian component of `r` over the active orbitals.
struct OneElectron {
    oo: ArrayD<f64>,
    ov: ArrayD<f64>,
    vv: ArrayD<f64>,
    /// `2 Σ_c <c|r|c>` of the frozen orbitals.
    core: f64,
}

/// `(Ω_V1, Ω_V2)` of the operator `v`, `Ω_V2` symmetric under `(ia) ↔ (jb)`,
/// with `F̃_ae = V_ae − Σ_m V_me t_ma` and `F̃_mi = V_mi + Σ_e V_me t_ie`.
fn omega_v(
    v: &OneElectron,
    t1: &ArrayD<f64>,
    t2: &ArrayD<f64>,
) -> Result<(ArrayD<f64>, ArrayD<f64>), FerricError> {
    let f_vv = &v.vv - &ein("me,ma->ae", &v.ov, t1)?;
    let f_oo = &v.oo + &ein("me,ie->mi", &v.ov, t1)?;
    let mut w1 = &v.ov + &ein("ae,ie->ia", &v.vv, t1)?;
    w1 = &w1 - &ein("mi,ma->ia", &f_oo, t1)?;
    w1 = &w1 + &ein("me,imae->ia", &v.ov, &theta_of(t2))?;
    let x = &ein("be,ijae->ijab", &f_vv, t2)? - &ein("mj,imab->ijab", &f_oo, t2)?;
    let w2 = &x + &perm(&x, &[1, 0, 3, 2]);
    Ok((w1, w2))
}

/// `∂(Ω_V1, Ω_V2)/∂t` along `(r1, r2)`.
fn omega_v_dt(
    v: &OneElectron,
    t1: &ArrayD<f64>,
    t2: &ArrayD<f64>,
    r1: &ArrayD<f64>,
    r2: &ArrayD<f64>,
) -> Result<(ArrayD<f64>, ArrayD<f64>), FerricError> {
    let f_vv = &v.vv - &ein("me,ma->ae", &v.ov, t1)?;
    let f_oo = &v.oo + &ein("me,ie->mi", &v.ov, t1)?;
    let df_vv = -ein("me,ma->ae", &v.ov, r1)?;
    let df_oo = ein("me,ie->mi", &v.ov, r1)?;
    let mut w1 = &ein("ae,ie->ia", &v.vv, r1)? - &ein("mi,ma->ia", &f_oo, r1)?;
    w1 = &w1 - &ein("mi,ma->ia", &df_oo, t1)?;
    w1 = &w1 + &ein("me,imae->ia", &v.ov, &theta_of(r2))?;
    let mut x = &ein("be,ijae->ijab", &f_vv, r2)? - &ein("mj,imab->ijab", &f_oo, r2)?;
    x = &x + &ein("be,ijae->ijab", &df_vv, t2)?;
    x = &x - &ein("mj,imab->ijab", &df_oo, t2)?;
    let w2 = &x + &perm(&x, &[1, 0, 3, 2]);
    Ok((w1, w2))
}

/// `z_ia = <0|Λ₂R₁|Φ_i^a> = Σ_jb λ_{ia,jb} (1 + δ_{ia,jb}) r_jb` from the
/// packed `lambda`. `E_ai E_bj|0>` carries the coefficient `r_ia s_jb +
/// s_ia r_jb`, which is `2 r_ia s_ia` on the diagonal.
fn z_singles(lambda: &Array1<f64>, r1: &ArrayD<f64>, no: usize, nv: usize) -> ArrayD<f64> {
    let nov = no * nv;
    let r: Vec<f64> = r1.iter().copied().collect();
    let mut z = vec![0.0; nov];
    let mut k = nov;
    for p in 0..nov {
        for q in 0..=p {
            let l = lambda[k];
            k += 1;
            if p == q {
                z[p] += 2.0 * l * r[p];
            } else {
                z[p] += l * r[q];
                z[q] += l * r[p];
            }
        }
    }
    ArrayD::from_shape_vec(IxDyn(&[no, nv]), z).expect("nov elements")
}

fn dot(a: &ArrayD<f64>, b: &ArrayD<f64>) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// A packed dual vector (left or Lambda) as `(l1, l2)` with
/// `l · r = Σ l1 r1 + Σ l2 r2` over the unpacked right vector.
fn unpack_dual(y: ArrayView1<f64>, no: usize, nv: usize) -> (Array2<f64>, Array4<f64>) {
    let (l1, mut l2) = unpack(y, no, nv);
    // `unpack` wrote each off-diagonal pair twice.
    for ((i, j, a, b), x) in l2
        .view_mut()
        .into_dimensionality::<Ix4>()
        .expect("rank 4")
        .indexed_iter_mut()
    {
        if (i, a) != (j, b) {
            *x *= 0.5;
        }
    }
    (
        l1.into_dimensionality::<Ix2>().expect("rank 2"),
        l2.into_dimensionality::<Ix4>().expect("rank 4"),
    )
}

/// `η = ∂E_CC/∂t` in packed coordinates, from
/// `E = Σ (2(ia|jb) − (ib|ja)) (t_ijab + t_ia t_jb)`.
fn eta(opr: &EomCcsdOperator) -> Result<Array1<f64>, FerricError> {
    let ovov = &opr.blocks.ovov;
    let l = &(2.0 * ovov) - &perm(ovov, &[0, 3, 2, 1]);
    let e1 = 2.0 * &ein("iajb,jb->ia", &l, &opr.t1)?;
    let e2 = perm(&l, &[0, 2, 1, 3]);
    Ok(pack_adjoint(&e1, &e2, opr.no, opr.nv))
}

/// Solve `Aᵀλ = −η`; returns `λ` and the relative residual.
fn solve_lambda(
    opr: &EomCcsdOperator,
    diag: &Array1<f64>,
) -> Result<(Array1<f64>, f64), FerricError> {
    let b: Vec<f64> = eta(opr)?.iter().map(|x| -x).collect();
    let opts = GmresOptions {
        rtol: LAMBDA_RTOL,
        restart: LAMBDA_RESTART,
        max_iter: LAMBDA_MAX_ITER,
        tier: Tier::Memory,
    };
    let sol = gmres(
        |x| {
            let y = opr.apply_left(ArrayView1::from(&x))?;
            Ok(y.into_raw_vec_and_offset().0)
        },
        |x| x.iter_mut().zip(diag).for_each(|(x, d)| *x /= d),
        &b,
        &opts,
    )?
    .converged("EOM-CCSD Lambda equations")?;
    Ok((Array1::from(sol.x), sol.residual))
}

/// The left roots, the solve started from the right eigenvectors and the usual
/// guesses; returns `(ω, l, residual norms)`.
fn solve_left(
    opr: &EomCcsdOperator,
    diag: &Array1<f64>,
    right: &[Vec<f64>],
    settings: &DavidsonSettings,
) -> Result<(Vec<f64>, Vec<Vec<f64>>, Vec<f64>), FerricError> {
    let dim = diag.len();
    let n_roots = right.len();
    let guess = guess_indices(diag, n_roots);
    let mut start: Vec<Vec<f64>> = right.to_vec();
    start.extend(
        guess_vectors(dim, &guess)
            .columns()
            .into_iter()
            .map(|c| c.to_vec()),
    );
    let opts = NonsymmetricOptions {
        n_roots,
        conv_tol: settings.conv_tol,
        max_iter: settings.max_iter,
        max_space: nonsymmetric_space(settings, guess.len(), n_roots, dim),
        keep: guess.len(),
        root_floor: Some(POSITIVE_ROOT),
        tier: opr.davidson_tier(),
    };
    let diag = diag.as_standard_layout();
    let precond = Olsen(diag.as_slice().expect("standard layout"));
    let mut op = vector_by_vector(|x| opr.apply_left(x));
    match davidson_nonsymmetric_from(&mut op, &precond, start, &opts)? {
        Outcome::Converged(p, _) => Ok((p.eigenvalues, p.vectors, p.residuals)),
        Outcome::Unconverged(u) => Err(unconverged("EOM left", u)),
    }
}

/// Recombine the left vectors within each degenerate set of right roots so
/// that `l_k · r_m = δ_km`, for the sets that hold a root below `n_report`.
///
/// # Errors
///
/// A degenerate set that reaches the last root solved (it may be incomplete),
/// left and right eigenvalues that do not match, or a left set with no overlap
/// with the right one.
fn biorthonormalise(
    w: &[f64],
    right: &[Vec<f64>],
    w_left: &[f64],
    left: &mut [Vec<f64>],
    n_report: usize,
    match_tol: f64,
    complete: bool,
) -> Result<(), FerricError> {
    let n = w.len();
    let mut start = 0;
    while start < n_report {
        let mut end = start + 1;
        while end < n && w[end] - w[end - 1] < DEGENERATE {
            end += 1;
        }
        if end == n && !complete {
            return Err(FerricError::General(format!(
                "EOM-CCSD properties: the degenerate set of roots at {:.8} Ha reaches the last of \
                 the {n} roots solved and may be incomplete; raise n_roots",
                w[start]
            )));
        }
        let m = end - start;
        for k in start..end {
            if (w[k] - w_left[k]).abs() > match_tol {
                return Err(FerricError::General(format!(
                    "EOM-CCSD properties: left root {k} is at {:.8} Ha and right root {k} at \
                     {:.8} Ha; the two solves found different states (tighten conv_tol or raise \
                     n_roots)",
                    w_left[k], w[k]
                )));
            }
        }
        let overlap = Array2::from_shape_fn((m, m), |(p, q)| {
            left[start + p]
                .iter()
                .zip(&right[start + q])
                .map(|(x, y)| x * y)
                .sum::<f64>()
        });
        let inverse = overlap.inv().map_err(|e| {
            FerricError::General(format!(
                "EOM-CCSD properties: the left and right vectors of the roots at {:.8} Ha have a \
                 singular overlap: {e}",
                w[start]
            ))
        })?;
        if inverse.iter().any(|x| !x.is_finite() || x.abs() > 1e8) {
            return Err(FerricError::General(format!(
                "EOM-CCSD properties: the left and right vectors of the roots at {:.8} Ha are \
                 nearly orthogonal",
                w[start]
            )));
        }
        let old: Vec<Vec<f64>> = left[start..end].to_vec();
        for p in 0..m {
            let mut new = vec![0.0; old[0].len()];
            for (q, l) in old.iter().enumerate() {
                let c = inverse[[p, q]];
                new.iter_mut().zip(l).for_each(|(n, x)| *n += c * x);
            }
            left[start + p] = new;
        }
        start = end;
    }
    Ok(())
}

/// The dipole integrals over the orbitals the operator was built on.
fn dipole_blocks(
    obs: &PreparedBasis,
    c_core: &Array2<f64>,
    c_occ: &Array2<f64>,
    c_vir: &Array2<f64>,
) -> Result<Vec<OneElectron>, FerricError> {
    let ao = oneelectron::dipole(obs, [0.0; 3])?;
    Ok(ao
        .iter()
        .map(|m| {
            let half_occ = m.dot(c_occ);
            let half_vir = m.dot(c_vir);
            let block = |l: &Array2<f64>, r: &Array2<f64>| {
                l.t().dot(r).as_standard_layout().into_owned().into_dyn()
            };
            OneElectron {
                oo: block(c_occ, &half_occ),
                ov: block(c_occ, &half_vir),
                vv: block(c_vir, &half_vir),
                core: 2.0 * c_core.t().dot(m).dot(c_core).diag().sum(),
            }
        })
        .collect())
}

/// The orbitals and charges the dipole needs: `[frozen, active occupied,
/// virtual]` coefficients and `Σ Z R`.
pub(crate) struct DipoleInputs<'a> {
    pub(crate) obs: &'a PreparedBasis,
    pub(crate) c_core: Array2<f64>,
    pub(crate) c_occ: Array2<f64>,
    pub(crate) c_vir: Array2<f64>,
    pub(crate) nuclear: [f64; 3],
}

/// `Ω_V` of one component: its singles, its packed vector and `λ·Ω_V`.
struct OmegaV {
    w1: ArrayD<f64>,
    packed: Array1<f64>,
    lambda_omega: f64,
}

fn omega_vectors(
    opr: &EomCcsdOperator,
    blocks: &[OneElectron],
    lambda: &Array1<f64>,
) -> Result<Vec<OmegaV>, FerricError> {
    let (no, nv) = opr.sizes();
    blocks
        .iter()
        .map(|v| {
            let (w1, w2) = omega_v(v, &opr.t1, &opr.t2)?;
            let packed = pack(&w1, &w2, no, nv);
            let lambda_omega = lambda.dot(&packed);
            Ok(OmegaV {
                w1,
                packed,
                lambda_omega,
            })
        })
        .collect()
}

/// `(<0~|r|k>, <k~|r|0>)` for the packed right and left vectors of one root.
fn transition_moments(
    opr: &EomCcsdOperator,
    blocks: &[OneElectron],
    omega: &[OmegaV],
    lambda: &Array1<f64>,
    r: ArrayView1<f64>,
    l: ArrayView1<f64>,
) -> Result<([f64; 3], [f64; 3]), FerricError> {
    let (no, nv) = opr.sizes();
    let (r1, r2) = unpack(r, no, nv);
    let z = z_singles(lambda, &r1, no, nv);
    let lambda_r = lambda.dot(&r);
    let mut mu_0n = [0.0; 3];
    let mut mu_n0 = [0.0; 3];
    for (x, (v, o)) in blocks.iter().zip(omega).enumerate() {
        let (d1, d2) = omega_v_dt(v, &opr.t1, &opr.t2, &r1, &r2)?;
        mu_0n[x] = 2.0 * dot(&v.ov, &r1) + lambda.dot(&pack(&d1, &d2, no, nv)) + dot(&z, &o.w1)
            - lambda_r * o.lambda_omega;
        mu_n0[x] = l.dot(&o.packed);
    }
    Ok((mu_0n, mu_n0))
}

/// The right roots of the Davidson solve, as `transition_properties` takes
/// them.
pub(crate) struct RightRoots<'a> {
    /// Eigenvalues, ascending.
    pub(crate) w: &'a [f64],
    /// Packed right vectors, in any scale.
    pub(crate) right: &'a [Vec<f64>],
    /// The factor each right vector is reported with.
    pub(crate) scales: &'a [f64],
    /// How many of the first roots are reported.
    pub(crate) n_report: usize,
}

/// Lambda, left vectors and moments for the right `roots` of `opr`.
pub(crate) fn transition_properties(
    opr: &EomCcsdOperator,
    roots: &RightRoots<'_>,
    settings: &DavidsonSettings,
    dip: &DipoleInputs<'_>,
) -> Result<EomCcsdProperties, FerricError> {
    let &RightRoots {
        w,
        right,
        scales,
        n_report,
    } = roots;
    // Whether `w` holds every root of the operator.
    let complete = w.len() == opr.dim();
    let (no, nv) = opr.sizes();
    let t1 = &opr.t1;
    let diag = opr.diagonal();
    let right: Vec<Vec<f64>> = right
        .iter()
        .zip(scales)
        .map(|(r, s)| r.iter().map(|x| x * s).collect())
        .collect();

    let (lambda, lambda_residual) = solve_lambda(opr, &diag)?;
    let (w_left, mut left, left_residuals) = solve_left(opr, &diag, &right, settings)?;
    let match_tol = (100.0 * settings.conv_tol).max(1e-6);
    biorthonormalise(w, &right, &w_left, &mut left, n_report, match_tol, complete)?;

    let blocks = dipole_blocks(dip.obs, &dip.c_core, &dip.c_occ, &dip.c_vir)?;
    let omega = omega_vectors(opr, &blocks, &lambda)?;
    let mut ground = dip.nuclear;
    for (x, (v, o)) in blocks.iter().zip(&omega).enumerate() {
        let trace =
            v.oo.view()
                .into_dimensionality::<Ix2>()
                .expect("rank 2")
                .diag()
                .sum();
        ground[x] -= v.core + 2.0 * trace + 2.0 * dot(&v.ov, t1) + o.lambda_omega;
    }

    let mut props = EomCcsdProperties {
        oscillator_strengths: Vec::new(),
        transition_dipoles: Vec::new(),
        transition_dipoles_left: Vec::new(),
        l1: Vec::new(),
        l2: Vec::new(),
        left_excitation_energies: w_left[..n_report].to_vec(),
        left_residuals: left_residuals[..n_report].to_vec(),
        lambda1: unpack_dual(lambda.view(), no, nv).0,
        lambda2: unpack_dual(lambda.view(), no, nv).1,
        lambda_residual,
        ground_state_dipole: ground,
    };
    for k in 0..n_report {
        let r = ArrayView1::from(&right[k]);
        let l = ArrayView1::from(&left[k]);
        let (mu_0n, mu_n0) = transition_moments(opr, &blocks, &omega, &lambda, r, l)?;
        let strength: f64 = (0..3).map(|x| mu_0n[x] * mu_n0[x]).sum();
        props.oscillator_strengths.push(2.0 / 3.0 * w[k] * strength);
        props.transition_dipoles.push(mu_0n);
        props.transition_dipoles_left.push(mu_n0);
        let (l1, l2) = unpack_dual(l, no, nv);
        props.l1.push(l1);
        props.l2.push(l2);
    }
    Ok(props)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Running maximum of `|diff|` that refuses a non-finite difference:
    /// `f64::max` returns the other operand for NaN, which would read as zero error.
    fn max_finite(acc: f64, diff: f64) -> f64 {
        assert!(
            diff.is_finite(),
            "non-finite difference in an error reduction"
        );
        acc.max(diff.abs())
    }
    use ferric_core::basis;
    use ferric_core::mol::Molecule;
    use ferric_core::parallel::ParallelContext;
    use ferric_integrals::operator::Operator;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;
    use ndarray_linalg::{Eigh, UPLO};

    /// At `t = 0` and `λ = 0` a CIS vector (`l = r`) gives the CIS oscillator
    /// strength of `ferric_gw::bse::run_cis_tda`, a separate assembly.
    ///
    /// Summed over the near-degenerate roots. Bar 1e-9: both diagonalize the
    /// same symmetric matrix built from the same RI factors.
    ///
    /// Mutation: dropping the factor 2 of the `v_ov · r1` term in
    /// `transition_moments` fails the assertion.
    #[test]
    fn zero_amplitude_moments_are_the_cis_ones() {
        let mol = Molecule::parse_xyz(
            "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\n\
             H 0.000000 -0.755453 -0.471161\n",
            0,
            1,
        )
        .unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("6-31g").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let cfg = RhfConfig::default()
            .with_max_iter(200)
            .with_energy_conv(1e-11)
            .with_density_conv(1e-9);
        let rhf = solve_rhf(&ParallelContext::default(), &mol, &obs, op, &bounds, &cfg).unwrap();
        let space = crate::helpers::closed_shell_space(&mol, &rhf, 0).unwrap();
        let (no, nv) = (space.nocc, space.nvir);
        let t1 = Array2::<f64>::zeros((no, nv));
        let t2 = Array4::<f64>::zeros((no, no, nv, nv));
        let opr =
            EomCcsdOperator::new(&mol, &obs, &dfbs, op, &rhf, &t1, &t2, 0, 5, None, None).unwrap();
        let (w, x) = opr.singles_block().unwrap().eigh(UPLO::Lower).unwrap();
        let (c_occ, c_vir) = space.active_blocks(rhf.mos_r()).unwrap();
        let blocks =
            dipole_blocks(&obs, &Array2::zeros((obs.nbasis(), 0)), &c_occ, &c_vir).unwrap();
        let lambda = Array1::<f64>::zeros(opr.dim());
        let omega = omega_vectors(&opr, &blocks, &lambda).unwrap();
        let ours: Vec<f64> = (0..w.len())
            .map(|k| {
                let mut r = Array1::<f64>::zeros(opr.dim());
                r.slice_mut(ndarray::s![..no * nv]).assign(&x.column(k));
                let (a, b) =
                    transition_moments(&opr, &blocks, &omega, &lambda, r.view(), r.view()).unwrap();
                2.0 / 3.0 * w[k] * (0..3).map(|c| a[c] * b[c]).sum::<f64>()
            })
            .collect();
        let cis = ferric_gw::bse::run_cis_tda(&mol, &obs, &dfbs, op, &rhf, 0).unwrap();
        assert_eq!(ours.len(), cis.oscillator_strength.len());
        let mut k = 0;
        let mut worst = 0.0f64;
        while k < ours.len() {
            let mut end = k + 1;
            while end < ours.len() && w[end] - w[end - 1] < DEGENERATE {
                end += 1;
            }
            let a: f64 = ours[k..end].iter().sum();
            let b: f64 = cis.oscillator_strength[k..end].iter().sum();
            worst = max_finite(worst, (a - b).abs());
            k = end;
        }
        println!("t=0 moments vs run_cis_tda: max |df| = {worst:.3e}");
        assert!(cis.oscillator_strength.iter().any(|f| *f > 0.05));
        assert!(worst < 1e-9, "t=0 oscillator strengths vs CIS: {worst:e}");
    }
}
