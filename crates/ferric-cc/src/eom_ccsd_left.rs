//! The transposed EOM-CCSD singlet product `(H̄ − E_CC)ᵀ y`, for the left
//! eigenvectors and the CCSD Lambda equations
//! ([`crate::eom_ccsd_props`]).
//!
//! `sigma` ([`crate::eom_ccsd`]) is a sum of contractions of fixed tensors
//! with the trial vector. [`sigma_transpose`] is each of those contractions
//! run backwards, in the same order of terms, so the result is the transpose
//! of the right product by construction. `eom_ccsd_props.rs` checks it
//! against the transpose of the dense right operator.
//!
//! The packed vector is not the full `(r1, r2)`: `r2` is stored once per pair
//! `(ia) ≥ (jb)`. With `P` the packing and `U` the unpacking, the right
//! operator is `P S U` and the transpose is `Uᵀ Sᵀ Pᵀ`: [`lower_full`] is
//! `Pᵀ` and [`pack_adjoint`] is `Uᵀ`.

use crate::eom_ccsd::{ein, make_tau, packed_len, perm, theta_of, EomCcsdOperator};
use ferric_core::FerricError;
use ndarray::{Array1, Array2, ArrayD, ArrayView1, IxDyn};

/// `Pᵀ y`: the singles, and the doubles with the packed entries on the lower
/// triangle `(ia) ≥ (jb)` and zeros above it.
fn lower_full(y: ArrayView1<f64>, no: usize, nv: usize) -> (ArrayD<f64>, ArrayD<f64>) {
    let nov = no * nv;
    let mut y1 = ArrayD::<f64>::zeros(IxDyn(&[no, nv]));
    let mut y2 = ArrayD::<f64>::zeros(IxDyn(&[no, no, nv, nv]));
    for (k, v) in y1.iter_mut().enumerate() {
        *v = y[k];
    }
    let mut k = nov;
    for p in 0..nov {
        let (i, a) = (p / nv, p % nv);
        for q in 0..=p {
            let (j, b) = (q / nv, q % nv);
            y2[[i, j, a, b]] = y[k];
            k += 1;
        }
    }
    (y1, y2)
}

/// `Uᵀ`: the gradient with respect to the packed vector of a function whose
/// gradient with respect to the unpacked `(r1, r2)` is `(b1, b2)`.
pub(crate) fn pack_adjoint(
    b1: &ArrayD<f64>,
    b2: &ArrayD<f64>,
    no: usize,
    nv: usize,
) -> Array1<f64> {
    let nov = no * nv;
    let mut out = Array1::<f64>::zeros(packed_len(no, nv));
    for (k, v) in b1.iter().enumerate() {
        out[k] = *v;
    }
    let mut k = nov;
    for p in 0..nov {
        let (i, a) = (p / nv, p % nv);
        for q in 0..=p {
            let (j, b) = (q / nv, q % nv);
            out[k] = if p == q {
                b2[[i, i, a, a]]
            } else {
                b2[[i, j, a, b]] + b2[[j, i, b, a]]
            };
            k += 1;
        }
    }
    out
}

/// The gradient `(b1, b2)` of `⟨(y1, y2), sigma(r1, r2)⟩` with respect to the
/// unpacked `(r1, r2)`, where `sigma`'s doubles are its symmetrized output.
fn sigma_transpose(
    opr: &EomCcsdOperator,
    y1: &ArrayD<f64>,
    y2: &ArrayD<f64>,
) -> Result<(ArrayD<f64>, ArrayD<f64>), FerricError> {
    let (t1, t2, g, im) = (&opr.t1, &opr.t2, &opr.blocks, &opr.imds);
    let (ovov, ovvv) = (&g.ovov, &g.ovvv);
    // Adjoint of the final `hr2 + perm(hr2)`.
    let yy = y2 + &perm(y2, &[1, 0, 3, 2]);
    let wvo = &(0.5 * &im.w_ovvo_x) + &im.w_ovvo;

    // Singles output.
    let mut b1 = &ein("ae,ia->ie", &im.f_vv, y1)? - &ein("mi,ia->ma", &im.f_oo, y1)?;
    let mut b2 = &(2.0 * &ein("me,ia->imae", &im.fov, y1)?) - &ein("me,ia->imea", &im.fov, y1)?;
    let mut theta_bar = ein("mfae,ia->mife", ovvv, y1)?;
    b1 = &b1 + &(2.0 * &ein("maei,ia->me", &wvo, y1)?);
    theta_bar = &theta_bar - &ein("mnie,ia->mnae", &im.w_ooov, y1)?;
    // Adjoint of the `(nemf,imef->ni)` intermediate.
    let mut ni_bar = -ein("na,ia->ni", t1, y1)?;

    // Doubles output: ladder, hole ladder and the dressed Fock terms.
    let mut tau2_bar = g.ladder.apply(&yy)?;
    tau2_bar *= 0.5;
    b2 = &b2 + &(0.5 * &ein("mnij,ijab->mnab", &im.w_oooo, &yy)?);
    b2 = &b2 + &ein("be,ijab->ijae", &im.f_vv, &yy)?;
    b2 = &b2 - &ein("mj,ijab->imab", &im.f_oo, &yy)?;

    let mbij = -ein("ma,ijab->mbij", t1, &yy)?;
    tau2_bar = &tau2_bar + &ein("meaf,maij->ijef", ovvv, &mbij)?;

    let af = ein("ijab,ijfb->af", &yy, t2)?;
    b1 = &b1 + &(2.0 * &ein("meaf,af->me", ovvv, &af)?);
    b1 = &b1 - &ein("mfae,af->me", ovvv, &af)?;
    b1 = &b1 - &ein("mbij,ijab->ma", &im.w_ovoo, &yy)?;
    b1 = &b1 + &ein("ejab,ijab->ie", &im.w_vovv, &yy)?;

    let tmp = &yy + &(0.5 * &perm(&yy, &[0, 1, 3, 2]));
    b2 = &b2 + &ein("mbej,jiab->imea", &im.w_ovvo_x, &tmp)?;
    theta_bar = &theta_bar + &ein("mbej,ijab->imae", &wvo, &yy)?;

    let ni = -ein("ijab,njab->ni", &yy, t2)?;
    b1 = &b1 + &(2.0 * &ein("nmie,ni->me", &im.w_ooov, &ni)?);
    b1 = &b1 - &ein("mnie,ni->me", &im.w_ooov, &ni)?;

    let eb = -ein("jiab,ijea->eb", &yy, t2)?;
    theta_bar = &theta_bar + &ein("menf,eb->mnbf", ovov, &eb)?;
    let en = ein("eb,nb->en", &eb, t1)?;
    b1 = &b1 + &(2.0 * &ein("mfne,en->mf", ovov, &en)?);
    b1 = &b1 - &ein("menf,en->mf", ovov, &en)?;

    ni_bar = &ni_bar - &ein("ijba,miab->mj", &yy, t2)?;
    theta_bar = &theta_bar + &ein("nemf,ni->imef", ovov, &ni_bar)?;

    let tau = 0.5 * &make_tau(t2, t1, t1, 1.0)?;
    let mnij = ein("ijab,mnab->mnij", &yy, &tau)?;
    tau2_bar = &tau2_bar + &ein("menf,mnij->ijef", ovov, &mnij)?;

    // theta = 2 r2 − r2ᵀ_{ab}.
    b2 = &b2 + &theta_of(&theta_bar);
    // tau2 = r2 + r1 t1 + t1 r1.
    b2 = &b2 + &tau2_bar;
    let s = &tau2_bar + &perm(&tau2_bar, &[1, 0, 3, 2]);
    b1 = &b1 + &ein("ijab,jb->ia", &s, t1)?;
    Ok((b1, b2))
}

impl EomCcsdOperator {
    /// `(H̄ − E_CC)ᵀ y` for one packed vector.
    ///
    /// # Errors
    ///
    /// A wrong vector length, or an internal contraction failure.
    pub fn apply_left(&self, y: ArrayView1<f64>) -> Result<Array1<f64>, FerricError> {
        if y.len() != self.dim() {
            return Err(FerricError::General(format!(
                "EOM-CCSD left product: vector length {} != {}",
                y.len(),
                self.dim()
            )));
        }
        let (y1, y2) = lower_full(y, self.no, self.nv);
        let (b1, b2) = sigma_transpose(self, &y1, &y2)?;
        Ok(pack_adjoint(&b1, &b2, self.no, self.nv))
    }

    /// The transposed operator as a dense `dim × dim` matrix, built from
    /// [`Self::apply_left`] (test oracle).
    ///
    /// # Errors
    ///
    /// A failed product.
    pub fn dense_left(&self) -> Result<Array2<f64>, FerricError> {
        let n = self.dim();
        let mut m = Array2::<f64>::zeros((n, n));
        let mut e = Array1::<f64>::zeros(n);
        for k in 0..n {
            e[k] = 1.0;
            m.column_mut(k).assign(&self.apply_left(e.view())?);
            e[k] = 0.0;
        }
        Ok(m)
    }
}
