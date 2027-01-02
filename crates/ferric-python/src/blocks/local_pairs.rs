//! `LocalizedSpaces`, `LocalPairs` and `PairBlocks`: the pieces of the local
//! pair methods (`ferric_mp2::lmp2_amplitude`, `ferric_mp2::local_pairs`), for
//! prototyping a mixed-operator local pair energy in Python: localized
//! orbitals with their Fock blocks, a pair and virtual pattern, integrals of
//! any operator on it, and the local MP2 operator applied or inverted for any
//! right-hand side.
//!
//! Index order is `x[i, j, a, b]` for `(ia|jb)`; `i, j` run over the ACTIVE
//! localized occupied orbitals, `a, b` over the localized virtuals.

use super::mo_factors::parse_op;
use super::store::{parse_tier, tier_name};
use super::{make_err, PyAoIntegrals};
use crate::errors::input_err;
use crate::frozen_core::FrozenCoreArg;
use crate::{PyBasisSet, PyRhfResult};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::oneelectron;
use ferric_mo::localize::OccupiedScheme;
use ferric_mp2::cutoff::{Cutoff, Switch};
use ferric_mp2::lmp2_amplitude::{
    checked_vvhv, localized_spaces_lambda, localized_spaces_with_occupied, LocalizedSpaces, VvHv,
};
use ferric_mp2::local_memory::LocalShapes;
use ferric_mp2::local_pairs::{
    canonical_rotations, dressed_local_factor, PairSystem, PairValues, Place,
};
use ferric_mp2::ragged;
use ferric_scf::result::ScfResult;
use ferric_tensors::store::Tier;
use ndarray::{s, Array2, Array4};
use numpy::{
    PyArray1, PyArray2, PyArray4, PyArrayDyn, PyReadonlyArray2, PyReadonlyArray4,
    PyReadonlyArrayDyn,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Arc;

/// `General` errors of `local_pairs` name a bad argument: `InputError`. The
/// others keep their class.
fn pair_err(e: FerricError) -> PyErr {
    match e {
        FerricError::General(_) => input_err(e),
        other => make_err(other),
    }
}

/// Localized orbitals of a closed-shell reference: Boys active occupieds and
/// VV-HV virtuals, with the reference's Fock matrix in them.
#[pyclass(frozen)]
#[pyo3(name = "LocalizedSpaces")]
pub(super) struct PyLocalizedSpaces {
    ints: Py<PyAoIntegrals>,
    sp: LocalizedSpaces,
    u_occ: Array2<f64>,
    u_vir: Array2<f64>,
}

/// The `localization` / `c_occ` keywords of `LocalizedSpaces`, checked.
fn occupied_choice(
    localization: &str,
    c_occ: Option<numpy::PyReadonlyArray2<'_, f64>>,
    lambda_boys: f64,
) -> PyResult<(OccupiedScheme, Option<Array2<f64>>)> {
    let scheme = OccupiedScheme::parse(localization).map_err(input_err)?;
    let given = c_occ.map(|c| c.as_array().to_owned());
    let not_boys = scheme != OccupiedScheme::Boys;
    if (not_boys || given.is_some()) && lambda_boys != 0.0 {
        return Err(input_err("lambda_boys belongs to localization=\"boys\""));
    }
    if not_boys && given.is_some() {
        return Err(input_err("give localization or c_occ, not both"));
    }
    Ok((scheme, given))
}

/// The spaces on the given occupieds, or on those `scheme` localizes.
fn spaces(
    (mol, prep, scf, fc, vvhv): (&Molecule, &PreparedBasis, &ScfResult, usize, &VvHv),
    given: Option<&Array2<f64>>,
    (scheme, lambda_boys): (OccupiedScheme, f64),
) -> Result<LocalizedSpaces, FerricError> {
    if let Some(c) = given {
        return localized_spaces_with_occupied(mol, prep, scf, fc, vvhv, c);
    }
    let spec = ferric_mo::boys::LambdaBoysSpec {
        scheme,
        ..lambda_boys.into()
    };
    localized_spaces_lambda(mol, prep, scf, fc, vvhv, spec)
}

#[pymethods]
impl PyLocalizedSpaces {
    /// Localize the orbitals of `rhf`, solved on the molecule and basis of
    /// `ints`. `frozen_core` as in `run_rimp2`; `lambda_boys` (Bohr^2/Ha^2)
    /// weights the orbital-energy spread in the occupied localization (0:
    /// plain Boys). The occupied orbitals that the thresholds see are chosen
    /// by `localization` ("boys", "pipek-mezey", "pipek-mezey-lowdin", "ibo"
    /// or "cholesky"), or given as `c_occ` (nao, n_occ): orthonormal and
    /// spanning the active occupied space. `lambda_boys` belongs to "boys".
    /// `f_oo` and `f_vv` are the reference's own Fock matrix, the
    /// Kohn-Sham one for a KS reference.
    #[new]
    #[pyo3(signature = (ints, rhf, frozen_core=None, lambda_boys=0.0, localization="boys", c_occ=None))]
    fn new(
        py: Python<'_>,
        ints: Py<PyAoIntegrals>,
        rhf: PyRef<'_, PyRhfResult>,
        frozen_core: Option<FrozenCoreArg>,
        lambda_boys: f64,
        localization: &str,
        c_occ: Option<numpy::PyReadonlyArray2<'_, f64>>,
    ) -> PyResult<Self> {
        let (scheme, given) = occupied_choice(localization, c_occ, lambda_boys)?;
        let this = ints.get();
        let fc = crate::frozen_core::resolve(frozen_core, &this.mol, &this.bs)?.unwrap_or(0);
        let scf = Arc::clone(&rhf.scf_data);
        if !(lambda_boys.is_finite() && lambda_boys >= 0.0) {
            return Err(input_err(format!(
                "lambda_boys must be finite and >= 0, got {lambda_boys}"
            )));
        }
        let (nao, rows) = (this.prep.nbasis(), scf.mos_r().nrows());
        if rows != nao {
            return Err(input_err(format!(
                "rhf has {rows} basis functions and ints has {nao}"
            )));
        }
        if !scf.converged {
            return Err(input_err("the reference SCF did not converge"));
        }
        // the retained virtuals: the MO space is padded to nao columns when the
        // basis is linearly dependent
        let shapes = LocalShapes::of_reference(&this.mol, &scf, 0, fc).map_err(input_err)?;
        let (nocc, nmo) = (fc + shapes.no, fc + shapes.no + shapes.nv);
        let (sp, (u_occ, u_vir)) = py
            .detach(|| -> Result<_, FerricError> {
                let (mol, prep) = (&this.mol, &this.prep);
                let (vvhv, _) = checked_vvhv(mol, prep, &this.bs, &scf, "LocalizedSpaces")?;
                let data = (mol, prep, &*scf, fc, &vvhv);
                let sp = spaces(data, given.as_ref(), (scheme, lambda_boys))?;
                let c_occ = scf.mos_r().slice(s![.., fc..nocc]).to_owned();
                let c_vir = scf.mos_r().slice(s![.., nocc..nmo]).to_owned();
                let s_ao = oneelectron::overlap(prep);
                let u = canonical_rotations(&s_ao, (&c_occ, &c_vir), &sp)?;
                Ok((sp, u))
            })
            .map_err(make_err)?;
        this.note("localized_spaces");
        Ok(Self {
            ints,
            sp,
            u_occ,
            u_vir,
        })
    }
    /// Active (not frozen) occupied orbitals.
    #[getter]
    fn n_occ(&self) -> usize {
        self.sp.no
    }
    /// Virtual orbitals.
    #[getter]
    fn n_vir(&self) -> usize {
        self.sp.nv
    }
    /// Localized occupied coefficients (nao, n_occ).
    #[getter]
    fn c_occ<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_array(py, &self.sp.c_locc)
    }
    /// Localized virtual coefficients (nao, n_vir), orthonormal.
    #[getter]
    fn c_vir<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_array(py, &self.sp.c_vloc)
    }
    /// Fock matrix of the localized occupieds (Hartree).
    #[getter]
    fn f_oo<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_array(py, &self.sp.f_oo)
    }
    /// Fock matrix of the localized virtuals (Hartree).
    #[getter]
    fn f_vv<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_array(py, &self.sp.f_vv)
    }
    /// Occupied centroids `<i|r|i>` (n_occ, 3), Bohr.
    #[getter]
    fn occ_centers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_array(py, &self.sp.occ_centers)
    }
    /// Occupied spreads `sqrt(<r^2> - |<r>|^2)`, Bohr.
    #[getter]
    fn occ_spreads<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.sp.occ_spreads)
    }
    /// Virtual centroids `<a|r|a>` (n_vir, 3), Bohr.
    #[getter]
    fn vir_centers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_array(py, &self.sp.virt_centers)
    }
    /// `U` with `c_occ = C_canonical_active @ U`.
    #[getter]
    fn u_occ<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_array(py, &self.u_occ)
    }
    /// `U` with `c_vir = C_canonical_virtual @ U`.
    #[getter]
    fn u_vir<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_array(py, &self.u_vir)
    }
    /// The dressed RI factor `B[P, i*n_vir + a]` of `operator` in its own
    /// metric, `(ia|jb) = B.T @ B`. `omega` in Bohr^-1, `r0` in Bohr, as
    /// `compute_metric_2c` takes them. terf is refused: it has no positive
    /// metric (`LocalPairs.integrals` forms it as Coulomb minus terfc).
    #[pyo3(signature = (aux, operator="coulomb", omega=None, r0=None, memory_budget_gb=None))]
    fn factor<'py>(
        &self,
        py: Python<'py>,
        aux: &PyBasisSet,
        operator: &str,
        omega: Option<f64>,
        r0: Option<f64>,
        memory_budget_gb: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let _pool = crate::memory_scope::enter(memory_budget_gb);
        let budget = crate::budget_bytes_from_gb(memory_budget_gb);
        let b = self.dressed(py, aux, (operator, omega, r0), budget)?;
        Ok(PyArray2::from_owned_array(py, b))
    }
    fn __repr__(&self) -> String {
        format!(
            "LocalizedSpaces(n_occ={}, n_vir={})",
            self.sp.no, self.sp.nv
        )
    }
}

impl PyLocalizedSpaces {
    fn dressed(
        &self,
        py: Python<'_>,
        aux: &PyBasisSet,
        (operator, omega, r0): (&str, Option<f64>, Option<f64>),
        budget: Option<usize>,
    ) -> PyResult<Array2<f64>> {
        let this = self.ints.get();
        let op = parse_op(operator, omega, r0)?;
        let dfbs = this.aux_prep(aux)?;
        let c = (&self.sp.c_locc, &self.sp.c_vloc);
        let b = py
            .detach(|| dressed_local_factor((&this.prep, &dfbs), op, c, budget))
            .map_err(pair_err)?;
        this.log
            .note(this.op_use("local_factor", operator, omega, Some(aux)));
        Ok(b)
    }
}

/// Where a handle puts its results.
#[derive(Clone, Copy, Default)]
struct Storage {
    tier: Option<Tier>,
    gb: Option<f64>,
}

impl Storage {
    fn place(self) -> Place {
        Place {
            tier: self.tier,
            budget_bytes: crate::budget_bytes_from_gb(self.gb),
        }
    }
}

/// A pattern of pairs and virtuals with the localized Fock data: what the
/// local MP2 operator `A` acts on.
#[pyclass(frozen)]
#[pyo3(name = "LocalPairs")]
pub(super) struct PyLocalPairs {
    sys: Arc<PairSystem>,
    at: Storage,
}

impl PyLocalPairs {
    fn wrap(sys: Arc<PairSystem>) -> Self {
        Self {
            sys,
            at: Storage::default(),
        }
    }
    /// `make` without the GIL, under this handle's budget and storage.
    fn run(
        &self,
        py: Python<'_>,
        make: impl FnOnce(&Arc<PairSystem>, Place) -> Result<PairValues, FerricError> + Send,
    ) -> PyResult<PyPairBlocks> {
        let _pool = crate::memory_scope::enter(self.at.gb);
        let (sys, at) = (&self.sys, self.at.place());
        let x = py.detach(|| make(sys, at)).map_err(pair_err)?;
        Ok(PyPairBlocks { x, at: self.at })
    }
    fn check_block(&self, p: usize) -> PyResult<()> {
        let n = self.sys.pairs().len();
        if p >= n {
            return Err(input_err(format!("block {p} out of range for {n} pairs")));
        }
        Ok(())
    }
}

fn cutoff(eps: f64, ratio: f64) -> Cutoff {
    Cutoff { eps, ratio }
}

fn matrix(a: &PyReadonlyArray2<'_, f64>) -> Array2<f64> {
    a.as_array().as_standard_layout().into_owned()
}

#[pymethods]
impl PyLocalPairs {
    /// An explicit pattern on the localized Fock blocks `f_oo`, `f_vv`.
    /// `pairs` lists ordered pairs `(i, j)` (None: all), `virtuals[k]` the
    /// strictly increasing virtuals of `pairs[k]` for both `a` and `b` (None:
    /// all). `(j, i)` must be listed with the virtuals of `(i, j)`;
    /// `add_mirrors=True` adds a missing one. ValueError otherwise.
    #[new]
    #[pyo3(signature = (f_oo, f_vv, pairs=None, virtuals=None, add_mirrors=false))]
    fn new(
        py: Python<'_>,
        f_oo: PyReadonlyArray2<'_, f64>,
        f_vv: PyReadonlyArray2<'_, f64>,
        pairs: Option<Vec<(usize, usize)>>,
        virtuals: Option<Vec<Vec<usize>>>,
        add_mirrors: bool,
    ) -> PyResult<Self> {
        let (f_oo, f_vv) = (matrix(&f_oo), matrix(&f_vv));
        py.detach(|| {
            let (p, v) = (pairs.as_deref(), virtuals.as_deref());
            PairSystem::from_pattern(f_oo, f_vv, p, v, add_mirrors, None)
        })
        .map(Self::wrap)
        .map_err(pair_err)
    }
    /// The pattern the local drivers use at threshold `eps`: `(i, j, a, b)` is
    /// kept when `|(ia|jb)| > eps` or `|(ib|ja)| > eps` for the integrals of
    /// the dressed factor `b` `(rows, n_occ*n_vir)`; `eps=0` keeps everything.
    /// With `switch_ratio > 1` the cutoff is the smooth one of the drivers: every
    /// element down to `eps / switch_ratio` is kept, and those below `eps` have a
    /// level shift `D (1/w^2 - 1)`, `w` their weight, in `matvec` and `solve`.
    #[staticmethod]
    #[pyo3(signature = (f_oo, f_vv, b, eps, switch_ratio=1.0))]
    fn from_factor(
        py: Python<'_>,
        f_oo: PyReadonlyArray2<'_, f64>,
        f_vv: PyReadonlyArray2<'_, f64>,
        b: PyReadonlyArray2<'_, f64>,
        eps: f64,
        switch_ratio: f64,
    ) -> PyResult<Self> {
        let (f_oo, f_vv, b) = (matrix(&f_oo), matrix(&f_vv), b.as_array());
        py.detach(|| PairSystem::from_factor(b, f_oo, f_vv, cutoff(eps, switch_ratio), None))
            .map(Self::wrap)
            .map_err(pair_err)
    }
    /// `from_factor` with the factor of `operator` (`omega` in Bohr^-1, `r0`
    /// in Bohr) in `spaces`. terf is refused: threshold its integrals with
    /// `with_threshold`. Under a smooth cutoff the hard virtuals of an atom that
    /// are close in energy share it, as in the drivers.
    #[staticmethod]
    #[pyo3(signature = (spaces, aux, eps, operator="coulomb", omega=None, r0=None, switch_ratio=1.0))]
    fn from_operator(
        spaces: &Bound<'_, PyLocalizedSpaces>,
        aux: &PyBasisSet,
        eps: f64,
        operator: &str,
        omega: Option<f64>,
        r0: Option<f64>,
        switch_ratio: f64,
    ) -> PyResult<Self> {
        let _pool = crate::memory_scope::enter(None);
        let (py, sp) = (spaces.py(), spaces.get());
        let b = sp.dressed(py, aux, (operator, omega, r0), None)?;
        let cut = cutoff(eps, switch_ratio);
        py.detach(|| PairSystem::from_spaces(b.view(), &sp.sp, cut, None))
            .map(Self::wrap)
            .map_err(pair_err)
    }
    /// The part of this pattern where `|x_ij[a,b]| > eps` or `|x_ij[b,a]| >
    /// eps`, for any `x` on it with `x_ji = x_ij^T` (a difference of operators,
    /// say): a new `LocalPairs`.
    fn with_threshold(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyPairBlocks>,
        eps: f64,
    ) -> PyResult<Self> {
        let x = &x.get().x;
        let sys = py
            .detach(|| self.sys.with_threshold(x, eps))
            .map_err(pair_err)?;
        Ok(Self { sys, at: self.at })
    }
    /// The same pattern, whose results go to `tier` (`"memory"`, `"disk"`;
    /// None: memory while `memory_budget_gb` holds them, else disk). Blocks of
    /// the two handles mix freely; the tier changes no bit.
    #[pyo3(signature = (tier=None, memory_budget_gb=None))]
    fn with_storage(&self, tier: Option<&str>, memory_budget_gb: Option<f64>) -> PyResult<Self> {
        let tier = tier.map(parse_tier).transpose()?;
        if tier == Some(Tier::Recompute) {
            return Err(input_err(
                "pair blocks are stored: tier is 'memory' or 'disk'",
            ));
        }
        Ok(Self {
            sys: Arc::clone(&self.sys),
            at: Storage {
                tier,
                gb: memory_budget_gb,
            },
        })
    }
    /// Occupied orbitals.
    #[getter]
    fn n_occ(&self) -> usize {
        self.sys.n_occ()
    }
    /// Virtual orbitals.
    #[getter]
    fn n_vir(&self) -> usize {
        self.sys.n_vir()
    }
    /// The kept ordered pairs `(i, j)`, in block order: each `i <= j`
    /// ascending, followed by its mirror.
    #[getter]
    fn pairs(&self) -> Vec<(usize, usize)> {
        self.sys.pairs()
    }
    /// Kept ordered pairs.
    #[getter]
    fn n_pairs(&self) -> usize {
        self.sys.pairs().len()
    }
    /// Kept elements `(i, j, a, b)`.
    #[getter]
    fn n_kept(&self) -> usize {
        self.sys.n_kept()
    }
    /// `n_kept / (n_occ * n_vir)**2`.
    #[getter]
    fn kept_fraction(&self) -> f64 {
        self.sys.kept_fraction()
    }
    /// The virtuals of block `p`.
    fn virtuals(&self, p: usize) -> PyResult<Vec<usize>> {
        self.check_block(p)?;
        Ok(self.sys.virtuals(p).unwrap_or_default().to_vec())
    }
    /// The kept elements of block `p`, a bool matrix over its virtuals.
    fn mask<'py>(&self, py: Python<'py>, p: usize) -> PyResult<Bound<'py, PyArray2<bool>>> {
        self.check_block(p)?;
        let m = self.sys.mask(p).unwrap_or_default();
        Ok(PyArray2::from_owned_array(py, m))
    }
    /// `(ia|jb)` of `operator` on the pattern, in the RI of its own metric
    /// (terf: the Coulomb blocks minus the terfc blocks). `omega` in Bohr^-1,
    /// `r0` in Bohr, as `compute_metric_2c` takes them; terf and terfc with
    /// `omega=None` use `omega = 1/(sqrt(2) r0)`. `spaces` must be the ones
    /// this pattern's Fock blocks came from.
    #[pyo3(signature = (spaces, aux, operator="coulomb", omega=None, r0=None))]
    fn integrals(
        &self,
        py: Python<'_>,
        spaces: &Bound<'_, PyLocalizedSpaces>,
        aux: &PyBasisSet,
        operator: &str,
        omega: Option<f64>,
        r0: Option<f64>,
    ) -> PyResult<PyPairBlocks> {
        let sp = spaces.get();
        let this = sp.ints.get();
        let op = parse_op(operator, omega, r0)?;
        let dfbs = this.aux_prep(aux)?;
        let c = (&sp.sp.c_locc, &sp.sp.c_vloc);
        let out = self.run(py, |s, at| {
            s.values_of_operator((&this.prep, &dfbs), op, c, at)
        })?;
        this.log
            .note(this.op_use("local_pair_integrals", operator, omega, Some(aux)));
        Ok(out)
    }
    /// `(ia|jb) = sum_P b[P, i*n_vir + a] b[P, j*n_vir + b]` on the pattern,
    /// from a dressed factor `b` `(rows, n_occ*n_vir)`.
    fn blocks_from_factor(
        &self,
        py: Python<'_>,
        b: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<PyPairBlocks> {
        let b = b.as_array();
        self.run(py, |s, at| s.values_from_factor(b, at))
    }
    /// The elements of a dense `x[i, j, a, b]` the pattern keeps.
    fn blocks_from_dense(
        &self,
        py: Python<'_>,
        x: PyReadonlyArray4<'_, f64>,
    ) -> PyResult<PyPairBlocks> {
        let x = x.as_array();
        self.run(py, |s, at| s.values_from_dense(x, at))
    }
    /// `sum_k c_k x_k` of `[(c_k, x_k), ...]`, added in that order.
    fn combine(
        &self,
        py: Python<'_>,
        terms: Vec<(f64, Py<PyPairBlocks>)>,
    ) -> PyResult<PyPairBlocks> {
        let terms: Vec<(f64, &PairValues)> = terms.iter().map(|(c, x)| (*c, &x.get().x)).collect();
        self.run(py, |s, at| s.combine(&terms, at))
    }
    /// The blocks `x` of another pattern of the same orbitals on this one:
    /// elements both keep are copied, the rest are zero.
    fn project(&self, py: Python<'_>, x: &Bound<'_, PyPairBlocks>) -> PyResult<PyPairBlocks> {
        let x = &x.get().x;
        self.run(py, |s, at| s.project(x, at))
    }
    /// `P sum_k x_ik y_kj` on the pattern, `c` over the virtuals that both
    /// `(i, k)` and `(k, j)` keep: the ring product of the local dRPA and CCD
    /// drivers. `x` and `y` may have any symmetry.
    fn ring_product(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyPairBlocks>,
        y: &Bound<'_, PyPairBlocks>,
    ) -> PyResult<PyPairBlocks> {
        let (x, y) = (&x.get().x, &y.get().x);
        self.run(py, |s, at| s.ring_product(x, y, at))
    }
    /// `(r1, r2)`: how the singles `t1` `(n_occ, n_vir)` and the doubles `t2`
    /// drive each other in local LCCSD. With `w` the weights of the pair's
    /// virtuals and `U = 2 t2 - t2.swap()`:
    ///
    /// `X_ij[a,b] = sum_c (ac|jb) w_c t1[i,c] - sum_k t1[k,a] (ki|jb)`,
    /// `r2 = P (X + X^T)`, and `r1` the transpose of that map on `U`. The
    /// integrals are products of the whitened factors `b_oo`
    /// `(naux, n_occ**2)`, `b_ov` `(naux, n_occ*n_vir)` and `b_vv`
    /// `(naux, n_vir**2)`; `t2` has the symmetry `t_ji = t_ij^T`.
    fn singles_coupling<'py>(
        &self,
        py: Python<'py>,
        t1: PyReadonlyArray2<'_, f64>,
        t2: &Bound<'py, PyPairBlocks>,
        b_oo: PyReadonlyArray2<'_, f64>,
        b_ov: PyReadonlyArray2<'_, f64>,
        b_vv: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, PyPairBlocks)> {
        let _pool = crate::memory_scope::enter(self.at.gb);
        // the four copies are admitted before they are made, and come off the
        // handle's budget for what the coupling then admits
        let mut at = self.at.place();
        let bytes = [&t1, &b_oo, &b_ov, &b_vv]
            .iter()
            .map(|x| x.as_array().len().saturating_mul(8))
            .fold(0usize, usize::saturating_add);
        let _copies = crate::memory_scope::charge("local singles inputs", bytes, at.budget_bytes)
            .map_err(pair_err)?;
        let budget = ferric_core::memory::resolve_budget_bytes(at.budget_bytes);
        at.budget_bytes = Some(budget.saturating_sub(bytes));
        let own = |x: &PyReadonlyArray2<'_, f64>| x.as_array().to_owned();
        let (t1, factors) = (own(&t1), (own(&b_oo), own(&b_ov), own(&b_vv)));
        let t2 = &t2.get().x;
        let (r1, x) = py
            .detach(|| {
                let (oo, ov, vv) = &factors;
                self.sys.singles_coupling((&t1, t2), (oo, ov, vv), at)
            })
            .map_err(pair_err)?;
        Ok((
            PyArray2::from_owned_array(py, r1),
            PyPairBlocks { x, at: self.at },
        ))
    }
    /// `P A x`: `(A x)_ij = F_vv x_ij + x_ij F_vv - sum_k (F_ik x_kj + x_ik
    /// F_kj)` on the pattern, positive definite (`eps_a + eps_b - eps_i -
    /// eps_j` in canonical orbitals).
    fn matvec(&self, py: Python<'_>, x: &Bound<'_, PyPairBlocks>) -> PyResult<PyPairBlocks> {
        let x = &x.get().x;
        self.run(py, |s, at| s.matvec(x, at))
    }
    /// `t` with `P A P t = rhs` (no sign is added: MP2 amplitudes are
    /// `solve(-1 * j)`), by the local drivers' preconditioned CG to `|r| <
    /// rtol |rhs|`; the right-hand side may have any symmetry or none. Returns
    /// `(t, info)`, `info` with `converged`, `iterations`, `relres`, `kappa`
    /// (a lower bound on the preconditioned condition number) and `matvec`
    /// (`"halved"`: one block per pair). A `rhs` without `x_ji = x_ij^T` takes
    /// two solves, for its even and its odd part, each to its share of the
    /// tolerance; `iterations` is that of the longer one. Running out of `max_iter` does not raise: check
    /// `info["converged"]`.
    #[pyo3(signature = (rhs, rtol=1e-10, max_iter=200))]
    fn solve<'py>(
        &self,
        py: Python<'py>,
        rhs: &Bound<'py, PyPairBlocks>,
        rtol: f64,
        max_iter: usize,
    ) -> PyResult<(PyPairBlocks, Bound<'py, PyDict>)> {
        let _pool = crate::memory_scope::enter(self.at.gb);
        let (rhs, at) = (&rhs.get().x, self.at.place());
        let (x, i) = py
            .detach(|| self.sys.solve(rhs, rtol, max_iter, at))
            .map_err(pair_err)?;
        let d = PyDict::new(py);
        d.set_item("converged", i.converged)?;
        d.set_item("iterations", i.iterations)?;
        d.set_item("relres", i.relres)?;
        d.set_item("kappa", i.kappa)?;
        d.set_item("matvec", i.path.as_str())?;
        Ok((PyPairBlocks { x, at: self.at }, d))
    }
    fn __repr__(&self) -> String {
        format!(
            "LocalPairs(n_occ={}, n_vir={}, n_pairs={}, n_kept={})",
            self.sys.n_occ(),
            self.sys.n_vir(),
            self.sys.pairs().len(),
            self.sys.n_kept()
        )
    }
}

/// One value per kept `(i, j, a, b)` of a `LocalPairs`: integrals or
/// amplitudes. `x + y`, `x - y` and `c * x` are `LocalPairs.combine`.
#[pyclass(frozen)]
#[pyo3(name = "PairBlocks")]
pub(super) struct PyPairBlocks {
    x: PairValues,
    at: Storage,
}

impl PyPairBlocks {
    /// `Σ c_k x_k` where this object's results go.
    fn sum(&self, py: Python<'_>, terms: &[(f64, &PairValues)]) -> PyResult<Self> {
        let handle = PyLocalPairs {
            sys: Arc::clone(self.x.system()),
            at: self.at,
        };
        handle.run(py, |s, at| s.combine(terms, at))
    }
}

#[pymethods]
impl PyPairBlocks {
    /// `"memory"` or `"disk"`.
    #[getter]
    fn tier(&self) -> &'static str {
        tier_name(self.x.tier())
    }
    /// Block `p`, `x_ij[a, b]` over the pair's virtuals.
    fn block<'py>(&self, py: Python<'py>, p: usize) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let n = self.x.system().pairs().len();
        if p >= n {
            return Err(input_err(format!("block {p} out of range for {n} pairs")));
        }
        let b = self.x.block(p).map_err(pair_err)?;
        Ok(PyArray2::from_owned_array(py, b))
    }
    /// `y_ij[a, b] = x_ij[b, a]`: `(ib|ja)` from `(ia|jb)`.
    fn swap(&self, py: Python<'_>) -> PyResult<Self> {
        let _pool = crate::memory_scope::enter(self.at.gb);
        let x = py
            .detach(|| self.x.swap(self.at.place()))
            .map_err(pair_err)?;
        Ok(Self { x, at: self.at })
    }
    /// `sum x_ij[a,b] y_ij[a,b]` over the ordered pairs of one pattern.
    fn dot(&self, py: Python<'_>, other: &Bound<'_, PyPairBlocks>) -> PyResult<f64> {
        let y = &other.get().x;
        py.detach(|| self.x.dot(y)).map_err(pair_err)
    }
    /// The dense `[i, j, a, b]` array, zero off the pattern. For checks:
    /// MemoryBudgetError when it exceeds the budget.
    fn to_dense<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray4<f64>>> {
        let budget = self.at.place().budget_bytes;
        let x = py.detach(|| self.x.to_dense(budget)).map_err(pair_err)?;
        Ok(PyArray4::from_owned_array(py, x))
    }
    fn __add__(&self, py: Python<'_>, other: &Bound<'_, PyPairBlocks>) -> PyResult<Self> {
        self.sum(py, &[(1.0, &self.x), (1.0, &other.get().x)])
    }
    fn __sub__(&self, py: Python<'_>, other: &Bound<'_, PyPairBlocks>) -> PyResult<Self> {
        self.sum(py, &[(1.0, &self.x), (-1.0, &other.get().x)])
    }
    fn __mul__(&self, py: Python<'_>, c: f64) -> PyResult<Self> {
        self.sum(py, &[(c, &self.x)])
    }
    fn __rmul__(&self, py: Python<'_>, c: f64) -> PyResult<Self> {
        self.sum(py, &[(c, &self.x)])
    }
    fn __repr__(&self) -> String {
        format!(
            "PairBlocks(n_pairs={}, tier={:?})",
            self.x.system().pairs().len(),
            self.tier()
        )
    }
}

/// What the occupied off-diagonal Fock couplings add to integrals `x[i, j, a, b]`
/// over localized orbitals: `n_ij = sum_{k != i} F_ik x_kj + sum_{k != j} F_kj
/// x_ik`. Over the denominators it is the occupied gate of the smooth cutoff.
#[pyfunction]
fn occupied_couplings<'py>(
    py: Python<'py>,
    f_oo: PyReadonlyArray2<'py, f64>,
    x: PyReadonlyArray4<'py, f64>,
) -> PyResult<Bound<'py, PyArray4<f64>>> {
    let (f_oo, x) = (matrix(&f_oo), x.as_array());
    let (no, nj, nv, nb) = x.dim();
    if f_oo.dim() != (no, no) || nj != no {
        return Err(input_err(format!(
            "f_oo is {:?} and x {:?}: want (no, no) and (no, no, na, nb)",
            f_oo.dim(),
            x.dim()
        )));
    }
    let mut n = Array4::<f64>::zeros((no, no, nv, nb));
    py.detach(|| {
        for i in 0..no {
            for j in 0..no {
                let block = |k: usize, l: usize| x.slice_move(s![k, l, .., ..]);
                n.slice_mut(s![i, j, .., ..])
                    .assign(&ragged::occupied_couplings(&f_oo, (i, j), block));
            }
        }
    });
    Ok(PyArray4::from_owned_array(py, n))
}

/// The switch of the smooth locality maps, for each `x >= 0`:
/// `s(ln(x/at)/ln(ratio))`, `s(u) = u^3 (10 - 15 u + 6 u^2)` on `[0, 1]`. 0 up to
/// `at`, 1 from `ratio * at` on, two continuous derivatives.
#[pyfunction]
fn switch_weight<'py>(
    py: Python<'py>,
    x: PyReadonlyArrayDyn<'py, f64>,
    at: f64,
    ratio: f64,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    if !(at > 0.0 && at.is_finite() && ratio > 1.0 && ratio.is_finite()) {
        return Err(input_err(format!(
            "want finite at > 0 and ratio > 1, got {at} and {ratio}"
        )));
    }
    let w = x.as_array().mapv(|x| Switch { at, ratio }.weight(x));
    Ok(PyArrayDyn::from_owned_array(py, w))
}

/// Register `LocalizedSpaces`, `LocalPairs`, `PairBlocks`,
/// `occupied_couplings` and `switch_weight`.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    register_classes(m)?;
    register_cutoff_functions(m)
}

fn register_classes(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyLocalizedSpaces>()?;
    m.add_class::<PyLocalPairs>()?;
    m.add_class::<PyPairBlocks>()
}

/// What a caller needs to form the gates and weights of the smooth cutoff.
fn register_cutoff_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(occupied_couplings, m)?)?;
    m.add_function(wrap_pyfunction!(switch_weight, m)?)
}
