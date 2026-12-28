//! The local response of the small-set long range: the dRPA ring and its second-order
//! term from the local fit coefficients, with work per aux atom in its neighbourhood.
//! Derivation: `book/src/13-local-mp2/08-robust-local-fit.md`, "Local response".
//!
//! With the coefficients `c_i` of the Boys-localized occupieds (rows: the functions of
//! the fit domain of `i`, columns: virtuals) the response `x` to the right-hand side
//! `g c` solves `(D + iω) x = g c`, `D = ε_a δ_ij − F_ij`, where
//!
//! * the occupied coupling `F_ij` fades over the coupling window (`F_ii` stays),
//! * the functions `P` on atom `A` respond in the orbitals `i` with weight
//!   `w_i = fade(|R_i − R_A|)` over the spread window, `g = √w`, `x_i = g_i y_i`.
//!
//! Per atom the operator is `g F g` on its few orbitals with `F_ii` on the diagonal, so
//! the solve is one small symmetric eigenproblem and a division per virtual. The
//! stationary form of the response function,
//! `T_PQ = Re[c_P·x_Q + x_P·c_Q − x_P·(D + iω) x_Q]`, is second order in the error of
//! `x`; `χ = 4 W T Wᵀ` with `W = F V` of the metric factor, and the energy is that of the
//! eigenvalues of `χ`, as in the dense route.

use crate::config::QuadratureConfig;
use crate::lr_local_fit::{with_local_fit, LrLocalFit};
use crate::quadrature::{grid_of_reference, FrequencyGrid};
use ferric_core::exec::{Exec, WorkerWidth};
use ferric_core::linalg::{eigh_dc, eigvalsh_dc, Uplo};
use ferric_core::mol::Molecule;
use ferric_core::orbitals::OrbitalSpaces;
use ferric_core::units::ANGSTROM_TO_BOHR;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::cutoff::smoothstep;
use ferric_mp2::local_fit_factor::OccupiedCoefficients;
use ferric_scf::ScfResult;
use ndarray::{s, Array2, Array3, ArrayView2};

/// The two fades of the local response (Å): the occupied coupling and the spread of the
/// response of the functions of an atom over the orbitals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LrLocalResponse {
    /// `(inner, outer)` over which `F_ij` fades with the distance of the two centres.
    pub coupling: (f64, f64),
    /// `(inner, outer)` over which the weight of orbital `i` in the response of atom `A` fades.
    pub spread: (f64, f64),
}

impl LrLocalResponse {
    /// Both windows with `0 < inner < outer`.
    pub fn validate(&self) -> Result<(), FerricError> {
        for (what, (a, b)) in [("coupling", self.coupling), ("spread", self.spread)] {
            if !(a.is_finite() && b.is_finite() && 0.0 < a && a < b) {
                return Err(FerricError::General(format!(
                    "lr_local_response {what} window ({a}, {b}) A: need 0 < inner < outer"
                )));
            }
        }
        Ok(())
    }
}

/// `1` up to `inner`, `0` from `outer` on, `1 − smoothstep` between (Bohr).
fn fade(r: f64, (inner, outer): (f64, f64)) -> f64 {
    1.0 - smoothstep((r - inner) / (outer - inner))
}

fn distance(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// What the response reads.
pub struct ResponseData<'a> {
    /// Fit coefficients of the localized occupieds, aux functions of the small set.
    pub coefficients: &'a dyn OccupiedCoefficients,
    /// `F V`: rows of the factor, columns the aux functions.
    pub dress: ArrayView2<'a, f64>,
    /// Fock matrix in the localized occupieds.
    pub f_oo: ArrayView2<'a, f64>,
    /// Virtual orbital energies.
    pub eps_vir: &'a [f64],
    /// Centres of the occupieds and the positions of the atoms (Bohr).
    pub occupied_centres: &'a [[f64; 3]],
    pub atoms: &'a [[f64; 3]],
    /// The aux functions of each atom, one contiguous range per atom.
    pub atom_functions: &'a [std::ops::Range<usize>],
}

/// Counted work of one run, from the arrays and products actually made.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ResponseCounts {
    /// Wall time of the response and the log-dets of all frequencies, s.
    pub seconds: f64,
    /// Floating-point operations of the products over all frequencies.
    pub flops: f64,
    /// Elements of the largest array held (responses of all atoms at one frequency are
    /// counted together).
    pub largest_array: usize,
    /// Elements of the fit coefficients held (`Σ_i |D_i| · nv`).
    pub fit_elements: usize,
    /// Mean number of orbitals that respond on an atom.
    pub mean_responders: f64,
}

/// The ring and its second-order term.
#[derive(Debug, Clone, Copy)]
pub struct LocalRing {
    /// Wall time of the fits and the factor before the response, s.
    pub setup_seconds: f64,
    pub ring: f64,
    pub second_order: f64,
    pub counts: ResponseCounts,
}

/// The responses of the functions of one atom.
struct Atom {
    functions: std::ops::Range<usize>,
    /// Responding orbitals and their `g`.
    responders: Vec<usize>,
    /// Eigenvalues and `g z` of `g F g`.
    l: Vec<f64>,
    gz: Array2<f64>,
    /// Orbitals `D x` reaches: the responders and those coupled to them.
    reached: Vec<usize>,
}

/// Elements held at one frequency: the rows by orbital of the responses and `D x` of all
/// atoms, those of the atom being made, the matrices of the largest orbital, and `T`, `T2`,
/// `χ` and `W T`.
fn held_elements(atoms: &[Atom], data: &ResponseData<'_>, n: usize) -> usize {
    let nv = data.eps_vir.len();
    let (mut per_atom, mut temporary) = (0, 0);
    let mut rows = vec![(0usize, 0usize); data.coefficients.occupieds()];
    for atom in atoms {
        let np = atom.functions.len();
        let one = 2 * np * (atom.responders.len() + atom.reached.len()) * nv;
        per_atom += one;
        temporary = temporary.max(one);
        atom.responders.iter().for_each(|&i| rows[i].0 += np);
        atom.reached.iter().for_each(|&i| rows[i].1 += np);
    }
    let largest = rows
        .iter()
        .map(|&(x, d)| 2 * (x + d) * nv)
        .max()
        .unwrap_or(0);
    per_atom + temporary + largest + 4 * n * n + data.dress.nrows() * n
}

/// The ring of the local response, `W T Wᵀ` over the quadrature `grid`.
pub fn local_ring(
    data: &ResponseData<'_>,
    windows: &LrLocalResponse,
    grid: &FrequencyGrid,
) -> Result<LocalRing, FerricError> {
    windows.validate()?;
    let started = std::time::Instant::now();
    let (coupling, spread) = (windows.coupling, windows.spread);
    let to_bohr = |(a, b): (f64, f64)| (a * ANGSTROM_TO_BOHR, b * ANGSTROM_TO_BOHR);
    let (coupling, spread) = (to_bohr(coupling), to_bohr(spread));
    let c = data.coefficients;
    let (no, nv) = (c.occupieds(), c.virtuals());
    let n = data.dress.ncols();
    let centres = data.occupied_centres;
    let mut f = data.f_oo.to_owned();
    for i in 0..no {
        for j in 0..no {
            if i != j {
                f[(i, j)] *= fade(distance(&centres[i], &centres[j]), coupling);
            }
        }
    }
    let coefficients: Vec<Array2<f64>> = (0..no)
        .map(|i| c.coefficients(i))
        .collect::<Result<_, _>>()?;
    let atoms = atoms_of(data, &f, spread, coupling)?;
    let _held = ferric_core::memory::pool::reserve_global(
        "rs-mp2-rpa local response (responses of all atoms, one orbital, T and chi)",
        8 * held_elements(&atoms, data, n),
    )?;
    let lowest = data.eps_vir.iter().copied().fold(f64::INFINITY, f64::min);
    let highest = atoms
        .iter()
        .flat_map(|a| a.l.iter().copied())
        .fold(f64::NEG_INFINITY, f64::max);
    if lowest <= highest {
        return Err(FerricError::General(format!(
            "lr_local_response: the lowest virtual {lowest} is not above the occupied operator {highest}"
        )));
    }
    let mut counts = ResponseCounts {
        fit_elements: coefficients.iter().map(Array2::len).sum(),
        mean_responders: atoms.iter().map(|a| a.responders.len() as f64).sum::<f64>()
            / atoms.len().max(1) as f64,
        ..Default::default()
    };
    let (mut ring, mut second) = (0.0, 0.0);
    for (&omega, &weight) in grid.freqs.iter().zip(&grid.weights) {
        let t = response_matrix(data, (&f, &coefficients, &atoms), omega, n, &mut counts);
        let w = data.dress;
        let chi = (w.dot(&t).dot(&w.t())) * 4.0;
        counts.flops += 2.0 * (w.nrows() * n * (n + w.nrows())) as f64;
        let chi = (&chi + &chi.t()) * 0.5;
        let lambda = eigvalsh_dc(&chi, Uplo::Upper)?;
        if lambda.iter().any(|&l| l <= -1.0) {
            return Err(FerricError::General(
                "lr_local_response: the response function has an eigenvalue at or below -1; \
                 the windows are too narrow"
                    .into(),
            ));
        }
        let dielectric: Vec<f64> = lambda.iter().map(|l| 1.0 + l).collect();
        ring += weight * crate::energy::trace_log_sum(&dielectric);
        second -= weight * lambda.iter().map(|l| l * l).sum::<f64>() / 2.0;
    }
    let two_pi = 2.0 * std::f64::consts::PI;
    counts.seconds = started.elapsed().as_secs_f64();
    let _ = nv;
    Ok(LocalRing {
        setup_seconds: 0.0,
        ring: ring / two_pi,
        second_order: second / two_pi,
        counts,
    })
}

/// The responders, the operator and what it reaches, of every atom with functions.
fn atoms_of(
    data: &ResponseData<'_>,
    f: &Array2<f64>,
    spread: (f64, f64),
    coupling: (f64, f64),
) -> Result<Vec<Atom>, FerricError> {
    let no = f.nrows();
    let mut out = Vec::new();
    for (a, functions) in data.atom_functions.iter().enumerate() {
        if functions.is_empty() {
            continue;
        }
        let w: Vec<f64> = data
            .occupied_centres
            .iter()
            .map(|r| fade(distance(r, &data.atoms[a]), spread))
            .collect();
        let responders: Vec<usize> = (0..no).filter(|&i| w[i] > 0.0).collect();
        let g: Vec<f64> = responders.iter().map(|&i| w[i].sqrt()).collect();
        let nq = responders.len();
        let m = Array2::from_shape_fn((nq, nq), |(p, q)| {
            let (i, j) = (responders[p], responders[q]);
            if i == j {
                f[(i, i)]
            } else {
                g[p] * f[(i, j)] * g[q]
            }
        });
        let (l, z) = eigh_dc(&m, Uplo::Upper)?;
        let gz = Array2::from_shape_fn((nq, nq), |(p, k)| g[p] * z[(p, k)]);
        let reached: Vec<usize> = (0..no)
            .filter(|&i| responders.iter().any(|&j| i == j || f[(i, j)] != 0.0))
            .collect();
        out.push(Atom {
            functions: functions.clone(),
            responders,
            l,
            gz,
            reached,
        });
    }
    let _ = coupling;
    Ok(out)
}

/// The rows of one orbital over the atoms that respond in it (`x`) or that `D x` reaches
/// (`dx`): the function of each row, and the real and imaginary parts.
#[derive(Default)]
struct Rows {
    functions: Vec<usize>,
    re: Vec<f64>,
    im: Vec<f64>,
}

impl Rows {
    /// Append the rows of `atom`'s functions for its orbital number `at`.
    fn push(
        &mut self,
        functions: std::ops::Range<usize>,
        (re, im): (&Array3<f64>, &Array3<f64>),
        at: usize,
    ) {
        self.functions.extend(functions);
        self.re.extend(re.slice(s![at, .., ..]).iter());
        self.im.extend(im.slice(s![at, .., ..]).iter());
    }

    /// The rows as two matrices of `nv` columns, moved out.
    fn matrices(&mut self, nv: usize) -> (Array2<f64>, Array2<f64>) {
        let shape = (self.functions.len(), nv);
        let make = |v: &mut Vec<f64>| {
            Array2::from_shape_vec(shape, std::mem::take(v)).expect("rows of nv")
        };
        (make(&mut self.re), make(&mut self.im))
    }
}

/// What the products of one orbital give: its block of `T` (`rows × responding rows`) and of
/// `T2` (`responding rows × reached rows`), and their operation counts.
struct OrbitalBlocks {
    t1: Array2<f64>,
    t2: Array2<f64>,
    responding: Vec<usize>,
    reached: Vec<usize>,
    flops: f64,
}

/// The responses of every atom at `omega` and `T`, assembled orbital by orbital: the
/// rows of an orbital over all atoms are contiguous, so each orbital is a few products.
/// Atoms, then orbitals, run as tiles of the shared executor and are consumed in
/// ascending order, so the bits are those of one thread at any width.
fn response_matrix(
    data: &ResponseData<'_>,
    (f, coefficients, atoms): (&Array2<f64>, &[Array2<f64>], &[Atom]),
    omega: f64,
    n: usize,
    counts: &mut ResponseCounts,
) -> Array2<f64> {
    const WHAT: &str = "rs-mp2-rpa local response: responses of one atom, products of one orbital";
    let nv = data.eps_vir.len();
    let no = coefficients.len();
    counts.largest_array = held_elements(atoms, data, n);
    let resident = 8 * counts.largest_array;
    let mut results: Vec<(Array3<f64>, Array3<f64>, Array3<f64>, Array3<f64>)> =
        Vec::with_capacity(atoms.len());
    let exec = Exec::driver();
    let one_atom =
        |a: &Atom| 8 * 4 * a.functions.len() * (a.responders.len() + a.reached.len()) * nv;
    let width = WorkerWidth::beside_live(
        atoms.iter().map(one_atom).max().unwrap_or(0),
        resident,
        None,
    );
    let _charge = width.charge_soft(WHAT, atoms.len());
    exec.tiles(
        WHAT,
        atoms.len(),
        width,
        |k| {
            let atom = &atoms[k];
            let mut local = ResponseCounts::default();
            let (xr, xi) = respond(data, atom, coefficients, omega, nv, &mut local);
            let (dr, di) = coupled(data, (atom, f), (&xr, &xi), omega, &mut local);
            (xr, xi, dr, di, local.flops)
        },
        |_, (xr, xi, dr, di, flops)| {
            counts.flops += flops;
            results.push((xr, xi, dr, di));
        },
    );
    // For each orbital, the atoms that respond in it and that reach it, with its place there.
    let (mut responds_in, mut reached_by) = (vec![Vec::new(); no], vec![Vec::new(); no]);
    for (k, atom) in atoms.iter().enumerate() {
        atom.responders
            .iter()
            .enumerate()
            .for_each(|(q, &i)| responds_in[i].push((k, q)));
        atom.reached
            .iter()
            .enumerate()
            .for_each(|(r, &i)| reached_by[i].push((k, r)));
    }
    let mut t1 = Array2::<f64>::zeros((n, n));
    let mut t2 = Array2::<f64>::zeros((n, n));
    let rows_of = |places: &[(usize, usize)],
                   pick: fn(
        &(Array3<f64>, Array3<f64>, Array3<f64>, Array3<f64>),
    ) -> (&Array3<f64>, &Array3<f64>)| {
        let mut rows = Rows::default();
        for &(k, at) in places {
            rows.push(atoms[k].functions.clone(), pick(&results[k]), at);
        }
        rows
    };
    let one_orbital = |i: usize| {
        let rows = |places: &[(usize, usize)]| -> usize {
            places.iter().map(|&(k, _)| atoms[k].functions.len()).sum()
        };
        let (x, d) = (rows(&responds_in[i]), rows(&reached_by[i]));
        8 * (2 * x * nv + 2 * d * nv + data.coefficients.functions(i).len() * x + x * d)
    };
    let width =
        WorkerWidth::beside_live((0..no).map(one_orbital).max().unwrap_or(0), resident, None);
    let _charge = width.charge_soft(WHAT, no);
    exec.tiles(
        WHAT,
        no,
        width,
        |i| {
            let mut xs = rows_of(&responds_in[i], |r| (&r.0, &r.1));
            let mut ds = rows_of(&reached_by[i], |r| (&r.2, &r.3));
            let (xr, xi) = xs.matrices(nv);
            let (dr, di) = ds.matrices(nv);
            let flops = 2.0 * (data.coefficients.functions(i).len() * nv * xr.nrows()) as f64
                + 4.0 * (xr.nrows() * dr.nrows() * nv) as f64;
            OrbitalBlocks {
                t1: coefficients[i].dot(&xr.t()),
                t2: xr.dot(&dr.t()) - xi.dot(&di.t()),
                responding: xs.functions,
                reached: ds.functions,
                flops,
            }
        },
        |i, blocks| {
            counts.flops += blocks.flops;
            for (r, &p) in data.coefficients.functions(i).iter().enumerate() {
                for (c, &q) in blocks.responding.iter().enumerate() {
                    t1[(p, q)] += blocks.t1[(r, c)];
                }
            }
            for (r, &p) in blocks.responding.iter().enumerate() {
                for (c, &q) in blocks.reached.iter().enumerate() {
                    t2[(p, q)] += blocks.t2[(r, c)];
                }
            }
        },
    );
    &t1 + &t1.t() - (&t2 + &t2.t()) * 0.5
}

/// `x[q, P, a]` of the responders and the functions of `atom` (real and imaginary part): one
/// product into the eigenbasis of the responders, a division, and one product back, over all
/// functions and virtuals at once.
fn respond(
    data: &ResponseData<'_>,
    atom: &Atom,
    coefficients: &[Array2<f64>],
    omega: f64,
    nv: usize,
    counts: &mut ResponseCounts,
) -> (Array3<f64>, Array3<f64>) {
    let (np, nq) = (atom.functions.len(), atom.responders.len());
    // c of the responders at the functions of the atom
    let mut rhs = Array3::<f64>::zeros((nq, np, nv));
    for (q, &i) in atom.responders.iter().enumerate() {
        let rows = data.coefficients.functions(i);
        for (r, &p) in rows.iter().enumerate() {
            if atom.functions.contains(&p) {
                let at = p - atom.functions.start;
                rhs.slice_mut(s![q, at, ..]).assign(&coefficients[i].row(r));
            }
        }
    }
    let wide = (nq, np * nv);
    let rhs = rhs.into_shape_with_order(wide).expect("contiguous");
    // y[k, (P, a)] = Σ_q (g z)[q, k] c[q, (P, a)]
    let mut y = atom.gz.t().dot(&rhs);
    counts.flops += 2.0 * (nq * nq * np * nv) as f64;
    let mut yi = Array2::<f64>::zeros(wide);
    for k in 0..nq {
        for (idx, v) in y.row_mut(k).iter_mut().enumerate() {
            let d = data.eps_vir[idx % nv] - atom.l[k];
            let den = d * d + omega * omega;
            yi[(k, idx)] = -*v * omega / den;
            *v *= d / den;
        }
    }
    let back = |m: &Array2<f64>| {
        atom.gz
            .dot(m)
            .into_shape_with_order((nq, np, nv))
            .expect("contiguous")
    };
    counts.flops += 4.0 * (nq * nq * np * nv) as f64;
    (back(&y), back(&yi))
}

/// `(D + iω) x` of the responders over the orbitals it reaches, `[r, P, a]`: the coupling
/// `F x` is one product over all functions and virtuals.
fn coupled(
    data: &ResponseData<'_>,
    (atom, f): (&Atom, &Array2<f64>),
    (xr, xi): (&Array3<f64>, &Array3<f64>),
    omega: f64,
    counts: &mut ResponseCounts,
) -> (Array3<f64>, Array3<f64>) {
    let nv = data.eps_vir.len();
    let (nq, np, nr) = (atom.responders.len(), xr.shape()[1], atom.reached.len());
    let fr = Array2::from_shape_fn((nr, nq), |(r, q)| f[(atom.reached[r], atom.responders[q])]);
    let wide = |x: &Array3<f64>| {
        x.view()
            .into_shape_with_order((nq, np * nv))
            .expect("contiguous")
            .to_owned()
    };
    let (fx_r, fx_i) = (fr.dot(&wide(xr)), fr.dot(&wide(xi)));
    counts.flops += 4.0 * (nr * nq * np * nv) as f64;
    let (mut dr, mut di) = (
        Array3::<f64>::zeros((nr, np, nv)),
        Array3::<f64>::zeros((nr, np, nv)),
    );
    for (r, i) in atom.reached.iter().enumerate() {
        let q = atom.responders.binary_search(i).ok();
        for p in 0..np {
            for a in 0..nv {
                let e = data.eps_vir[a];
                let (vr, vi) = q.map_or((0.0, 0.0), |q| (xr[(q, p, a)], xi[(q, p, a)]));
                let at = p * nv + a;
                dr[(r, p, a)] = e * vr - omega * vi - fx_r[(r, at)];
                di[(r, p, a)] = e * vi + omega * vr - fx_i[(r, at)];
            }
        }
    }
    (dr, di)
}

/// The local ring of `op` in the aux set `dfbs` from the local fits of `fit_setting`.
pub(crate) fn local_terms(
    bases: (&PreparedBasis, &PreparedBasis),
    op: Operator,
    reference: (&ScfResult, &OrbitalSpaces, &Molecule),
    settings: (&LrLocalFit, &LrLocalResponse, &QuadratureConfig),
    (budget, frozen_core): (usize, usize),
) -> Result<LocalRing, FerricError> {
    let (rhf, spaces, mol) = reference;
    let (fit_setting, windows, quadrature) = settings;
    let space = *spaces.closed_shell()?;
    let grid = grid_of_reference(quadrature, mol, rhf, frozen_core)?;
    let dfbs = bases.1;
    let atoms: Vec<[f64; 3]> = dfbs.atoms().iter().map(|a| [a.x, a.y, a.z]).collect();
    let ranges = dfbs.atom_ao_ranges();
    let eps_vir = space.virtuals().energies(rhf.eps_r()).to_vec();
    let started = std::time::Instant::now();
    let mut ring = with_local_fit(
        bases,
        op,
        (rhf, spaces),
        (fit_setting, budget),
        |fits, p| {
            let f_oo = p.c_loc.t().dot(&rhf.fock_r().dot(&p.c_loc));
            let data = ResponseData {
                coefficients: fits,
                dress: p.dress.view(),
                f_oo: f_oo.view(),
                eps_vir: &eps_vir,
                occupied_centres: &p.centres,
                atoms: &atoms,
                atom_functions: &ranges,
            };
            local_ring(&data, windows, &grid)
        },
    )?;
    ring.setup_seconds = started.elapsed().as_secs_f64() - ring.counts.seconds;
    Ok(ring)
}
