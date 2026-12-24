//! TDA excitation energies of water against stored PySCF `tddft.TDA` values,
//! fast enough for every CI run. `validation_tddft.rs` compares more molecules
//! and functionals at a tighter bar, with the same density fitting on both
//! sides.
//!
//! # State matching is by CHARACTER, not by energy order
//!
//! `docs/VALIDATION.md` records that BSE-TDA's reported MAE is only a LOWER
//! BOUND because naive nearest-energy matching assigned a bright π→π* to a dark
//! root and double-assigned three N-heterocycle states. That failure mode is
//! avoided here: each PySCF state carries its dominant `(i, a)` pair, and we
//! match on that, then check the energies of the matched pairs. A test that
//! sorted both lists and zipped them could report a small MAE while comparing
//! physically different states.
//!
//! Oscillator strengths are compared too, at a looser tolerance — they are far
//! more sensitive to basis/grid details than the energies, so a tight bound
//! would produce noise failures rather than signal.
//!
//! # Why the energy tolerance is 3e-3 eV and not tighter
//!
//! ferric evaluates the `(ia|jb)` Coulomb coupling through the RI/density-fitted
//! 3-index path; PySCF's `tddft.TDA` uses exact 4-index integrals. So a residual
//! offset is EXPECTED and is not implementation error. The measured signature
//! (dense solver) confirms that reading rather than assuming it — on HF/STO-3G
//! every state deviates in the SAME direction (ferric low) with a tight
//! relative spread:
//!
//! ```text
//!   state   dev (eV)    relative
//!     0     -1.33e-3    -1.01e-4
//!     1     -1.06e-3    -7.01e-5
//!     2     -1.30e-3    -7.76e-5
//!     3     -1.12e-3    -5.82e-5
//!     4     -1.24e-3    -5.61e-5
//!     5     -1.45e-3    -4.99e-5
//!   mean relative deviation -6.9e-5, stdev 1.9e-5
//! ```
//!
//! Uniform sign and a tight relative spread across six states of different
//! character is one systematic mechanism, not scatter. The same ~1.0-1.5e-3 eV
//! band appears for LDA and PBE, i.e. it does not depend on the functional —
//! which is what an RI-on-the-Coulomb-term explanation predicts and what a
//! broken f_xc adapter would NOT produce.
//!
//! 3e-3 eV therefore clears the measured RI floor with ~2x margin while still
//! catching a real defect: the GGA symmetrization bug this suite found showed up
//! as a 3.1e-2 RELATIVE (ia)-block asymmetry, and a wrong kernel term moves
//! excitation energies by tenths of an eV, not thousandths.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_tddft::{run_tddft, TddftConfig, TddftMethod, TddftSolver};

const WATER: &str =
    "3\nwater\nO 0.0000 0.0000 0.1173\nH 0.0000 0.7572 -0.4692\nH 0.0000 -0.7572 -0.4692\n";
const HARTREE_TO_EV: f64 = 27.211_386_245_988;

struct PyState {
    omega_ev: f64,
    osc_length: f64,
    /// `[i, a]` of the largest-|X| amplitude, in PySCF's LOCAL active indexing.
    dominant_ia: [usize; 2],
}

struct PyCase {
    basis: String,
    nocc: usize,
    nvir: usize,
    states: Vec<PyState>,
}

fn load(key: &str) -> PyCase {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/reference/water_tda_dft_pyscf.json"
    );
    let txt = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("missing PySCF TDA reference {path}: {e}"));
    let all: serde_json::Value = serde_json::from_str(&txt).unwrap();
    let c = all
        .get(key)
        .unwrap_or_else(|| panic!("reference has no case {key}"));
    let states = c["states"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| {
            let d = s["dominant_ia"].as_array().unwrap();
            PyState {
                omega_ev: s["omega_ev"].as_f64().unwrap(),
                osc_length: s["osc_length"].as_f64().unwrap(),
                dominant_ia: [
                    d[0].as_u64().unwrap() as usize,
                    d[1].as_u64().unwrap() as usize,
                ],
            }
        })
        .collect();
    PyCase {
        basis: c["basis"].as_str().unwrap().to_string(),
        nocc: c["nocc"].as_u64().unwrap() as usize,
        nvir: c["nvir"].as_u64().unwrap() as usize,
        states,
    }
}

/// Run ferric TDA-DFT for one functional and compare against PySCF.
///
/// `xc` is ferric's functional name; `key` selects the PySCF case. `tol_ev` is
/// the excitation-energy bound; `n_check` limits how many of the lowest states
/// are compared (the high-lying ones are basis-set artifacts on a minimal basis
/// and are not physically meaningful to bound tightly).
fn compare(xc: Option<&str>, key: &str, obs_name: &str, tol_ev: f64, n_check: usize) {
    let py = load(key);
    assert_eq!(py.basis, obs_name, "reference basis mismatch for {key}");

    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled(obs_name).unwrap()).unwrap();
    // cc-pvdz-ri throughout. NOTE this aux is undersized for EXCITATION
    // energies at cc-pVDZ: an aux sweep on water/cc-pVDZ/PBE moves the lowest
    // state 7.3472 (cc-pvdz-ri, naux=84) -> 7.3670 (aug-cc-pvdz-rifit, 118)
    // -> 7.3676 (def2-universal-jkfit, 113), i.e. the two larger sets agree
    // with each other to 6e-4 eV while cc-pvdz-ri sits ~2e-2 eV away. The
    // series converges, so this is genuine RI fitting error, not a bug -- but
    // it is why the cc-pVDZ case carries a looser bound than the STO-3G ones.
    let aux = "cc-pvdz-ri";
    let dfbs = PreparedBasis::new(&mol, &basis::bundled(aux).unwrap()).unwrap();
    let op = Operator::coulomb();
    let ctx = ParallelContext::default();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();

    // NOTE the SCF thresholds are looser for KS than for HF. A KS density
    // cannot converge past the XC grid's own noise floor, so demanding
    // density_conv = 1e-9 makes PBE/B3LYP fail to converge on this grid while
    // HF converges fine (cf. the `energy_conv-is-a-sanity-bound` note in
    // CLAUDE.md). 1e-8 is comfortably tighter than the ~1e-3 eV agreement being
    // asserted downstream.
    // SCF settings. `energy_conv` is a NOT-DESCENDING sanity bound, not a
    // tightness target (see CLAUDE.md). Setting it to 1e-10 puts it below the
    // XC grid's own noise floor, so `de < energy_conv` can never be satisfied
    // and a KS SCF spins to max_iter no matter how well the DENSITY converges.
    //
    // MEASURED on water/cc-pVDZ/PBE, sweeping energy_conv at fixed
    // density_conv = 1e-8:
    //
    //     energy_conv   converged   iters   E (Ha)
    //        1e-10         NO        200    -76.3334713912
    //        1e-8          yes        13    -76.3334713822
    //        1e-6          yes        12    -76.3334713801
    //        1e-3 (deflt)  yes        12    -76.3334713801
    //
    // Same energy to ~1e-8 Ha in every case — it was converged all along and
    // only the exit gate was unreachable. The density threshold is what
    // actually bounds accuracy here, and 1e-8 is far tighter than the ~1e-3 eV
    // agreement asserted downstream.
    let mut cfg = RhfConfig::default()
        .with_density_conv(1e-8)
        .with_max_iter(200);
    cfg.xc = xc.map(|s| s.to_string());
    cfg = cfg.with_ks_fits();
    let ks = solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg).unwrap();
    assert!(ks.converged, "{key}: reference SCF did not converge");

    for solver in [TddftSolver::Dense, TddftSolver::Davidson] {
        let tda_cfg = TddftConfig {
            xc: xc.map(str::to_string),
            solver,
            ..TddftConfig::new(n_check, TddftMethod::Tda)
        };
        let tda = run_tddft(&mol, &obs, &dfbs, &ks, &tda_cfg).unwrap();
        assert_eq!(tda.solver, solver);
        assert_eq!(tda.amplitudes.spaces, [(py.nocc, py.nvir)], "{key}");
        // For a functional the f_xc term must be active, else this re-tests CIS.
        assert_eq!(tda.fxc_included, xc.is_some(), "{key}");
        assert_eq!(tda.excitation_energies.len(), n_check, "{key}");

        let (mut max_dev, mut max_f_dev) = (0.0f64, 0.0f64);
        for (s, want) in py.states.iter().take(n_check).enumerate() {
            // The character check comes first: with another dominant (i, a) the
            // energies compared would belong to different states.
            let pair = tda.amplitudes.dominant_pairs(s, 1, 0.0)[0];
            assert_eq!(
                [pair.occ, pair.vir - py.nocc],
                want.dominant_ia,
                "{key} state {s} ({solver:?}): dominant (i, a) differs"
            );
            let dev = (tda.excitation_energies[s] * HARTREE_TO_EV - want.omega_ev).abs();
            max_dev = max_dev.max(dev);
            max_f_dev = max_f_dev.max((tda.oscillator_strengths[s] - want.osc_length).abs());
        }
        println!("{key} {solver:?}: max |dOmega| {max_dev:.3e} eV, max |df| {max_f_dev:.3e}");
        assert!(
            max_dev < tol_ev,
            "{key} ({solver:?}): max excitation-energy deviation {max_dev:.3e} eV exceeds \
             {tol_ev:.1e} eV"
        );
        // Much more grid and basis sensitive than the energies; a wrong
        // transition dipole shows at O(1).
        assert!(
            max_f_dev < 5e-2,
            "{key} ({solver:?}): max oscillator-strength deviation {max_f_dev:.3e} exceeds 5e-2"
        );
    }
}

/// HF reference: this is CIS, so a failure here is in the (ia) Coulomb and
/// exchange assembly, not in f_xc.
#[test]
fn tda_hf_water_sto3g_matches_pyscf() {
    compare(None, "sto-3g__HF", "sto-3g", 3e-3, 6);
}

/// Pure LDA — the first case where the f_xc adapter is load-bearing, and the
/// simplest kernel (no sigma coupling).
#[test]
fn tda_lda_water_sto3g_matches_pyscf() {
    compare(Some("LDA"), "sto-3g__lda,vwn", "sto-3g", 3e-3, 6);
}

/// Pure GGA — exercises the sigma = |grad rho|^2 coupling terms
/// (v2rhosigma / v2sigma2) that LDA does not touch.
#[test]
fn tda_pbe_water_sto3g_matches_pyscf() {
    compare(Some("pbe"), "sto-3g__pbe,pbe", "sto-3g", 3e-3, 6);
}

/// Hybrid — both a nonzero c_HF on the (ij|ab) term AND the GGA f_xc kernel,
/// so it catches a wrong exact-exchange fraction that the pure functionals
/// cannot (their c_HF is 0, so an error there is invisible).
#[test]
fn tda_b3lyp_water_sto3g_matches_pyscf() {
    compare(Some("b3lyp"), "sto-3g__b3lyp", "sto-3g", 3e-3, 6);
}

/// One real-basis case. STO-3G alone could hide a bug that only appears with a
/// larger virtual space or with polarization functions on the grid.
///
/// Bound is 3e-2 eV, an order looser than the STO-3G cases, because
/// `cc-pvdz-ri` is undersized for excitation energies at this orbital basis
/// (see the aux-sweep note in `compare`). The looseness is an RI-basis
/// limitation, NOT slack for implementation error: the deviation shrinks
/// monotonically toward the exact-integral answer as the aux grows.
#[test]
fn tda_pbe_water_ccpvdz_matches_pyscf() {
    compare(Some("pbe"), "cc-pvdz__pbe,pbe", "cc-pvdz", 3e-2, 6);
}
