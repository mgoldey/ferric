//! Claims this format must hold. The mutants these were seen to fail against are
//! listed in the PR that introduced them. Kills cannot test the fsyncs: a killed
//! process's writes survive in the page cache, so only power loss would differ.

use super::format::{self, Members, WriteStage};
use super::identity::{ProcessSettings, ENV_SWITCHES};
use super::*;
use crate::diis::DiisFlavor;
use crate::result::{
    ConvergenceReport, DfJkRoute, DiisFallback, GradientVetoes, NonAufbauRefusals, ScfExit, Spin,
};
use crate::rhf::RhfConfig;
use ferric_core::basis::{bundled, BasisSet};
use ferric_core::external_potential::{ExternalPotential, PointCharge, SmearedCharge};
use ferric_core::gpu::provenance::PrecisionRecord;
use ferric_core::mol::Molecule;
use ferric_integrals::operator::{Operator, OperatorKind};
use ndarray::{Array1, Array2, Axis, ShapeBuilder};
use std::collections::BTreeSet;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

const WATER: &str = "3\nwater\nO 0 0 0.117\nH 0 0.757 -0.470\nH 0 -0.757 -0.470\n";

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

/// A private directory per test, removed at the end.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("ferric-ckpt-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn file(&self) -> PathBuf {
        self.0.join("state.npz")
    }
    fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(&self.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn clean_build() -> BuildStamp {
    BuildStamp {
        version: "0.0.0.dev1".to_string(),
        commit: Some("a".repeat(40)),
        dirty: Some(false),
    }
}

/// Everything an identity is computed from.
#[derive(Clone)]
struct Scenario {
    mol: Molecule,
    basis: BasisSet,
    spin: Spin,
    op: Operator,
    config: RhfConfig,
    process: ProcessSettings,
}

/// Fixed, so these tests do not depend on the environment they run in.
fn fixed_process() -> ProcessSettings {
    ProcessSettings {
        eri_precision: 1e-20,
        ecp_backend: "quadrature".to_string(),
        lindep_thresh: 1e-6,
        precision: "F64 MixedKernelSet(0)".to_string(),
        gpu_mode: "Off".to_string(),
        libint_version: "2.7.2".to_string(),
        cargo_features: "mpi=false gpu=false cfmm-incomplete=false".to_string(),
        env: vec![None; ENV_SWITCHES.len()],
    }
}

impl Scenario {
    fn water(spin: Spin) -> Self {
        Self {
            mol: Molecule::parse_xyz(WATER, 0, 1).unwrap(),
            basis: bundled("sto-3g").unwrap(),
            spin,
            op: Operator::coulomb(),
            config: RhfConfig::default(),
            process: fixed_process(),
        }
    }
    fn identity(&self) -> ScfIdentity {
        ScfIdentity::with_process(
            &self.mol,
            &self.basis,
            self.spin,
            &self.op,
            &self.config,
            &self.process,
        )
        .unwrap()
    }
}

/// `tag + sqrt(i + 1) / (j + 2)`: every value distinct, none a short decimal, and
/// correctly rounded in IEEE arithmetic, so the Python test recomputes it exactly.
fn value(tag: f64, i: usize, j: usize) -> f64 {
    tag + ((i + 1) as f64).sqrt() / ((j + 2) as f64)
}

fn c_order(tag: f64, n: usize, m: usize) -> Array2<f64> {
    Array2::from_shape_fn((n, m), |(i, j)| value(tag, i, j))
}

fn f_order(tag: f64, n: usize, m: usize) -> Array2<f64> {
    Array2::from_shape_fn((n, m).f(), |(i, j)| value(tag, i, j))
}

fn eps(tag: f64, n: usize) -> Vec<f64> {
    (0..n).map(|k| tag - ((k + 1) as f64) / 3.0).collect()
}

const NMO: usize = 6;

fn orbitals(spin: Spin, nao: usize) -> OrbitalState {
    let open = spin != Spin::Restricted;
    OrbitalState {
        spin,
        density_total: c_order(1.0, nao, nao),
        density_alpha: f_order(2.0, nao, nao),
        density_beta: open.then(|| c_order(3.0, nao, nao)),
        // nmo < nao, as in a linearly dependent basis.
        mos_alpha: f_order(4.0, nao, NMO),
        mos_beta: open.then(|| f_order(5.0, nao, NMO)),
        eps_alpha: eps(6.0, NMO),
        eps_beta: open.then(|| eps(7.0, NMO)),
    }
}

fn route() -> DfJkRoute {
    DfJkRoute {
        j_aux: Some(crate::FitBasis::bundled("def2-universal-jkfit").unwrap()),
        k_aux: None,
        rsh_k: Some((crate::FitBasis::bundled("cc-pvtz-jkfit").unwrap(), 0.3)),
        op: Operator::erfc(0.4),
        budget_bytes: 123_456_789,
        // The frozen v1 file predates the field, which reads back as f64.
        ri_j_precision: crate::df_j::RiJPrecision::F64,
        // The frozen v1 file predates the field, which reads back as f64.
        ri_k_precision: crate::df_k::RiKPrecision::F64,
        // The frozen v1 file predates the field: both halves fitted.
        rsh_sr_exact: false,
        // The frozen v1 file predates the field: no screen to follow.
        j_pair_thresh: 0.0,
    }
}

/// An f32 RI-J route and a pair screen survive the write/read round trip (the
/// fixture above is f64 and unscreened, what a file without the keys reads
/// back as).
#[test]
fn an_f32_ri_j_route_round_trips() {
    let route = DfJkRoute {
        ri_j_precision: crate::df_j::RiJPrecision::F32,
        j_pair_thresh: 1e-12,
        ..route()
    };
    let back = format::route_from_meta(format::route_to_meta(&route)).unwrap();
    assert_eq!(back, route);
}

/// A fitting basis that is not bundled travels inside the file: the route
/// reads back with the same set (equal by content, same label), through the
/// JSON meta the file stores. A route of bundled sets only writes no
/// `custom_aux` key, so those files are byte-identical to before the field.
#[test]
fn a_custom_fit_basis_round_trips_inside_the_route() {
    let mut set = ferric_core::basis::bundled("def2-universal-jkfit").unwrap();
    set.shells.get_mut(&8).unwrap().pop();
    set.shells.get_mut(&1).unwrap()[0].exponents[0] *= 1.25;
    let custom = crate::FitBasis::new(set);
    assert!(!custom.is_bundled());
    let custom_route = DfJkRoute {
        j_aux: Some(custom.clone()),
        k_aux: Some(custom.clone()),
        ..route()
    };
    let json = serde_json::to_vec(&format::route_to_meta(&custom_route)).unwrap();
    let meta: format::RouteMeta = serde_json::from_slice(&json).unwrap();
    let back = format::route_from_meta(meta).unwrap();
    assert_eq!(back, custom_route);
    let back_j = back.j_aux.unwrap();
    assert_eq!(back_j.label(), custom.label());
    assert_eq!(back_j.set().shells, custom.set().shells);

    let bundled = serde_json::to_string(&format::route_to_meta(&route())).unwrap();
    assert!(!bundled.contains("custom_aux"), "{bundled}");
}

/// A label naming a custom set the file does not carry is a format error,
/// not a silent fall-back to a bundled set of a similar name.
#[test]
fn a_custom_label_without_its_set_is_refused() {
    let mut set = ferric_core::basis::bundled("def2-universal-jkfit").unwrap();
    set.shells.get_mut(&8).unwrap().pop();
    let route = DfJkRoute {
        j_aux: Some(crate::FitBasis::new(set)),
        ..route()
    };
    let mut meta = format::route_to_meta(&route);
    meta.custom_aux.clear();
    assert!(format::route_from_meta(meta).is_err());
}

fn report() -> ConvergenceReport {
    ConvergenceReport {
        iteration: 12,
        de: 1e-9,
        // The report legitimately holds infinities, which JSON numbers cannot.
        dp_rms: f64::INFINITY,
        dp_max: 3e-7,
        err_max: 4e-6,
        energy_conv: 1e-3,
        density_conv: 1e-6,
        density_max_conv: None,
        de_noise_floor: Some(2e-5),
        diis_fallback: Some(DiisFallback {
            iteration: 3,
            err_max: 0.5,
            bound: 0.25,
            flavor: "ADIIS",
        }),
        gradient_vetoes: Some(GradientVetoes {
            count: 2,
            last_iteration: 9,
            last_orbital_gradient: 1e-3,
            bound: 1e-4,
        }),
        non_aufbau_refusals: Some(NonAufbauRefusals {
            count: 1,
            last_iteration: 5,
            last_energy_drop: -0.7,
            tol: 1e-6,
        }),
        one_step_energy_drop: Some(-3.5e-13),
    }
}

fn eri_route() -> crate::incore_jk::EriRoute {
    crate::incore_jk::EriRoute {
        nbasis: 7,
        bytes: 123_456,
        quartets: 789,
        build_seconds: 0.25,
        mode: crate::incore_jk::EriMode::Incore,
    }
}

/// A long-range exchange record on the closed-shell state (the only spin
/// whose SCF writes one).
fn rsh_lr_record(spin: Spin) -> Option<crate::rsh_lr::RshLrRecord> {
    (spin == Spin::Restricted).then_some(crate::rsh_lr::RshLrRecord {
        exchange: crate::RshLrExchange::Cosx,
        anchored: true,
        exact_builds: 2,
        cheap_builds: 11,
        anchors: 2,
        failed_verifications: 1,
        ..Default::default()
    })
}

/// A plain choice, one that departs from the budget's in every way, and one
/// made from the GPU's memory.
fn run_choices() -> Vec<ferric_core::memory::choices::Choice> {
    use ferric_core::memory::{choices::Choice, BudgetResolution, BudgetSource};
    let plain = Choice {
        site: "ri-jk-route".into(),
        chosen: "J and K from the pair-major tensor".to_string(),
        budget: BudgetResolution {
            bytes: 3 << 30,
            source: BudgetSource::UnifiedEnv,
        },
        narrowed: None,
        fitted: None,
        changed: None,
    };
    let departed = Choice {
        site: "ri-j-block".into(),
        budget: BudgetResolution {
            bytes: 12_345,
            source: BudgetSource::Nominal,
        },
        narrowed: Some("48 rows do not fit".to_string()),
        fitted: Some("half a block fits".to_string()),
        changed: Some("0.1 GB free".to_string()),
        ..plain.clone()
    };
    let on_device = Choice {
        site: "on-device".into(),
        budget: BudgetResolution {
            bytes: 6 << 30,
            source: BudgetSource::Device,
        },
        ..plain.clone()
    };
    vec![plain, departed, on_device]
}

fn final_state(spin: Spin, nao: usize) -> FinalState {
    let open = spin != Spin::Restricted;
    FinalState {
        energy: -74.962_991_23,
        one_electron_energy: -122.5,
        nuclear_repulsion: 9.25,
        fock_alpha: c_order(8.0, nao, nao),
        fock_beta: open.then(|| f_order(9.0, nao, nao)),
        rohf_spin_focks: (spin == Spin::RestrictedOpen)
            .then(|| (c_order(10.0, nao, nao), f_order(11.0, nao, nao))),
        df_jk: Some(route()),
        exit: ScfExit::Converged,
        converged: true,
        iterations: 13,
        computed_quartets: 4242,
        convergence: Some(report()),
        precision_summary: "f64".to_string(),
        precision_detail: format!("{:?}", PrecisionRecord::f64()),
        precision_json: Some(PrecisionRecord::f64().to_json().to_string()),
        eri_route: Some(eri_route()),
        writer_threads: Some(3),
        rsh_lr: rsh_lr_record(spin),
        run_choices: run_choices(),
        not_stored: Vec::new(),
    }
}

fn final_ck(spin: Spin) -> Checkpoint {
    let identity = Scenario::water(spin).identity();
    let nao = identity.nao;
    Checkpoint {
        build: clean_build(),
        identity,
        orbitals: orbitals(spin, nao),
        final_state: Some(final_state(spin, nao)),
        iteration: 13,
        file_hash: None,
    }
}

const ALL_SPINS: [Spin; 3] = [Spin::Restricted, Spin::Unrestricted, Spin::RestrictedOpen];

/// Values by bit pattern, and the layout in memory.
fn same_array(a: &Array2<f64>, b: &Array2<f64>) -> bool {
    a.shape() == b.shape()
        && a.is_standard_layout() == b.is_standard_layout()
        && a.as_slice_memory_order().map(same_slice_bits_owned)
            == b.as_slice_memory_order().map(same_slice_bits_owned)
}

fn same_slice_bits_owned(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn same_opt(a: &Option<Array2<f64>>, b: &Option<Array2<f64>>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => same_array(x, y),
        (None, None) => true,
        _ => false,
    }
}

fn same_vec(a: &[f64], b: &[f64]) -> bool {
    same_slice_bits_owned(a) == same_slice_bits_owned(b)
}

fn same_final(a: &FinalState, b: &FinalState) -> bool {
    let same_spin_focks = match (&a.rohf_spin_focks, &b.rohf_spin_focks) {
        (Some((x, y)), Some((u, v))) => same_array(x, u) && same_array(y, v),
        (None, None) => true,
        _ => false,
    };
    a.energy.to_bits() == b.energy.to_bits()
        && a.one_electron_energy.to_bits() == b.one_electron_energy.to_bits()
        && a.nuclear_repulsion.to_bits() == b.nuclear_repulsion.to_bits()
        && same_array(&a.fock_alpha, &b.fock_alpha)
        && same_opt(&a.fock_beta, &b.fock_beta)
        && same_spin_focks
        && a.df_jk == b.df_jk
        && (a.exit, a.converged, a.iterations, a.computed_quartets)
            == (b.exit, b.converged, b.iterations, b.computed_quartets)
        && same_report(&a.convergence, &b.convergence)
        && a.precision_summary == b.precision_summary
        && a.precision_detail == b.precision_detail
        && a.precision_json == b.precision_json
        && a.eri_route == b.eri_route
        && a.writer_threads == b.writer_threads
        && a.rsh_lr == b.rsh_lr
        && a.run_choices == b.run_choices
        && a.not_stored == b.not_stored
}

/// `ConvergenceReport` by `PartialEq` would pass `-0.0 == 0.0`; its `Debug` does not.
fn same_report(a: &Option<ConvergenceReport>, b: &Option<ConvergenceReport>) -> bool {
    format!("{a:?}") == format!("{b:?}")
}

fn same_state(a: &Checkpoint, b: &Checkpoint) -> bool {
    let (x, y) = (&a.orbitals, &b.orbitals);
    let finals = match (&a.final_state, &b.final_state) {
        (Some(s), Some(t)) => same_final(s, t),
        (None, None) => true,
        _ => false,
    };
    x.spin == y.spin
        && same_array(&x.density_total, &y.density_total)
        && same_array(&x.density_alpha, &y.density_alpha)
        && same_opt(&x.density_beta, &y.density_beta)
        && same_array(&x.mos_alpha, &y.mos_alpha)
        && same_opt(&x.mos_beta, &y.mos_beta)
        && same_vec(&x.eps_alpha, &y.eps_alpha)
        && x.eps_beta.as_deref().map(same_slice_bits_owned)
            == y.eps_beta.as_deref().map(same_slice_bits_owned)
        && a.iteration == b.iteration
        && finals
}

fn same_checkpoint(a: &Checkpoint, b: &Checkpoint) -> bool {
    same_state(a, b) && a.identity == b.identity && a.build == b.build
}

fn round_trip(ck: &Checkpoint) -> Checkpoint {
    let dir = Scratch::new();
    let hash = ck.write(&dir.file()).unwrap();
    let back = Checkpoint::read(&dir.file()).unwrap();
    assert_eq!(back.file_hash, Some(hash));
    back
}

// ---------------------------------------------------------------- round trip

#[test]
fn final_and_mid_run_files_round_trip_bitwise_for_every_spin_kind() {
    for spin in ALL_SPINS {
        let ck = final_ck(spin);
        assert!(same_checkpoint(&ck, &round_trip(&ck)), "final {spin:?}");
        let mut mid = final_ck(spin);
        mid.final_state = None;
        mid.iteration = 5;
        let back = round_trip(&mid);
        assert!(same_checkpoint(&mid, &back), "mid-run {spin:?}");
        assert!(back.final_state.is_none());
    }
}

#[test]
fn memory_layout_survives_in_both_orders() {
    let mut ck = final_ck(Spin::Restricted);
    assert!(ck.orbitals.density_total.is_standard_layout());
    assert!(!ck.orbitals.density_alpha.is_standard_layout());
    ck.orbitals.mos_alpha = f_order(4.0, 7, NMO);
    let back = round_trip(&ck);
    assert!(back.orbitals.density_total.is_standard_layout());
    assert!(!back.orbitals.density_alpha.is_standard_layout());
    assert!(!back.orbitals.mos_alpha.is_standard_layout());
    // Flat indexing, which is what layout decides, sees the same numbers.
    assert_eq!(
        same_slice_bits_owned(back.orbitals.density_alpha.as_slice_memory_order().unwrap()),
        same_slice_bits_owned(ck.orbitals.density_alpha.as_slice_memory_order().unwrap()),
    );
}

#[test]
fn an_eigensolver_output_round_trips_in_the_layout_it_came_in() {
    use ndarray_linalg::{Eigh, UPLO};
    let symmetric = Array2::from_shape_fn((7, 7), |(i, j)| value(0.0, i.min(j), i.max(j)));
    let (w, v) = symmetric.eigh(UPLO::Lower).unwrap();
    let mut ck = final_ck(Spin::Restricted);
    ck.orbitals.eps_alpha = w.to_vec();
    ck.orbitals.mos_alpha = v;
    let back = round_trip(&ck);
    assert!(same_array(&back.orbitals.mos_alpha, &ck.orbitals.mos_alpha));
}

#[test]
fn a_non_contiguous_layout_keeps_its_values_and_verifies_on_read() {
    let mut ck = final_ck(Spin::Restricted);
    let mut reversed = c_order(1.0, 7, 7);
    reversed.invert_axis(Axis(0));
    let expected = reversed.clone();
    ck.orbitals.density_total = reversed;
    let back = round_trip(&ck);
    for (a, b) in back.orbitals.density_total.iter().zip(expected.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!(back.orbitals.density_total.is_standard_layout());
}

#[test]
fn extreme_finite_values_round_trip_including_through_json() {
    let mut ck = final_ck(Spin::Restricted);
    let extremes = [
        -0.0,
        5e-324,
        f64::MAX,
        f64::MIN_POSITIVE,
        1.0 + f64::EPSILON,
        -1e-300,
    ];
    ck.orbitals.eps_alpha = extremes.to_vec();
    let state = ck.final_state.as_mut().unwrap();
    state.energy = -0.0;
    state.one_electron_energy = 5e-324;
    state.nuclear_repulsion = f64::MAX;
    ck.identity.coords_bohr[0] = [-0.0, 5e-324, 1.0 + f64::EPSILON];
    let back = round_trip(&ck);
    assert!(same_checkpoint(&ck, &back));
}

#[test]
fn df_jk_route_is_never_confused_with_exact() {
    let mut exact = final_ck(Spin::Restricted);
    exact.final_state.as_mut().unwrap().df_jk = None;
    assert_eq!(round_trip(&exact).final_state.unwrap().df_jk, None);
    for op in [
        Operator::coulomb(),
        Operator::erf(0.33),
        Operator::erfc(0.42),
        Operator::terfc(1.05),
        Operator::terf_with_omega(1.05, 0.7),
        Operator::yukawa(0.5),
        Operator::slater_geminal(1.5),
        Operator::stg(1.2, OperatorKind::CgtgCoulomb),
        Operator::stg(1.2, OperatorKind::Delcgtg2),
        Operator::terfc_fit(1.05),
    ] {
        let mut ck = final_ck(Spin::Restricted);
        let wanted = DfJkRoute { op, ..route() };
        ck.final_state.as_mut().unwrap().df_jk = Some(wanted.clone());
        let back = round_trip(&ck).final_state.unwrap().df_jk.unwrap();
        assert_eq!(back, wanted);
        assert_eq!(back.op.is_composite(), op.is_composite());
    }
}

#[test]
fn every_exit_state_round_trips() {
    for exit in [
        ScfExit::Converged,
        ScfExit::Stalled,
        ScfExit::Diverged,
        ScfExit::MaxIter,
        ScfExit::NotCertified,
    ] {
        let mut ck = final_ck(Spin::Unrestricted);
        ck.final_state.as_mut().unwrap().exit = exit;
        assert_eq!(round_trip(&ck).final_state.unwrap().exit, exit);
    }
}

fn scf_result(spin: Spin) -> crate::result::ScfResult {
    let o = orbitals(spin, 7);
    let s = final_state(spin, 7);
    crate::result::ScfResult {
        pcm: None,
        xc_grids: None,
        spin,
        energy: s.energy,
        density_total: o.density_total,
        density_alpha: o.density_alpha,
        density_beta: o.density_beta,
        mos_alpha: o.mos_alpha,
        mos_beta: o.mos_beta,
        eps_alpha: o.eps_alpha,
        eps_beta: o.eps_beta,
        fock_alpha: s.fock_alpha,
        fock_beta: s.fock_beta,
        converged: s.converged,
        exit: s.exit,
        iterations: s.iterations,
        computed_quartets: s.computed_quartets,
        induced_dipoles: None,
        stability: None,
        stability_external: None,
        df_jk: s.df_jk,
        rohf_spin_focks: s.rohf_spin_focks,
        xc: None,
        cosx_final: None,
        cosx_schedule: None,
        rsh_lr: s.rsh_lr,
        convergence: s.convergence,
        guess_basis: None,
        precision: PrecisionRecord::f64(),
        relativistic: None,
    }
}

#[test]
fn from_result_carries_every_stored_field_to_disk() {
    for spin in ALL_SPINS {
        let result = scf_result(spin);
        let identity = Scenario::water(spin).identity();
        let mut ck =
            Checkpoint::from_result(&result, -122.5, 9.25, identity, clean_build()).unwrap();
        let state = ck.final_state.as_mut().unwrap();
        // The writer's thread count, and no ERI route (the caller sets it).
        assert_eq!(state.writer_threads, Some(rayon::current_num_threads()));
        assert_eq!(state.eri_route, None);
        state.writer_threads = Some(3);
        state.eri_route = Some(eri_route());
        assert_eq!(state.run_choices, []);
        state.run_choices = run_choices();
        let back = round_trip(&ck);
        assert!(same_state(&final_ck(spin), &back), "{spin:?}");
        let state = back.final_state.unwrap();
        assert_eq!(state.df_jk, result.df_jk);
        assert_eq!(state.precision_summary, "f64");
    }
}

#[test]
fn from_result_records_what_it_could_not_store() {
    let mut result = scf_result(Spin::Restricted);
    result.induced_dipoles = Some(Array2::zeros((1, 3)));
    let identity = Scenario::water(Spin::Restricted).identity();
    let ck = Checkpoint::from_result(&result, 0.0, 0.0, identity, clean_build()).unwrap();
    assert_eq!(
        ck.final_state.unwrap().not_stored,
        vec!["induced_dipoles".to_string()]
    );
}

fn result_bits(r: &crate::result::ScfResult) -> Vec<u64> {
    let mut out = vec![r.energy.to_bits()];
    let arrays = [
        Some(&r.density_total),
        Some(&r.density_alpha),
        r.density_beta.as_ref(),
        Some(&r.mos_alpha),
        r.mos_beta.as_ref(),
        Some(&r.fock_alpha),
        r.fock_beta.as_ref(),
        r.rohf_spin_focks.as_ref().map(|f| &f.0),
        r.rohf_spin_focks.as_ref().map(|f| &f.1),
    ];
    for a in arrays.into_iter().flatten() {
        out.push(u64::from(a.is_standard_layout()));
        out.extend(a.iter().map(|v| v.to_bits()));
    }
    out.extend(r.eps_alpha.iter().map(|v| v.to_bits()));
    out.extend(r.eps_beta.iter().flatten().map(|v| v.to_bits()));
    out
}

#[test]
fn into_result_gives_back_the_stored_result_bit_for_bit() {
    for spin in ALL_SPINS {
        let mut result = scf_result(spin);
        result.xc = Some("PBE".to_string());
        let identity = Scenario::water(spin).identity();
        let ck = Checkpoint::from_result(&result, -122.5, 9.25, identity, clean_build()).unwrap();
        let config = RhfConfig::default().with_xc("PBE");
        let back = round_trip(&ck).clone().into_result(&config).unwrap();
        assert_eq!(result_bits(&back), result_bits(&result), "{spin:?}");
        assert_eq!(back.spin, result.spin);
        assert_eq!(back.df_jk, result.df_jk);
        assert_eq!(back.exit, result.exit);
        assert_eq!(back.converged, result.converged);
        assert_eq!(back.iterations, result.iterations);
        assert_eq!(back.computed_quartets, result.computed_quartets);
        assert_eq!(back.convergence, result.convergence);
        assert_eq!(back.rsh_lr, result.rsh_lr, "{spin:?}");
        assert_eq!(back.xc.as_deref(), Some("PBE"));
        assert_eq!(back.precision, PrecisionRecord::f64());
        assert!(back.stability.is_none() && back.guess_basis.is_none());
        assert_eq!(config.eri_route.get(), None, "from_result stores no route");
    }
}

#[test]
fn into_result_records_the_stored_eri_route_on_the_config() {
    let config = RhfConfig::default();
    let back = round_trip(&final_ck(Spin::Unrestricted));
    assert_eq!(
        back.final_state.as_ref().unwrap().eri_route,
        Some(eri_route())
    );
    assert_eq!(back.final_state.as_ref().unwrap().writer_threads, Some(3));
    let _ = back.into_result(&config).unwrap();
    assert_eq!(config.eri_route.get(), Some(eri_route()));
}

/// A file from a development build whose unset `k_builder` ran LinK records
/// that in `k_builder_route`. It loads, and compares as the run that names
/// `k_builder = "link"`: that run takes it, a run with `k_builder` unset is
/// refused naming the setting, and a guess only logs it.
#[test]
fn a_file_that_defaulted_to_link_reads_as_a_run_that_names_link() {
    use crate::options::KBuilderKind;
    let identity = |kb: Option<KBuilderKind>| {
        let mut s = Scenario::water(Spin::Restricted);
        s.config.k_builder = kb;
        s.identity()
    };
    let dir = Scratch::new();
    let ck = final_ck(Spin::Restricted);
    let build = clean_build();
    // `route`: what the older build wrote beside its `(unset)` digest mark.
    let older = |route: Option<&str>| {
        forged(&ck, &dir.file(), |m| {
            let mut meta: serde_json::Value = serde_json::from_slice(&m.meta).unwrap();
            if let Some(r) = route {
                meta["final_state"]["k_builder_route"] = r.into();
            }
            for f in meta["identity"]["fields"].as_array_mut().unwrap() {
                if f["name"] == "jk_digest" {
                    f["value"] = format!("{} (unset)", f["value"].as_str().unwrap()).into();
                }
            }
            m.meta = serde_json::to_vec(&meta).unwrap();
        });
        Checkpoint::read(&dir.file())
    };
    let ran_link = older(Some("link")).unwrap();
    assert!(same_state(&ck, &ran_link));
    let named = identity(Some(KBuilderKind::Link));
    let ok = ran_link.check(&named, &build, CLASSES_SKIP).unwrap();
    assert!(ok.warnings.is_empty() && ok.logged.is_empty());
    let err = ran_link
        .check(&identity(None), &build, CLASSES_SKIP)
        .unwrap_err();
    let CheckpointError::Identity(found) = &err else {
        panic!("{err}");
    };
    assert_eq!(found.len(), 1, "{err}");
    assert_eq!(found[0].name, "k_builder");
    let text = err.to_string();
    assert!(
        text.contains("set k_builder = \"link\" to resume"),
        "{text}"
    );
    let guess = ran_link
        .check(&identity(None), &build, ReadMode::Guess)
        .unwrap();
    expect_guess(FieldClass::Route, &guess, "k_builder");
    // Without the record the file ran the direct builder or the store.
    let ran_direct = older(None).unwrap();
    let ok = ran_direct
        .check(&identity(None), &build, CLASSES_SKIP)
        .unwrap();
    assert!(ok.warnings.is_empty() && ok.logged.is_empty());
    let err = older(Some("lnk")).unwrap_err();
    assert!(err.to_string().contains("k_builder_route"), "{err}");
}

#[test]
fn an_f64_state_without_precision_json_restores_and_a_mixed_one_does_not() {
    let mut ck = final_ck(Spin::Restricted);
    ck.final_state.as_mut().unwrap().precision_json = None;
    let r = ck.clone().into_result(&RhfConfig::default()).unwrap();
    assert_eq!(r.precision, PrecisionRecord::f64());
    let state = ck.final_state.as_mut().unwrap();
    state.precision_summary = "mixed (dfj-f32 mixed on cpu: 2 mixed call(s))".to_string();
    state.precision_detail = "PrecisionRecord { precision: Mixed, kernels: [..] }".to_string();
    let e = ck
        .clone()
        .into_result(&RhfConfig::default())
        .unwrap_err()
        .to_string();
    assert!(e.contains("precision (mixed (dfj-f32"), "{e}");
}

#[test]
fn into_result_refuses_a_mid_run_file_and_what_it_cannot_rebuild() {
    let config = RhfConfig::default();
    let identity = Scenario::water(Spin::Restricted).identity();
    let mid = Checkpoint::mid_run(
        orbitals(Spin::Restricted, 7),
        3,
        identity.clone(),
        clean_build(),
    )
    .unwrap();
    assert_eq!(
        mid.clone().into_result(&config).unwrap_err(),
        CheckpointError::MidRun
    );

    let mut ck = final_ck(Spin::Restricted);
    ck.final_state.as_mut().unwrap().not_stored = vec!["cosx_final".to_string()];
    let e = ck.clone().into_result(&config).unwrap_err();
    assert_eq!(e, CheckpointError::NotRestorable(vec!["cosx_final".into()]));

    let mut ck = final_ck(Spin::Restricted);
    let state = ck.final_state.as_mut().unwrap();
    // The JSON (an f64 record) does not rebuild the stored `Debug`: refused.
    state.precision_summary = "mixed (dfk: 3)".to_string();
    state.precision_detail = "PrecisionRecord { mixed }".to_string();
    let e = ck.clone().into_result(&config).unwrap_err().to_string();
    assert!(e.contains("precision (mixed (dfk: 3))"), "{e}");
}

// --------------------------------------------------------- unusable files

fn is_format(e: &CheckpointError) -> bool {
    matches!(e, CheckpointError::Format(_))
}

#[test]
fn a_missing_file_is_an_error_with_no_way_to_read_it_as_absent() {
    let dir = Scratch::new();
    let err = Checkpoint::read(&dir.file()).unwrap_err();
    assert!(matches!(err, CheckpointError::Missing { .. }), "{err}");
    let err = Checkpoint::read(&dir.0).unwrap_err();
    assert!(matches!(err, CheckpointError::Io { .. }), "{err}");
}

#[test]
fn not_an_npz_is_a_format_error() {
    let dir = Scratch::new();
    for bytes in [&b""[..], &b"not a zip file"[..]] {
        std::fs::write(dir.file(), bytes).unwrap();
        let err = Checkpoint::read(&dir.file()).unwrap_err();
        assert!(is_format(&err), "{err}");
    }
}

/// Every single-byte corruption is either rejected or changes nothing that is
/// read. A few bytes (zip timestamps, say) carry no content, so "always rejected"
/// would be false; "never silently different" is the property that matters.
#[test]
fn no_single_byte_flip_produces_a_different_checkpoint() {
    let dir = Scratch::new();
    let ck = final_ck(Spin::Unrestricted);
    ck.write(&dir.file()).unwrap();
    let good = std::fs::read(dir.file()).unwrap();
    let (mut rejected, mut harmless) = (0_usize, 0_usize);
    for i in 0..good.len() {
        let mut bad = good.clone();
        bad[i] ^= 0xFF;
        std::fs::write(dir.file(), &bad).unwrap();
        match Checkpoint::read(&dir.file()) {
            Err(_) => rejected += 1,
            Ok(back) => {
                assert!(
                    same_checkpoint(&ck, &back),
                    "flip at byte {i} changed content"
                );
                harmless += 1;
            }
        }
    }
    eprintln!(
        "{} bytes: {rejected} rejected, {harmless} harmless",
        good.len()
    );
    // Reachability: the check is not vacuous, and the payload alone is far more
    // than the harmless count.
    assert!(
        rejected > good.len() * 9 / 10,
        "{rejected} of {}",
        good.len()
    );
}

#[test]
fn every_truncation_is_an_error() {
    let dir = Scratch::new();
    final_ck(Spin::Unrestricted).write(&dir.file()).unwrap();
    let good = std::fs::read(dir.file()).unwrap();
    for len in 0..good.len() {
        std::fs::write(dir.file(), &good[..len]).unwrap();
        assert!(Checkpoint::read(&dir.file()).is_err(), "kept {len} bytes");
    }
}

/// Encode `ck`, let `edit` change the members, and sign the result: what a reader
/// sees if the writer was wrong rather than the disk.
fn forged(ck: &Checkpoint, path: &Path, edit: impl FnOnce(&mut Members)) {
    let meta = format::encode_meta(ck).unwrap();
    let arrays = format::encode_arrays(ck);
    let mut members = Members {
        version: FORMAT_VERSION,
        checksum: 0,
        meta,
        arrays,
    };
    edit(&mut members);
    members.checksum = format::checksum(members.version, &members.meta, &members.arrays);
    format::write_atomic(path, &members, &mut |_| {}).unwrap();
}

#[test]
fn a_clean_forgery_reads_so_the_forgery_tests_below_mean_something() {
    let dir = Scratch::new();
    let ck = final_ck(Spin::Unrestricted);
    forged(&ck, &dir.file(), |_| {});
    assert!(same_checkpoint(
        &ck,
        &Checkpoint::read(&dir.file()).unwrap()
    ));
}

#[test]
fn wrong_version_is_named_with_or_without_a_good_checksum() {
    let dir = Scratch::new();
    let ck = final_ck(Spin::Restricted);
    for version in [0, 2, u64::MAX] {
        forged(&ck, &dir.file(), |m| m.version = version);
        let err = Checkpoint::read(&dir.file()).unwrap_err();
        assert_eq!(err, CheckpointError::Version { found: version });
    }
}

#[test]
fn wrong_checksum_is_an_error() {
    let dir = Scratch::new();
    let ck = final_ck(Spin::Restricted);
    let meta = format::encode_meta(&ck).unwrap();
    let arrays = format::encode_arrays(&ck);
    let right = format::checksum(FORMAT_VERSION, &meta, &arrays);
    let members = Members {
        version: FORMAT_VERSION,
        checksum: right ^ 1,
        meta,
        arrays,
    };
    format::write_atomic(&dir.file(), &members, &mut |_| {}).unwrap();
    let err = Checkpoint::read(&dir.file()).unwrap_err();
    assert_eq!(
        err,
        CheckpointError::Checksum {
            stored: right ^ 1,
            computed: right
        }
    );
}

#[test]
fn non_finite_values_are_refused_on_write_and_on_read() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let dir = Scratch::new();
        let mut ck = final_ck(Spin::Restricted);
        ck.orbitals.density_total[[2, 3]] = bad;
        let err = ck.write(&dir.file()).unwrap_err();
        assert!(matches!(err, CheckpointError::NonFinite { .. }), "{err}");
        assert!(
            !dir.file().exists(),
            "a refused write must not create a file"
        );

        let good = final_ck(Spin::Restricted);
        forged(&good, &dir.file(), |m| {
            m.arrays.get_mut("fock_alpha").unwrap()[[1, 1]] = bad;
        });
        let err = Checkpoint::read(&dir.file()).unwrap_err();
        assert_eq!(
            err,
            CheckpointError::NonFinite {
                array: "fock_alpha".to_string()
            }
        );
    }
    let mut ck = final_ck(Spin::Restricted);
    ck.final_state.as_mut().unwrap().energy = f64::NAN;
    assert!(ck.validate().is_err());
    let mut ck = final_ck(Spin::Restricted);
    ck.identity.coords_bohr[1][2] = f64::NAN;
    assert!(ck.validate().is_err());
}

#[test]
fn a_wrong_shape_is_named_for_each_array() {
    let dir = Scratch::new();
    let ck = final_ck(Spin::RestrictedOpen);
    for name in [
        "density_total",
        "density_alpha",
        "density_beta",
        "mos_alpha",
        "mos_beta",
        "fock_alpha",
        "fock_beta",
        "rohf_spin_fock_alpha",
        "rohf_spin_fock_beta",
    ] {
        forged(&ck, &dir.file(), |m| {
            let wrong = c_order(1.0, 3, 3).into_dyn();
            m.arrays.insert(name.to_string(), wrong);
        });
        let err = Checkpoint::read(&dir.file()).unwrap_err();
        assert!(
            matches!(&err, CheckpointError::Shape { array, .. } if array == name),
            "{name}: {err}"
        );
    }
    // eps must match the MO count, not merely be a vector.
    forged(&ck, &dir.file(), |m| {
        m.arrays.insert(
            "eps_alpha".to_string(),
            Array1::from(vec![1.0; NMO + 1]).into_dyn(),
        );
    });
    let err = Checkpoint::read(&dir.file()).unwrap_err();
    assert!(matches!(&err, CheckpointError::Shape { array, .. } if array == "eps_alpha"));
    // A 1-D array where a matrix belongs.
    forged(&ck, &dir.file(), |m| {
        m.arrays.insert(
            "mos_alpha".to_string(),
            Array1::from(vec![1.0; 7]).into_dyn(),
        );
    });
    let err = Checkpoint::read(&dir.file()).unwrap_err();
    assert!(matches!(&err, CheckpointError::Shape { array, .. } if array == "mos_alpha"));
}

#[test]
fn missing_and_unexpected_members_are_errors() {
    let dir = Scratch::new();
    let ck = final_ck(Spin::Unrestricted);
    for name in [
        "density_total",
        "density_alpha",
        "mos_alpha",
        "eps_alpha",
        "fock_alpha",
    ] {
        forged(&ck, &dir.file(), |m| {
            m.arrays.remove(name);
        });
        let err = Checkpoint::read(&dir.file()).unwrap_err();
        assert!(is_format(&err) && err.to_string().contains(name), "{err}");
    }
    forged(&ck, &dir.file(), |m| {
        m.arrays
            .insert("surprise".to_string(), c_order(1.0, 2, 2).into_dyn());
    });
    let err = Checkpoint::read(&dir.file()).unwrap_err();
    assert!(
        is_format(&err) && err.to_string().contains("surprise"),
        "{err}"
    );
    // Beta data on a restricted state, and beta missing on an open-shell one.
    let restricted = final_ck(Spin::Restricted);
    forged(&restricted, &dir.file(), |m| {
        m.arrays
            .insert("density_beta".to_string(), c_order(1.0, 7, 7).into_dyn());
    });
    assert!(is_format(&Checkpoint::read(&dir.file()).unwrap_err()));
    forged(&ck, &dir.file(), |m| {
        m.arrays.remove("density_beta");
    });
    assert!(is_format(&Checkpoint::read(&dir.file()).unwrap_err()));
}

#[test]
fn bad_metadata_is_an_error() {
    let dir = Scratch::new();
    let ck = final_ck(Spin::Restricted);
    let edits: [fn(&str) -> String; 5] = [
        |_| "not json".to_string(),
        |t| t.replacen("\"spin\":", "\"surprise\":1,\"spin\":", 1),
        |t| t.replacen("\"energy\":", "\"energy\":null,\"x\":", 1),
        |t| t.replacen("\"exit\":\"Converged\"", "\"exit\":\"Done\"", 1),
        |t| t.replacen("\"class\":\"Structure\"", "\"class\":\"Other\"", 1),
    ];
    for edit in edits {
        forged(&ck, &dir.file(), |m| {
            let text = String::from_utf8(m.meta.clone()).unwrap();
            let changed = edit(&text);
            assert_ne!(changed, text, "the edit must apply");
            m.meta = changed.into_bytes();
        });
        let err = Checkpoint::read(&dir.file()).unwrap_err();
        assert!(is_format(&err), "{err}");
    }
}

// ------------------------------------------------------------------ identity

const CLASSES_SKIP: ReadMode = ReadMode::Skip {
    allow_other_build: false,
};

type Mutator = fn(&mut Scenario);

/// One row per compared field: changing it must produce exactly that field's
/// mismatch. `every_identity_field_has_a_row` keeps this complete.
fn identity_table() -> Vec<(&'static str, FieldClass, Mutator)> {
    use FieldClass::{Environment, Method, Route, StateSelecting, Structure};
    vec![
        ("atoms", Structure, |s| s.mol.atoms[1].ghost = true),
        ("charge", Structure, |s| s.mol.charge = 1),
        ("multiplicity", Structure, |s| s.mol.multiplicity = 3),
        ("spin", Structure, |s| s.spin = Spin::Unrestricted),
        ("basis[Z=1]", Structure, |s| {
            s.basis.shells.get_mut(&1).unwrap()[0].exponents[0] *= 1.0 + f64::EPSILON;
        }),
        ("basis[Z=8]", Structure, |s| {
            s.basis.shells.get_mut(&8).unwrap()[0].coefficients[0] *= 1.0 + f64::EPSILON;
        }),
        ("operator", Method, |s| s.op = Operator::erfc(0.4)),
        ("precision", Route, |s| {
            s.process.precision = "Mixed".to_string();
        }),
        ("eri_precision", Route, |s| s.process.eri_precision = 1e-14),
        ("ecp_backend", Route, |s| {
            s.process.ecp_backend = "libecpint".to_string();
        }),
        ("lindep_thresh", Method, |s| s.process.lindep_thresh = 3e-3),
        ("gpu_mode", Route, |s| {
            s.process.gpu_mode = "Auto".to_string()
        }),
        ("libint_version", Route, |s| {
            s.process.libint_version = "2.13.1".to_string();
        }),
        ("cargo_features", Route, |s| {
            s.process.cargo_features = "mpi=true".to_string();
        }),
        ("FERRIC_SCF_INCREMENTAL", Route, |s| {
            s.process.env[0] = Some("0".to_string());
        }),
        ("FERRIC_SCF_UHF_INCREMENTAL", Route, |s| {
            s.process.env[1] = Some("1".to_string());
        }),
        ("FERRIC_SCF_COMBINED_JK", Route, |s| {
            s.process.env[2] = Some("0".to_string());
        }),
        ("FERRIC_SHELLPAIR_CACHE", Route, |s| {
            s.process.env[3] = Some("0".to_string());
        }),
        ("FERRIC_DFK_FORCE_DENSITY", Route, |s| {
            s.process.env[4] = Some("1".to_string());
        }),
        ("FERRIC_JK_STORAGE", Route, |s| {
            s.process.env[5] = Some("disk".to_string());
        }),
        ("FERRIC_DF_GUESS_TIGHT", StateSelecting, |s| {
            s.process.env[6] = Some("0".to_string());
        }),
        ("FERRIC_DFK_METRIC", Route, |s| {
            s.process.env[7] = Some("eigh".to_string());
        }),
        ("FERRIC_GC_ROTATE", Route, |s| {
            s.process.env[8] = Some("off".to_string());
        }),
        ("FERRIC_GPU_MIXED_K_PANEL", Route, |s| {
            s.process.env[9] = Some("1000000000".to_string());
        }),
        ("FERRIC_DF_LAYOUT", Route, |s| {
            s.process.env[10] = Some("aux".to_string());
        }),
        ("FERRIC_SEG_KERNEL", Route, |s| {
            s.process.env[11] = Some("off".to_string());
        }),
        ("use_sad_guess", StateSelecting, |s| {
            s.config.use_sad_guess = false;
        }),
        ("uhf_mix_beta_frontier", StateSelecting, |s| {
            s.config.uhf_mix_beta_frontier = false;
        }),
        ("init_guess_density", StateSelecting, |s| {
            s.config.init_guess_density = Some(Array2::zeros((7, 7)));
        }),
        ("guess_basis", StateSelecting, |s| {
            s.config.guess_basis = Some(crate::basis2::GuessBasis {
                basis: bundled("sto-3g").unwrap(),
                projection: crate::basis2::GuessProjection::Fock,
            });
        }),
        ("trah_trigger", StateSelecting, |s| {
            s.config.trah_trigger = Some(0.1);
        }),
        ("trah", StateSelecting, |s| s.config.trah.radius0 = 0.11),
        ("newton_trigger", StateSelecting, |s| {
            s.config.newton_trigger = 1e-2;
        }),
        ("ah_trigger", StateSelecting, |s| s.config.ah_trigger = 1e-3),
        ("aurora", StateSelecting, |s| s.config.aurora.enabled = true),
        ("diis_flavor", StateSelecting, |s| {
            s.config.diis_flavor = DiisFlavor::Ediis;
        }),
        ("diis_size", StateSelecting, |s| s.config.diis_size = 3),
        ("diis_switch_thresh", StateSelecting, |s| {
            s.config.diis_switch_thresh = 0.7;
        }),
        ("level_shift", StateSelecting, |s| {
            s.config.level_shift = 0.2
        }),
        ("meta_gga_auto_level_shift", StateSelecting, |s| {
            s.config.meta_gga_auto_level_shift = false;
        }),
        ("external_potential", Environment, |s| {
            s.config.external_potential = Some(ExternalPotential {
                field: Some([0.0, 0.0, 1e-3]),
                ..Default::default()
            });
        }),
        ("cosmo", Environment, |s| {
            s.config.cosmo = Some(Default::default())
        }),
        ("pcm", Environment, |s| {
            s.config.pcm = Some(Default::default())
        }),
        ("polarizable", Environment, |s| {
            s.config.polarizable = Some(Default::default());
        }),
        ("xc", Method, |s| s.config.xc = Some("PBE".to_string())),
        ("xc_omega", Method, |s| s.config.xc_omega = Some(0.3)),
        ("dft_grid", Method, |s| {
            s.config.dft_grid = Some(Default::default())
        }),
        ("nlc_grid", Method, |s| {
            s.config.nlc_grid = Some(Default::default())
        }),
        ("smearing_sigma", Method, |s| {
            s.config.smearing_sigma = Some(1e-3)
        }),
        ("symmetry", Method, |s| s.config.symmetry = true),
        ("irrep_nelec", Method, |s| {
            s.config.irrep_nelec = Some(vec![("A1".to_string(), 8)]);
        }),
        ("fractional_occ", Method, |s| s.config.fractional_occ = true),
        ("scf_stability_descent", Method, |s| {
            s.config.scf_stability_descent = true
        }),
        ("rohf_occupation_guard", Method, |s| {
            s.config.rohf_occupation_guard = false
        }),
        ("mom_after_iter", Method, |s| s.config.mom_after_iter = 5),
        ("mom_reference", Method, |s| {
            s.config.mom_reference = crate::mom::MomReference::Initial
        }),
        ("constraints", Method, |s| {
            s.config.constraints = vec![ferric_dft::cdft::Constraint {
                fragment: vec![0],
                spin: ferric_dft::cdft::SpinChannel::Total,
                target: 1.0,
            }];
        }),
        ("cdft_lambda_tol", Method, |s| {
            s.config.cdft_lambda_tol = 1e-7
        }),
        ("cdft_lambda_init", Method, |s| {
            s.config.cdft_lambda_init = Some(vec![0.5])
        }),
        ("cdft_stability_descent", Method, |s| {
            s.config.cdft_stability_descent = false
        }),
        ("k_builder", Route, |s| {
            s.config.k_builder = Some(crate::options::KBuilderKind::Link)
        }),
        ("cosx", Route, |s| {
            s.config.cosx.overlap_fit = !s.config.cosx.overlap_fit
        }),
        ("df_j_aux", Route, |s| {
            s.config.df_j_aux = Some(crate::options::AuxBasis::parse("cc-pvtz-jkfit").unwrap())
        }),
        ("df_k_aux", Route, |s| {
            s.config.df_k_aux = Some(crate::options::AuxBasis::parse("cc-pvtz-jkfit").unwrap())
        }),
        ("ri_j_precision", Route, |s| {
            s.config.ri_j_precision = Some(crate::df_j::RiJPrecision::F64)
        }),
        ("ri_j_task", Route, |s| {
            s.config.ri_j_task = crate::df_j::RiJTask::Geometry
        }),
        ("ri_k_precision", Route, |s| {
            s.config.ri_k_precision = Some(crate::df_k::RiKPrecision::F64)
        }),
        ("integral_thresh", Route, |s| {
            s.config.integral_thresh = 1e-11
        }),
        ("integral_thresh_named", Route, |s| {
            s.config.integral_thresh_named = true
        }),
        ("screening", Route, |s| {
            s.config.screening = crate::screening::ScreeningKind::Csb;
        }),
        ("rsh_sr_exchange", Route, |s| {
            s.config.rsh_sr_exchange = crate::RshSrExchange::Link;
        }),
        ("rsh_lr_exchange", Route, |s| {
            s.config.rsh_lr_exchange = crate::RshLrExchange::Cosx;
        }),
        ("rsh_lr_anchor", Route, |s| {
            s.config.rsh_lr_anchor = Some(crate::RshLrAnchor::default());
        }),
        ("rsh_sr_ace", Route, |s| {
            s.config.rsh_sr_ace = Some(3);
        }),
        ("eri", Route, |s| {
            s.config.eri = crate::incore_jk::EriMode::Direct;
        }),
        ("gc_rotation", Route, |s| {
            s.config.gc_rotation = Some(crate::direct_jk::GcRotate::Off);
        }),
        ("ri_k_local", Route, |s| {
            // A tolerance the unset baseline does not resolve to, whatever
            // `FERRIC_RI_K_LOCAL` this process inherited.
            let inherited = crate::df_pair::local::resolve_local_tol(None)
                .ok()
                .flatten();
            s.config.ri_k_local = Some(if inherited == Some(1e-6) { 1e-5 } else { 1e-6 });
        }),
        ("ri_k_local_aux", Route, |s| {
            // The setting the unset baseline does not resolve to, whatever the
            // variables this process inherited.
            let inherited = crate::df_k_nearby::resolve_nearby_tol(None, None);
            s.config.ri_k_local_aux = Some(!matches!(inherited, Ok(Some(_))));
        }),
        ("jk_digest", Route, |s| {
            // The digest the unset baseline does not resolve to, whatever
            // `FERRIC_JK_DIGEST` this process inherited.
            use crate::quartet_scatter::JkDigest;
            s.config.jk_digest = Some(match JkDigest::env_setting() {
                Ok(JkDigest::Legacy) => JkDigest::Pair,
                _ => JkDigest::Legacy,
            });
        }),
        ("gc_kernel", Route, |s| {
            // The setting the unset baseline does not resolve to, whatever
            // `FERRIC_GC_KERNEL` this process inherited.
            use crate::direct_jk::GcKernel;
            s.config.gc_kernel = Some(match GcKernel::env_setting() {
                Ok(GcKernel::Auto) => GcKernel::Off,
                _ => GcKernel::Auto,
            });
        }),
        ("relativistic", Method, |s| {
            s.config.relativistic = Some(crate::x2c::Relativistic::X2c1e);
        }),
    ]
}

/// The table above only moves `None` to `Some` for these, which would pass even
/// if the value were dropped and only its presence compared.
#[test]
fn a_change_between_two_values_is_seen_not_only_presence() {
    let mut base = Scenario::water(Spin::Restricted);
    base.config.xc = Some("PBE".to_string());
    base.config.k_builder = Some(crate::options::KBuilderKind::Link);
    base.config.df_j_aux = Some(crate::options::AuxBasis::parse("def2-universal-jkfit").unwrap());
    base.config.df_k_aux = Some(crate::options::AuxBasis::parse("def2-universal-jkfit").unwrap());
    base.config.xc_omega = Some(0.3);
    base.config.smearing_sigma = Some(1e-3);
    let table: [(&str, Mutator); 6] = [
        ("xc", |s| s.config.xc = Some("B3LYP".to_string())),
        ("k_builder", |s| {
            s.config.k_builder = Some(crate::options::KBuilderKind::Cosx)
        }),
        ("df_j_aux", |s| {
            s.config.df_j_aux = Some(crate::options::AuxBasis::parse("cc-pvtz-jkfit").unwrap())
        }),
        ("df_k_aux", |s| {
            s.config.df_k_aux = Some(crate::options::AuxBasis::parse("cc-pvtz-jkfit").unwrap())
        }),
        ("xc_omega", |s| {
            s.config.xc_omega = Some(0.30000000000000004)
        }),
        ("smearing_sigma", |s| s.config.smearing_sigma = Some(2e-3)),
    ];
    let mut file = final_ck(Spin::Restricted);
    file.identity = base.identity();
    for (name, mutate) in table {
        let mut changed = base.clone();
        mutate(&mut changed);
        let err = file
            .check(&changed.identity(), &clean_build(), CLASSES_SKIP)
            .unwrap_err();
        assert!(
            matches!(&err, CheckpointError::Identity(v) if v[0].name == name),
            "{err}"
        );
    }
}

fn is_checksum(e: &CheckpointError) -> bool {
    matches!(e, CheckpointError::Checksum { .. })
}

/// Change content but keep the original checksum, in a well-formed zip whose own
/// CRCs are right. The byte-flip test cannot show this: the zip CRC catches a
/// disk flip first, so only a file like this needs the checksum itself.
fn stale_checksum(ck: &Checkpoint, path: &Path, edit: impl FnOnce(&mut Members)) {
    let meta = format::encode_meta(ck).unwrap();
    let arrays = format::encode_arrays(ck);
    let checksum = format::checksum(FORMAT_VERSION, &meta, &arrays);
    let mut members = Members {
        version: FORMAT_VERSION,
        checksum,
        meta,
        arrays,
    };
    edit(&mut members);
    format::write_atomic(path, &members, &mut |_| {}).unwrap();
}

#[test]
fn the_checksum_covers_values_metadata_layout_and_member_names() {
    let dir = Scratch::new();
    let ck = final_ck(Spin::Unrestricted);

    stale_checksum(&ck, &dir.file(), |m| {
        let a = m.arrays.get_mut("mos_alpha").unwrap();
        a[[1, 1]] = f64::from_bits(a[[1, 1]].to_bits() + 1);
    });
    let err = Checkpoint::read(&dir.file()).unwrap_err();
    assert!(is_checksum(&err), "one ulp of a value: {err}");

    stale_checksum(&ck, &dir.file(), |m| {
        let text = String::from_utf8(m.meta.clone()).unwrap();
        let changed = text.replacen("\"iteration\":13", "\"iteration\":14", 1);
        assert_ne!(changed, text);
        m.meta = changed.into_bytes();
    });
    let err = Checkpoint::read(&dir.file()).unwrap_err();
    assert!(is_checksum(&err), "metadata: {err}");

    // The same logical matrix in the other memory order.
    stale_checksum(&ck, &dir.file(), |m| {
        let a = m.arrays.remove("density_total").unwrap();
        let (shape, values) = (
            a.shape().to_vec(),
            a.t().iter().copied().collect::<Vec<_>>(),
        );
        let f = ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(&shape).f(), values).unwrap();
        assert_eq!(f, a, "the swap must keep the logical matrix");
        m.arrays.insert("density_total".to_string(), f);
    });
    let err = Checkpoint::read(&dir.file()).unwrap_err();
    assert!(is_checksum(&err), "layout: {err}");

    // The same bytes under the other order flag: the transpose. Only the flag in
    // the checksum can see this, because the values hash identically.
    stale_checksum(&ck, &dir.file(), |m| {
        let a = m.arrays.remove("fock_alpha").unwrap();
        let values = a.as_slice_memory_order().unwrap().to_vec();
        let shape = a.shape().to_vec();
        let f = ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(&shape).f(), values).unwrap();
        assert_ne!(f, a, "the flag must change the logical matrix");
        m.arrays.insert("fock_alpha".to_string(), f);
    });
    let err = Checkpoint::read(&dir.file()).unwrap_err();
    assert!(is_checksum(&err), "layout flag alone: {err}");

    // Two same-shape arrays exchanged.
    stale_checksum(&ck, &dir.file(), |m| {
        let a = m.arrays.remove("density_alpha").unwrap();
        let b = m.arrays.remove("density_beta").unwrap();
        m.arrays.insert("density_alpha".to_string(), b);
        m.arrays.insert("density_beta".to_string(), a);
    });
    let err = Checkpoint::read(&dir.file()).unwrap_err();
    assert!(is_checksum(&err), "swapped members: {err}");
}

fn expect_guess(class: FieldClass, verdict: &ReadVerdict, name: &str) {
    let names = |v: &[Mismatch]| v.iter().map(|m| m.name.clone()).collect::<Vec<_>>();
    let want = vec![name.to_string()];
    match class {
        FieldClass::Environment
        | FieldClass::Method
        | FieldClass::Coordinates
        | FieldClass::StateSelecting => {
            assert_eq!(names(&verdict.warnings), want);
            assert!(verdict.logged.is_empty(), "{name}");
        }
        FieldClass::Route => {
            assert_eq!(names(&verdict.logged), want);
            assert!(verdict.warnings.is_empty(), "{name}");
        }
        FieldClass::Structure => unreachable!("a structure mismatch is an error under guess"),
    }
}

#[test]
fn each_identity_mismatch_is_one_named_error_or_the_documented_guess_outcome() {
    let base = Scenario::water(Spin::Restricted);
    let file = {
        let mut ck = final_ck(Spin::Restricted);
        ck.identity = base.identity();
        ck
    };
    let build = clean_build();
    for (name, class, mutate) in identity_table() {
        let mut changed = base.clone();
        mutate(&mut changed);
        let current = changed.identity();

        let err = file.check(&current, &build, CLASSES_SKIP).unwrap_err();
        let CheckpointError::Identity(found) = &err else {
            panic!("{name}: {err}");
        };
        assert_eq!(found.len(), 1, "{name}: {err}");
        assert_eq!(found[0].name, name);
        assert_eq!(found[0].class, class, "{name}");
        assert!(err.to_string().contains(name), "{err}");

        let guess = file.check(&current, &build, ReadMode::Guess);
        if class == FieldClass::Structure {
            let err = guess.unwrap_err();
            assert!(
                matches!(&err, CheckpointError::Identity(v) if v[0].name == name),
                "{err}"
            );
        } else {
            expect_guess(class, &guess.unwrap(), name);
        }
    }
    // The control: nothing changed, nothing reported, under both modes.
    let quiet = file.check(&base.identity(), &build, CLASSES_SKIP).unwrap();
    assert!(quiet.warnings.is_empty() && quiet.logged.is_empty());
    let quiet = file
        .check(&base.identity(), &build, ReadMode::Guess)
        .unwrap();
    assert!(quiet.warnings.is_empty() && quiet.logged.is_empty());
}

/// Water with the fields written only off their default set off it: the
/// range-separated routes (COSX, anchored, short-range ACE), the local RI-K
/// tolerance and a named integral threshold.
fn off_default_lr_route() -> Scenario {
    let mut s = Scenario::water(Spin::Restricted);
    s.config.ri_k_local = Some(1e-6);
    s.config.ri_k_local_aux = Some(true);
    s.config.rsh_lr_exchange = crate::RshLrExchange::Cosx;
    s.config.rsh_lr_anchor = Some(crate::RshLrAnchor::default());
    s.config.rsh_sr_ace = Some(3);
    s.config.integral_thresh_named = true;
    s
}

#[test]
fn every_identity_field_has_a_row() {
    // The fields it sets are written only off their default.
    let fields: BTreeSet<String> = off_default_lr_route()
        .identity()
        .fields
        .iter()
        .map(|f| f.name.clone())
        .collect();
    let mut rows: BTreeSet<String> = identity_table()
        .iter()
        .map(|(name, _, _)| (*name).to_string())
        .collect();
    // Covered by its own test: it moves with the basis in any real change.
    rows.insert("nao".to_string());
    assert_eq!(fields, rows);
}

/// `jk_digest` is recorded resolved: an unset key is the digest the run
/// uses (`FERRIC_JK_DIGEST`, then `pair`), and the canonical spelling is
/// what is stored.
#[test]
fn jk_digest_identity_is_the_resolved_digest() {
    use crate::quartet_scatter::JkDigest;
    let identity = |d: Option<JkDigest>| {
        let mut s = Scenario::water(Spin::Restricted);
        s.config.jk_digest = d;
        s.identity()
    };
    let field = |id: &ScfIdentity| {
        id.fields
            .iter()
            .find(|f| f.name == "jk_digest")
            .unwrap()
            .value
            .clone()
    };
    let env = JkDigest::env_setting().unwrap();
    assert_eq!(identity(None), identity(Some(env)));
    assert_eq!(field(&identity(Some(JkDigest::Pair))), "pair");
    assert_eq!(field(&identity(Some(JkDigest::Legacy))), "legacy");
}

/// A checkpoint written before `jk_digest` existed (the field absent) ran
/// the legacy digest, and compares as `legacy`: a skip into a `legacy` run
/// is accepted, a skip into a `pair` run is refused naming `jk_digest`
/// (`file legacy vs current pair`), and a guess into it only logs (Route).
#[test]
fn a_file_without_jk_digest_compares_as_legacy() {
    use crate::quartet_scatter::JkDigest;
    let current = |d: JkDigest| {
        let mut s = Scenario::water(Spin::Restricted);
        s.config.jk_digest = Some(d);
        s.identity()
    };
    let mut ck = final_ck(Spin::Restricted);
    ck.identity = current(JkDigest::Legacy);
    ck.identity.fields.retain(|f| f.name != "jk_digest");
    let build = clean_build();
    let ok = ck
        .check(&current(JkDigest::Legacy), &build, CLASSES_SKIP)
        .unwrap();
    assert!(ok.warnings.is_empty() && ok.logged.is_empty());
    let err = ck
        .check(&current(JkDigest::Pair), &build, CLASSES_SKIP)
        .unwrap_err();
    let CheckpointError::Identity(found) = &err else {
        panic!("{err}");
    };
    assert_eq!(found.len(), 1, "{err}");
    assert_eq!(found[0].name, "jk_digest");
    assert_eq!(found[0].file.as_deref(), Some("legacy"));
    assert_eq!(found[0].current.as_deref(), Some("pair"));
    let guess = ck
        .check(&current(JkDigest::Pair), &build, ReadMode::Guess)
        .unwrap();
    expect_guess(FieldClass::Route, &guess, "jk_digest");
    // A field absent from the CURRENT side is not filled in (only an older
    // file's gap is): a newer file against an identity without it differs.
    let mut ck2 = final_ck(Spin::Restricted);
    ck2.identity = current(JkDigest::Legacy);
    let mut older_current = current(JkDigest::Legacy);
    older_current.fields.retain(|f| f.name != "jk_digest");
    assert!(ck2.check(&older_current, &build, CLASSES_SKIP).is_err());
}

/// A file that recorded `FERRIC_TERF_TABLE_DIR` (set or unset) before it left
/// the identity still loads, in both modes and without a message; an unknown
/// field that was never retired is still refused.
#[test]
fn a_file_that_recorded_the_terf_table_directory_still_loads() {
    let current = Scenario::water(Spin::Restricted).identity();
    let build = clean_build();
    let with = |name: &str, value: Option<&str>| {
        let mut ck = final_ck(Spin::Restricted);
        ck.identity = current.clone();
        ck.identity.fields.push(IdentityField {
            name: name.to_string(),
            class: FieldClass::Route,
            value: format!("{value:?}"),
        });
        ck
    };
    for value in [None, Some("/elsewhere/terf-tables")] {
        let ck = with("FERRIC_TERF_TABLE_DIR", value);
        for mode in [CLASSES_SKIP, ReadMode::Guess] {
            let ok = ck.check(&current, &build, mode).unwrap();
            assert!(ok.warnings.is_empty() && ok.logged.is_empty(), "{value:?}");
        }
    }
    let other = with("FERRIC_NEVER_CLASSIFIED", None);
    assert!(other.check(&current, &build, CLASSES_SKIP).is_err());
}

/// `gc_kernel` is recorded resolved: an unset key is the setting the run
/// uses (`FERRIC_GC_KERNEL`, then `auto`), in its canonical spelling.
#[test]
fn gc_kernel_identity_is_the_resolved_setting() {
    use crate::direct_jk::GcKernel;
    let identity = |g: Option<GcKernel>| {
        let mut s = Scenario::water(Spin::Restricted);
        s.config.gc_kernel = g;
        s.identity()
    };
    let field = |id: &ScfIdentity| {
        id.fields
            .iter()
            .find(|f| f.name == "gc_kernel")
            .unwrap()
            .value
            .clone()
    };
    let env = GcKernel::env_setting().unwrap();
    assert_eq!(identity(None), identity(Some(env)));
    assert_eq!(field(&identity(Some(GcKernel::Auto))), "auto");
    assert_eq!(field(&identity(Some(GcKernel::Off))), "off");
}

/// A checkpoint written before `gc_kernel` existed (the field absent) ran
/// libint throughout and compares as `off`: a skip into an `off` run is
/// accepted, a skip into an `auto` run is refused naming `gc_kernel`, and a
/// guess into it only logs (Route).
#[test]
fn a_file_without_gc_kernel_compares_as_off() {
    use crate::direct_jk::GcKernel;
    let current = |g: GcKernel| {
        let mut s = Scenario::water(Spin::Restricted);
        s.config.gc_kernel = Some(g);
        s.identity()
    };
    let mut ck = final_ck(Spin::Restricted);
    ck.identity = current(GcKernel::Off);
    ck.identity.fields.retain(|f| f.name != "gc_kernel");
    let build = clean_build();
    let ok = ck
        .check(&current(GcKernel::Off), &build, CLASSES_SKIP)
        .unwrap();
    assert!(ok.warnings.is_empty() && ok.logged.is_empty());
    let err = ck
        .check(&current(GcKernel::Auto), &build, CLASSES_SKIP)
        .unwrap_err();
    let CheckpointError::Identity(found) = &err else {
        panic!("{err}");
    };
    assert_eq!(found.len(), 1, "{err}");
    assert_eq!(found[0].name, "gc_kernel");
    assert_eq!(found[0].file.as_deref(), Some("off"));
    assert_eq!(found[0].current.as_deref(), Some("auto"));
    // The default moved to `auto` after such files were written: the
    // refusal names the setting that resumes the file.
    assert!(
        err.to_string()
            .contains("set gc_kernel = \"off\" to resume this file"),
        "{err}"
    );
    let guess = ck
        .check(&current(GcKernel::Auto), &build, ReadMode::Guess)
        .unwrap();
    expect_guess(FieldClass::Route, &guess, "gc_kernel");
}

/// The `k_builder` identity value is the spelling's `Debug` text, exactly
/// as when the field was an `Option<String>`, so a checkpoint written before
/// `KBuilderKind` still matches its run.
#[test]
fn k_builder_identity_value_is_the_pre_enum_spelling() {
    use crate::options::KBuilderKind;
    let value = |kb: Option<KBuilderKind>| {
        let mut s = Scenario::water(Spin::Restricted);
        s.config.k_builder = kb;
        s.identity()
            .fields
            .into_iter()
            .find(|f| f.name == "k_builder")
            .unwrap()
            .value
    };
    assert_eq!(value(None), format!("{:?}", None::<String>));
    for kind in KBuilderKind::ALL {
        let old: Option<String> = Some(kind.as_str().to_string());
        assert_eq!(value(Some(kind)), format!("{old:?}"), "{kind:?}");
    }
    assert_eq!(value(Some(KBuilderKind::Cosx)), "Some(\"cosx\")");
}

#[test]
fn nao_is_a_structure_field_and_follows_the_shell_type() {
    let mut s = Scenario::water(Spin::Restricted);
    s.basis = bundled("cc-pvdz").unwrap();
    let spherical = s.identity();
    for shells in s.basis.shells.values_mut() {
        for shell in shells.iter_mut() {
            shell.pure = false;
        }
    }
    let cartesian = s.identity();
    assert_eq!(spherical.nao, 24);
    assert_eq!(cartesian.nao, 25);
    let mut ck = final_ck(Spin::Restricted);
    ck.identity = spherical;
    let err = ck
        .check(&cartesian, &clean_build(), ReadMode::Guess)
        .unwrap_err();
    assert!(err.to_string().contains("nao"), "{err}");
    assert!(err.to_string().contains("basis[Z=8]"), "{err}");
}

#[test]
fn basis_identity_is_the_data_of_this_molecules_elements() {
    let base = Scenario::water(Spin::Restricted);
    let file = base.identity();

    // A name alone is not a difference.
    let mut renamed = base.clone();
    renamed.basis.name = "an alias".to_string();
    assert_eq!(renamed.identity().fields, file.fields);

    // Elements this molecule does not have cannot change it.
    let mut other_element = base.clone();
    other_element.basis.shells.get_mut(&6).unwrap()[0].exponents[0] *= 2.0;
    other_element.basis.shells.remove(&7);
    assert_eq!(other_element.identity().fields, file.fields);

    // Shell order is AO order.
    let mut reordered = base.clone();
    reordered.basis.shells.get_mut(&8).unwrap().swap(0, 1);
    assert_ne!(reordered.identity().fields, file.fields);

    // `pure` is data, even where the shell's function count does not show it.
    let mut pure = base.clone();
    let p_shell = pure.basis.shells.get_mut(&8).unwrap();
    let i = p_shell.iter().position(|s| s.l == 1).unwrap();
    p_shell[i].pure = !p_shell[i].pure;
    assert_ne!(pure.identity().fields, file.fields);
    assert_eq!(pure.identity().nao, file.nao);

    let mut no_oxygen = base.clone();
    no_oxygen.basis.shells.remove(&8);
    assert!(ScfIdentity::with_process(
        &no_oxygen.mol,
        &no_oxygen.basis,
        no_oxygen.spin,
        &no_oxygen.op,
        &no_oxygen.config,
        &no_oxygen.process,
    )
    .is_err());
}

fn iodomethane() -> Scenario {
    let xyz =
        "5\nCH3I\nC 0 0 0\nI 0 0 2.14\nH 1.03 0 -0.36\nH -0.51 0.89 -0.36\nH -0.51 -0.89 -0.36\n";
    let basis = bundled("def2-svp").unwrap();
    let mut mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    mol.apply_ecp(&basis);
    Scenario {
        mol,
        basis,
        ..Scenario::water(Spin::Restricted)
    }
}

#[test]
fn ecp_data_is_identity() {
    let base = iodomethane();
    let file = base.identity();
    assert!(file.fields.iter().any(|f| f.name == "ecp[Z=53]"));
    let mut changed = base.clone();
    changed.basis.ecps.get_mut(&53).unwrap().shells[0].terms[0].coef *= 1.0 + f64::EPSILON;
    let names: Vec<String> = changed
        .identity()
        .fields
        .iter()
        .zip(&file.fields)
        .filter(|(a, b)| a != b)
        .map(|(a, _)| a.name.clone())
        .collect();
    assert_eq!(names, ["ecp[Z=53]"]);
    // An ECP the molecule's atoms were not given changes the valence count.
    let mut not_applied = base.clone();
    not_applied.mol.atoms[1].n_core_ecp = 0;
    assert_ne!(not_applied.identity().fields, file.fields);
}

#[test]
fn an_empty_external_potential_is_no_potential() {
    let mut a = Scenario::water(Spin::Restricted);
    let none = a.identity();
    a.config.external_potential = Some(ExternalPotential::default());
    assert_eq!(a.identity().fields, none.fields);
}

#[test]
fn unchecked_settings_do_not_touch_the_identity() {
    let base = Scenario::water(Spin::Restricted);
    let mut s = base.clone();
    let c = &mut s.config;
    c.max_iter = 7;
    c.stall_window = Some(4);
    c.divergence_tol = Some(1.0);
    c.cdft_max_outer = 9;
    c.three_index_budget_bytes = 1;
    c.verbose = true;
    c.check_stability = true;
    c.stability_limits.max_iter = 9;
    assert_eq!(s.identity(), base.identity());
}

/// The table moves these from `None`, which would pass if only presence counted.
#[test]
fn a_state_selecting_field_is_compared_by_its_contents() {
    let mut base = Scenario::water(Spin::Restricted);
    base.config.guess_basis = Some(crate::basis2::GuessBasis {
        basis: bundled("sto-3g").unwrap(),
        projection: crate::basis2::GuessProjection::Fock,
    });
    base.config.init_guess_density = Some(c_order(1.0, 7, 7));
    let file = base.identity();
    let differs = |s: &Scenario| -> Vec<String> {
        s.identity()
            .fields
            .iter()
            .zip(&file.fields)
            .filter(|(a, b)| a != b)
            .map(|(a, _)| a.name.clone())
            .collect()
    };
    let mut exponent = base.clone();
    let guess = exponent.config.guess_basis.as_mut().unwrap();
    guess.basis.shells.get_mut(&1).unwrap()[0].exponents[0] *= 1.0 + f64::EPSILON;
    assert_eq!(differs(&exponent), ["guess_basis"]);
    let mut projection = base.clone();
    projection.config.guess_basis.as_mut().unwrap().projection =
        crate::basis2::GuessProjection::Overlap;
    assert_eq!(differs(&projection), ["guess_basis"]);
    let mut density = base.clone();
    density.config.init_guess_density = Some(c_order(1.5, 7, 7));
    assert_eq!(differs(&density), ["init_guess_density"]);
    // The same matrix in the other memory order is the same guess.
    let mut layout = base.clone();
    layout.config.init_guess_density = Some(f_order(1.0, 7, 7));
    assert!(differs(&layout).is_empty());
}

#[test]
fn skip_refuses_a_converged_exit_whose_flag_says_otherwise() {
    let current = Scenario::water(Spin::Restricted).identity();
    let mut ck = final_ck(Spin::Restricted);
    ck.final_state.as_mut().unwrap().converged = false;
    for allow_other_build in [false, true] {
        let mode = ReadMode::Skip { allow_other_build };
        let err = ck.check(&current, &clean_build(), mode).unwrap_err();
        assert!(matches!(err, CheckpointError::ExitRefused { .. }), "{err}");
    }
    assert!(ck.check(&current, &clean_build(), ReadMode::Guess).is_ok());
}

#[test]
fn orbitals_of_another_spin_kind_than_the_identity_are_refused() {
    let dir = Scratch::new();
    let mut ck = final_ck(Spin::Restricted);
    ck.identity = Scenario::water(Spin::Unrestricted).identity();
    let err = ck.write(&dir.file()).unwrap_err();
    assert!(
        is_format(&err) && err.to_string().contains("Restricted"),
        "{err}"
    );
    forged(&final_ck(Spin::Restricted), &dir.file(), |m| {
        let text = String::from_utf8(m.meta.clone()).unwrap();
        let changed = text.replacen(
            "\"name\":\"spin\",\"class\":\"Structure\",\"value\":\"Restricted\"",
            "\"name\":\"spin\",\"class\":\"Structure\",\"value\":\"Unrestricted\"",
            1,
        );
        assert_ne!(changed, text, "the edit must apply");
        m.meta = changed.into_bytes();
    });
    assert!(is_format(&Checkpoint::read(&dir.file()).unwrap_err()));
}

// ------------------------------------------------------- hostile member headers

/// An NPY 1.0 member with this header text and data, unpadded.
fn npy(header: &str, data: &[u8]) -> Vec<u8> {
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(data);
    out
}

/// Write these members as a stored zip, with no checksum or validation at all.
fn raw_npz(path: &Path, members: &[(&str, Vec<u8>)]) {
    use std::io::Write as _;
    let mut zip = zip::ZipWriter::new(std::fs::File::create(path).unwrap());
    let options =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for (name, bytes) in members {
        zip.start_file(format!("{name}.npy"), options).unwrap();
        zip.write_all(bytes).unwrap();
    }
    zip.finish().unwrap();
}

fn good_version() -> (&'static str, Vec<u8>) {
    let header = "{'descr': '<u8', 'fortran_order': False, 'shape': (1,)}\n";
    let data = FORMAT_VERSION.to_le_bytes();
    ("format_version", npy(header, &data))
}

/// A header that asks for far more than the file holds reached `vec![0; len]` and
/// aborted the process. It must come back through `Checkpoint::read` as `Err`.
#[test]
fn a_huge_shape_in_a_header_is_an_error_not_an_abort() {
    let dir = Scratch::new();
    let f8 = "{'descr': '<f8', 'fortran_order': False, 'shape': (1152921504606846975,)}\n";
    let u8_ = "{'descr': '<u8', 'fortran_order': False, 'shape': (1152921504606846975,)}\n";
    let u1 = "{'descr': '|u1', 'fortran_order': False, 'shape': (9223372036854775807,)}\n";
    let cases: Vec<Vec<(&str, Vec<u8>)>> = vec![
        vec![("format_version", npy(u8_, &[0; 8]))],
        vec![good_version(), ("checksum", npy(u8_, &[0; 8]))],
        vec![good_version(), ("meta", npy(u1, &[0; 8]))],
        vec![good_version(), ("density_total", npy(f8, &[0; 8]))],
    ];
    for members in cases {
        raw_npz(&dir.file(), &members);
        let err = Checkpoint::read(&dir.file()).unwrap_err();
        assert!(
            is_format(&err) && err.to_string().contains("shape"),
            "{err}"
        );
    }
}

#[test]
fn a_shape_that_overflows_or_disagrees_with_the_member_size_is_an_error() {
    let dir = Scratch::new();
    let overflow = "{'descr': '<f8', 'fortran_order': False, 'shape': (4294967296, 4294967296)}\n";
    let too_long = "{'descr': '<f8', 'fortran_order': False, 'shape': (2,)}\n";
    let too_short = "{'descr': '<f8', 'fortran_order': False, 'shape': (1,)}\n";
    // (2^61 + 1) * 8 wraps to exactly the 8 bytes present, so only a checked
    // multiplication catches it: a wrapping one sees a consistent member.
    let wraps_to_fit =
        "{'descr': '<f8', 'fortran_order': False, 'shape': (2305843009213693953,)}\n";
    let cases = [
        npy(overflow, &[0; 8]),
        npy(too_long, &[0; 8]),
        npy(too_short, &[0; 16]),
        npy(wraps_to_fit, &[0; 8]),
    ];
    for bytes in cases {
        raw_npz(&dir.file(), &[good_version(), ("density_total", bytes)]);
        let err = Checkpoint::read(&dir.file()).unwrap_err();
        // Named: without `density_total` this could be the missing checksum.
        assert!(
            is_format(&err) && err.to_string().contains("density_total"),
            "{err}"
        );
    }
}

/// Spellings the real parser may accept must not get past a check that cannot read
/// them. The escaped key here spells `shape`, hiding it from a substring search.
#[test]
fn a_header_this_format_does_not_write_is_refused() {
    let dir = Scratch::new();
    let hidden_shape =
        "{'descr': '<f8', 'fortran_order': False, 'sh\\x61pe': (9,), 'shape': (1,)}\n";
    // Consistent if read as NPY 1.0, so only the version byte can refuse it. NPY 2.0
    // has a longer length field, so reading it as 1.0 would misplace the header.
    let mut version_2 = npy(
        "{'descr': '<f8', 'fortran_order': False, 'shape': (1,)}\n",
        &[0; 8],
    );
    version_2[6] = 2;
    let cases = [
        npy(
            "{'descr':'<f8','fortran_order':False,'shape':(1,),}\n",
            &[0; 8],
        ),
        npy(
            // One element: a mutant treating every dtype as 8 bytes finds this
            // consistent, so the dtype itself has to refuse it.
            "{'descr': '<f4', 'fortran_order': False, 'shape': (1,)}\n",
            &[0; 8],
        ),
        npy(
            "{'descr': '<f8', 'fortran_order': False, 'shape': (0x1,)}\n",
            &[0; 8],
        ),
        npy(
            "{'descr': '<f8', 'fortran_order': False, 'shape': (1,)} x\n",
            &[0; 8],
        ),
        npy(hidden_shape, &[0; 8]),
        b"not an npy file at all".to_vec(),
        version_2,
    ];
    for bytes in cases {
        raw_npz(&dir.file(), &[good_version(), ("density_total", bytes)]);
        let err = Checkpoint::read(&dir.file()).unwrap_err();
        assert!(
            is_format(&err) && err.to_string().contains("density_total"),
            "{err}"
        );
    }
}

/// The zip's own size field is a claim too. Here it agrees with a large header
/// shape, so only the bound against the real file length stops the allocation.
#[test]
fn a_member_size_larger_than_the_file_is_refused() {
    let dir = Scratch::new();
    let header = "{'descr': '<f8', 'fortran_order': False, 'shape': (100000000,)}\n";
    let bytes = npy(header, &[0; 8]);
    let claimed = (10 + header.len() + 800_000_000) as u32;
    raw_npz(&dir.file(), &[("density_total", bytes)]);
    let mut file = std::fs::read(dir.file()).unwrap();
    let central = file
        .windows(4)
        .position(|w| w == b"PK\x01\x02")
        .expect("a central directory entry");
    // Uncompressed size in the central directory, then in the local header.
    file[central + 24..central + 28].copy_from_slice(&claimed.to_le_bytes());
    file[22..26].copy_from_slice(&claimed.to_le_bytes());
    std::fs::write(dir.file(), &file).unwrap();
    let err = Checkpoint::read(&dir.file()).unwrap_err();
    assert!(
        is_format(&err) && err.to_string().contains("larger than the file"),
        "{err}"
    );
}

/// A deflated member's stored size says nothing about what it expands to.
#[test]
fn a_compressed_member_is_refused() {
    let dir = Scratch::new();
    let file = std::fs::File::create(dir.file()).unwrap();
    let mut npz = ndarray_npy::NpzWriter::new_compressed(file);
    npz.add_array("format_version", &ndarray::arr1(&[FORMAT_VERSION]))
        .unwrap();
    npz.finish().unwrap();
    let err = Checkpoint::read(&dir.file()).unwrap_err();
    assert!(
        is_format(&err) && err.to_string().contains("compressed"),
        "{err}"
    );
}

// ---------------------------------------------------------------- temp files

/// `count` names this process's next writes could pick, as a restarted job with a
/// reused PID would find them: its sequence restarts while the old files remain.
fn planted_names(dir: &Scratch, count: u64) -> Vec<PathBuf> {
    let start = ferric_core::atomic_write::TEMP_SEQ.load(Ordering::Relaxed);
    (start..start + count)
        .map(|seq| {
            let name = format!(".state.npz.tmp.{}.{seq}", std::process::id());
            dir.0.join(name)
        })
        .collect()
}

#[test]
fn a_leftover_temp_file_from_a_reused_pid_is_removed_and_does_not_block_the_write() {
    let dir = Scratch::new();
    for path in planted_names(&dir, 64) {
        std::fs::write(path, b"from a job that was killed").unwrap();
    }
    let ck = final_ck(Spin::Restricted);
    ck.write(&dir.file()).unwrap();
    assert!(same_checkpoint(
        &ck,
        &Checkpoint::read(&dir.file()).unwrap()
    ));
    assert_eq!(dir.names(), ["state.npz"]);
}

/// A name taken by a locked file belongs to a live writer, here standing in for one
/// in another PID namespace: the write steps past it and leaves it alone.
#[test]
fn a_temp_file_a_live_writer_holds_survives_and_its_name_is_stepped_past() {
    let dir = Scratch::new();
    let planted = planted_names(&dir, 64);
    let mut held = Vec::new();
    for path in &planted {
        let file = std::fs::File::create(path).unwrap();
        file.try_lock().unwrap();
        held.push(file);
    }
    let ck = final_ck(Spin::Restricted);
    ck.write(&dir.file()).unwrap();
    assert!(same_checkpoint(
        &ck,
        &Checkpoint::read(&dir.file()).unwrap()
    ));
    for path in &planted {
        assert!(path.exists(), "{path:?} was removed under a live writer");
    }
    assert_eq!(dir.names().len(), planted.len() + 1);
}

#[test]
fn cleanup_touches_only_this_paths_temp_files() {
    let dir = Scratch::new();
    std::fs::write(dir.0.join(".other.npz.tmp.1.1"), b"keep").unwrap();
    std::fs::write(dir.0.join("state.npz.bak"), b"keep").unwrap();
    std::fs::create_dir(dir.0.join(".state.npz.tmp.dir")).unwrap();
    final_ck(Spin::Restricted).write(&dir.file()).unwrap();
    assert_eq!(
        dir.names(),
        [
            ".other.npz.tmp.1.1",
            ".state.npz.tmp.dir",
            "state.npz",
            "state.npz.bak"
        ]
    );
}

/// The real thing rather than a planted file: a writer stopped mid-write, alive.
#[test]
fn a_write_does_not_remove_the_temp_file_of_a_writer_still_running() {
    // The last stage matters most: the lock must outlast the sync, up to the rename.
    for stage in BEFORE_RENAME_STAGES {
        let dir = Scratch::new();
        let mut running = writer_stopped_at(&dir.file(), stage);
        final_ck(Spin::Restricted).write(&dir.file()).unwrap();
        let names = dir.names();
        running.kill().unwrap();
        running.wait().unwrap();
        assert_eq!(names.len(), 2, "{stage}: {names:?}");
        assert!(
            names.iter().any(|n| n.contains(".tmp.")),
            "{stage}: {names:?}"
        );
    }
}

// Unix only: creating a symlink on Windows needs SeCreateSymbolicLinkPrivilege
// (Developer Mode or an elevated process), which a test cannot assume, and
// `std::os::unix::fs::symlink` does not exist there.
#[cfg(unix)]
#[test]
fn a_symlink_at_the_path_is_refused_and_left_as_it_was() {
    let dir = Scratch::new();
    let target = dir.0.join("target.npz");
    let old = final_ck(Spin::Restricted);
    old.write(&target).unwrap();
    let before = std::fs::read(&target).unwrap();
    std::os::unix::fs::symlink(&target, dir.file()).unwrap();
    let err = newer_ck().write(&dir.file()).unwrap_err();
    assert!(
        matches!(&err, CheckpointError::Io { detail, .. } if detail.contains("symlink")),
        "{err}"
    );
    assert!(std::fs::symlink_metadata(dir.file())
        .unwrap()
        .file_type()
        .is_symlink());
    assert_eq!(std::fs::read(&target).unwrap(), before);
    assert_eq!(dir.names(), ["state.npz", "target.npz"]);
    // Reading through a link is harmless and still works.
    assert!(same_checkpoint(
        &old,
        &Checkpoint::read(&dir.file()).unwrap()
    ));
    // A dangling link is refused too, instead of being replaced.
    std::fs::remove_file(&target).unwrap();
    assert!(newer_ck().write(&dir.file()).is_err());
}

// -------------------------------------------------- process-wide settings, live

/// Set one variable on a real child and see which identity fields move. Children
/// because `set_var` would race every other test in this process.
#[test]
fn each_process_setting_reaches_the_identity_from_the_environment() {
    let test = "checkpoint::tests::child_prints_identity";
    let key = |envs: &[(&str, &str)]| -> ScfIdentity {
        let lines = child(test, envs);
        let line = lines.iter().find(|l| l.starts_with("KEY ")).unwrap();
        serde_json::from_str(&line["KEY ".len()..]).unwrap()
    };
    let base = key(&[]);
    for (variable, value, name) in [
        ("FERRIC_ERI_PRECISION", "1e-14", "eri_precision"),
        ("FERRIC_ECP_BACKEND", "libecpint", "ecp_backend"),
        ("FERRIC_LINDEP_THRESH", "0.003", "lindep_thresh"),
        ("FERRIC_GPU", "auto", "gpu_mode"),
        ("FERRIC_SCF_INCREMENTAL", "0", "FERRIC_SCF_INCREMENTAL"),
        (
            "FERRIC_SCF_UHF_INCREMENTAL",
            "1",
            "FERRIC_SCF_UHF_INCREMENTAL",
        ),
        ("FERRIC_SCF_COMBINED_JK", "0", "FERRIC_SCF_COMBINED_JK"),
        ("FERRIC_SHELLPAIR_CACHE", "0", "FERRIC_SHELLPAIR_CACHE"),
        ("FERRIC_DFK_FORCE_DENSITY", "1", "FERRIC_DFK_FORCE_DENSITY"),
        ("FERRIC_JK_STORAGE", "disk", "FERRIC_JK_STORAGE"),
        ("FERRIC_DF_GUESS_TIGHT", "0", "FERRIC_DF_GUESS_TIGHT"),
        ("FERRIC_DFK_METRIC", "eigh", "FERRIC_DFK_METRIC"),
        ("FERRIC_GC_ROTATE", "off", "FERRIC_GC_ROTATE"),
        (
            "FERRIC_GPU_MIXED_K_PANEL",
            "1000000000",
            "FERRIC_GPU_MIXED_K_PANEL",
        ),
        ("FERRIC_DF_LAYOUT", "aux", "FERRIC_DF_LAYOUT"),
        ("FERRIC_SEG_KERNEL", "off", "FERRIC_SEG_KERNEL"),
        // Off by default, so the value that moves the identity is a tolerance.
        ("FERRIC_RI_K_LOCAL", "1e-6", "ri_k_local"),
        // Recorded through the resolved config field.
        ("FERRIC_JK_DIGEST", "legacy", "jk_digest"),
        // The default is `auto`, so the value that moves the identity is `off`.
        ("FERRIC_GC_KERNEL", "off", "gc_kernel"),
    ] {
        let changed = key(&[(variable, value)]);
        // By name: a field written only off its default appears, which
        // shifts the positions of the fields after it.
        let was = |name: &str| base.fields.iter().find(|f| f.name == name);
        let moved: Vec<&str> = changed
            .fields
            .iter()
            .filter(|a| was(&a.name) != Some(*a))
            .map(|a| a.name.as_str())
            .collect();
        assert_eq!(moved, [name], "{variable}={value}");
    }
    // The terf tables are not an SCF setting: the same tables in two
    // directories, or found without the variable, are one identity.
    for dir in ["/one/terf-tables", "/two/terf-tables"] {
        assert_eq!(
            key(&[("FERRIC_TERF_TABLE_DIR", dir)]).fields,
            base.fields,
            "FERRIC_TERF_TABLE_DIR={dir}"
        );
    }
    // FERRIC_DFK_METRIC is recorded parsed: unset, `auto` and ` AUTO ` are one
    // identity.
    for value in ["auto", " AUTO "] {
        assert_eq!(
            key(&[("FERRIC_DFK_METRIC", value)]).fields,
            base.fields,
            "FERRIC_DFK_METRIC={value:?}"
        );
    }
    // So is FERRIC_GC_ROTATE; `OFF` and `off` are one identity too, and a
    // value that does not parse keeps its raw text (the SCF refuses it).
    for value in ["auto", " AUTO ", "Auto"] {
        assert_eq!(
            key(&[("FERRIC_GC_ROTATE", value)]).fields,
            base.fields,
            "FERRIC_GC_ROTATE={value:?}"
        );
    }
    assert_eq!(
        key(&[("FERRIC_GC_ROTATE", "OFF")]).fields,
        key(&[("FERRIC_GC_ROTATE", "off")]).fields
    );
    // FERRIC_DF_LAYOUT is recorded parsed: unset (`pair`) and ` PAIR ` are one
    // identity.
    for value in ["pair", " PAIR "] {
        assert_eq!(
            key(&[("FERRIC_DF_LAYOUT", value)]).fields,
            base.fields,
            "FERRIC_DF_LAYOUT={value:?}"
        );
    }
    let raw = key(&[("FERRIC_GC_ROTATE", "none")]);
    let gc = raw
        .fields
        .iter()
        .find(|f| f.name == "FERRIC_GC_ROTATE")
        .unwrap();
    assert_eq!(gc.value, format!("{:?}", Some("none")));
    // FERRIC_JK_DIGEST is recorded through the resolved `jk_digest`: the
    // variable's `pair` and `legacy` are the config's, and `pair` is what a
    // digest nobody named resolves to.
    let digest = |id: &ScfIdentity| {
        id.fields
            .iter()
            .find(|f| f.name == "jk_digest")
            .unwrap()
            .value
            .clone()
    };
    assert_eq!(digest(&base), "pair");
    for value in ["pair", " PAIR "] {
        assert_eq!(
            digest(&key(&[("FERRIC_JK_DIGEST", value)])),
            "pair",
            "FERRIC_JK_DIGEST={value:?}"
        );
    }
    assert_eq!(digest(&key(&[("FERRIC_JK_DIGEST", "legacy")])), "legacy");
    let field = |name: &str| base.fields.iter().find(|f| f.name == name).unwrap();
    assert_eq!(
        field("libint_version").value,
        ferric_integrals::libint_version()
    );
    assert!(field("cargo_features").value.contains("mpi="));
}

/// Every environment variable named in the source of the crates an SCF runs
/// through: each `"FERRIC_*"` literal (that is how `ConfigVar` descriptors and
/// `env_name` constants spell them) plus every literal passed straight to
/// `env::var` / `env::var_os`. Variables read through a key computed at run
/// time (the MPI launcher hints in `ferric_core::parallel`) are not seen.
fn environment_variables_named_in_scf_path_sources() -> BTreeSet<String> {
    let crates = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("..");
    let mut found = BTreeSet::new();
    let mut stack: Vec<PathBuf> = [
        "ferric-core",
        "ferric-integrals",
        "ferric-scf",
        "ferric-dft",
        "ferric-pcm",
        "ferric-quadrature",
    ]
    .iter()
    .map(|c| crates.join(c).join("src"))
    .collect();
    let is_name_char = |c: char| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_';
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            // The classification itself and this module's own test harness
            // (whose variables only these tests read) would match themselves.
            let own =
                path.ends_with("checkpoint/identity.rs") || path.ends_with("checkpoint/tests.rs");
            if path.extension().and_then(|e| e.to_str()) != Some("rs") || own {
                continue;
            }
            let text = std::fs::read_to_string(&path).unwrap();
            for prefix in ["\"FERRIC_", "var(\"", "var_os(\""] {
                for (at, _) in text.match_indices(prefix) {
                    let start = at + prefix.len() - if prefix == "\"FERRIC_" { 7 } else { 0 };
                    let name: String = text[start..]
                        .chars()
                        .take_while(|&c| is_name_char(c))
                        .collect();
                    // Only whole literals: `"FERRIC_X"`, not a `"FERRIC_X=1"` message.
                    if text[start + name.len()..].starts_with('"') && name.len() > 1 {
                        found.insert(name);
                    }
                }
            }
        }
    }
    found
}

/// Drift guard for the identity's environment coverage: a variable the SCF
/// path reads must be compared ([`identity::ENV_SWITCHES`] or
/// [`identity::ENV_RECORDED_AS_FIELD`]) or excluded with a reason
/// ([`identity::ENV_NOT_IN_IDENTITY`]); a new, unclassified one fails here
/// instead of letting a skip reuse state computed under another setting.
/// Mutation (seen to fail): deleting `FERRIC_DF_LAYOUT` from `ENV_SWITCHES`.
#[test]
fn every_scf_path_environment_variable_is_classified() {
    use super::identity::{ENV_NOT_IN_IDENTITY, ENV_RECORDED_AS_FIELD};
    let mut classified: Vec<&str> = ENV_SWITCHES.iter().map(|(n, _)| *n).collect();
    classified.extend(ENV_RECORDED_AS_FIELD.iter().map(|(n, _)| *n));
    classified.extend(ENV_NOT_IN_IDENTITY.iter().map(|(n, _)| *n));
    let unique: BTreeSet<&str> = classified.iter().copied().collect();
    assert_eq!(
        unique.len(),
        classified.len(),
        "a variable is classified twice"
    );
    for (name, reason) in ENV_NOT_IN_IDENTITY {
        assert!(
            !reason.trim().is_empty(),
            "{name}: an exclusion needs a reason"
        );
    }
    // A field named as the variable's record must exist in the identity.
    // (`ri_k_local` and `ri_k_local_aux` are written only off their
    // defaults, so they are set here.)
    let mut s = iodomethane();
    s.config.ri_k_local = Some(1e-6);
    s.config.ri_k_local_aux = Some(true);
    let identity = ScfIdentity::new(&s.mol, &s.basis, s.spin, &s.op, &s.config).unwrap();
    for (variable, field) in ENV_RECORDED_AS_FIELD {
        assert!(
            identity.fields.iter().any(|f| f.name == field),
            "{variable} is recorded as `{field}`, which the identity lacks"
        );
    }
    let read = environment_variables_named_in_scf_path_sources();
    assert!(
        read.contains("FERRIC_DF_LAYOUT"),
        "the scan found nothing: {read:?}"
    );
    let unclassified: Vec<&String> = read
        .iter()
        .filter(|n| !unique.contains(n.as_str()))
        .collect();
    assert!(
        unclassified.is_empty(),
        "environment variables read on the SCF path but neither in the checkpoint \
         identity nor excluded with a reason (checkpoint/identity.rs): {unclassified:?}"
    );
    // And no stale entries: a classified name the code no longer reads.
    let stale: Vec<&&str> = unique.iter().filter(|n| !read.contains(**n)).collect();
    assert!(stale.is_empty(), "classified but no longer read: {stale:?}");
}

// ------------------------------------------------------------ identity, continued

#[test]
fn coordinates_warn_with_the_shift_under_guess_and_fail_bitwise_under_skip() {
    let base = Scenario::water(Spin::Restricted);
    let mut ck = final_ck(Spin::Restricted);
    ck.identity = base.identity();
    let mut moved = base.clone();
    moved.mol.atoms[2].y += 0.125;
    let current = moved.identity();
    let verdict = ck.check(&current, &clean_build(), ReadMode::Guess).unwrap();
    assert_eq!(verdict.warnings.len(), 1);
    assert_eq!(verdict.warnings[0].class, FieldClass::Coordinates);
    assert!((verdict.max_coord_shift_bohr.unwrap() - 0.125).abs() < 1e-12);
    let err = ck
        .check(&current, &clean_build(), CLASSES_SKIP)
        .unwrap_err();
    assert!(err.to_string().contains("coordinates"), "{err}");

    // One ulp, and the sign of zero, are both differences under "bitwise".
    let mut ulp = base.clone();
    ulp.mol.atoms[0].zpos = f64::from_bits(ulp.mol.atoms[0].zpos.to_bits() + 1);
    assert!(ck
        .check(&ulp.identity(), &clean_build(), CLASSES_SKIP)
        .is_err());
    let mut negative_zero = base.clone();
    negative_zero.mol.atoms[0].x = -0.0;
    assert!(ck
        .check(&negative_zero.identity(), &clean_build(), CLASSES_SKIP)
        .is_err());
}

#[test]
fn skip_needs_a_file_at_least_as_tight_and_guess_ignores_it() {
    let base = Scenario::water(Spin::Restricted);
    let mut ck = final_ck(Spin::Restricted);
    ck.identity = base.identity();
    let (e, d) = (base.config.energy_conv, base.config.density_conv);
    let cases = [
        // (requested energy_conv, requested density_conv, Some(field that fails))
        (e, d, None),
        (e * 10.0, d, None),
        (e, d * 10.0, None),
        (e / 10.0, d, Some("energy_conv")),
        (e, d / 10.0, Some("density_conv")),
    ];
    for (req_e, req_d, fails) in cases {
        let mut s = base.clone();
        s.config.energy_conv = req_e;
        s.config.density_conv = req_d;
        let current = s.identity();
        match (ck.check(&current, &clean_build(), CLASSES_SKIP), fails) {
            (Ok(_), None) => {}
            (Err(CheckpointError::Looser { field, .. }), Some(name)) => assert_eq!(field, name),
            (other, _) => panic!("{req_e} {req_d}: {other:?}"),
        }
        assert!(ck.check(&current, &clean_build(), ReadMode::Guess).is_ok());
    }
}

/// A requested `density_max_conv` holds a skip to the stored report's
/// achieved `dp_max`; a guess ignores it.
#[test]
fn skip_holds_a_requested_density_max_conv_to_the_stored_dp_max() {
    let base = Scenario::water(Spin::Restricted);
    let mut ck = final_ck(Spin::Restricted);
    ck.identity = base.identity();
    let dp_max = ck
        .final_state
        .as_ref()
        .and_then(|f| f.convergence)
        .expect("the fixture carries a report")
        .dp_max;
    for (req, fails) in [
        (None, false),
        (Some(dp_max * 2.0), false),
        (Some(dp_max), true),
    ] {
        let mut s = base.clone();
        s.config.density_max_conv = req;
        let current = s.identity();
        match (ck.check(&current, &clean_build(), CLASSES_SKIP), fails) {
            (Ok(_), false) => {}
            (Err(CheckpointError::Looser { field, .. }), true) => assert_eq!(field, "dp_max"),
            (other, _) => panic!("{req:?}: {other:?}"),
        }
        assert!(ck.check(&current, &clean_build(), ReadMode::Guess).is_ok());
    }
}

#[test]
fn skip_accepts_converged_and_refuses_every_other_exit() {
    let current = Scenario::water(Spin::Restricted).identity();
    for (exit, accepted) in [
        (ScfExit::Converged, true),
        (ScfExit::Stalled, false),
        (ScfExit::Diverged, false),
        (ScfExit::MaxIter, false),
        (ScfExit::NotCertified, false),
    ] {
        let mut ck = final_ck(Spin::Restricted);
        ck.final_state.as_mut().unwrap().exit = exit;
        let skip = ck.check(&current, &clean_build(), CLASSES_SKIP);
        if accepted {
            assert_eq!(skip.unwrap().file_exit, Some(exit));
        } else {
            let err = skip.unwrap_err();
            assert!(matches!(err, CheckpointError::ExitRefused { .. }), "{err}");
        }
        // The override is about builds; it cannot buy an uncertified state.
        let forced = ReadMode::Skip {
            allow_other_build: true,
        };
        assert_eq!(ck.check(&current, &clean_build(), forced).is_ok(), accepted);
        // A guess still iterates, so it takes any state and echoes it.
        let guess = ck.check(&current, &clean_build(), ReadMode::Guess).unwrap();
        assert_eq!(guess.file_exit, Some(exit));
    }
}

#[test]
fn a_mid_run_file_can_seed_but_not_replace_an_scf() {
    let current = Scenario::water(Spin::Restricted).identity();
    let mut ck = final_ck(Spin::Restricted);
    ck.final_state = None;
    let err = ck
        .check(&current, &clean_build(), CLASSES_SKIP)
        .unwrap_err();
    assert_eq!(err, CheckpointError::MidRun);
    assert_eq!(
        ck.check(&current, &clean_build(), ReadMode::Guess)
            .unwrap()
            .file_exit,
        None
    );
}

#[test]
fn a_state_that_had_unstored_physics_cannot_replace_an_scf() {
    let current = Scenario::water(Spin::Restricted).identity();
    for (name, blocks) in [
        ("induced_dipoles", true),
        ("cosx_final", true),
        ("stability", false),
        ("stability_external", false),
        ("cosx_schedule", false),
        ("guess_basis", false),
    ] {
        let mut ck = final_ck(Spin::Restricted);
        ck.final_state.as_mut().unwrap().not_stored = vec![name.to_string()];
        let skip = ck.check(&current, &clean_build(), CLASSES_SKIP);
        assert_eq!(skip.is_err(), blocks, "{name}");
        assert!(ck.check(&current, &clean_build(), ReadMode::Guess).is_ok());
    }
}

#[test]
fn skip_across_builds_is_an_error_unless_overridden_and_the_override_is_recorded() {
    let current = Scenario::water(Spin::Restricted).identity();
    let stamp = |commit: Option<&str>, dirty: Option<bool>| BuildStamp {
        version: "v".to_string(),
        commit: commit.map(str::to_string),
        dirty,
    };
    let clean_a = stamp(Some("a"), Some(false));
    let cases = [
        // (file, current, same build?)
        (clean_a.clone(), clean_a.clone(), true),
        (clean_a.clone(), stamp(Some("b"), Some(false)), false),
        // Same commit, but a dirty tree is not provably the same code.
        (stamp(Some("a"), Some(true)), clean_a.clone(), false),
        (clean_a.clone(), stamp(Some("a"), Some(true)), false),
        (
            stamp(Some("a"), Some(true)),
            stamp(Some("a"), Some(true)),
            false,
        ),
        // Unknown cannot be shown equal, even to itself.
        (stamp(None, Some(false)), stamp(None, Some(false)), false),
        (stamp(Some("a"), None), stamp(Some("a"), None), false),
    ];
    for (file_build, current_build, same) in cases {
        let mut ck = final_ck(Spin::Restricted);
        ck.build = file_build.clone();
        let strict = ck.check(&current, &current_build, CLASSES_SKIP);
        let forced = ck
            .check(
                &current,
                &current_build,
                ReadMode::Skip {
                    allow_other_build: true,
                },
            )
            .unwrap();
        assert_eq!(forced.file_build, file_build);
        let guess = ck.check(&current, &current_build, ReadMode::Guess).unwrap();
        assert!(!guess.build_override_used);
        if same {
            assert!(!strict.unwrap().build_override_used);
            assert!(
                !forced.build_override_used,
                "an unneeded override is not used"
            );
            assert!(guess.logged.is_empty());
        } else {
            let err = strict.unwrap_err();
            assert!(matches!(err, CheckpointError::OtherBuild { .. }), "{err}");
            assert!(
                forced.build_override_used,
                "{file_build:?} {current_build:?}"
            );
            assert_eq!(guess.logged[0].name, "build");
        }
    }
}

#[test]
fn the_override_does_not_excuse_an_identity_mismatch() {
    let mut changed = Scenario::water(Spin::Restricted);
    changed.config.xc = Some("PBE".to_string());
    let ck = final_ck(Spin::Restricted);
    let err = ck
        .check(
            &changed.identity(),
            &clean_build(),
            ReadMode::Skip {
                allow_other_build: true,
            },
        )
        .unwrap_err();
    assert!(matches!(err, CheckpointError::Identity(_)), "{err}");
}

#[test]
fn a_field_only_one_side_has_is_a_mismatch_in_that_fields_class() {
    let base = Scenario::water(Spin::Restricted);
    let mut ck = final_ck(Spin::Restricted);
    ck.identity = base.identity();
    let mut current = base.identity();
    current.fields.push(IdentityField {
        name: "new_method_knob".to_string(),
        class: FieldClass::Method,
        value: "1".to_string(),
    });
    let verdict = ck.check(&current, &clean_build(), ReadMode::Guess).unwrap();
    assert_eq!(verdict.warnings[0].name, "new_method_knob");
    assert_eq!(verdict.warnings[0].file, None);
    assert!(ck.check(&current, &clean_build(), CLASSES_SKIP).is_err());
    ck.identity.fields.retain(|f| f.name != "xc");
    assert!(ck
        .check(&base.identity(), &clean_build(), CLASSES_SKIP)
        .is_err());
}

#[test]
fn state_that_does_not_fit_the_identity_is_refused_at_construction() {
    let identity = Scenario::water(Spin::Restricted).identity();
    let wrong = orbitals(Spin::Restricted, 5);
    let err = Checkpoint::mid_run(wrong, 1, identity.clone(), clean_build()).unwrap_err();
    assert!(matches!(err, CheckpointError::Shape { .. }), "{err}");
    let right = orbitals(Spin::Restricted, 7);
    assert!(Checkpoint::mid_run(right, 1, identity, clean_build()).is_ok());
}

// ------------------------------------------------- across separate processes

const CHILD_ENV: &str = "FERRIC_CKPT_TEST_CHILD";

/// Run one test of this binary in a new process and return its stdout lines.
fn child(test: &str, envs: &[(&str, &str)]) -> Vec<String> {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", test, "--nocapture", "--test-threads=1"]);
    // An inherited debug route switch would move the unset baseline.
    cmd.env_remove("FERRIC_DFK_METRIC");
    cmd.env_remove("FERRIC_GC_ROTATE");
    cmd.env_remove("FERRIC_JK_DIGEST");
    cmd.env_remove("FERRIC_GC_KERNEL");
    cmd.env_remove("FERRIC_RI_K_LOCAL");
    cmd.env_remove("FERRIC_RI_K_LOCAL_AUX");
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let out = cmd.env(CHILD_ENV, "1").output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::to_string)
        .collect()
}

/// Every map-free nested config populated, so that a future `HashMap` in any of
/// them is seen by the test below.
fn full_config() -> RhfConfig {
    RhfConfig {
        xc: Some("wB97X-V".to_string()),
        xc_omega: Some(0.3),
        dft_grid: Some(Default::default()),
        nlc_grid: Some(Default::default()),
        smearing_sigma: Some(1e-3),
        irrep_nelec: Some(vec![("A1".to_string(), 8), ("B2".to_string(), 2)]),
        k_builder: Some(crate::options::KBuilderKind::Cosx),
        df_j_aux: Some(crate::options::AuxBasis::parse("def2-universal-jkfit").unwrap()),
        df_k_aux: Some(crate::options::AuxBasis::parse("def2-universal-jkfit").unwrap()),
        external_potential: Some(ExternalPotential {
            point_charges: vec![PointCharge {
                q: 0.5,
                x: 1.0,
                y: 2.0,
                z: 3.0,
            }],
            smeared_charges: vec![SmearedCharge {
                q: -0.5,
                x: 1.0,
                y: 2.0,
                z: 4.0,
                width: 0.7,
            }],
            field: Some([0.0, 0.0, 1e-3]),
        }),
        cosmo: Some(Default::default()),
        pcm: Some(Default::default()),
        polarizable: Some(crate::polarizable::PolarizableSites {
            sites: vec![crate::polarizable::PolarizableSite {
                x: 1.0,
                y: 0.0,
                z: 0.0,
                alpha: 2.0,
            }],
            exclusions: vec![(0, 1)],
            ..Default::default()
        }),
        constraints: vec![ferric_dft::cdft::Constraint {
            fragment: vec![0, 1],
            spin: ferric_dft::cdft::SpinChannel::SpinDiff,
            target: 1.0,
        }],
        cdft_lambda_init: Some(vec![0.5]),
        // Holds a `BasisSet`, which is the one with maps in it.
        guess_basis: Some(crate::basis2::GuessBasis {
            basis: bundled("def2-svp").unwrap(),
            projection: crate::basis2::GuessProjection::Overlap,
        }),
        init_guess_density: Some(c_order(1.0, 3, 3)),
        use_sad_guess: false,
        trah_trigger: Some(0.1),
        newton_trigger: 1e-2,
        ah_trigger: 1e-3,
        diis_flavor: DiisFlavor::Ediis,
        level_shift: 0.2,
        meta_gga_auto_level_shift: false,
        ..Default::default()
    }
}

#[test]
fn child_prints_identity() {
    if std::env::var_os(CHILD_ENV).is_none() {
        return;
    }
    let mut s = iodomethane();
    s.config = full_config();
    s.op = Operator::terfc_fit(1.05);
    let identity = ScfIdentity::new(&s.mol, &s.basis, s.spin, &s.op, &s.config).unwrap();
    // libtest has already printed "test name ... " on this line.
    println!();
    println!("KEY {}", serde_json::to_string(&identity).unwrap());
    println!("DEBUG {:?}", s.basis);
}

/// `BasisSet`'s `Debug` text must differ between these processes, or the test has
/// no power: this is the exact trap a key built from `{:?}` falls into.
#[test]
fn identity_is_the_same_bytes_across_processes_though_debug_order_is_not() {
    let test = "checkpoint::tests::child_prints_identity";
    let runs: Vec<Vec<String>> = (0..4).map(|_| child(test, &[])).collect();
    let pick = |lines: &[String], tag: &str| -> String {
        lines
            .iter()
            .find(|l| l.starts_with(tag))
            .unwrap_or_else(|| panic!("no {tag} line in {lines:?}"))
            .clone()
    };
    let keys: BTreeSet<String> = runs.iter().map(|r| pick(r, "KEY ")).collect();
    let debug: BTreeSet<String> = runs.iter().map(|r| pick(r, "DEBUG ")).collect();
    assert_eq!(keys.len(), 1, "the key changed between processes");
    assert!(
        debug.len() > 1,
        "the witness did not vary, so this proved nothing"
    );
}

// ---------------------------------------------------------- atomic write, kill

const KILL_PATH_ENV: &str = "FERRIC_CKPT_TEST_KILL_PATH";
const KILL_STAGE_ENV: &str = "FERRIC_CKPT_TEST_KILL_STAGE";
const READY: &str = "CHILD-AT-STAGE";

/// The new contents a killed writer was writing: distinct from `final_ck`.
fn newer_ck() -> Checkpoint {
    let mut ck = final_ck(Spin::Unrestricted);
    ck.iteration = 99;
    ck.orbitals.density_total[[0, 0]] = 123.5;
    ck
}

#[test]
fn child_stops_in_a_write() {
    if std::env::var_os(CHILD_ENV).is_none() {
        return;
    }
    let path = PathBuf::from(std::env::var(KILL_PATH_ENV).unwrap());
    let stage = std::env::var(KILL_STAGE_ENV).unwrap();
    let ck = newer_ck();
    format::write(&ck, &path, &mut |s: WriteStage| {
        if format!("{s:?}") == stage {
            println!("{READY}");
            std::thread::sleep(std::time::Duration::from_secs(600));
        }
    })
    .unwrap();
    panic!("the write finished without reaching {stage}");
}

/// Start a real writer and wait until it is inside `stage`, where it sleeps.
fn writer_stopped_at(path: &Path, stage: &str) -> std::process::Child {
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "checkpoint::tests::child_stops_in_a_write",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_ENV, "1")
        .env(KILL_PATH_ENV, path)
        .env(KILL_STAGE_ENV, stage)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let stdout = child.stdout.take().unwrap();
    let reached = BufReader::new(stdout)
        .lines()
        .any(|line| line.is_ok_and(|l| l.contains(READY)));
    assert!(reached, "the writer never reached {stage}");
    child
}

/// Start a real writer, wait until it is inside `stage`, SIGKILL it.
fn kill_writer_at(path: &Path, stage: &str) {
    let mut child = writer_stopped_at(path, stage);
    child.kill().unwrap();
    assert_killed(child.wait().unwrap(), stage);
}

#[cfg(unix)]
fn assert_killed(status: std::process::ExitStatus, stage: &str) {
    use std::os::unix::process::ExitStatusExt;
    assert_eq!(status.signal(), Some(9), "{stage}: {status:?}");
}

/// Windows: `Child::kill` is TerminateProcess, which has no signal; the writer
/// must still have died rather than finished.
#[cfg(not(unix))]
fn assert_killed(status: std::process::ExitStatus, stage: &str) {
    assert!(!status.success(), "{stage}: {status:?}");
}

const BEFORE_RENAME_STAGES: [&str; 3] = ["PartWritten", "TempWritten", "BeforeRename"];

#[test]
fn a_kill_before_the_rename_leaves_the_old_file_byte_identical() {
    for stage in BEFORE_RENAME_STAGES {
        let dir = Scratch::new();
        let old = final_ck(Spin::Unrestricted);
        old.write(&dir.file()).unwrap();
        let old_bytes = std::fs::read(dir.file()).unwrap();
        kill_writer_at(&dir.file(), stage);
        assert_eq!(std::fs::read(dir.file()).unwrap(), old_bytes, "{stage}");
        let read = Checkpoint::read(&dir.file()).unwrap();
        assert!(same_checkpoint(&old, &read), "{stage}");
        // The seam is real: the killed writer left its temp file behind.
        let leftovers = dir.names();
        assert_eq!(leftovers.len(), 2, "{stage}: {leftovers:?}");
        assert!(
            leftovers.iter().any(|n| n.contains(".tmp.")),
            "{leftovers:?}"
        );
        // The next writer is not obstructed, and supersedes the old file.
        let newer = newer_ck();
        newer.write(&dir.file()).unwrap();
        assert!(same_checkpoint(
            &newer,
            &Checkpoint::read(&dir.file()).unwrap()
        ));
        // A dead writer holds no lock, so its leftover goes.
        assert_eq!(dir.names(), ["state.npz"], "{stage}");
    }
}

#[test]
fn a_kill_part_way_through_really_is_part_way_through() {
    let dir = Scratch::new();
    kill_writer_at(&dir.file(), "PartWritten");
    let names = dir.names();
    assert_eq!(names.len(), 1, "{names:?}");
    let partial = std::fs::metadata(dir.0.join(&names[0])).unwrap().len();
    let whole_path = dir.0.join("whole.npz");
    newer_ck().write(&whole_path).unwrap();
    let whole = std::fs::metadata(whole_path).unwrap().len();
    assert!(0 < partial && partial < whole, "{partial} of {whole}");
}

#[test]
fn a_kill_with_no_old_file_leaves_no_readable_file_at_the_path() {
    for stage in BEFORE_RENAME_STAGES {
        let dir = Scratch::new();
        kill_writer_at(&dir.file(), stage);
        let err = Checkpoint::read(&dir.file()).unwrap_err();
        assert!(
            matches!(err, CheckpointError::Missing { .. }),
            "{stage}: {err}"
        );
    }
}

#[test]
fn a_kill_after_the_rename_leaves_the_complete_new_file() {
    let dir = Scratch::new();
    final_ck(Spin::Unrestricted).write(&dir.file()).unwrap();
    kill_writer_at(&dir.file(), "Renamed");
    let read = Checkpoint::read(&dir.file()).unwrap();
    assert!(same_checkpoint(&newer_ck(), &read));
    assert_eq!(dir.names(), ["state.npz"]);
}

#[test]
fn a_successful_write_leaves_only_the_file_and_observes_the_order() {
    let dir = Scratch::new();
    let mut stages = Vec::new();
    format::write(&final_ck(Spin::Unrestricted), &dir.file(), &mut |s| {
        // The destination must not appear before the rename.
        assert_eq!(dir.file().exists(), s == WriteStage::Renamed, "{s:?}");
        stages.push(s);
    })
    .unwrap();
    assert_eq!(
        stages,
        [
            WriteStage::PartWritten,
            WriteStage::TempWritten,
            WriteStage::BeforeRename,
            WriteStage::Renamed
        ]
    );
    assert_eq!(dir.names(), ["state.npz"]);
}

#[test]
fn failed_writes_are_errors_and_clean_up() {
    let dir = Scratch::new();
    let ck = final_ck(Spin::Restricted);
    // The destination's directory does not exist.
    let err = ck
        .write(&dir.0.join("no-such-dir").join("x.npz"))
        .unwrap_err();
    assert!(matches!(err, CheckpointError::Io { .. }), "{err}");
    // The rename cannot replace a directory.
    let occupied = dir.0.join("occupied");
    std::fs::create_dir(&occupied).unwrap();
    let err = ck.write(&occupied).unwrap_err();
    assert!(matches!(err, CheckpointError::Io { .. }), "{err}");
    assert_eq!(dir.names(), ["occupied"]);
    // A path with no file name at all.
    let err = ck.write(Path::new("/")).unwrap_err();
    assert!(matches!(err, CheckpointError::Io { .. }), "{err}");
}

// -------------------------------------------------- the frozen file for numpy

fn golden_path() -> PathBuf {
    // At run time: a compile-time path is wrong for a test archive run elsewhere,
    // and cargo and nextest both set this for the process, remapped.
    Path::new(&std::env::var("CARGO_MANIFEST_DIR").expect("run this through cargo or nextest"))
        .join("../../testdata/checkpoint/synthetic_rohf_v1.npz")
}

fn golden_ck() -> Checkpoint {
    let mut ck = final_ck(Spin::RestrictedOpen);
    // The v1 file predates `one_step_energy_drop` and `non_aufbau_refusals`;
    // they must read back as None.
    // It also predates `density_max_conv`, and its gate was 10 × density_conv.
    if let Some(rep) = ck.final_state.as_mut().and_then(|f| f.convergence.as_mut()) {
        rep.one_step_energy_drop = None;
        rep.non_aufbau_refusals = None;
        rep.density_max_conv = Some(10.0 * rep.density_conv);
    }
    // ... and `precision_json`, which reads back as None (an f64 record
    // restores without it).
    if let Some(state) = ck.final_state.as_mut() {
        state.precision_json = None;
        state.eri_route = None;
        state.run_choices = Vec::new();
        state.writer_threads = None;
    }
    ck
}

/// A file a v1 reader must keep reading, and which
/// `crates/ferric-python/tests/test_scf_checkpoint_format.py` reads with numpy.
/// Regenerate only with a [`FORMAT_VERSION`] bump:
/// `FERRIC_REGEN_CKPT_GOLDEN=1 cargo test -p ferric-scf --lib checkpoint::tests::the_frozen`.
#[test]
fn the_frozen_v1_file_still_reads_to_the_same_state() {
    let path = golden_path();
    if std::env::var_os("FERRIC_REGEN_CKPT_GOLDEN").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        golden_ck().write(&path).unwrap();
    }
    let read = Checkpoint::read(&path).unwrap();
    let want = golden_ck();
    assert!(same_state(&want, &read));
    assert_eq!(read.build, want.build);
    // Only structure is frozen: a new RhfConfig field legitimately adds a row
    // that this file predates. A canonicalization change would show up here.
    let structure = |id: &ScfIdentity| -> Vec<IdentityField> {
        id.fields
            .iter()
            .filter(|f| f.class == FieldClass::Structure)
            .cloned()
            .collect()
    };
    assert_eq!(structure(&read.identity), structure(&want.identity));
}

/// The chain from a fresh file to numpy: the Python test reads the frozen one, and
/// this holds the current writer to that file's members, dtypes and layouts.
#[test]
fn a_fresh_file_has_the_frozen_files_member_structure() {
    let dir = Scratch::new();
    golden_ck().write(&dir.file()).unwrap();
    let members = |path: &Path| -> Vec<(String, Vec<usize>, bool)> {
        let bytes = std::fs::read(path).unwrap();
        let mut npz = ndarray_npy::NpzReader::new(std::io::Cursor::new(bytes)).unwrap();
        let mut out = Vec::new();
        for name in npz.names().unwrap() {
            if let Ok(a) = npz.by_name::<ndarray::OwnedRepr<f64>, ndarray::IxDyn>(&name) {
                out.push((name, a.shape().to_vec(), a.is_standard_layout()));
            } else {
                out.push((name, Vec::new(), true));
            }
        }
        out.sort();
        out
    };
    assert_eq!(members(&dir.file()), members(&golden_path()));
}

/// The RI-K storage precision survives a write and a read (the frozen v1 file
/// covers its absence, which reads as f64).
#[test]
fn an_f32_ri_k_route_round_trips() {
    let mut ck = final_ck(Spin::Restricted);
    let fin = ck.final_state.as_mut().unwrap();
    let mut r = route();
    r.ri_k_precision = crate::df_k::RiKPrecision::F32;
    fin.df_jk = Some(r.clone());
    assert_eq!(round_trip(&ck).final_state.unwrap().df_jk, Some(r));
}

/// A default-route file (fitted long-range band, no anchor) carries no
/// `rsh_lr` key, in its final state or its identity: it is the file a build
/// from before the long-range routes wrote, which refuses unknown keys and
/// reads an unknown identity field as a mismatch. A non-default route is
/// written in both places.
#[test]
fn a_default_route_file_carries_no_rsh_lr_key() {
    let mut ck = final_ck(Spin::Restricted);
    ck.final_state.as_mut().unwrap().rsh_lr = None;
    let meta = String::from_utf8(super::format::encode_meta(&ck).unwrap()).unwrap();
    assert!(!meta.contains("rsh_lr"), "{meta}");
    assert!(!meta.contains("rsh_sr_ace"), "{meta}");

    let mut ck = final_ck(Spin::Restricted);
    ck.identity = off_default_lr_route().identity();
    let meta = String::from_utf8(super::format::encode_meta(&ck).unwrap()).unwrap();
    for key in [
        "\"rsh_lr\"",
        "rsh_lr_exchange",
        "rsh_lr_anchor",
        "rsh_sr_ace",
    ] {
        assert!(meta.contains(key), "{key}: {meta}");
    }
}
