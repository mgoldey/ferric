//! The distributed closed-shell dRPA on water, on fake ranks (threads of this
//! process), against the serial routes. The same runs under `mpirun` are in
//! `mpi_rpa_freq_banding.rs`.
//!
//! `BAR` is the bar `mpi_rpa_freq_banding.rs` puts on serial against
//! distributed energies; ranks must agree with each other to the bit, since
//! every summand has one owner.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::rank_agree::inject_fault_for_test;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mo::intermediates::compute_rpa_intermediates;
use ferric_rpa::dist_rpa::{
    ring_drpa_energy, run_pdep_rpa_energy_mpi, DistRpaEnergy, RingRun, BUILD_VOTE, PLAN_VOTE,
};
use ferric_rpa::energy::{signed_drpa_energy, SignedChannel};
use ferric_rpa::ring_response::{LOG_DET_SUM, RING_VOTE};
use ferric_rpa::{exact_drpa_config, run_pdep_rpa_energy, PdepRpaConfig};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::ScfResult;
use ferric_tensors::dist::fake::run_ranks;
use ferric_tensors::store::Tier;

const RANKS: [usize; 4] = [1, 2, 3, 6];
const BAR: f64 = 1e-11;
const AMPLE: usize = 1 << 40;

struct Water {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    rhf: ScfResult,
}

impl Water {
    fn new() -> Self {
        let mol = Molecule::parse_xyz(
            "3\nH2O\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\n\
             H 0.000000 -0.755453 -0.471161\n",
            0,
            1,
        )
        .unwrap();
        let prepare = |name| PreparedBasis::new(&mol, &basis::bundled(name).unwrap()).unwrap();
        let (obs, dfbs) = (prepare("cc-pvdz"), prepare("cc-pvdz-ri"));
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let config = RhfConfig::default()
            .with_energy_conv(1e-10)
            .with_density_conv(1e-8);
        let rhf = solve_rhf(
            &ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &config,
        )
        .unwrap();
        assert!(rhf.converged);
        Self {
            mol,
            obs,
            dfbs,
            rhf,
        }
    }

    fn serial(&self, op: Operator, config: &PdepRpaConfig) -> f64 {
        run_pdep_rpa_energy(&self.mol, &self.obs, &self.dfbs, op, &self.rhf, config)
            .unwrap()
            .e_rpa
    }

    /// Every rank's result with `budget` bytes a rank; `fault` arms that site on
    /// the last rank.
    fn ranks(
        &self,
        size: usize,
        (op, config): (Operator, &PdepRpaConfig),
        budget: usize,
        fault: Option<&'static str>,
    ) -> Vec<Result<DistRpaEnergy, FerricError>> {
        run_ranks(size, |c| {
            use ferric_tensors::dist::Comm;
            let _armed = fault
                .filter(|_| c.rank() + 1 == size)
                .map(inject_fault_for_test);
            let sys = (&self.mol, &self.obs, &self.dfbs);
            ring_drpa_energy(c, sys, op, &self.rhf, config, budget)
        })
        .into_iter()
        .map(|r| r.0)
        .collect()
    }
}

/// Check every rank's energy against `want`; returns the ranks' records.
fn check(got: Vec<Result<DistRpaEnergy, FerricError>>, want: f64, what: &str) -> Vec<RingRun> {
    let got: Vec<_> = got.into_iter().map(Result::unwrap).collect();
    for r in &got {
        let e = r.result.e_rpa;
        assert!((e - want).abs() < BAR, "{what}: {e} against {want}");
        assert_eq!(e.to_bits(), got[0].result.e_rpa.to_bits(), "{what}");
    }
    got.iter().map(|r| r.ring.unwrap()).collect()
}

#[test]
fn every_number_of_ranks_gives_the_serial_energy() {
    let w = Water::new();
    let config = exact_drpa_config(1, None);
    for op in [Operator::coulomb(), Operator::erf(0.4)] {
        let want = w.serial(op, &config);
        assert!(want < -1e-4, "vacuous: {want}");
        for size in RANKS {
            let runs = check(
                w.ranks(size, (op, &config), AMPLE, None),
                want,
                &format!("{size} ranks"),
            );
            // The ranks' rows partition the auxiliary basis.
            assert_eq!(runs[0].aux_rows.0, 0);
            assert_eq!(runs[size - 1].aux_rows.1, w.dfbs.nbasis());
            assert!(runs.windows(2).all(|p| p[0].aux_rows.1 == p[1].aux_rows.0));
            assert!(runs.iter().all(|r| r.tier == Tier::Memory));
            assert_eq!(runs.iter().any(|r| r.bytes_sent > 0), size > 1);
        }
    }
}

/// terf, whose serial energy comes from the signed loop over two whole `B`s.
#[test]
fn a_signed_operator_gives_the_signed_energy() {
    ferric_testkit::paths::use_terf_tables();
    let w = Water::new();
    let config = exact_drpa_config(1, None);
    let (r0, omega) = (2.0, 0.35);
    let spaces = w.rhf.orbital_spaces(&w.mol, 1).unwrap();
    let build = |op| compute_rpa_intermediates(&w.obs, &w.dfbs, op, &w.rhf, &spaces, None).unwrap();
    let pos = build(Operator::coulomb());
    let neg = build(Operator::terfc_with_omega(r0, omega));
    let e = w.rhf.eps_r();
    let nocc_total = pos.nocc_total;
    let channel = SignedChannel {
        pos: &pos.b_ov,
        neg: &neg.b_ov,
        eps_occ: &e[1..nocc_total],
        eps_vir: &e[nocc_total..],
        prefactor: 4.0,
    };
    let want = signed_drpa_energy(&[channel], &config.quadrature, None).unwrap();
    assert!(want.abs() > 1e-6, "vacuous: {want}");
    let op = Operator::terf_with_omega(r0, omega);
    for size in [1, 3] {
        check(w.ranks(size, (op, &config), AMPLE, None), want, "terf");
    }
}

/// Near the smallest budget that runs, the rows leave memory and the energy
/// stays; below it every rank refuses. Found by bisection: a rank's rows take
/// 17 kB in memory, so budgets some 16 kB apart separate the two.
#[test]
fn a_tight_budget_changes_the_storage_not_the_energy() {
    let w = Water::new();
    // Few points: each frequency has its own ring at these budgets.
    let mut config = exact_drpa_config(1, None);
    config.quadrature.n_points = 6;
    let want = w.serial(Operator::coulomb(), &config);
    let run = |budget: usize| {
        let got = w.ranks(3, (Operator::coulomb(), &config), budget, None);
        if got.iter().all(Result::is_err) {
            return None;
        }
        let runs = check(got, want, &format!("{budget} bytes"));
        assert!(runs.iter().all(|r| r.planned_peak_bytes <= budget));
        Some(runs)
    };
    let (mut refused, mut enough) = (1 << 16, 3 << 20);
    assert!(run(refused).is_none());
    let ample = run(enough).unwrap();
    assert!(ample.iter().all(|r| r.tier == Tier::Memory));
    loop {
        assert!(enough - refused > 1024, "the rows never left memory");
        let budget = (enough + refused) / 2;
        match run(budget) {
            Some(runs) if runs.iter().all(|r| r.tier != Tier::Memory) => break,
            Some(_) => enough = budget,
            None => refused = budget,
        }
    }
}

/// A failure on one rank at any step is an error on every rank, never a rank
/// left waiting (the fake reports that as "has left").
#[test]
fn a_failure_on_one_rank_ends_every_rank() {
    let w = Water::new();
    let config = exact_drpa_config(1, None);
    for size in [2, 3] {
        for site in [PLAN_VOTE, BUILD_VOTE, RING_VOTE, LOG_DET_SUM] {
            for r in w.ranks(size, (Operator::coulomb(), &config), AMPLE, Some(site)) {
                let e = r.expect_err(site).to_string();
                assert!(!e.contains("has left"), "{site}: {e}");
            }
        }
    }
}

/// Without a multi-rank world the entry point is the serial energy, bit for
/// bit.
#[test]
fn one_rank_is_the_serial_route() {
    let ctx = ParallelContext::for_rank(0, 1);
    let w = Water::new();
    let config = exact_drpa_config(1, None);
    let op = Operator::coulomb();
    let sys = (&w.mol, &w.obs, &w.dfbs);
    let got = run_pdep_rpa_energy_mpi(&ctx, sys, op, &w.rhf, &config).unwrap();
    assert!(got.ring.is_none());
    assert_eq!(got.result.e_rpa.to_bits(), w.serial(op, &config).to_bits());
}
