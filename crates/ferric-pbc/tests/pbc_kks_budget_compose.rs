//! The k-point KS drivers' memory gates compose: the RS-GDF fit's ledger is
//! opened on the budget NETTED of the Bloch AO cache of the XC and the k
//! hcore, both resident for the whole SCF. Before, each object tested the
//! WHOLE budget on its own ledger, so a budget that held either one but not
//! both passed every gate.
//!
//! `fit_and_xc_cache_that_fit_only_alone_are_refused`: `x` = the smallest
//! budget the XC cache alone accepts, `g` = the smallest the fit alone
//! accepts (both found by bisection on the real constructors). At
//! `max(x, g)` each fits alone; the KS driver must REFUSE (the fit sees
//! `max(x, g) − cache − hcore < g`). At `x + g` (plus the hcore) it runs.
//! Mutation (2026-12-05): `netted_fit_config` returning the config
//! unchanged makes the refusal case pass the gates (test FAILS).

mod common;

use common::*;
use ferric_core::basis;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_pbc::dense_aft::ExxDiv;
use ferric_pbc::dft::{PeriodicGrid, PeriodicXcConfig};
use ferric_pbc::hcore::kpoint::periodic_hcore_kpts;
use ferric_pbc::hcore::PeriodicHcoreConfig;
use ferric_pbc::kdft::{solve_krks_on_grid, KPeriodicXc, KRksConfig};
use ferric_pbc::kpts::KPointMesh;
use ferric_pbc::kscf::KJkKind;
use ferric_pbc::rsgdf::kpoint::{KRsGdf, KRsGdfConfig};
use ferric_pbc::rsgdf::RsGdfConfig;

/// Smallest `b` in `[1, hi]` with `ok(b)` (monotone; `ok(hi)` must hold).
fn smallest_ok(hi: usize, ok: impl Fn(usize) -> bool) -> usize {
    assert!(ok(hi));
    let (mut lo, mut hi) = (1usize, hi);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if ok(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

fn fit_cfg(budget: usize) -> KRsGdfConfig {
    KRsGdfConfig {
        gdf: RsGdfConfig {
            omega: 0.8,
            exxdiv: ExxDiv::Ewald,
            budget_bytes: Some(budget),
            ..Default::default()
        },
        mutation: None,
    }
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn fit_and_xc_cache_that_fit_only_alone_are_refused() {
    const HI: usize = 1 << 31;
    let cell = h2_cell(4.0);
    let bs = pyscf_sto3g_h();
    let prep = prep_for(&cell, &bs);
    let aux = PreparedBasis::new(cell.mol(), &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let mesh = KPointMesh::gamma_centred(&cell, [1, 1, 2]).unwrap();
    // A fine grid: the AO cache is the larger object.
    let grid = PeriodicGrid::uniform(&cell, [40; 3]).unwrap();
    let hcfg = PeriodicHcoreConfig::with_omega(0.8);
    let hk = periodic_hcore_kpts(&cell, &prep, &mesh, &hcfg).unwrap();
    let xcfg = |b: usize| PeriodicXcConfig {
        budget_bytes: Some(b),
        ..Default::default()
    };
    let x = smallest_ok(HI, |b| {
        KPeriodicXc::new(&cell, &bs, "PBE", &grid, &mesh, &xcfg(b)).is_ok()
    });
    let g = smallest_ok(HI, |b| {
        KRsGdf::build_coulomb_only(&cell, &prep, &aux, &mesh, &hk.s, &fit_cfg(b)).is_ok()
    });
    let cache = KPeriodicXc::new(&cell, &bs, "PBE", &grid, &mesh, &xcfg(HI))
        .unwrap()
        .resident_bytes();
    eprintln!(
        "XC alone {x} B (cache {cache} B), fit alone {g} B, hcore {} B",
        hk.resident_bytes()
    );
    let run = |b: usize| {
        let mut c = KRksConfig::new(&cell, ExxDiv::Ewald, "PBE");
        c.krhf.hcore = hcfg;
        c.krhf.jk = KJkKind::RsGdf;
        c.krhf.rsgdf = fit_cfg(b);
        c.xc = xcfg(b);
        solve_krks_on_grid(&cell, &prep, Some(&aux), &mesh, &grid, &c)
    };
    let both_alone = x.max(g);
    match run(both_alone) {
        Ok(r) => panic!(
            "budget {both_alone} B holds the cache or the fit alone but not both, yet the KS run \
             passed (E {})",
            r.scf.energy
        ),
        Err(e) => eprintln!("refused at {both_alone} B: {e}"),
    }
    let sum = x + g + hk.resident_bytes();
    let r = run(sum).unwrap_or_else(|e| panic!("budget {sum} B (x + g + hcore) refused: {e}"));
    assert!(r.scf.converged);
}
