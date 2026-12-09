//! Compare the RPA exchange variants with ferric's existing dRPA route on
//! atoms, their cations and the H2 dissociation curve.
//!
//! ```text
//! cargo run --release -p ferric-rpa --example rpa_variants_compare -- out.json
//! ```
//!
//! Per system: the SCF energy, ferric's existing exact dRPA
//! (`run_pdep_rpa_energy` with `exact_drpa_config`, or `run_u_pdep_rpa` with
//! no truncation on a UHF), every variant of `run_rpa_variants`, MP2, the
//! channel stability, and RPAx-I at 8 and 24 coupling points. Reference
//! CCSD(T)/FCI numbers come from the ferric CLI on the same basis; the
//! comparison write-up cites the literature values.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::{
    exact_drpa_config, run_pdep_rpa_energy, run_rpa_variants, run_u_pdep_rpa, RpaVariant,
    RpaVariantsConfig,
};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::{solve_uhf, UhfConfig};
use serde_json::json;

fn run(name: &str, xyz: &str, charge: i32, mult: usize, obs: &str, aux: &str) -> serde_json::Value {
    let mol = Molecule::parse_xyz(xyz, charge, mult).unwrap();
    let o = PreparedBasis::new(&mol, &basis::bundled(obs).unwrap()).unwrap();
    let d = PreparedBasis::new(&mol, &basis::bundled(aux).unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &o).unwrap();
    let ctx = ParallelContext::default();
    let scf = if mult == 1 {
        let cfg = RhfConfig::default()
            .with_energy_conv(1e-11)
            .with_density_conv(1e-9)
            .with_max_iter(300);
        solve_rhf(&ctx, &mol, &o, op, &bounds, &cfg).unwrap()
    } else {
        let cfg = UhfConfig::default()
            .with_energy_conv(1e-11)
            .with_density_conv(1e-9)
            .with_max_iter(300);
        solve_uhf(&ctx, &mol, &o, &bounds, &cfg).unwrap()
    };
    assert!(scf.converged, "{name}: SCF not converged");
    let mut pcfg = exact_drpa_config(0, None);
    pcfg.eigensolver_conv_thresh = 1e-9;
    let existing = if mult == 1 {
        run_pdep_rpa_energy(&mol, &o, &d, op, &scf, &pcfg).map(|r| r.e_rpa)
    } else {
        run_u_pdep_rpa(&mol, &o, &d, op, &scf, &pcfg).map(|r| r.e_rpa)
    };
    let existing = match existing {
        Ok(e) => json!(e),
        Err(e) => json!(format!("error: {e}")),
    };
    let r = run_rpa_variants(&mol, &o, &d, op, &scf, &RpaVariantsConfig::default()).unwrap();
    let r24 = run_rpa_variants(
        &mol,
        &o,
        &d,
        op,
        &scf,
        &RpaVariantsConfig {
            variants: vec![RpaVariant::RpaxI],
            coupling_points: 24,
            ..Default::default()
        },
    )
    .unwrap();
    let variants: serde_json::Map<String, serde_json::Value> = r
        .variants
        .iter()
        .map(|(v, o)| {
            (
                v.as_str().to_string(),
                match o.energy() {
                    Some(e) => json!(e),
                    None => json!(format!("{o:?}")),
                },
            )
        })
        .collect();
    let stability: Vec<_> = r
        .stability
        .iter()
        .map(|c| {
            json!({"channel": c.channel, "dim": c.dim, "min_eig_a_minus_b": c.min_eig_a_minus_b,
                   "min_eig_a_plus_b": c.min_eig_a_plus_b, "zero_modes": c.zero_modes, "stable": c.stable})
        })
        .collect();
    let out = json!({
        "system": name, "basis": obs, "aux": aux, "charge": charge, "multiplicity": mult,
        "e_scf": scf.energy, "drpa_existing_route": existing, "variants": variants,
        "rpax_i_24pt": r24.energy(RpaVariant::RpaxI), "mp2": r.mp2, "direct_mp2": r.direct_mp2,
        "max_riccati_residual": r.max_riccati_residual, "stability": stability, "notes": r.notes,
    });
    eprintln!(
        "{name}: {}",
        serde_json::to_string(&out["variants"]).unwrap()
    );
    out
}

fn atom(sym: &str) -> String {
    format!("1\n{sym}\n{sym} 0 0 0\n")
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "rpa_variants_compare.json".into());
    let mut rows = Vec::new();
    for (sym, q, m) in [
        ("He", 0, 1),
        ("He", 1, 2),
        ("Be", 0, 1),
        ("Be", 1, 2),
        ("Ne", 0, 1),
        ("Ne", 1, 2),
    ] {
        let name = if q == 0 {
            sym.to_string()
        } else {
            format!("{sym}+")
        };
        rows.push(run(&name, &atom(sym), q, m, "cc-pvqz", "cc-pvqz-ri"));
    }
    for r in [0.74, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0] {
        rows.push(run(
            &format!("H2 R={r}"),
            &format!("2\nh2\nH 0 0 0\nH 0 0 {r}\n"),
            0,
            1,
            "cc-pvtz",
            "cc-pvtz-ri",
        ));
    }
    std::fs::write(&path, serde_json::to_string_pretty(&rows).unwrap()).unwrap();
    eprintln!("wrote {path}");
}
