//! The hard virtuals follow the atoms: [`HardSet::AtomComplement`] against the
//! pivoted choice of AOs, along bond stretches and under rotations. Test-only.

use crate::cutoff::SWITCH_RATIO_DEFAULT;
use crate::lmp2_amplitude::*;
use crate::lmp2_direct::{amplitude_lmp2_direct_with_virtuals, DirectConfig};
use ferric_core::basis::BasisSet;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::oneelectron::{dipole, r2_moment};
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::ScfResult;
use ndarray::s;

struct Run {
    mol: Molecule,
    obs: PreparedBasis,
    obs_bs: BasisSet,
    aux: PreparedBasis,
    rhf: ScfResult,
}

impl Run {
    fn new(mol: Molecule, basis: &str, auxbasis: &str) -> Self {
        let obs_bs = ferric_core::basis::bundled(basis).unwrap();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let aux_bs = ferric_core::basis::bundled(auxbasis).unwrap();
        let aux = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
        let cfg = RhfConfig::default()
            .with_max_iter(200)
            .with_energy_conv(1e-12)
            .with_density_conv(1e-10);
        let ctx = ParallelContext::default();
        let rhf = solve_rhf(&ctx, &mol, &obs, Operator::coulomb(), &bounds, &cfg).unwrap();
        assert!(rhf.converged);
        Self {
            mol,
            obs,
            obs_bs,
            aux,
            rhf,
        }
    }

    fn virtuals(&self, hard: HardSet) -> (VvHv, Vec<usize>) {
        let f = self.rhf.fock_r();
        build_vvhv_traced_dense(&self.mol, &self.obs, &self.obs_bs, &self.rhf, f, hard).unwrap()
    }

    /// Spreads ⟨r²⟩ − |⟨r⟩|² of the hard virtuals, Bohr².
    fn hard_spreads(&self, v: &VvHv) -> Vec<f64> {
        let c = v.c_vloc.slice(s![.., v.n_valence..]).to_owned();
        let r2 = column_expectations(&r2_moment(&self.obs, [0.0; 3]).unwrap(), &c);
        let r = dipole(&self.obs, [0.0; 3]).unwrap();
        let r = r.map(|m| column_expectations(&m, &c));
        let centre = |k: usize| r.iter().map(|x| x[k] * x[k]).sum::<f64>();
        r2.iter().enumerate().map(|(k, x)| x - centre(k)).collect()
    }

    /// Local MP2 with maps that drop nothing: (energy, kept fraction).
    fn energy(&self, v: &VvHv, eps: f64) -> (f64, f64) {
        self.energy_at(v, eps, SWITCH_RATIO_DEFAULT)
    }

    fn energy_at(&self, v: &VvHv, eps: f64, switch_ratio: f64) -> (f64, f64) {
        let cfg = AmplitudeLmp2Config {
            switch_ratio,
            cg_energy_target: CgEnergyTarget::Ha(1e-11),
            ..AmplitudeLmp2Config::production(eps, 0, None)
        };
        let maps = DirectConfig {
            aux_radius_bohr: 1e3,
            virt_radius_bohr: None,
            ao_tail: 1e-14,
            schwarz_skip: 0.0,
            ..DirectConfig::production()
        };
        let op = Operator::coulomb();
        let run = amplitude_lmp2_direct_with_virtuals(
            &self.mol, &self.obs, &self.aux, op, &self.rhf, &cfg, &maps, v,
        );
        let r = run.unwrap().0;
        (r.e_corr, r.keep_fraction)
    }
}

/// Water with one O-H bond of length `r` (Angstrom).
fn water(r: f64) -> Molecule {
    let xyz =
        format!("3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.0 {r:.12}\nH 0.0 0.926627213 -0.239987296\n");
    Molecule::parse_xyz(&xyz, 0, 1).unwrap()
}

/// `mol` in another frame: a rotation about (1, 2, 3) by `angle`.
fn turned(mol: &Molecule, angle: f64) -> Molecule {
    let n = [1.0, 2.0, 3.0].map(|x: f64| x / 14.0_f64.sqrt());
    let (sin, cos) = angle.sin_cos();
    let mut out = mol.clone();
    for a in &mut out.atoms {
        let r = [a.x, a.y, a.zpos];
        let along: f64 = (0..3).map(|k| n[k] * r[k]).sum();
        let across = |k: usize| {
            let (i, j) = ((k + 1) % 3, (k + 2) % 3);
            n[i] * r[j] - n[j] * r[i]
        };
        let at = [0, 1, 2].map(|k| cos * r[k] + sin * across(k) + (1.0 - cos) * along * n[k]);
        [a.x, a.y, a.zpos] = at;
    }
    out
}

/// One O-H bond of water stretched from 0.94 to 0.98 Angstrom, cc-pVDZ. Two
/// AOs change rank near 0.96 and again near 0.97, and the summed spread of the
/// pivoted hard virtuals jumps there. The atoms' own complement does not.
#[test]
fn hard_virtuals_do_not_jump_as_a_bond_stretches() {
    let runs: Vec<Run> = (0..21)
        .map(|k| Run::new(water(0.94 + 0.002 * f64::from(k)), "cc-pvdz", "cc-pvdz-ri"))
        .collect();
    let along = |hard: HardSet| -> Vec<f64> {
        let total = |r: &Run| r.hard_spreads(&r.virtuals(hard).0).iter().sum();
        runs.iter().map(total).collect()
    };
    let picks = |k: usize| {
        let mut aos = runs[k].virtuals(HardSet::PivotedAos).1;
        aos.sort_unstable();
        aos
    };
    assert_ne!(picks(0), picks(20), "the scan crosses no swap");
    let [fixed, picked] = [HardSet::AtomComplement, HardSet::PivotedAos].map(along);
    let [f, p] = [&fixed, &picked].map(|y| ferric_testkit::scan::polynomial_residual(y, 4));
    println!("hard spreads: residual from a quartic {f:.2e} against {p:.2e} Bohr^2");
    assert!(p > 1e-2 && 1000.0 * f < p, "{f:.2e} against {p:.2e}");
}

/// The space of the atoms' own complement does not see the axes, so neither
/// does a truncated energy. The pivoted choice is one of AOs along the axes.
#[test]
fn a_truncated_energy_does_not_depend_on_the_axes() {
    let energy = |hard: HardSet| {
        [0.0, 0.7].map(|angle| {
            let run = Run::new(turned(&water(0.97), angle), "cc-pvdz", "cc-pvdz-ri");
            run.energy(&run.virtuals(hard).0, 1e-3).0
        })
    };
    let [a, b] = energy(HardSet::AtomComplement);
    let [c, d] = energy(HardSet::PivotedAos);
    println!("turned: {:.1e} against {:.1e} Ha", a - b, c - d);
    assert!((a - b).abs() < 1e-8, "{:e}", a - b);
    assert!((c - d).abs() > 1e-6, "the control does not see the axes");
}

/// The complement spans the same virtual space (same energy at eps = 0), holds
/// one vector per hard virtual, and does not exist for an atom whose basis
/// lacks its minimal functions.
#[test]
fn the_atom_complement_is_exact_and_says_when_it_does_not_exist() {
    let run = Run::new(water(0.97), "aug-cc-pvdz", "aug-cc-pvdz-ri");
    let (fixed, atoms) = run.virtuals(HardSet::AtomComplement);
    let (picked, _) = run.virtuals(HardSet::PivotedAos);
    assert_eq!(atoms.len(), fixed.n_hard);
    assert_eq!(
        [0, 1, 2].map(|a| atoms.iter().filter(|x| **x == a).count()),
        [18, 8, 8]
    );
    let (orth, span) = check_vvhv(&run.obs, &run.rhf, 5, &fixed.c_vloc);
    assert!(orth < 1e-10 && span < 1e-10, "{orth:e} {span:e}");
    let de = run.energy(&fixed, 0.0).0 - run.energy(&picked, 0.0).0;
    assert!(de.abs() < 1e-9, "{de:e}");

    let one = ndarray::Array2::<f64>::eye(3);
    let atoms = [0, 0, 1];
    // atom 1 has one function, orthogonal to its minimal one
    let blind = ndarray::array![[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]];
    assert!(atom_complement(&atoms, &one, &blind, &[0, 1])
        .unwrap()
        .is_none());
    let seen = ndarray::array![[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]];
    let (z, parents) = atom_complement(&atoms, &one, &seen, &[0, 1])
        .unwrap()
        .unwrap();
    assert_eq!((parents, z[(1, 0)].abs()), (vec![0], 1.0));
}

/// Locality of the two hard sets, measured (`--ignored --nocapture`).
/// `FERRIC_HARD_CASES` lists `molecule:basis`.
#[test]
#[ignore = "measurement: locality of the hard virtual sets, of the cases in FERRIC_HARD_CASES; checks nothing"]
fn locality_of_the_hard_sets() {
    let set = std::env::var("FERRIC_HARD_CASES").unwrap_or("alkane_4:cc-pvdz".into());
    for case in set.split(',') {
        let (n, basis) = case.split_once(':').unwrap();
        let path = ferric_testkit::paths::testdata(&format!("molecules/{n}.xyz"));
        let mol = Molecule::load_xyz(path.to_str().unwrap()).unwrap();
        let aux = if basis.starts_with("aug") {
            "aug-cc-pvdz-ri"
        } else {
            "cc-pvdz-ri"
        };
        let run = Run::new(mol, basis, aux);
        for hard in [HardSet::PivotedAos, HardSet::AtomComplement] {
            let (v, _) = run.virtuals(hard);
            let sp = run.hard_spreads(&v);
            let mean = sp.iter().sum::<f64>() / sp.len() as f64;
            let max = sp.iter().fold(0.0, |m, x| f64::max(m, *x));
            let e0 = run.energy(&v, 0.0).0;
            print!("{case} {hard:?}: spread mean {mean:.2} max {max:.1} Bohr^2, E {e0:.10}");
            for eps in [1e-3, 1e-4, 1e-5] {
                let (e, k) = run.energy(&v, eps);
                print!(
                    "; eps {eps:.0e} error {:.3e} kept {:.2}%",
                    e - e0,
                    100.0 * k
                );
            }
            println!();
        }
    }
}

/// Ammonia with the given N-H bonds (Angstrom), threefold when they are equal.
fn ammonia(bonds: [f64; 3]) -> Molecule {
    let y = 0.465 * 3.0_f64.sqrt();
    let at = [[0.93, 0.0], [-0.465, y], [-0.465, -y]];
    let mut xyz = String::from("4\nNH3\nN 0 0 0\n");
    for ([x, y], r) in at.into_iter().zip(bonds) {
        let k = r / (x * x + y * y + 0.38 * 0.38).sqrt();
        xyz += &format!("H {:.12} {:.12} {:.12}\n", k * x, k * y, k * 0.38);
    }
    Molecule::parse_xyz(&xyz, 0, 1).unwrap()
}

/// The hard virtuals of `run`, and the same without their atoms: each then has
/// a cutoff of its own ([`crate::near_levels`]).
fn shared_and_alone(run: &Run) -> [VvHv; 2] {
    let (shared, _) = run.virtuals(HardSet::AtomComplement);
    let mut alone = run.virtuals(HardSet::AtomComplement).0;
    alone.hard_atom.clear();
    [shared, alone]
}

/// The width of the window of the two tests below, from `x` to `WIDE · x`. It holds
/// elements of the degenerate pairs at both `x`; the default width does not at
/// `x` = 1e-4, and the control would show nothing.
const WIDE: f64 = 3.0;

/// With the threefold axis the Fock block of nitrogen has degenerate pairs, and
/// nothing fixes their rotation: turning the molecule picks another one. The
/// truncated energy must not see it.
#[test]
fn a_degenerate_pair_does_not_open_the_truncated_energy() {
    let mol = ammonia([1.0; 3]);
    let runs = [0.0, 0.31, 0.93, 1.55].map(|x| Run::new(turned(&mol, x), "cc-pvdz", "cc-pvdz-ri"));
    for eps in [WIDE * 1e-3, WIDE * 1e-4] {
        // What the control must show scales as eps^2. How far it shows depends
        // on the orientation of the pair each solver returns: 2.0e-5 Ha at
        // eps 3e-3 here (OpenBLAS 0.3.26), 6.4e-6 Ha on a CI runner (0.71
        // eps^2, the least seen); the bar is a tenth of that.
        let open = 0.1 * eps * eps;
        let e = runs
            .each_ref()
            .map(|r| shared_and_alone(r).map(|v| r.energy_at(&v, eps, WIDE).0));
        let [shared, alone] = [0, 1].map(|k| {
            let of = |f: fn(f64, f64) -> f64| e.iter().map(|x| x[k]).reduce(f).unwrap();
            of(f64::max) - of(f64::min)
        });
        println!("eps {eps:.0e}: range {shared:.1e} Ha, each on its own {alone:.1e} Ha");
        assert!(alone > open, "the control does not see the rotation");
        assert!(shared < 1e-9, "{shared:.1e}");
    }
}

/// One N-H bond goes from 0.98 to 1.02 Angstrom, another stays at 1.0005: the
/// path passes the threefold geometry at a small distance, and there the
/// orbitals of each nearly degenerate pair turn within a few steps.
#[test]
fn the_truncated_energy_does_not_step_where_a_degeneracy_is_lifted() {
    let (mut shared, mut alone) = (Vec::new(), Vec::new());
    for k in 0..21 {
        let r = 0.98 + 0.002 * f64::from(k);
        let run = Run::new(ammonia([r, 1.0005, 1.0]), "cc-pvdz", "cc-pvdz-ri");
        let [s, a] = shared_and_alone(&run).map(|v| run.energy_at(&v, WIDE * 1e-3, WIDE).0);
        shared.push(s);
        alone.push(a);
    }
    ferric_testkit::scan::assert_smooth("NH3 past C3v", &shared, &alone, 1e-9);
}

/// What is left on that path is a curve and no step: the largest fourth
/// difference falls with the fourth power of the spacing. A step gives a factor
/// near 1 for half the spacing, a jump in the third derivative 8, a curve 16. The
/// amplitudes that fade on this path do so within a few thousandths of an
/// Angstrom, so 2 mÅ is too coarse to tell (8.3 down to 1 mÅ, then 14.6 and
/// 15.9; 2026-12-26). The rounding noise is 8e-13 Ha, below the last difference.
#[test]
fn the_rest_on_that_path_is_curvature() {
    let e: Vec<f64> = (0..=120)
        .map(|k| {
            let r = 0.985 + 2.5e-4 * f64::from(k);
            let run = Run::new(ammonia([r, 1.0005, 1.0]), "cc-pvdz", "cc-pvdz-ri");
            run.energy(&run.virtuals(HardSet::AtomComplement).0, 1e-3).0
        })
        .collect();
    let [a, b, c] = [4, 2, 1].map(|s| {
        let coarse: Vec<f64> = e.iter().copied().step_by(s).collect();
        ferric_testkit::scan::fourth_difference(&coarse)
    });
    println!(
        "NH3 past C3v, largest fourth difference at 1, 0.5, 0.25 mA: {a:.2e} {b:.2e} {c:.2e} Ha"
    );
    assert!(a > 10.0 * b && b > 10.0 * c, "{a:e} {b:e} {c:e}");
}

/// Hard functions of the atoms that are linearly dependent in the molecule do
/// not stop a run: both builds take the ranked AOs instead, bit for bit those
/// of the ranked build, and the results and the certificate carry a warning.
#[test]
fn a_dependent_complement_falls_back_to_the_ranked_set_with_a_warning() {
    use crate::vvhv_local::{build_vvhv_local_with, Knobs, LocalVvhvConfig};
    let run = Run::new(water(0.96), "6-31g", "cc-pvdz-ri");
    let forced = run.virtuals(HardSet::DependentComplement).0;
    let ranked = run.virtuals(HardSet::PivotedAos).0;
    assert_eq!(forced.c_vloc, ranked.c_vloc);
    assert_eq!(forced.ranked_hard, Some(RANKED_DEPENDENT));
    // asked for: nothing to warn about
    assert_eq!(ranked.ranked_hard, None);
    assert_eq!(run.virtuals(HardSet::AtomComplement).0.ranked_hard, None);

    let local = |hard: HardSet| {
        let knobs = Knobs {
            hard,
            ..Knobs::default()
        };
        let (f, cfg) = (run.rhf.fock_r(), LocalVvhvConfig::trivial());
        build_vvhv_local_with(&run.mol, &run.obs, &run.obs_bs, &run.rhf, f, &cfg, knobs)
            .unwrap()
            .vv
    };
    let forced_local = local(HardSet::DependentComplement);
    assert_eq!(forced_local.c_vloc, local(HardSet::PivotedAos).c_vloc);
    assert_eq!(forced_local.ranked_hard, Some(RANKED_DEPENDENT));

    let cfg = AmplitudeLmp2Config::production(1e-3, 0, None);
    let sorted = forced.sorted(&run.mol, &run.obs).unwrap();
    let (r, _) = amplitude_lmp2_direct_with_virtuals(
        &run.mol,
        &run.obs,
        &run.aux,
        Operator::coulomb(),
        &run.rhf,
        &cfg,
        &DirectConfig::production(),
        &sorted,
    )
    .unwrap();
    assert!(r.e_corr.is_finite() && r.e_corr < 0.0);
    let cert = crate::lmp2_certificate::Lmp2Certificate::new(
        &cfg,
        None,
        &r,
        &crate::lmp2_certificate::SystemShape::new(&run.mol, &run.obs_bs),
        &Operator::coulomb(),
    );
    let said = |w: &String| w.contains("picked by rank") && w.contains("eps > 0 can step");
    assert!(cert.warnings.iter().any(said), "{:?}", cert.warnings);
}
