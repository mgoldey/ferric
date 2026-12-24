//! `ferric_export::pdep_bundle::write_pdep_npz`: the NPZ written from a
//! `ferric_rpa` property bundle has the keys (in order), shapes and dtypes the
//! bundle layout promises, and the values of the bundle.
//!
//! The writer used to live in `ferric-rpa` (`property_bundle.rs`) and moved
//! here with its body unchanged. The expectations below are written from the
//! layout of `ml::write_npz` and the dimensions of the inputs (basis size,
//! number of atoms, number of kept eigenpotentials, number of quadrature
//! nodes), not from the writer's output, so a dropped, renamed, reordered or
//! re-typed key fails. Reading each array back as its expected element type
//! (`f64`, `i64` for `atomic_numbers`, `u8` for the strings and the
//! certificate) is the dtype check: `ndarray-npy` refuses a dtype mismatch.
//!
//! Not vacuous: the bundle is water / STO-3G with every default property
//! computed, so about forty keys are checked, and `props.gaps` must be empty
//! so that none of them is absent for a benign reason.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_export::pdep_bundle::{write_pdep_npz, Eigenpotentials, NpzWrite};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::property_bundle::{
    compute_pdep_properties, PdepPropertyRequest, PropertyInputs, StdReporter,
};
use ferric_rpa::{run_pdep_rpa, PdepRpaConfig};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::PreparedSystem;
use ndarray::ArrayD;
use ndarray_npy::NpzReader;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    F64,
    I64,
    U8,
}

#[test]
fn npz_from_a_property_bundle_has_the_documented_keys_shapes_and_dtypes() {
    let mol = Molecule::parse_xyz(
        "3\nh2o\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n",
        0,
        1,
    )
    .unwrap();
    let obs_bs = basis::bundled("sto-3g").unwrap();
    let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
    let op = Operator::coulomb();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
    let ctx = ParallelContext::default();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf_cfg = RhfConfig::default();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &rhf_cfg).unwrap();
    let cfg = PdepRpaConfig::default();
    let rpa = run_pdep_rpa(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();

    let sys = PreparedSystem::new(mol.clone(), &obs_bs).unwrap();
    let aux = sys.prepare_aux(&aux_bs).unwrap();
    let proatom = ferric_scf::properties::scf_proatom_provider(&ctx, &obs_bs, op, &rhf_cfg);
    let inputs = PropertyInputs {
        aux: &aux,
        result: &rhf,
        rpa_cfg: &cfg,
        rhf_config: &rhf_cfg,
        proatom: &proatom,
    };
    let props = compute_pdep_properties(&inputs, &PdepPropertyRequest::default(), &mut StdReporter)
        .unwrap();
    assert!(props.gaps.is_empty(), "{:?}", props.gaps);

    let dir =
        std::env::temp_dir().join(format!("ferric-export-pdep-bundle-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("bundle.npz");
    let path_str = path.to_str().unwrap();
    let cert = "{\"anchor\":\"pdep_bundle\"}";
    let modes = Eigenpotentials {
        coefficients: &rpa.eigenpotentials,
        eigenvalues: &rpa.eigenvalues_static,
    };
    let wrote = write_pdep_npz(path_str, &rhf, &props, modes, cert).unwrap();
    assert_eq!(wrote, NpzWrite::Written);

    // Dimensions from the inputs, not from the file.
    let nbf = obs.nbasis();
    let nmo = rhf.mos_r().ncols();
    let (naux_modes, m) = rpa.eigenpotentials.dim();
    let nat = mol.atoms.len();
    assert_eq!((nat, nbf, nmo), (3, 7, 7), "water / STO-3G");
    let c6 = props.c6.as_ref().expect("default request computes C6");
    let nfreq = c6.freqs.len();
    assert!(nfreq > 1 && m > 0 && naux_modes > 0);

    // (key, shape, dtype) in the order `ml::write_npz` emits them.
    let mut want: Vec<(&str, Vec<usize>, Kind)> = vec![
        ("mo_coeffs", vec![nbf, nmo], Kind::F64),
        ("orbital_energies", vec![nmo], Kind::F64),
        ("pdep_eigenvectors", vec![naux_modes, m], Kind::F64),
    ];
    let push = |want: &mut Vec<(&'static str, Vec<usize>, Kind)>,
                cond: bool,
                key: &'static str,
                shape: Vec<usize>,
                kind: Kind| {
        assert!(cond, "the default request must produce {key}");
        want.push((key, shape, kind));
    };
    push(
        &mut want,
        props.orbital_centers.is_some(),
        "orbital_centers",
        vec![nmo, 3],
        Kind::F64,
    );
    push(
        &mut want,
        props.orbital_spreads.is_some(),
        "orbital_spreads",
        vec![nmo],
        Kind::F64,
    );
    push(
        &mut want,
        props.density_second_moment.is_some(),
        "density_second_moment",
        vec![3, 3],
        Kind::F64,
    );
    push(&mut want, true, "coords", vec![nat, 3], Kind::F64);
    push(&mut want, true, "atomic_numbers", vec![nat], Kind::I64);
    push(
        &mut want,
        props.esp_atoms.is_some(),
        "esp_atoms",
        vec![nat],
        Kind::F64,
    );
    push(
        &mut want,
        props.alpha_tensor.is_some(),
        "alpha_tensor",
        vec![3, 3],
        Kind::F64,
    );
    push(
        &mut want,
        props.electric_field.is_some(),
        "electric_field",
        vec![nat, 3],
        Kind::F64,
    );
    push(
        &mut want,
        props.density_matrix,
        "density_matrix",
        vec![nbf, nbf],
        Kind::F64,
    );
    push(
        &mut want,
        props.alpha_ct.is_some(),
        "alpha_ct",
        vec![3, 3],
        Kind::F64,
    );
    push(
        &mut want,
        props.alpha_atomic.is_some(),
        "alpha_atomic",
        vec![nat, 3, 3],
        Kind::F64,
    );
    for (key, present) in [
        ("hirshfeld_charges", props.hirshfeld.is_some()),
        ("lowdin_charges", props.lowdin.is_some()),
        ("mulliken_charges", props.mulliken.is_some()),
        ("chelpg_charges", props.chelpg.is_some()),
        ("resp_charges", props.resp.is_some()),
    ] {
        push(&mut want, present, key, vec![nat], Kind::F64);
    }
    push(
        &mut want,
        true,
        "c6_partition",
        vec![c6.partition.len()],
        Kind::U8,
    );
    push(
        &mut want,
        true,
        "c6_source",
        vec![c6.source.len()],
        Kind::U8,
    );
    push(&mut want, true, "c6_freqs", vec![nfreq], Kind::F64);
    push(&mut want, true, "c6_weights", vec![nfreq], Kind::F64);
    push(
        &mut want,
        true,
        "alpha_atomic_dynamic",
        vec![nat, nfreq, 3, 3],
        Kind::F64,
    );
    if c6.alpha_ct_dynamic.is_some() {
        want.push(("alpha_ct_dynamic", vec![nfreq, 3, 3], Kind::F64));
    }
    want.push(("c6_iso", vec![nat, nat], Kind::F64));
    want.push(("c6_aniso", vec![nat, nat, 3, 3], Kind::F64));
    want.push(("c6_molecular_iso", vec![1], Kind::F64));
    want.push(("certificate", vec![cert.len()], Kind::U8));
    push(
        &mut want,
        props.dipole.is_some(),
        "dipole",
        vec![3],
        Kind::F64,
    );

    let mut npz = NpzReader::new(std::fs::File::open(&path).unwrap()).unwrap();
    let names = npz.names().unwrap();
    // `names()` follows the archive's directory order, which is the write order.
    let want_names: Vec<String> = want.iter().map(|w| w.0.to_string()).collect();
    assert_eq!(names, want_names, "keys and their order");

    for (key, shape, kind) in &want {
        let got_shape = match kind {
            Kind::F64 => npz
                .by_name::<_, ndarray::IxDyn>(key)
                .map(|a: ArrayD<f64>| a.shape().to_vec()),
            Kind::I64 => npz
                .by_name::<_, ndarray::IxDyn>(key)
                .map(|a: ArrayD<i64>| a.shape().to_vec()),
            Kind::U8 => npz
                .by_name::<_, ndarray::IxDyn>(key)
                .map(|a: ArrayD<u8>| a.shape().to_vec()),
        }
        .unwrap_or_else(|e| panic!("{key}: not readable as {kind:?}: {e}"));
        assert_eq!(&got_shape, shape, "{key}: shape");
    }

    // The values are the bundle's, not just well-shaped.
    let coords: ArrayD<f64> = npz.by_name("coords").unwrap();
    assert_eq!(coords.into_dimensionality().unwrap(), props.coords);
    let z: ArrayD<i64> = npz.by_name("atomic_numbers").unwrap();
    assert_eq!(z.iter().copied().collect::<Vec<_>>(), vec![8, 1, 1]);
    let q: ArrayD<f64> = npz.by_name("lowdin_charges").unwrap();
    assert_eq!(
        q.iter().copied().collect::<Vec<_>>(),
        props.lowdin.clone().unwrap()
    );
    let part: ArrayD<u8> = npz.by_name("c6_partition").unwrap();
    assert_eq!(
        part.iter().copied().collect::<Vec<_>>(),
        c6.partition.as_bytes()
    );
    let cert_back: ArrayD<u8> = npz.by_name("certificate").unwrap();
    assert_eq!(
        cert_back.iter().copied().collect::<Vec<_>>(),
        cert.as_bytes()
    );
    let ev: ArrayD<f64> = npz.by_name("pdep_eigenvectors").unwrap();
    assert_eq!(ev.into_dimensionality().unwrap(), rpa.eigenpotentials);

    std::fs::remove_dir_all(&dir).ok();
}
