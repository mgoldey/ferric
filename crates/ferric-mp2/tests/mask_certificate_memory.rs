//! The mask certificate's arrays are charged to the memory pool: a pool one
//! byte short of what it allocates refuses, naming the array, and an exact
//! one admits and returns to an empty ledger. Without the charge the tight
//! pools below would admit the run. The global pool is per process, so this
//! file holds one test that installs it.

use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::FerricError;
use ferric_mp2::lmp2_amplitude::LocalMp2Memory;
use ferric_mp2::lmp2_mask_certificate::{mask_certificate, MaskCertificate, MaskCertificateInputs};
use ferric_mp2::local_memory::{local_memory_check, local_memory_minimum, LocalRoute, LocalShapes};
use ferric_mp2::ragged::{pcg_least_vectors, Denominators, PairBlock, Ragged};
use ndarray::{array, Array2};
use std::sync::Arc;

/// One occupied and two virtual orbitals with one kept amplitude; `tau = inf`
/// leaves the other three in the far set, so the Gram matrix (1 x 1) is built.
fn one_kept_of_four() -> Result<MaskCertificate, FerricError> {
    let one = |x: f64| Array2::from_elem((1, 1), x);
    let f_vv = array![[1.5, 0.1], [0.1, 2.0]];
    let btilde = array![[1.0, 0.5]];
    let fvv = Arc::new(one(1.5));
    let rg = Ragged::from_pairs(vec![PairBlock {
        i: 0,
        j: 0,
        da: vec![0],
        db: vec![0],
        pat: vec![true],
        fvv_aa: Arc::clone(&fvv),
        fvv_bb: fvv,
        fvv_of_mirror: false,
        j_blk: one(1.0),
        denom: Denominators {
            shift: Default::default(),
            row: vec![1.5],
            col: vec![1.5],
            occ: [-0.5, -0.5],
        },
        pos_da: vec![0],
        pos_db: vec![0],
    }]);
    let t = -0.25;
    mask_certificate(&MaskCertificateInputs {
        rg: &rg,
        t: &[one(t)],
        f_oo: &one(-0.5),
        f_vv: &f_vv,
        btilde: &btilde,
        tau: f64::INFINITY,
        e_corr: 2.0 * t + 4.0 * t * t,
    })
}

#[test]
fn certificate_arrays_are_charged_to_the_pool() {
    // one 24-byte entry (two u32, two f64) and a 1 x 1 f64 Gram matrix
    const ENTRY: usize = 24;
    const GRAM: usize = 8;
    for (capacity, refused) in [
        (ENTRY - 1, Some("mask certificate entries")),
        (ENTRY + GRAM - 1, Some("mask certificate Gram")),
        (ENTRY + GRAM, None),
    ] {
        let pool = MemoryPool::with_capacity_bytes(capacity);
        install_global(pool.clone());
        let r = one_kept_of_four();
        clear_global();
        match (refused, r) {
            (Some(label), Err(e)) => {
                let e = e.to_string();
                assert!(e.contains(label), "{capacity} bytes: {e}");
            }
            (None, Ok(c)) => {
                assert_eq!((c.n_kept, c.n_near, c.n_far), (1, 0, 3));
                assert_eq!(pool.peak_bytes(), ENTRY + GRAM);
            }
            (want, got) => panic!("{capacity} bytes: wanted {want:?}, got {got:?}"),
        }
        assert_eq!(
            pool.outstanding_bytes(),
            0,
            "{capacity} bytes: leaked charge"
        );
    }
}

/// At eps = 0 every amplitude is kept, so the early check knows the
/// certificate's size before the SCF: the whitened factor plus four words per
/// amplitude (the amplitude and its entry). Without it the largest transient is
/// the smallest solve's vectors or the factor beside the pair assembly.
#[test]
fn early_check_counts_the_certificate_at_eps_zero() {
    let s = LocalShapes {
        nbas: 24,
        naux: 200,
        no: 5,
        nv: 19,
    };
    let need = |eps: f64, mask_certificate: bool| {
        let model = LocalMp2Memory {
            eps,
            route: LocalRoute::GlobalFactor,
            mask_certificate,
        };
        local_memory_minimum("test", &model, &s)
    };
    let amplitudes = (s.no * s.nv).pow(2);
    let factor = s.naux * s.no * s.nv;
    let without = factor.max(pcg_least_vectors(false) * amplitudes);
    let cert = factor + 4 * amplitudes;
    assert!(cert > without);
    assert_eq!(need(0.0, true) - need(0.0, false), (cert - without) * 8);
}

/// The early refusal names `mask_certificate = false` exactly when the run fits
/// without the certificate.
#[test]
fn early_refusal_names_the_way_out_only_when_it_fits() {
    let s = LocalShapes {
        nbas: 24,
        naux: 200,
        no: 5,
        nv: 19,
    };
    let model = |mask_certificate: bool| LocalMp2Memory {
        eps: 1e-4,
        route: LocalRoute::GlobalFactor,
        mask_certificate,
    };
    let [without, with] = [false, true].map(|c| local_memory_minimum("test", &model(c), &s));
    assert!(without < with);
    let refusal = |cert: bool, budget: usize| {
        local_memory_check("test", &model(cert), &s, Some(budget))
            .unwrap_err()
            .to_string()
    };
    for budget in [without, with - 1] {
        let e = refusal(true, budget);
        assert!(e.contains("mask_certificate = false"), "{e}");
    }
    for e in [refusal(true, without - 1), refusal(false, without - 1)] {
        assert!(!e.contains("mask_certificate = false"), "{e}");
    }
}

/// At eps > 0 the pattern is unknown, but the certificate always holds either
/// the Gram matrix or an entry for every amplitude beside the whitened factor
/// (which the pair assembly needs too): the smaller of the two is counted.
#[test]
fn early_check_counts_the_certificate_floor_at_finite_eps() {
    for (naux, floor_words) in [(200, 3 * (5 * 19usize).pow(2)), (100, 100 * 100)] {
        let s = LocalShapes {
            nbas: 24,
            naux,
            no: 5,
            nv: 19,
        };
        let need = |mask_certificate: bool| {
            let model = LocalMp2Memory {
                eps: 1e-4,
                route: LocalRoute::GlobalFactor,
                mask_certificate,
            };
            local_memory_minimum("test", &model, &s)
        };
        assert_eq!(need(true) - need(false), 8 * floor_words, "naux={naux}");
    }
}
