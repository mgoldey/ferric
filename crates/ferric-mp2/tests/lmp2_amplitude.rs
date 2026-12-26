//! Exactness anchors for the amplitude-threshold local MP2 (Rust Phase 2).
//!
//! Protocol order (CLAUDE.md Experimental Protocol): the trivial-limit
//! anchor and its mutation test come FIRST; the finite-ε behavior checks
//! ride behind them. The anchor pair is canonical-orbital closed-form RI-MP2
//! vs localized-orbital ragged CG — independent constructions sharing only
//! the RI integrals, so the bar is CG tolerance, not the RI floor.
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::lmp2_amplitude::{
    amplitude_lmp2, amplitude_lmp2_with_virtuals, build_vvhv, check_vvhv, AmplitudeLmp2Config, VvHv,
};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_testkit::near::shared_gate;
use ndarray::s;

struct Setup {
    mol: Molecule,
    obs: PreparedBasis,
    obs_bs: basis::BasisSet,
    dfbs: PreparedBasis,
    rhf: ferric_scf::result::ScfResult,
}

fn setup(xyz: &str) -> Setup {
    let mol = Molecule::load_xyz(&format!(
        "{}/../../testdata/molecules/{xyz}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let obs_bs = basis::bundled("6-31g").unwrap();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(
        &ferric_core::parallel::ParallelContext::default(),
        &mol,
        &obs,
        op,
        &bounds,
        &RhfConfig::default().with_energy_conv(1e-10),
    )
    .unwrap();
    Setup {
        mol,
        obs,
        obs_bs,
        dfbs,
        rhf,
    }
}

#[test]
fn vvhv_construction_is_orthonormal_and_spans_the_virtual_space() {
    let su = setup("water.xyz");
    let vvhv = build_vvhv(&su.mol, &su.obs, &su.obs_bs, &su.rhf).unwrap();
    let nocc = (su.mol.nelec() as usize) / 2;
    let (dev_orth, dev_span) = check_vvhv(&su.obs, &su.rhf, nocc, &vvhv.c_vloc);
    assert!(dev_orth < 1e-8, "orthonormality dev {dev_orth:.2e}");
    assert!(dev_span < 1e-8, "span dev {dev_span:.2e}");
    assert_eq!(vvhv.n_valence + vvhv.n_hard, su.obs.nbasis() - nocc);
}

#[test]
fn eps_zero_matches_canonical_ri_mp2() {
    let su = setup("water.xyz");
    let cfg = AmplitudeLmp2Config {
        compute_reference: true,
        eps: 0.0,
        frozen_core: 1,
        ..AmplitudeLmp2Config::strict_cg()
    };
    let r = amplitude_lmp2(
        &su.mol,
        &su.obs,
        &su.obs_bs,
        &su.dfbs,
        Operator::coulomb(),
        &su.rhf,
        &cfg,
    )
    .unwrap();
    let de = r.e_corr - r.e_corr_canonical_ri;
    eprintln!(
        "ANCHOR water/6-31G: E_corr={:.10} canonical={:.10} dE={de:+.3e} (cg {} iters)",
        r.e_corr, r.e_corr_canonical_ri, r.cg_iterations
    );
    assert!(r.cg_converged);
    assert!(r.keep_fraction == 1.0 && r.pair_fraction == 1.0);
    assert!(de.abs() < 1e-9, "eps=0 anchor FAILED: dE={de:+.3e}");
    // its integrals are mirror symmetric to the bit, so the solve forms half of
    // the operator
    let (all, half) = (r.dense_flops_per_matvec, r.ragged_flops_per_matvec);
    assert!(2 * half <= all, "{half} of {all} operations an iteration");
}

/// A TEST YOU HAVE NEVER SEEN FAIL IS AN ASSUMPTION: breaking the virtual
/// space (dropping one hard virtual) must break the anchor. Bar matches the
/// Python rig's measured mutation scale (span loss moves E by >1e-6).
#[test]
fn mutated_virtual_space_fails_the_anchor() {
    let su = setup("water.xyz");
    let vvhv = build_vvhv(&su.mol, &su.obs, &su.obs_bs, &su.rhf).unwrap();
    let nvir = vvhv.c_vloc.ncols();
    let broken = VvHv {
        c_vloc: vvhv.c_vloc.slice(s![.., ..nvir - 1]).to_owned(),
        n_valence: vvhv.n_valence,
        n_hard: vvhv.n_hard - 1,
        maximum_unconfirmed: vvhv.maximum_unconfirmed,
        ranked_hard: vvhv.ranked_hard,
        hard_atom: vvhv.hard_atom[..vvhv.n_hard - 1].to_vec(),
    };
    let cfg = AmplitudeLmp2Config {
        compute_reference: true,
        eps: 0.0,
        frozen_core: 1,
        ..Default::default()
    };
    let r = amplitude_lmp2_with_virtuals(
        &su.mol,
        &su.obs,
        &su.dfbs,
        Operator::coulomb(),
        &su.rhf,
        &cfg,
        &broken,
    )
    .unwrap();
    let de = (r.e_corr - r.e_corr_canonical_ri).abs();
    eprintln!("MUTATION water/6-31G: |dE|={de:.3e} (must exceed 1e-6)");
    assert!(de > 1e-6, "mutation NOT detected: |dE|={de:.3e}");
}

/// Finite-ε behavior on C4: error one-sided (under-correlation), counters
/// live, CG converged, and the keep fraction in the same band the Python
/// rig measured (0.0785 at ε=1e-3 with PySCF's auto aux; the aux here is
/// cc-pvdz-ri so J magnitudes — and hence the mask — differ slightly).
#[test]
fn eps_sweep_on_c4_is_one_sided_with_live_counters() {
    let su = setup("alkane_4.xyz");
    let cfg = AmplitudeLmp2Config {
        compute_reference: true,
        eps: 1e-3,
        frozen_core: 4,
        ..Default::default()
    };
    let r = amplitude_lmp2(
        &su.mol,
        &su.obs,
        &su.obs_bs,
        &su.dfbs,
        Operator::coulomb(),
        &su.rhf,
        &cfg,
    )
    .unwrap();
    eprintln!(
        "C4 eps=1e-3: dE={:+.3e} keep={:.4} pairs={:.3} dom(mean/max)={:.1}/{} cg={} raggedx={}",
        r.e_corr - r.e_corr_canonical_ri,
        r.keep_fraction,
        r.pair_fraction,
        r.dom_mean,
        r.dom_max,
        r.cg_iterations,
        r.dense_flops_per_matvec / r.ragged_flops_per_matvec.max(1),
    );
    assert!(r.cg_converged);
    let de = r.e_corr - r.e_corr_canonical_ri;
    assert!(
        de > 0.0,
        "threshold error must be one-sided (under-correlation), got {de:+.3e}"
    );
    assert!(de < 5e-2, "eps=1e-3 error implausibly large: {de:+.3e}");
    assert!(
        r.keep_fraction > 0.03 && r.keep_fraction < 0.20,
        "keep fraction {:.4} outside the Python-measured band (0.0785 ±aux)",
        r.keep_fraction
    );
    // C4 is BELOW the locality onset, so dom_max may touch the full virtual
    // space (Python measured the same); the mask biting shows in the MEAN.
    let nv = su.obs.nbasis() - (su.mol.nelec() as usize) / 2;
    assert!(
        r.dom_mean < nv as f64,
        "dom mean {:.1} not below nv={nv}",
        r.dom_mean
    );
}

/// Operator threading + frozen_core=0 edge: the ε=0 anchor must also hold
/// for an ATTENUATED operator (erfc) with nothing frozen — same independent
/// construction, different kernel, so an op-threading bug on either side
/// breaks it.
#[test]
fn eps_zero_anchor_holds_for_erfc_with_no_frozen_core() {
    let su = setup("water.xyz");
    let op = Operator::erfc(1.0); // omega in Bohr^-1
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &su.obs).unwrap();
    let _ = &bounds; // RHF reference is Coulomb-SCF (attenuated MP2 convention)
    let cfg = AmplitudeLmp2Config {
        compute_reference: true,
        eps: 0.0,
        frozen_core: 0,
        ..AmplitudeLmp2Config::strict_cg()
    };
    let r = amplitude_lmp2(&su.mol, &su.obs, &su.obs_bs, &su.dfbs, op, &su.rhf, &cfg).unwrap();
    let de = r.e_corr - r.e_corr_canonical_ri;
    eprintln!(
        "ANCHOR water/erfc(1.0)/fc=0: E_corr={:.10} canonical={:.10} dE={de:+.3e}",
        r.e_corr, r.e_corr_canonical_ri
    );
    assert!(r.e_corr < 0.0, "SR correlation must be negative");
    assert!(de.abs() < 1e-9, "erfc eps=0 anchor FAILED: dE={de:+.3e}");
}

/// Independent-algebra cross-check of the FINITE-ε masked solve: a naive
/// dense masked PCG written here in the test (flat (no·nv)² matrices,
/// explicit loops, no shared solver code) must agree with the ragged
/// solver's energy to 1e-10 on the same assembled problem — and the
/// comparison is proven non-vacuous by perturbing the naive path's Fvv,
/// which must break it.
#[test]
fn ragged_masked_solve_matches_naive_dense_reference() {
    ragged_vs_naive(1e-4, 1.0);
    // nothing lies in the switch region of water at 1e-4
    ragged_vs_naive(3e-2, 3.0);
}

fn ragged_vs_naive(eps: f64, switch_ratio: f64) {
    use ferric_mp2::lmp2_amplitude::assemble_localized;
    let su = setup("water.xyz");
    let cfg = AmplitudeLmp2Config {
        eps,
        switch_ratio,
        frozen_core: 1,
        ..AmplitudeLmp2Config::strict_cg()
    };
    let vvhv = build_vvhv(&su.mol, &su.obs, &su.obs_bs, &su.rhf).unwrap();
    let lp = assemble_localized(
        &su.mol,
        &su.obs,
        &su.dfbs,
        Operator::coulomb(),
        &su.rhf,
        &cfg,
        &vvhv,
    )
    .unwrap();
    let r = amplitude_lmp2_with_virtuals(
        &su.mol,
        &su.obs,
        &su.dfbs,
        Operator::coulomb(),
        &su.rhf,
        &cfg,
        &vvhv,
    )
    .unwrap();

    let gate = shared_gate(&lp.j_dense, &lp.f_vv.diag().to_vec(), &vvhv.hard_atom);
    let naive = |cut: (f64, f64), bump: f64| {
        naive_masked_mp2(
            (&lp.j_dense, &gate),
            &lp.f_oo,
            &lp.f_vv,
            lp.no,
            lp.nv,
            cut,
            bump,
        )
    };
    let e_naive = naive((cfg.eps, switch_ratio), 0.0);
    let dx = (r.e_corr - e_naive).abs();
    eprintln!("XCHECK ragged vs naive-dense (eps={eps}, ratio {switch_ratio}): |dE|={dx:.3e}");
    assert!(dx < 1e-10, "ragged/naive cross-check FAILED: |dE|={dx:.3e}");

    // non-vacuousness: corrupt the naive path's Fvv; it must now disagree.
    // Sized per the measured quadratic insensitivity of the Hylleraas energy
    // (Python rig: 1e-3 moved E by only 1.8e-7).
    let e_broken = naive((cfg.eps, switch_ratio), 5e-2);
    let dxb = (r.e_corr - e_broken).abs();
    eprintln!("XCHECK mutation: |dE|={dxb:.3e} (must exceed 1e-10)");
    assert!(
        dxb > 1e-10,
        "xcheck comparison is vacuous: mutation not detected"
    );
    if switch_ratio > 1.0 {
        let e_sharp = naive((cfg.eps, 1.0), 0.0);
        assert!((r.e_corr - e_sharp).abs() > 1e-6, "the switch does nothing");
    }
}

/// Naive dense masked preconditioned CG — deliberately simple flat-matrix
/// loops, sharing NOTHING with the ragged solver. `fvv_bump` perturbs
/// Fvv[0,1]/[1,0] for the non-vacuousness arm.
fn naive_masked_mp2(
    (j, gate): (&ndarray::Array2<f64>, &ndarray::Array2<f64>),
    f_oo: &ndarray::Array2<f64>,
    fvv: &ndarray::Array2<f64>,
    no: usize,
    nv: usize,
    (eps, ratio): (f64, f64),
    fvv_bump: f64,
) -> f64 {
    let n = no * nv;
    let mut fvv = fvv.clone();
    fvv[(0, 1)] += fvv_bump;
    fvv[(1, 0)] += fvv_bump;
    let idx = |i: usize, a: usize| i * nv + a;
    let mut mask = vec![false; n * n];
    let mut damp = vec![0.0; n * n];
    for i in 0..no {
        for a in 0..nv {
            for jj in 0..no {
                for b in 0..nv {
                    let jd = j[(idx(i, a), idx(jj, b))].abs();
                    let kd = j[(idx(i, b), idx(jj, a))].abs();
                    let row = idx(i, a) * n + idx(jj, b);
                    if ratio == 1.0 {
                        mask[row] = eps == 0.0 || jd > eps || kd > eps;
                        continue;
                    }
                    let ab = gate[(idx(i, a), idx(jj, b))];
                    let ba = gate[(idx(i, b), idx(jj, a))];
                    // 0 at eps / ratio, 1 at eps / 2^(1/8), for a ratio from 2 on
                    let g = (0.5 * (ab.powi(8) + ba.powi(8))).powf(0.125);
                    let u = ((ratio * g / eps).log2() / (ratio.log2() - 0.125)).clamp(0.0, 1.0);
                    let w = 6.0 * u.powi(5) - 15.0 * u.powi(4) + 10.0 * u.powi(3);
                    if w > 1e-12 {
                        let d = fvv[(a, a)] + fvv[(b, b)] - f_oo[(i, i)] - f_oo[(jj, jj)];
                        mask[row] = true;
                        damp[row] = d * (1.0 / (w * w) - 1.0);
                    }
                }
            }
        }
    }
    let aop = |t: &Vec<f64>| -> Vec<f64> {
        let mut r = vec![0.0; n * n];
        for i in 0..no {
            for a in 0..nv {
                for jj in 0..no {
                    for b in 0..nv {
                        let row = idx(i, a) * n + idx(jj, b);
                        if !mask[row] {
                            continue;
                        }
                        let mut v = 0.0;
                        for c in 0..nv {
                            v += fvv[(a, c)] * t[idx(i, c) * n + idx(jj, b)];
                            v += t[idx(i, a) * n + idx(jj, c)] * fvv[(c, b)];
                        }
                        for k in 0..no {
                            v -= f_oo[(i, k)] * t[idx(k, a) * n + idx(jj, b)];
                            v -= t[idx(i, a) * n + idx(k, b)] * f_oo[(k, jj)];
                        }
                        r[row] = v + damp[row] * t[row];
                    }
                }
            }
        }
        r
    };
    let mut d = vec![0.0; n * n];
    for i in 0..no {
        for a in 0..nv {
            for jj in 0..no {
                for b in 0..nv {
                    d[idx(i, a) * n + idx(jj, b)] =
                        fvv[(a, a)] + fvv[(b, b)] - f_oo[(i, i)] - f_oo[(jj, jj)]
                            + damp[idx(i, a) * n + idx(jj, b)];
                }
            }
        }
    }
    let mut rhs = vec![0.0; n * n];
    for r_ in 0..n {
        for c_ in 0..n {
            if mask[r_ * n + c_] {
                rhs[r_ * n + c_] = -j[(r_, c_)];
            }
        }
    }
    let dot = |x: &Vec<f64>, y: &Vec<f64>| -> f64 { x.iter().zip(y).map(|(a, b)| a * b).sum() };
    let bnorm = dot(&rhs, &rhs).sqrt();
    let mut t = vec![0.0; n * n];
    let mut r = rhs.clone();
    let mut z: Vec<f64> = r.iter().zip(&d).map(|(a, b)| a / b).collect();
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    for _ in 0..400 {
        let ap = aop(&p);
        let alpha = rz / dot(&p, &ap);
        for k in 0..n * n {
            t[k] += alpha * p[k];
            r[k] -= alpha * ap[k];
        }
        if dot(&r, &r).sqrt() / bnorm < 1e-11 {
            break;
        }
        z = r.iter().zip(&d).map(|(a, b)| a / b).collect();
        let rz_new = dot(&r, &z);
        let beta = rz_new / rz;
        for k in 0..n * n {
            p[k] = z[k] + beta * p[k];
        }
        rz = rz_new;
    }
    // E = sum (2 t_iajb - t_ibja) J_iajb
    let mut e = 0.0;
    for i in 0..no {
        for a in 0..nv {
            for jj in 0..no {
                for b in 0..nv {
                    let jv = j[(idx(i, a), idx(jj, b))];
                    e += (2.0 * t[idx(i, a) * n + idx(jj, b)] - t[idx(i, b) * n + idx(jj, a)]) * jv;
                }
            }
        }
    }
    e
}

/// C8 counter cross-check vs the Python rig (loose band — different aux
/// basis, zero shared code): eps=1e-3 keep 0.0133, dom max 65, cg 17.
#[test]
fn c8_counters_land_in_the_python_measured_band() {
    let su = setup("alkane_8.xyz");
    let cfg = AmplitudeLmp2Config {
        compute_reference: true,
        eps: 1e-3,
        frozen_core: 8,
        // the rig's mask is the sharp one
        switch_ratio: 1.0,
        ..Default::default()
    };
    let r = amplitude_lmp2(
        &su.mol,
        &su.obs,
        &su.obs_bs,
        &su.dfbs,
        Operator::coulomb(),
        &su.rhf,
        &cfg,
    )
    .unwrap();
    eprintln!(
        "C8 eps=1e-3: dE={:+.3e} keep={:.4} pairs={:.3} dom(mean/max)={:.1}/{} cg={} raggedx={}",
        r.e_corr - r.e_corr_canonical_ri,
        r.keep_fraction,
        r.pair_fraction,
        r.dom_mean,
        r.dom_max,
        r.cg_iterations,
        r.dense_flops_per_matvec / r.ragged_flops_per_matvec.max(1),
    );
    assert!(r.cg_converged);
    let de = r.e_corr - r.e_corr_canonical_ri;
    assert!(
        de > 0.0 && de < 6e-2,
        "C8 eps=1e-3 dE out of band: {de:+.3e}"
    );
    assert!(
        r.keep_fraction > 0.008 && r.keep_fraction < 0.022,
        "keep {:.4} outside Python band (0.0133 ±aux)",
        r.keep_fraction
    );
    assert!(
        r.dom_max >= 55 && r.dom_max <= 75,
        "dom max {} far from Python's 65",
        r.dom_max
    );
    // the ragged work advantage must be substantial at this retention
    assert!(
        r.dense_flops_per_matvec / r.ragged_flops_per_matvec.max(1) > 20,
        "ragged advantage collapsed"
    );
}

/// TRIVIAL-LIMIT ANCHOR for the per-pair domain-local fit: an infinite
/// fit radius must reproduce the global-metric fit — algebraically
/// A^T V^-1 A vs (V^-1/2 A)^T (V^-1/2 A), two different factorizations,
/// so agreement is a real check, not an identity.
#[test]
fn domain_fit_trivial_limit_matches_global() {
    let su = setup("water.xyz");
    let base = AmplitudeLmp2Config {
        compute_reference: true,
        eps: 0.0,
        frozen_core: 1,
        ..AmplitudeLmp2Config::strict_cg()
    };
    let glob = amplitude_lmp2(
        &su.mol,
        &su.obs,
        &su.obs_bs,
        &su.dfbs,
        Operator::coulomb(),
        &su.rhf,
        &base,
    )
    .unwrap();
    let cfg = AmplitudeLmp2Config {
        fit_radius_bohr: Some(1e6),
        ..base
    };
    let dom = amplitude_lmp2(
        &su.mol,
        &su.obs,
        &su.obs_bs,
        &su.dfbs,
        Operator::coulomb(),
        &su.rhf,
        &cfg,
    )
    .unwrap();
    let dd = (dom.e_corr - glob.e_corr).abs();
    eprintln!("TRIVIAL LIMIT: |E(domain,inf) - E(global)| = {dd:.3e}");
    assert!(dd < 1e-10, "trivial-limit anchor FAILED: {dd:.3e}");
    // and the eps=0 canonical anchor must still hold through the domain path
    let de = (dom.e_corr - dom.e_corr_canonical_ri).abs();
    assert!(
        de < 1e-9,
        "canonical anchor through domain path FAILED: {de:.3e}"
    );
}

/// Finite radius: µHa-class truncation, strictly nonzero (proves the domain
/// path actually truncates — the non-vacuousness arm of the trivial limit).
#[test]
fn domain_fit_finite_radius_truncation_is_microhartree_class() {
    let su = setup("alkane_4.xyz");
    let base = AmplitudeLmp2Config {
        eps: 0.0,
        frozen_core: 4,
        ..Default::default()
    };
    let glob = amplitude_lmp2(
        &su.mol,
        &su.obs,
        &su.obs_bs,
        &su.dfbs,
        Operator::coulomb(),
        &su.rhf,
        &base,
    )
    .unwrap();
    let cfg = AmplitudeLmp2Config {
        fit_radius_bohr: Some(8.0),
        ..base
    };
    let dom = amplitude_lmp2(
        &su.mol,
        &su.obs,
        &su.obs_bs,
        &su.dfbs,
        Operator::coulomb(),
        &su.rhf,
        &cfg,
    )
    .unwrap();
    let dd = (dom.e_corr - glob.e_corr).abs();
    eprintln!("C4 r=8 Bohr domain truncation: |dE| = {dd:.3e} Ha");
    assert!(
        dd > 1e-12,
        "domain path identical to global at r=8 — truncation vacuous?"
    );
    assert!(dd < 5e-5, "domain truncation not µHa-class: {dd:.3e}");
}

/// Integral-free pair gate on the attenuated operator: drops a substantial
/// pair fraction at bounded energy cost; a deliberately absurd calibration
/// (mutation arm) must gate nearly everything and wreck the energy —
/// proving the gate genuinely removes blocks from the solve.
#[test]
fn pair_gate_drops_pairs_with_bounded_cost_and_mutates_loudly() {
    let su = setup("alkane_8.xyz");
    let op = Operator::erfc(1.0);
    let base = AmplitudeLmp2Config {
        eps: 1e-3,
        frozen_core: 8,
        ..Default::default()
    };
    let ungated =
        amplitude_lmp2(&su.mol, &su.obs, &su.obs_bs, &su.dfbs, op, &su.rhf, &base).unwrap();
    let cfg = AmplitudeLmp2Config {
        pair_gate_cal: Some(0.02),
        ..base.clone()
    };
    let gated = amplitude_lmp2(&su.mol, &su.obs, &su.obs_bs, &su.dfbs, op, &su.rhf, &cfg).unwrap();
    let cost = (gated.e_corr - ungated.e_corr).abs();
    eprintln!(
        "C8/erfc gate: dropped {} unique pairs (of {}), |dE(gate)| = {cost:.3e} Ha",
        gated.n_pairs_gated,
        25 * 24 / 2
    );
    assert!(
        gated.n_pairs_gated > 50,
        "gate dropped only {} pairs",
        gated.n_pairs_gated
    );
    assert!(cost < 1e-3, "gate cost too large: {cost:.3e}");
    // mutation: absurd calibration must gate ~everything and move E a lot
    let broken = AmplitudeLmp2Config {
        pair_gate_cal: Some(1e-12),
        ..base
    };
    let wrecked =
        amplitude_lmp2(&su.mol, &su.obs, &su.obs_bs, &su.dfbs, op, &su.rhf, &broken).unwrap();
    let dwreck = (wrecked.e_corr - ungated.e_corr).abs();
    eprintln!(
        "gate MUTATION (cal=1e-12): dropped {} pairs, |dE| = {dwreck:.3e}",
        wrecked.n_pairs_gated
    );
    assert!(
        wrecked.n_pairs_gated > gated.n_pairs_gated && dwreck > 1e-3,
        "gate mutation not loud: {} pairs, |dE|={dwreck:.3e}",
        wrecked.n_pairs_gated
    );
}

/// Wall-clock stage table over the alkane series vs canonical ri_mp2.
/// #[ignore]d: run explicitly, RELEASE build, quiet box:
///   OPENBLAS_NUM_THREADS=1 cargo test -p ferric-mp2 --release \
///     --test lmp2_amplitude -- --ignored --nocapture bench_wall_clock
///
/// HONEST FRAMING (do not quote as a scaling win): J assembly here is
/// dense-from-RI, so total LMP2 cost is expected to EXCEED ri_mp2 at these
/// sizes — the meaningful numbers are the stage breakdown (does the solve
/// stage stay cheap as N grows, as the FLOP counters promised?) and the
/// counter parity with the Python rig. End-to-end wins require the
/// integral-direct assembly this module does not yet have.
#[test]
#[ignore]
fn bench_wall_clock_alkane_series() {
    println!("mol      eps    op      E_corr        dE_vs_can  keep    dom(max)  t_asm(s) t_solve(s) t_ref(s) raggedx gated");
    // ---- part 2: WHITENED path (fit_radius None) — the rows where the
    // Schwarz candidate screen actually acts; C16 added to show the
    // (nv/|C|)^2 growth of its margin ----
    println!();
    println!("-- whitened path (Schwarz + aux_tail_frac=0.1), fit_radius = None --");
    for xyz in ["alkane_8.xyz", "alkane_12.xyz", "alkane_16.xyz"] {
        let su = setup(xyz);
        let nc = su.mol.atoms.iter().filter(|a| a.z == 6).count();
        for (opname, op, cal) in [
            ("coul", Operator::coulomb(), 0.7),
            ("erfc1", Operator::erfc(1.0), 0.02),
        ] {
            for eps in [1e-3, 1e-4] {
                let cfg = AmplitudeLmp2Config {
                    compute_reference: true,
                    eps,
                    frozen_core: nc,
                    pair_gate_cal: Some(cal),
                    fit_radius_bohr: None,
                    aux_tail_frac: Some(0.1),
                    ..Default::default()
                };
                let r = amplitude_lmp2(&su.mol, &su.obs, &su.obs_bs, &su.dfbs, op, &su.rhf, &cfg)
                    .unwrap();
                println!(
                    "{:9} {:6.0e} {:6} {:.8} {:+.3e} {:.4} {:4}/{:<4} {:8.2} {:9.2} {:7.2} {:6} {:5} aux {:.0}/{}",
                    xyz.trim_end_matches(".xyz"),
                    eps,
                    opname,
                    r.e_corr,
                    r.e_corr - r.e_corr_canonical_ri,
                    r.keep_fraction,
                    r.dom_max,
                    r.n_valence_virt + r.n_hard_virt,
                    r.timings.t_assembly_s,
                    r.timings.t_solve_s,
                    r.timings.t_reference_s,
                    r.dense_flops_per_matvec / r.ragged_flops_per_matvec.max(1),
                    r.n_pairs_gated,
                    r.aux_dom_mean,
                    r.aux_dom_max,
                );
            }
        }
    }
}

/// Part-1 helper kept as the original entry (domain-fit rows).
#[test]
#[ignore]
fn bench_wall_clock_alkane_series_domain_fit() {
    use std::time::Instant;
    println!("mol      eps    op      E_corr        dE_vs_can  keep    dom(max)  t_asm(s) t_solve(s) t_ref(s) raggedx gated");
    for xyz in ["alkane_4.xyz", "alkane_8.xyz", "alkane_12.xyz"] {
        let su = setup(xyz);
        let nc = su.mol.atoms.iter().filter(|a| a.z == 6).count();
        for (opname, op, cal) in [
            ("coul", Operator::coulomb(), 0.7),
            ("erfc1", Operator::erfc(1.0), 0.02),
        ] {
            for eps in [1e-3, 1e-4] {
                let cfg = AmplitudeLmp2Config {
                    compute_reference: true,
                    eps,
                    frozen_core: nc,
                    pair_gate_cal: Some(cal),
                    fit_radius_bohr: Some(10.0),
                    ..Default::default()
                };
                let t0 = Instant::now();
                let r = amplitude_lmp2(&su.mol, &su.obs, &su.obs_bs, &su.dfbs, op, &su.rhf, &cfg)
                    .unwrap();
                let _total = t0.elapsed().as_secs_f64();
                println!(
                    "{:8} {:6.0e} {:6} {:.8} {:+.3e} {:.4} {:4}/{:<4} {:8.2} {:9.2} {:7.2} {:6} {:5}",
                    xyz.trim_end_matches(".xyz"),
                    eps,
                    opname,
                    r.e_corr,
                    r.e_corr - r.e_corr_canonical_ri,
                    r.keep_fraction,
                    r.dom_max,
                    r.n_valence_virt + r.n_hard_virt,
                    r.timings.t_assembly_s,
                    r.timings.t_solve_s,
                    r.timings.t_reference_s,
                    r.dense_flops_per_matvec / r.ragged_flops_per_matvec.max(1),
                    r.n_pairs_gated,
                );
            }
        }
    }
}

/// SCREEN-EXACTNESS ANCHOR: the Schwarz candidate set must contain BOTH
/// indices of every Eq-8-retained element (either orientation) — verified
/// element-by-element against full unscreened blocks, plus the mutation
/// arm: an under-estimating bound (q scaled by 0.4) must LOSE retained
/// elements, proving the check is not vacuous at this eps.
#[test]
fn schwarz_candidates_cover_every_retained_element() {
    use ferric_mo::metric::metric_inverse_sqrt;
    use ferric_mp2::lmp2_amplitude::{assemble_basis, build_vvhv};
    let su = setup("alkane_4.xyz");
    let eps = 1e-3;
    let cfg = AmplitudeLmp2Config {
        eps,
        frozen_core: 4,
        ..Default::default()
    };
    let vvhv = build_vvhv(&su.mol, &su.obs, &su.obs_bs, &su.rhf).unwrap();
    let lb = assemble_basis(
        &su.mol,
        &su.obs,
        &su.dfbs,
        Operator::coulomb(),
        &su.rhf,
        &cfg,
        &vvhv,
    )
    .unwrap();
    let (no, nv) = (lb.no, lb.nv);
    let vis = metric_inverse_sqrt(&lb.v2c, Operator::coulomb()).unwrap();
    let bt = vis.dot(&lb.b_flat);
    let q: Vec<f64> = (0..no * nv)
        .map(|c| bt.column(c).dot(&bt.column(c)).sqrt())
        .collect();
    let qmax: Vec<f64> = (0..no)
        .map(|i| {
            q[i * nv..(i + 1) * nv]
                .iter()
                .cloned()
                .fold(0.0f64, f64::max)
        })
        .collect();
    let mut n_retained = 0usize;
    // adaptive mutation arm: the scale at which index x drops from the
    // candidate set is s_x = eps / max(q_ix qmax_j, q_jx qmax_i); an element
    // is lost once scale < max(s_a, s_b). crit = the largest such threshold
    // over all retained elements — testing just below it MUST lose >= 1.
    let mut crit = 0.0f64;
    for i in 0..no {
        for j in i..no {
            let bi = bt.slice(ndarray::s![.., i * nv..(i + 1) * nv]);
            let bj = bt.slice(ndarray::s![.., j * nv..(j + 1) * nv]);
            let g = bi.t().dot(&bj);
            let s_of = |x: usize| eps / (q[i * nv + x] * qmax[j]).max(q[j * nv + x] * qmax[i]);
            for a in 0..nv {
                for b in 0..nv {
                    let retained = g[(a, b)].abs() > eps || g[(b, a)].abs() > eps;
                    if retained {
                        n_retained += 1;
                        let (sa, sb) = (s_of(a), s_of(b));
                        assert!(
                            sa <= 1.0 && sb <= 1.0,
                            "retained ({i},{a},{j},{b}) outside candidates (s={:.3})",
                            sa.max(sb)
                        );
                        crit = crit.max(sa.max(sb));
                    }
                }
            }
        }
    }
    // count losses at 0.99*crit — must be nonzero by construction OF crit,
    // proving the coverage check has a reachable failure mode at this eps
    let scale = 0.99 * crit;
    let mut n_lost_mutated = 0usize;
    for i in 0..no {
        for j in i..no {
            let bi = bt.slice(ndarray::s![.., i * nv..(i + 1) * nv]);
            let bj = bt.slice(ndarray::s![.., j * nv..(j + 1) * nv]);
            let g = bi.t().dot(&bj);
            let s_of = |x: usize| eps / (q[i * nv + x] * qmax[j]).max(q[j * nv + x] * qmax[i]);
            for a in 0..nv {
                for b in 0..nv {
                    if (g[(a, b)].abs() > eps || g[(b, a)].abs() > eps)
                        && scale < s_of(a).max(s_of(b))
                    {
                        n_lost_mutated += 1;
                    }
                }
            }
        }
    }
    eprintln!(
        "screen exactness: {n_retained} retained all covered; slack crit={crit:.3}; \
         bound scaled to {scale:.3} loses {n_lost_mutated}"
    );
    assert!(n_retained > 1000, "test too small to be meaningful");
    assert!(crit > 0.0 && crit <= 1.0, "crit out of range: {crit}");
    assert!(
        n_lost_mutated > 0,
        "mutation arm vacuous: shrunken bound loses nothing"
    );
}

/// AUX-TRUNCATION ANCHORS: (a) trivial limit — a zero tail budget keeps
/// every aux function and must be BIT-IDENTICAL to no truncation;
/// (b) sub-dominance — at aux_tail_frac = 0.1 the aux error must stay
/// below the ε-threshold truncation itself (the family's port-fidelity
/// bar); (c) mutation — an absurd budget must gut the aux domains and
/// wreck the energy, proving the selection actually drops rows.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn aux_truncation_trivial_limit_subdominance_and_mutation() {
    let su = setup("alkane_8.xyz");
    let op = Operator::erfc(1.0);
    let base = AmplitudeLmp2Config {
        eps: 1e-3,
        frozen_core: 8,
        ..Default::default()
    };
    let r_full = amplitude_lmp2(
        &su.mol,
        &su.obs,
        &su.obs_bs,
        &su.dfbs,
        op,
        &su.rhf,
        &AmplitudeLmp2Config {
            eps: 0.0,
            frozen_core: 8,
            ..Default::default()
        },
    )
    .unwrap();
    let r_off = amplitude_lmp2(&su.mol, &su.obs, &su.obs_bs, &su.dfbs, op, &su.rhf, &base).unwrap();
    // (a) trivial limit: frac = 0.0 (empty budget -> keep all)
    let r_zero = amplitude_lmp2(
        &su.mol,
        &su.obs,
        &su.obs_bs,
        &su.dfbs,
        op,
        &su.rhf,
        &AmplitudeLmp2Config {
            aux_tail_frac: Some(0.0),
            ..base.clone()
        },
    )
    .unwrap();
    assert_eq!(
        r_zero.e_corr.to_bits(),
        r_off.e_corr.to_bits(),
        "trivial limit not bit-identical"
    );
    assert_eq!(r_zero.aux_dom_max, r_off.aux_dom_max);
    // (b) sub-dominance at frac = 0.1
    let r_tr = amplitude_lmp2(
        &su.mol,
        &su.obs,
        &su.obs_bs,
        &su.dfbs,
        op,
        &su.rhf,
        &AmplitudeLmp2Config {
            aux_tail_frac: Some(0.1),
            ..base.clone()
        },
    )
    .unwrap();
    let trunc_err = (r_off.e_corr - r_full.e_corr).abs();
    let aux_err = (r_tr.e_corr - r_off.e_corr).abs();
    eprintln!(
        "aux truncation: dom mean/max {:.1}/{} of {} | eps-trunc {trunc_err:.3e} aux-err {aux_err:.3e}",
        r_tr.aux_dom_mean, r_tr.aux_dom_max, r_off.aux_dom_max
    );
    assert!(
        r_tr.aux_dom_max < r_off.aux_dom_max,
        "aux truncation did not drop any function"
    );
    assert!(
        aux_err > 0.0,
        "aux error vanished with rows dropped — vacuous?"
    );
    assert!(
        aux_err < trunc_err,
        "aux error ({aux_err:.3e}) dominates the eps truncation ({trunc_err:.3e})"
    );
    // (c) mutation: absurd budget guts the domains and the energy
    let r_mut = amplitude_lmp2(
        &su.mol,
        &su.obs,
        &su.obs_bs,
        &su.dfbs,
        op,
        &su.rhf,
        &AmplitudeLmp2Config {
            aux_tail_frac: Some(1e6),
            ..base
        },
    )
    .unwrap();
    let wreck = (r_mut.e_corr - r_off.e_corr).abs();
    eprintln!(
        "mutation (frac=1e6): dom max {} -> {}, |dE| = {wreck:.3e}",
        r_off.aux_dom_max, r_mut.aux_dom_max
    );
    assert!(
        r_mut.aux_dom_max < r_off.aux_dom_max / 2 && wreck > 1e-3,
        "mutation not loud: dom {} |dE| {wreck:.3e}",
        r_mut.aux_dom_max
    );
}

/// OPT-IN REFERENCE (2026-09-23): the canonical `ri_mp2` reference is a full
/// N^5 canonical RI-MP2 over the global (naux, no·nv) tensor, so it must NOT
/// run unless asked for. Observables: `e_corr_canonical_ri` is NaN and
/// `t_reference_s` is exactly 0 (the timer only runs when `ri_mp2` is
/// called); the opt-in arm must produce a finite reference with a strictly
/// positive reference wall time, and the method energy must not depend on
/// the switch.
///
/// Fails if reverted: with `compute_reference: true` restored as the
/// `Default`, the first assert (`!default().compute_reference`) fails, and
/// the default run reports a finite `e_corr_canonical_ri` and
/// `t_reference_s > 0`, failing the NaN / zero-time asserts.
#[test]
fn default_config_does_not_compute_the_canonical_reference() {
    assert!(
        !AmplitudeLmp2Config::default().compute_reference,
        "the canonical reference must be OFF by default"
    );
    let su = setup("water.xyz");
    let cfg = AmplitudeLmp2Config {
        eps: 1e-3,
        frozen_core: 1,
        ..Default::default()
    };
    let off = amplitude_lmp2(
        &su.mol,
        &su.obs,
        &su.obs_bs,
        &su.dfbs,
        Operator::coulomb(),
        &su.rhf,
        &cfg,
    )
    .unwrap();
    assert!(
        off.e_corr_canonical_ri.is_nan(),
        "default run computed a canonical reference: {}",
        off.e_corr_canonical_ri
    );
    assert_eq!(
        off.timings.t_reference_s, 0.0,
        "default run spent time in the canonical ri_mp2 reference"
    );
    assert!(off.e_corr.is_finite() && off.e_corr < 0.0);

    let on = amplitude_lmp2(
        &su.mol,
        &su.obs,
        &su.obs_bs,
        &su.dfbs,
        Operator::coulomb(),
        &su.rhf,
        &AmplitudeLmp2Config {
            compute_reference: true,
            ..cfg
        },
    )
    .unwrap();
    assert!(
        on.e_corr_canonical_ri.is_finite() && on.e_corr_canonical_ri < 0.0,
        "opt-in reference missing: {}",
        on.e_corr_canonical_ri
    );
    assert!(
        on.timings.t_reference_s > 0.0,
        "opt-in run reports no reference time"
    );
    // the switch changes what is REPORTED, never the method energy
    assert!(
        (on.e_corr - off.e_corr).abs() < 1e-12,
        "reference switch moved the method energy: {:+.3e}",
        on.e_corr - off.e_corr
    );
}

/// The minimal basis of an ECP atom leaves out the core the ECP replaces:
/// HI/aug-cc-pVDZ-PP has 14 minimal functions and 13 occupieds, one valence
/// virtual. The all-electron STO-3G count would give 28 - 13 = 15. Every
/// local-correlation driver goes through build_vvhv.
#[test]
fn vvhv_counts_valence_virtuals_without_the_ecp_core() {
    let mut mol = Molecule::parse_xyz("2\nHI\nH 0 0 0\nI 0 0 1.609\n", 0, 1).unwrap();
    let obs_bs = basis::bundled("aug-cc-pvdz-pp").unwrap();
    mol.apply_ecp(&obs_bs);
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(
        &ferric_core::parallel::ParallelContext::default(),
        &mol,
        &obs,
        op,
        &bounds,
        &RhfConfig::default(),
    )
    .unwrap();
    let v = build_vvhv(&mol, &obs, &obs_bs, &rhf).unwrap();
    assert_eq!(v.n_valence, 1);
    assert_eq!(v.n_valence + v.n_hard + 13, obs.nbasis());
}

/// The plain local MP2 drivers refuse a Kohn-Sham reference with the typed
/// `Unsupported` error (before this guard they ran MP2 with KS
/// denominators silently). The SCF is Hartree-Fock; only its recorded
/// functional is changed, so the refusal can only come from the guard.
/// Each driver (global, integral-direct, and both `*_with_virtuals` entry
/// points) is checked, and the HF result itself still runs.
#[test]
fn kohn_sham_reference_is_refused() {
    use ferric_core::error::FerricError;
    use ferric_mp2::lmp2_direct::{
        amplitude_lmp2_direct, amplitude_lmp2_direct_with_virtuals, DirectConfig,
    };
    let su = setup("water.xyz");
    let op = Operator::coulomb();
    let cfg = AmplitudeLmp2Config::default();
    let dcfg = DirectConfig::default();
    let vvhv = build_vvhv(&su.mol, &su.obs, &su.obs_bs, &su.rhf).unwrap();
    assert!(su.rhf.xc.is_none());
    let hf = amplitude_lmp2_with_virtuals(&su.mol, &su.obs, &su.dfbs, op, &su.rhf, &cfg, &vvhv);
    assert!(hf.unwrap().e_corr < 0.0);
    let mut ks = su.rhf.clone();
    ks.xc = Some("PBE".to_string());
    let refused = |r: Result<(), FerricError>, who: &str| match r {
        Err(FerricError::Unsupported { feature, .. }) => {
            assert!(feature.contains("Kohn-Sham"), "{who}: {feature}")
        }
        other => panic!("{who}: KS reference not refused: {other:?}"),
    };
    refused(
        amplitude_lmp2(&su.mol, &su.obs, &su.obs_bs, &su.dfbs, op, &ks, &cfg).map(|_| ()),
        "amplitude_lmp2",
    );
    refused(
        amplitude_lmp2_with_virtuals(&su.mol, &su.obs, &su.dfbs, op, &ks, &cfg, &vvhv).map(|_| ()),
        "amplitude_lmp2_with_virtuals",
    );
    refused(
        amplitude_lmp2_direct(&su.mol, &su.obs, &su.obs_bs, &su.dfbs, op, &ks, &cfg, &dcfg)
            .map(|_| ()),
        "amplitude_lmp2_direct",
    );
    refused(
        amplitude_lmp2_direct_with_virtuals(
            &su.mol, &su.obs, &su.dfbs, op, &ks, &cfg, &dcfg, &vvhv,
        )
        .map(|_| ()),
        "amplitude_lmp2_direct_with_virtuals",
    );
}

/// The Fock-injection seam: `localized_spaces_with_fock` with
/// `rhf.fock_r()` is `localized_spaces` bit for bit, and the Fock blocks
/// come from the INJECTED matrix — 2F gives exactly 2·f_oo and 2·f_vv
/// (power-of-two scaling is exact; plain Boys does not read F). A seam that
/// ignored `f_ao` fails the second check.
#[test]
fn injected_fock_drives_the_localized_fock_blocks() {
    use ferric_mp2::lmp2_amplitude::{localized_spaces, localized_spaces_with_fock};
    let su = setup("water.xyz");
    let vvhv = build_vvhv(&su.mol, &su.obs, &su.obs_bs, &su.rhf).unwrap();
    let bits = |a: &ndarray::Array2<f64>| a.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let base = localized_spaces(&su.mol, &su.obs, &su.rhf, 0, &vvhv).unwrap();
    let same =
        localized_spaces_with_fock(&su.mol, &su.obs, &su.rhf, su.rhf.fock_r(), 0, &vvhv, 0.0)
            .unwrap();
    assert_eq!(bits(&same.f_oo), bits(&base.f_oo));
    assert_eq!(bits(&same.f_vv), bits(&base.f_vv));
    assert_eq!(bits(&same.c_locc), bits(&base.c_locc));
    let f2 = su.rhf.fock_r() * 2.0;
    let twice = localized_spaces_with_fock(&su.mol, &su.obs, &su.rhf, &f2, 0, &vvhv, 0.0).unwrap();
    assert_eq!(bits(&twice.f_oo), bits(&(&base.f_oo * 2.0)));
    assert_eq!(bits(&twice.f_vv), bits(&(&*base.f_vv * 2.0)));
}
