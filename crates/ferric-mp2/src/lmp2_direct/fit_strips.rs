//! The integrals of a local fit, `(P | i a)` for the aux functions `P` of the fit domain of
//! each occupied `i` and every virtual `a`, made by the aux-major pass of the integral-direct
//! local MP2 ([`super::aux_major_pass`]): per aux atom, only the occupieds whose domain holds
//! it are transformed, only the shell triples with an AO shell of their supports are
//! evaluated, and the values go straight into the rows of the domain: no band of all
//! occupieds is ever held.
use super::*;

/// What the strips are made from.
pub struct FitStripInputs<'a> {
    pub op: Operator,
    pub obs: &'a PreparedBasis,
    pub dfbs: &'a PreparedBasis,
    /// Coefficients of the localized occupieds, `(nao, no)`.
    pub c_occ: &'a Array2<f64>,
    /// Coefficients of the virtuals, `(nao, nv)`.
    pub c_vir: &'a Array2<f64>,
    /// The aux shells of the fit domain of each occupied, ascending.
    pub shells: &'a [Vec<usize>],
}

/// The two thresholds below which the integrals are cut (both smooth, as
/// [`DirectConfig`] makes them); `0` keeps everything.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StripCuts {
    /// An orbital is read on the atoms where the norm of its coefficients is above this.
    pub ao_tail: f64,
    /// A shell triple whose Schwarz bound is below this is not evaluated.
    pub schwarz_skip: f64,
}

/// The strips `(rows: aux functions of the domain, ascending; columns: virtuals)` of every
/// occupied, with `scratch_budget` bytes for the tasks in flight.
pub fn fit_strips(
    inp: &FitStripInputs<'_>,
    cuts: StripCuts,
    scratch_budget: usize,
) -> Result<Vec<Array2<f64>>, FerricError> {
    fit_strips_counted(inp, cuts, scratch_budget).map(|(strips, _)| strips)
}

/// [`fit_strips`] with what the pass counted.
fn fit_strips_counted(
    inp: &FitStripInputs<'_>,
    cuts: StripCuts,
    scratch_budget: usize,
) -> Result<(Vec<Array2<f64>>, DirectStats), FerricError> {
    let (obs, dfbs) = (inp.obs, inp.dfbs);
    let (no, nv) = (inp.c_occ.ncols(), inp.c_vir.ncols());
    let dcfg = DirectConfig {
        ao_tail: cuts.ao_tail,
        schwarz_skip: cuts.schwarz_skip,
        scratch_budget_bytes: scratch_budget,
        eri3_pass: Eri3Pass::AuxMajor,
        ..DirectConfig::default()
    };
    let (c_occ, occ_supp) = without_tails(obs, inp.c_occ, &dcfg);
    let all_shells: Vec<usize> = (0..obs.nshells()).collect();
    let virt_supp = vec![all_shells; nv];
    let virt_ext = vec![(0..nv).collect::<Vec<usize>>(); no];
    let qpair = triple_factors_of(inp.op, obs, dfbs, (inp.c_occ, inp.c_vir), &dcfg)?;
    Engine::new_3center(inp.op, obs, dfbs, DF_ERI_PRECISION)?;
    let ctx = BatchCtx {
        op: inp.op,
        obs,
        dfbs,
        nv,
        c_occ: &c_occ,
        c_virt: inp.c_vir,
        aux_ext: inp.shells,
        virt_ext: &virt_ext,
        occ_supp: &occ_supp,
        virt_supp: &virt_supp,
        qpair: qpair.as_ref(),
        schwarz_skip: dcfg.skip_floor(),
        skip_window: dcfg.skip_window(),
        worker_budget: scratch_budget,
        split_timers: false,
    };
    let mut stats = DirectStats::default();
    let out = aux_major_pass(&ctx, scratch_budget, &mut stats);
    let mut strips = collect_strips(no, out, false, None, &mut stats)?;
    let strips = strips
        .iter_mut()
        .map(|s| std::mem::take(s.values_mut()))
        .collect();
    Ok((strips, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_integrals::threeindex::eri3_tensor;

    struct Fixture {
        obs: PreparedBasis,
        dfbs: PreparedBasis,
        c_occ: Array2<f64>,
        c_vir: Array2<f64>,
        shells: Vec<Vec<usize>>,
    }

    /// A deterministic pseudo-random number in `(-1, 1)`.
    fn next(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    /// Octane, random coefficients (the transform is exact for any), each occupied on its
    /// own subset of the aux shells.
    fn fixture() -> Fixture {
        let path = format!(
            "{}/../../testdata/molecules/alkane_8.xyz",
            env!("CARGO_MANIFEST_DIR")
        );
        let mol = Molecule::load_xyz(&path).unwrap();
        let obs = PreparedBasis::new(&mol, &ferric_core::basis::bundled("6-31g").unwrap()).unwrap();
        let dfbs =
            PreparedBasis::new(&mol, &ferric_core::basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let (nao, no, nv) = (obs.nbasis(), 6, 12);
        let mut state = 7u64;
        let mut random = |n, m| Array2::from_shape_fn((n, m), |_| next(&mut state));
        let shells = (0..no)
            .map(|k| {
                (0..dfbs.nshells())
                    .filter(|p| (p + k) % 3 != 0 || p % 5 == 0)
                    .collect()
            })
            .collect();
        Fixture {
            c_occ: random(nao, no),
            c_vir: random(nao, nv),
            obs,
            dfbs,
            shells,
        }
    }

    fn strips(f: &Fixture, cuts: StripCuts, budget: usize) -> Vec<Array2<f64>> {
        let inp = FitStripInputs {
            op: Operator::erf(0.5),
            obs: &f.obs,
            dfbs: &f.dfbs,
            c_occ: &f.c_occ,
            c_vir: &f.c_vir,
            shells: &f.shells,
        };
        fit_strips(&inp, cuts, budget).unwrap()
    }

    const NONE: StripCuts = StripCuts {
        ao_tail: 0.0,
        schwarz_skip: 0.0,
    };

    /// With no cut every element is `Σ C_μi C_νa (P|μν)` of the dense tensor, to 1e-12.
    #[test]
    fn the_strips_are_the_transformed_integrals_of_the_domains() {
        let f = fixture();
        let eri = eri3_tensor(Operator::erf(0.5), &f.obs, &f.dfbs).unwrap();
        let mut worst = 0.0f64;
        for (i, strip) in strips(&f, NONE, 1 << 30).iter().enumerate() {
            let funcs = shell_funcs(&f.dfbs, &f.shells[i]);
            assert_eq!(strip.dim(), (funcs.len(), f.c_vir.ncols()));
            for (r, &p) in funcs.iter().enumerate() {
                let half = f.c_occ.column(i).dot(&eri.index_axis(Axis(0), p));
                let row = half.dot(&f.c_vir);
                for (a, v) in row.iter().enumerate() {
                    worst = worst.max((strip[(r, a)] - v).abs());
                }
            }
        }
        assert!(worst < 1e-12, "largest element difference {worst:e}");
    }

    /// Every occupied reads all virtual coefficients on all shells: one copy of them is held,
    /// not one per occupied (a (nao, nv) block each, 1.3 GB at C48).
    #[test]
    fn the_occupieds_share_one_copy_of_the_virtual_coefficients() {
        let f = fixture();
        let inp = FitStripInputs {
            op: Operator::erf(0.5),
            obs: &f.obs,
            dfbs: &f.dfbs,
            c_occ: &f.c_occ,
            c_vir: &f.c_vir,
            shells: &f.shells,
        };
        let (_, stats) = fit_strips_counted(&inp, NONE, 1 << 30).unwrap();
        assert!(f.c_occ.ncols() > 1);
        assert_eq!(
            stats.aux_major_coeff_bytes,
            8 * f.c_vir.len(),
            "bytes of the virtual blocks held"
        );
    }

    /// The same bits on one thread and four, and at a budget that runs the tasks one at a time.
    #[test]
    fn the_strips_have_the_same_bits_at_any_thread_count_and_budget() {
        let f = fixture();
        let run = |threads: usize, budget: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| strips(&f, NONE, budget))
        };
        let base = run(1, 1 << 30);
        for (threads, budget) in [(4, 1 << 30), (4, 1)] {
            assert_eq!(
                base,
                run(threads, budget),
                "{threads} threads, {budget} bytes"
            );
        }
    }
}
