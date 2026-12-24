//! Spin-blocked unrestricted MP2, MP3 and `W` matrices of the OP-MP3 family,
//! from tensor stores.
//!
//! The doubles amplitudes are held in three spin blocks: αα `(i<j, a<b)`, ββ
//! `(I<J, A<B)` and αβ `(iJ, aB)` (α first)
//! ([`SpinPair`](ferric_tensors::contract::spin_ladder::SpinPair)). With
//! `D = ε_i + ε_j − ε_a − ε_b`,
//!
//! ```text
//! T1 = K / D,   K^σσ_ijab = (ia|jb) − (ib|ja),   K^αβ_iJaB = (ia|JB)
//! R  = the MP3 doubles residual of T1 (below),   c^(2) = R / D
//! E2 = ¼ Σ T1_aa K_aa + ¼ Σ T1_bb K_bb + Σ T1_ab K_ab
//! E3 = ¼ Σ T1_aa R_aa + ¼ Σ T1_bb R_bb + Σ T1_ab R_ab
//! ```
//!
//! so `E2` and `E3` come out per channel: the αα + ββ sum is the same-spin
//! part and αβ the opposite-spin part. `¼ Σ` over a full same-spin block is
//! the plain sum over its strict pairs.
//!
//! # Residual
//!
//! In spin orbitals (canonical or semicanonical, doubles only),
//!
//! ```text
//! R_ijab = ½ Σ_cd ⟨ab‖cd⟩ c_ijcd + ½ Σ_kl ⟨kl‖ij⟩ c_klab
//!        + P(ij) P(ab) Σ_kc ⟨kb‖cj⟩ c_ikac
//! ```
//!
//! with `P(ij)P(ab) X = X_ijab − X_jiab − X_ijba + X_jiba`. Lower case is α,
//! upper case β; `t` is `T1`, `(pq|rs)` chemist:
//!
//! ```text
//! αα:  Σ_cd (ac|bd) t_ijcd + Σ_kl (ki|lj) t_klab + P(ij)P(ab) X_iajb
//!      X_iajb = Σ_kc M^α_kc,jb t^αα_ikac + Σ_KC (KC|jb) t^αβ_iKaC
//! ββ:  the same with α ↔ β; its mixed ring is Σ_kc (kc|JB) t^αβ_kIcA
//! αβ:  Σ_cD (ac|BD) t_iJcD + Σ_kL (ki|LJ) t_kLaB
//!      + Σ_kc (kc|JB) t^αα_ikac + Σ_KC M^β_KC,JB t^αβ_iKaC
//!      + Σ_kc M^α_ia,kc t^αβ_kJcB + Σ_KC (ia|KC) t^ββ_JKBC
//!      − Σ_kC (ki|BC) t^αβ_kJaC − Σ_Kc (KJ|ac) t^αβ_iKcB
//! M^σ_kc,jb = (kc|jb) − (kj|bc)
//! ```
//!
//! The rings run over one occupied `k` of spin `σ` at a time (`ring_sweep`).
//! With `τ` the other spin and the three kernels `M^σ_k`, `g_k = (kc|JB)` and
//! `J_k = (ki|BC)`, that `k` contributes five products, and the two spins
//! together give every term above. Proof of the block formulas:
//! `scripts/ump3_spin_blocks_sympy.py`; derivation:
//! `book/src/10-mp2/09-mp3.md#mp3-spin-blocked-unrestricted-mp3`.
//!
//! # References
//!
//! RHF (α = β), UHF, and ROHF/ROKS. An ROHF reference is semicanonicalized on
//! its spin Fock matrices first ([`ferric_scf::semicanonical::unrestricted_reference`]),
//! and the energy is doubles-only: the non-Brillouin singles `Σ |f_ia|²/(ε_i−ε_a)`
//! are not included. `frozen_core` drops the lowest spatial orbitals of each spin.
//!
//! # Integrals
//!
//! [`UMp3Eri::Ri`](crate::u_mp3::UMp3Eri::Ri) (metric RI of `op`) or
//! [`UMp3Eri::Exact`](crate::u_mp3::UMp3Eri::Exact) (four-centre AO integrals,
//! [`crate::exact_mo`]). Both run the same code ([`crate::u_mp3_eri`]).
//!
//! # Memory
//!
//! `T1` per block and `B_vv` per spin are stores
//! ([`ferric_tensors::store`]), decided together with, for the `W` matrices,
//! `R` and its pp ladders. With exact integrals the AO tensor takes the place of
//! `B_vv` (in memory, on disk or recomputed), and the MO blocks with at most two
//! virtuals are stores too. Energies alone keep neither: each block of the pp
//! ladder is overlapped with `T1` as it is formed, and the other terms a panel
//! of occupied pairs at a time. The widths are a function of the shape and the
//! budget ([`crate::third_order`]), so memory, disk and recompute give the same
//! bits, at any thread count. The whole call is pre-flighted before the first
//! large allocation, and the peak it checks is the one it charges to the
//! shared pool ([`u_mp3_plan`](crate::u_mp3::u_mp3_plan)).

use crate::ao_eri::AoEri;
use crate::exact_mo::{mo_pass_elems, mo_setup_elems, mo_store_dims, ExactIntegrals, MO_LABELS};
use crate::opmp3::{WChannels, WMatrices};
use crate::opmp3_reference::occupations;
use crate::rimp2::active_occ;
use crate::third_order::{
    decide_run_beside, decide_third_order, recompute_elems, ring_batch, setup_elems,
    third_order_widths, Extents, Output, ThirdOrderJob, Widths,
};
use crate::u_mp3_eri::{Integrals, Space, SpinIdx, SpinOrbitals, ALPHA, BETA, VV_SPIN_LABELS};
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::memory::pool::Reservation;
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::{PreparedAux, ScfResult, Spin};
use ferric_tensors::contract::panels::{form_rows, gemm_acc};
use ferric_tensors::contract::rings::{last_first, strict_slab, Fixed, SlabPanel, StrictPanel};
use ferric_tensors::contract::spin_ladder::{
    hole_ladder_panel_into, hole_matrix, spin_ladder, spin_ladder_block_elems, spin_ladder_into,
    LadderOut, SpinLadder, SpinPair,
};
use ferric_tensors::grid::{Grid, MIN_FREE_EXTENT};
use ferric_tensors::store::{placed, PanelStore, Residency, StoragePolicy, StoreWant, Tier};
use ndarray::{s, Array2, Array4, ArrayView2};
use rayon::prelude::*;

/// Which integrals the driver uses.
#[derive(Debug, Clone, Copy)]
pub enum UMp3Eri<'a> {
    /// Coulomb-metric RI with this auxiliary basis.
    Ri {
        /// Prepared auxiliary basis.
        aux: &'a PreparedBasis,
    },
    /// Exact four-centre integrals.
    Exact,
}

/// Integral kind recorded on the result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UMp3EriKind {
    /// Coulomb-metric RI.
    Ri,
    /// Exact four-centre integrals.
    Exact,
}

/// Options of [`u_mp3`].
#[derive(Debug, Clone, Default)]
pub struct UMp3Config {
    /// Lowest spatial orbitals of EACH spin left uncorrelated.
    pub frozen_core: usize,
    /// Memory budget in bytes (`None` = the resolved process budget).
    pub memory_budget_bytes: Option<usize>,
}

/// Doubles tensors in the three spin blocks, every index run in full.
#[derive(Debug, Clone)]
pub struct SpinBlockedDoubles {
    /// αα block `[i, j, a, b]`, antisymmetric in `ij` and in `ab`.
    pub aa: Array4<f64>,
    /// ββ block `[I, J, A, B]`, antisymmetric in `IJ` and in `AB`.
    pub bb: Array4<f64>,
    /// αβ block `[i, J, a, B]` (α occupied, β occupied, α virtual, β virtual).
    pub ab: Array4<f64>,
}

/// An energy split by spin channel (Hartree).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UMp3Channels {
    /// αα same-spin part.
    pub aa: f64,
    /// ββ same-spin part.
    pub bb: f64,
    /// αβ opposite-spin part.
    pub ab: f64,
}

impl UMp3Channels {
    /// Same-spin part, `aa + bb`.
    pub fn same_spin(&self) -> f64 {
        self.aa + self.bb
    }

    /// Opposite-spin part, `ab`.
    pub fn opposite_spin(&self) -> f64 {
        self.ab
    }

    /// `aa + bb + ab`.
    pub fn total(&self) -> f64 {
        self.aa + self.bb + self.ab
    }
}

/// Active orbital counts of a [`u_mp3`] run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UMp3Dims {
    /// Active α occupied.
    pub no_a: usize,
    /// Active β occupied.
    pub no_b: usize,
    /// α virtual.
    pub nv_a: usize,
    /// β virtual.
    pub nv_b: usize,
    /// Basis functions.
    pub nbas: usize,
    /// Auxiliary functions (0 for exact integrals).
    pub naux: usize,
    /// Spatial orbitals frozen in each spin.
    pub frozen_core: usize,
}

/// Result of [`u_mp3`]: the channel energies of a run.
#[derive(Debug, Clone)]
#[must_use]
pub struct UMp3Result {
    /// Reference SCF energy (Hartree).
    pub e_ref: f64,
    /// Second-order correlation energy by channel.
    pub e2: UMp3Channels,
    /// Third-order correlation increment by channel.
    pub e3: UMp3Channels,
    /// `e_ref + (e2 + e3)`, exactly [`UMp3Result::e_corr`] on the reference.
    pub e_total: f64,
    /// Orbital counts.
    pub dims: UMp3Dims,
    /// Integrals used.
    pub eri: UMp3EriKind,
    /// Bytes the call pre-flighted and charged at its peak.
    pub peak_bytes: usize,
}

impl UMp3Result {
    /// `e2 + e3` (Hartree).
    pub fn e_corr(&self) -> f64 {
        self.e2.total() + self.e3.total()
    }
}

impl std::fmt::Display for UMp3Result {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "U-MP3 total: {:.10} Ha (MP2: {:.10}, MP3: {:.10})",
            self.e_total,
            self.e2.total(),
            self.e3.total()
        )
    }
}

/// Result of [`u_mp3_w`]: the `W` matrices and the channel energies, their
/// traces.
#[derive(Debug, Clone)]
#[must_use]
pub struct UMp3W {
    /// `W^(2)` and `W^(3)` per spin and channel.
    pub w: WMatrices,
    /// Second-order energy by channel.
    pub e2: UMp3Channels,
    /// Third-order energy by channel.
    pub e3: UMp3Channels,
    /// Orbital counts.
    pub dims: UMp3Dims,
    /// Bytes the call pre-flighted and charged at its peak.
    pub peak_bytes: usize,
}

/// The integrals and amplitudes of a run as dense spin blocks
/// ([`u_mp3_doubles`]).
///
/// Not `Clone`: it holds a pool reservation for the nine tensors (see
/// [`crate::u_rimp2::UMp2Amplitudes`] for why a clone cannot carry one).
#[derive(Debug)]
#[must_use]
pub struct UMp3Doubles {
    /// `⟨ij‖ab⟩` (αα, ββ) and `⟨iJ|aB⟩ = (ia|JB)` (αβ).
    pub ints: SpinBlockedDoubles,
    /// First-order amplitudes `c^(1) = K / D`.
    pub c1: SpinBlockedDoubles,
    /// Second-order amplitudes `c^(2) = R / D`.
    pub c2: SpinBlockedDoubles,
    _charge: Reservation,
}

/// One spin's active orbitals from full MO coefficients and energies.
pub(crate) fn spin_orbitals(
    c: &ndarray::Array2<f64>,
    eps: &[f64],
    nocc: usize,
    frozen_core: usize,
) -> Result<SpinOrbitals, FerricError> {
    let first = nocc - active_occ(nocc, frozen_core)?;
    let c = &*ferric_core::orbitals::retained_mos(c)?;
    let nmo = c.ncols();
    if eps.len() < nmo || nocc > nmo {
        return Err(FerricError::General(format!(
            "u_mp3: {} orbital energies and {nmo} MOs for {nocc} occupied",
            eps.len()
        )));
    }
    Ok(SpinOrbitals {
        c_occ: c.slice(ndarray::s![.., first..nocc]).to_owned(),
        c_vir: c.slice(ndarray::s![.., nocc..]).to_owned(),
        e_occ: eps[first..nocc].to_vec(),
        e_vir: eps[nocc..nmo].to_vec(),
    })
}

/// α and β active orbitals of the reference (ROHF semicanonicalized).
fn reference_orbitals(
    mol: &Molecule,
    scf: &ScfResult,
    frozen_core: usize,
) -> Result<[SpinOrbitals; 2], FerricError> {
    ferric_scf::occupations::check_perturbative_reference(mol, scf, frozen_core, "MP3")?;
    let (na, nb) = occupations(mol)?;
    if matches!(scf.spin, Spin::Restricted) {
        if na != nb {
            return Err(FerricError::General(format!(
                "u_mp3: a restricted (RHF) reference needs a singlet, got multiplicity {}",
                mol.multiplicity
            )));
        }
        let o = spin_orbitals(scf.mos_r(), scf.eps_r(), na, frozen_core)?;
        return Ok([o.clone(), o]);
    }
    let view = ferric_scf::semicanonical::unrestricted_reference(mol, scf)?;
    Ok([
        spin_orbitals(view.mos_a(), view.eps_a(), na, frozen_core)?,
        spin_orbitals(view.mos_b(), view.eps_b(), nb, frozen_core)?,
    ])
}

/// The spin blocks in store order: their spins and their name.
const BLOCKS: [(SpinIdx, SpinIdx); 3] = [(ALPHA, ALPHA), (BETA, BETA), (ALPHA, BETA)];
/// The αβ entry of [`BLOCKS`].
const AB: usize = 2;

const T1_LABELS: [&str; 3] = ["T1 aa (i<j)x(a<b)", "T1 bb (i<j)x(a<b)", "T1 ab (iJ)x(aB)"];
const R_LABELS: [&str; 3] = [
    "residual R aa (i<j)x(a<b)",
    "residual R bb (i<j)x(a<b)",
    "residual R ab (iJ)x(aB)",
];
const Z_LABELS: [&str; 3] = [
    "pp ladder Z aa, rows (a<b)",
    "pp ladder Z bb, rows (a<b)",
    "pp ladder Z ab, rows (B,a)",
];

/// A spin-blocked run as the planner sees it.
#[derive(Debug, Clone, Copy)]
struct OpenJob {
    dims: UMp3Dims,
    exact: bool,
    output: Output,
}

/// Where the stores of a run live, in the order of `BLOCKS` and per spin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UMp3Tiers {
    /// `T1` per block (memory or disk).
    pub t1: [Tier; 3],
    /// `R` per block (memory or disk); unused for energies alone.
    pub r: [Tier; 3],
    /// The pp ladders kept while `R` is formed in panels (memory or disk).
    pub z: [Tier; 3],
    /// `B_vv` per spin; unused with exact integrals.
    pub b_vv: [Tier; 2],
    /// With exact integrals, `(kc|jb)` for the spins aa, ab, ba, bb of `k` and
    /// `j`, then `(kj|bc)` for those of `k` and `b` (memory or disk).
    pub mo: [Tier; 8],
    /// The AO tensor of exact integrals.
    pub ao: Tier,
}

impl UMp3Tiers {
    /// Every store at `tier` (amplitudes that would be recomputed: on disk).
    pub fn all(tier: Tier) -> Self {
        let kept = if tier == Tier::Recompute {
            Tier::Disk
        } else {
            tier
        };
        UMp3Tiers {
            t1: [kept; 3],
            r: [kept; 3],
            z: [kept; 3],
            b_vv: [tier; 2],
            mo: [kept; 8],
            ao: tier,
        }
    }
}

impl OpenJob {
    fn no(&self) -> [usize; 2] {
        [self.dims.no_a, self.dims.no_b]
    }

    fn nv(&self) -> [usize; 2] {
        [self.dims.nv_a, self.dims.nv_b]
    }

    fn pair(&self, q: usize) -> SpinPair {
        let (no, nv) = (self.no(), self.nv());
        match q {
            AB => SpinPair::Mixed { no, nv },
            s => SpinPair::Same {
                no: no[s],
                nv: nv[s],
            },
        }
    }

    fn occ(&self) -> usize {
        self.dims.no_a.max(self.dims.no_b)
    }

    fn name(&self) -> &'static str {
        match self.output {
            Output::Energies => "U-MP3",
            Output::W => "U-MP3 + W matrices",
        }
    }

    /// Whether the pp ladders are stores of their own.
    fn keeps_z(&self, w: Widths) -> bool {
        self.output == Output::W && w.r_in_panels(self.occ())
    }

    /// The tiers of this run's stores from those of its plan's wants (missing
    /// ones in memory): `T1`, then `R` and `Z` where kept, then `B_vv`, or the
    /// MO blocks and the AO tensor.
    fn tiers(&self, w: Widths, tiers: &[Tier]) -> UMp3Tiers {
        let mut left = tiers.iter().copied();
        let mut next = |used: bool| {
            if used {
                left.next().unwrap_or(Tier::Memory)
            } else {
                Tier::Memory
            }
        };
        let (keeps_r, keeps_z) = (self.output == Output::W, self.keeps_z(w));
        UMp3Tiers {
            t1: [0; 3].map(|_| next(true)),
            r: [0; 3].map(|_| next(keeps_r)),
            z: [0; 3].map(|_| next(keeps_z)),
            b_vv: [0; 2].map(|_| next(!self.exact)),
            mo: [0; 8].map(|_| next(self.exact)),
            ao: next(self.exact),
        }
    }

    /// The residual panels of a run, grouped by the sweeps over `k` that form
    /// them: every block in one sweep when none is cut, else one panel of
    /// `r_occ` first indices of one block each. Empty blocks have none.
    fn sweeps(&self, w: Widths) -> Vec<Vec<(usize, (usize, usize))>> {
        let blocks = (0..3).filter(|&q| !self.pair(q).is_empty());
        if !w.r_in_panels(self.occ()) {
            return vec![blocks.map(|q| (q, (0, self.pair(q).first()))).collect()];
        }
        let step = w.r_occ.max(1);
        blocks
            .flat_map(|q| {
                let n = self.pair(q).first();
                (0..n)
                    .step_by(step)
                    .map(move |i| vec![(q, (i, (i + step).min(n)))])
            })
            .filter(|p| self.panel_len(p[0]) > 0)
            .collect()
    }

    /// f64 of a residual panel.
    fn panel_len(&self, (q, (i0, i1)): (usize, (usize, usize))) -> usize {
        let pair = self.pair(q);
        (pair.row_start(i1) - pair.row_start(i0)).saturating_mul(pair.cols())
    }

    /// f64 of the widest residual sweep.
    fn sweep_len(&self, w: Widths) -> usize {
        let len = |s: &Vec<(usize, (usize, usize))>| -> usize {
            s.iter().map(|&p| self.panel_len(p)).sum()
        };
        self.sweeps(w).iter().map(len).max().unwrap_or(0)
    }

    /// f64 of the ring stage beside its residual panels: per spin of `k` the
    /// `J` rows of a batch, the kernels of one `k` with the copy one of them
    /// is formed through, one product (and the block of it a panel's edge cuts),
    /// and the two `T1` slabs.
    fn ring_elems(&self, w: Widths) -> usize {
        let nv = self.nv();
        let slab = nv[0].max(nv[1]).saturating_pow(2);
        let of = |s| self.ring_spin_elems(s, w);
        of(ALPHA)
            .max(of(BETA))
            .saturating_add(slab.saturating_mul(2))
    }

    /// [`ring_elems`](Self::ring_elems) of `k` of spin `s`, without the slabs.
    fn ring_spin_elems(&self, s: SpinIdx, w: Widths) -> usize {
        let (no, nv) = (self.no(), self.nv());
        let ([o, p], [v, u]) = ([no[s], no[1 - s]], [nv[s], nv[1 - s]]);
        let kb = ring_batch(o, &w);
        let batch = kb.saturating_mul(o).saturating_mul(v * v + u * u);
        let kernels = (2 * o * v * v)
            .saturating_add(v * p * u)
            .saturating_add(o * u * u);
        // A residual panel's edge cuts a block of the product, which is then
        // formed whole beside it ([`ring_product`]).
        let in_panels = w.r_in_panels(self.occ());
        let cut = |l: usize, y: usize| match ring_items(l, y) {
            g if in_panels && g.block() > 1 => g.widest(),
            _ => 0,
        };
        // `m` rows, `l` free occupied and `y` virtual indices.
        let product = [(v, o, v), (v, p, u), (u, p, u), (u, o, v), (v, o, u)]
            .map(|(m, l, y)| m * y * (l + cut(l, y)))
            .into_iter()
            .max()
            .unwrap_or(0);
        batch.saturating_add(kernels).saturating_add(product)
    }
}

impl ThirdOrderJob for OpenJob {
    fn extents(&self) -> Extents {
        let pairs = |q| self.pair(q).cols();
        Extents {
            pairs: pairs(0).max(pairs(1)).max(pairs(AB)),
            nv: self.dims.nv_a.max(self.dims.nv_b),
            // Exact integrals: `ao_rows` cuts the AO tensor and `vv_rows` the
            // virtuals, of which there are fewer.
            naux: if self.exact {
                self.dims.nbas
            } else {
                self.dims.naux
            },
            t1_rows: (0..3).map(|q| self.pair(q).rows()).max().unwrap_or(0),
            occ: self.occ(),
        }
    }

    /// A store is charged for the whole run, so a stage that ends before a
    /// store exists is credited its charge, as in
    /// [`crate::opmp3_closed_shell::cs_opmp3_memory_plan`]. Excluded: O(n)
    /// vectors, the per-thread half-transforms of the RI setup, the BLAS's own
    /// packing buffers and an ROHF reference's semicanonical copy.
    fn plan(&self, w: Widths, budget_bytes: usize, tiers: &[Tier]) -> (MemoryPlan, Vec<StoreWant>) {
        let UMp3Dims { nbas, naux, .. } = self.dims;
        let (no, nv) = (self.no(), self.nv());
        let keeps_r = self.output == Output::W;
        let in_panels = w.r_in_panels(self.occ());
        let at = self.tiers(w, tiers);
        let source = if self.exact { "Exact" } else { "Ri" };
        let mut plan = MemoryPlan::with_budget_bytes(
            budget_bytes,
            format!(
                "{} ({source} integrals; occ {}a/{}b, vir {}a/{}b, nbas {nbas}, naux {naux}; pp \
                 ladder panel {} pairs, B_vv panel {} rows, T1 panel {} rows, residual panel {} \
                 of {}, ring k batch {}, AO rows {})",
                self.name(),
                no[0],
                no[1],
                nv[0],
                nv[1],
                w.pp_rows,
                w.vv_rows,
                w.t1_rows,
                w.r_occ,
                self.occ(),
                w.k_batch,
                w.ao_rows,
            ),
        );
        let want = |label: &str, q: usize, panel: usize| {
            let p = self.pair(q);
            StoreWant::new(label, p.rows(), p.cols(), panel.clamp(1, p.rows().max(1)))
        };
        let t1: Vec<StoreWant> = (0..3).map(|q| want(T1_LABELS[q], q, w.t1_rows)).collect();
        let mut r = Vec::new();
        if keeps_r {
            r.extend((0..3).map(|q| want(R_LABELS[q], q, 1)));
            r.iter_mut().for_each(|r| r.movable = in_panels);
        }
        let mut z = Vec::new();
        if self.keeps_z(w) {
            z.extend((0..3).map(|q| {
                let p = self.pair(q);
                let panel = SpinLadder::panel_rows(p);
                StoreWant::new(Z_LABELS[q], p.cols(), p.rows(), panel)
            }));
        }
        let mut vv = Vec::new();
        if self.exact {
            vv.extend(MO_LABELS.iter().enumerate().map(|(i, label)| {
                let (rows, cols) = mo_store_dims(i, no, nv);
                StoreWant::new(*label, rows, cols, 1)
            }));
            vv.push(AoEri::want(nbas, w.ao_rows));
        } else {
            vv.extend(nv.iter().zip(VV_SPIN_LABELS).map(|(&v, label)| {
                StoreWant::new(label, naux, v.saturating_mul(v), w.vv_rows).recomputable()
            }));
        }
        let charge = |wants: &[StoreWant], at: &[Tier]| -> usize {
            wants.iter().zip(at).map(|(w, &t)| w.charged_elems(t)).sum()
        };
        let t1_charge = charge(&t1, &at.t1);
        let r_charge = charge(&r, &at.r);
        let rz_charge = r_charge.saturating_add(charge(&z, &at.z));

        let mos = no[0] + nv[0] + no[1] + nv[1];
        plan.reserve(
            "MO coefficients (active occupied + virtual, both spins)",
            nbas.saturating_mul(mos),
            Lifetime::Resident,
        );
        if self.exact {
            let images = BLOCKS.map(|(s, t)| no[s].saturating_mul(no[t]).saturating_pow(2));
            plan.reserve(
                "exact (ik|jl) of every spin block",
                images.into_iter().sum(),
                Lifetime::Resident,
            );
            plan.reserve(
                "exact integrals: the transform of the blocks (kc|jb), (kj|bc) and (ik|jl), \
                 less the stores not yet formed",
                mo_setup_elems(nbas, no, nv).saturating_sub(t1_charge.saturating_add(rz_charge)),
                Lifetime::Transient,
            );
        } else {
            let spins = [0, 1].map(|s| (no[s], nv[s], at.b_vv[s]));
            let oo_ov: usize = (0..2).map(|s| no[s].saturating_mul(no[s] + nv[s])).sum();
            plan.reserve(
                "dressed RI factors B_oo + B_ov, both spins",
                naux.saturating_mul(oo_ov),
                Lifetime::Resident,
            );
            let mut unborn = t1_charge.saturating_add(rz_charge);
            let producer = recompute_elems(&spins, (nbas, naux), w);
            if producer > 0 {
                plan.reserve(
                    "B_vv recomputed per read: L^-1, one AO block (P|mn), a chunk of MO rows \
                     and the dressed panels",
                    producer,
                    Lifetime::Resident,
                );
                unborn = unborn.saturating_add(producer);
            }
            for (want, &t) in vv.iter().zip(&at.b_vv) {
                if t == Tier::Disk {
                    unborn = unborn.saturating_add(want.charged_elems(t));
                }
            }
            plan.reserve(
                "RI setup: metric and its Cholesky factor, then L^-1 + AO rows (P|mn) + a chunk \
                 of MO rows (+ the B_vv rows being built), less the stores not yet formed",
                naux.saturating_pow(2)
                    .saturating_mul(3)
                    .max(setup_elems(&spins, (nbas, naux), w))
                    .saturating_sub(unborn),
                Lifetime::Transient,
            );
        }
        // The rows of one fixed occupied index, and the integrals they come
        // from, of the widest block.
        let row = |s: usize, t: usize| {
            let out = nv[s].saturating_mul(no[t]).saturating_mul(nv[t]);
            out.saturating_mul(2)
        };
        let rows = row(0, 0).max(row(1, 1)).max(row(0, 1)).max(row(1, 0));
        let widest_ov = (0..2).map(|s| no[s].saturating_mul(nv[s])).max();
        let more = widest_ov.unwrap_or(0).saturating_mul(nv[0].max(nv[1]));
        plan.reserve(
            if keeps_r {
                "T1 and W^(2): per-k (kc|jb), its pair rows and the T1 rows, less the stores not \
                 yet formed"
            } else {
                "T1: per-k (kc|jb) and its pair rows, less the stores not yet formed"
            },
            rows.saturating_add(more).saturating_sub(rz_charge),
            Lifetime::Transient,
        );
        let panel = if keeps_r && !in_panels {
            0 // formed in place
        } else {
            match (keeps_r, at.r) {
                (true, [Tier::Memory, Tier::Memory, Tier::Memory]) => 0,
                _ => self.sweep_len(w),
            }
        };
        let ladder = |q: usize| {
            let (s, t) = BLOCKS[q];
            let block = spin_ladder_block_elems(self.pair(q), w.pp_rows);
            if self.exact && !self.pair(q).is_empty() {
                // A panel of (ac|bd) is formed while the W panel is alive.
                let rest: [(usize, &[_]); 1] = [(nv[s], &[(nv[s], nv[t])])];
                let panel = mo_pass_elems(nbas, w.vv_rows.min(nv[t]), &rest, true);
                block.saturating_add(panel)
            } else {
                block
            }
        };
        // The ladders come before any residual panel, except those added into
        // a residual kept whole.
        let unborn = if keeps_r && !in_panels { 0 } else { r_charge };
        plan.reserve(
            "pp ladders: one W panel and its rows (before R when it is formed in panels)",
            ladder(0)
                .max(ladder(1))
                .max(ladder(AB))
                .saturating_sub(unborn),
            Lifetime::Transient,
        );
        let hole = |(s, t): (usize, usize)| {
            let n = no[s].saturating_mul(no[t]).saturating_pow(2);
            n.saturating_mul(2)
        };
        plan.reserve(
            "R panels + hh ladder (ik|jl): GEMM image and its pair copy",
            panel.saturating_add(BLOCKS.map(hole).into_iter().max().unwrap_or(0)),
            Lifetime::Transient,
        );
        plan.reserve(
            "R panels + rings: J of one k batch, the kernels of one k, one product, two T1 slabs",
            panel.saturating_add(self.ring_elems(w)),
            Lifetime::Transient,
        );
        if keeps_r {
            plan.reserve(
                "W^(3): per-k (kc|jb), its pair rows and the R rows",
                rows.saturating_add(more),
                Lifetime::Transient,
            );
        }
        let wants = t1.into_iter().chain(r).chain(z).chain(vv).collect();
        (plan, wants)
    }

    fn disk_traffic(&self, w: Widths) -> usize {
        let nv = self.nv();
        let occ = self.occ();
        let r_panels = occ.div_ceil(w.r_occ.max(1));
        let len: usize = (0..3).map(|q| self.pair(q).len()).sum();
        let b_vv = |v: usize| self.dims.naux.saturating_mul(v.saturating_mul(v));
        let blocks = |q: usize| self.pair(q).cols().div_ceil(w.pp_rows.max(1));
        // Per ladder block: its factors and its amplitudes. Exact integrals: the
        // AO tensor once per panel of `a`, whatever the block.
        let ladders: usize = (0..3)
            .map(|q| {
                let (s, t) = BLOCKS[q];
                let source = if self.exact {
                    let passes = nv[t].div_ceil(w.vv_rows.max(1));
                    passes.saturating_mul(self.dims.nbas.saturating_pow(4))
                } else if s == t {
                    blocks(q).saturating_mul(b_vv(nv[s]))
                } else {
                    blocks(q).saturating_mul(b_vv(nv[0]).saturating_add(b_vv(nv[1])))
                };
                source.saturating_add(blocks(q).saturating_mul(self.pair(q).len()))
            })
            .sum();
        // J of both spins of k from each factor, per residual panel; or the MO
        // blocks of exact integrals, whatever the batch.
        let rings = if self.exact {
            let len = |i| {
                let (rows, cols) = mo_store_dims(i, self.no(), nv);
                rows.saturating_mul(cols)
            };
            r_panels.saturating_mul((0..MO_LABELS.len()).map(len).sum())
        } else {
            (2 * r_panels * occ.div_ceil(ring_batch(occ, &w)))
                .saturating_mul(b_vv(nv[0]).saturating_add(b_vv(nv[1])))
        };
        let t1 = len.saturating_mul(3 + 2 * r_panels);
        let r_and_z = if self.keeps_z(w) {
            len.saturating_mul(3 + 1 + r_panels)
        } else {
            0
        };
        ladders
            .saturating_add(rings)
            .saturating_add(t1)
            .saturating_add(r_and_z)
    }
}

/// The widths and the memory plan, stores included, of a spin-blocked run at
/// `dims` under `budget_bytes` and `policy`, with `disk_free` scratch bytes
/// (`None`: ample). `plan.check()` refuses only when even every store out of
/// memory at the narrowest widths does not fit.
pub fn u_mp3_plan(
    dims: UMp3Dims,
    eri: UMp3EriKind,
    output: Output,
    budget_bytes: usize,
    (policy, disk_free): (StoragePolicy, Option<u64>),
) -> (Widths, MemoryPlan) {
    let job = OpenJob {
        dims,
        exact: eri == UMp3EriKind::Exact,
        output,
    };
    let w = third_order_widths(&job, budget_bytes);
    let on = (policy, disk_free);
    let (plan, _) = decide_third_order(&job, w, budget_bytes, on, &mut |_, _| {});
    (w, plan)
}

/// [`u_mp3`]'s admission from the molecule and the basis sizes alone, for a
/// driver to call BEFORE the reference SCF, so that a refusal comes before it
/// and not after. The orbital counts are the electron counts of `mol` and its
/// multiplicity less `frozen_core`, and every basis function counts as an
/// orbital (a linearly dependent basis drops some, so this can refuse a run
/// the post-SCF check admits, never the reverse). `naux` is not read for
/// `exact`.
///
/// # Errors
///
/// An inconsistent electron count, a frozen core that leaves nothing to
/// correlate, or a budget below the narrowest plan ([`u_mp3_plan`]).
pub fn u_mp3_preflight(
    mol: &Molecule,
    nbas: usize,
    naux: usize,
    frozen_core: usize,
    exact: bool,
    budget_bytes: usize,
) -> Result<(), FerricError> {
    let spaces = ferric_core::orbitals::OrbitalSpaces::unrestricted(mol, [nbas; 2], frozen_core)?;
    let [a, b] = spaces.alpha_beta()?;
    let dims = UMp3Dims {
        no_a: a.nocc,
        no_b: b.nocc,
        nv_a: a.nvir,
        nv_b: b.nvir,
        nbas,
        naux: if exact { 0 } else { naux },
        frozen_core,
    };
    let kind = if exact {
        UMp3EriKind::Exact
    } else {
        UMp3EriKind::Ri
    };
    let policy = ferric_tensors::store::storage_policy().unwrap_or(StoragePolicy::Auto);
    let (_, plan) = u_mp3_plan(dims, kind, Output::Energies, budget_bytes, (policy, None));
    plan.check()
}

/// `Σ_c x_c y_c` per row of `cols`, the rows in parallel and summed in order.
fn rows_dot(cols: usize, x: &[f64], y: &[f64]) -> f64 {
    let rows: Vec<f64> = x
        .par_chunks(cols.max(1))
        .zip(y.par_chunks(cols.max(1)))
        .map(|(x, y)| x.iter().zip(y).map(|(a, b)| a * b).sum())
        .collect();
    rows.iter().sum()
}

/// The `strict(n)` index of the pair `lo < hi`.
fn strict_index(lo: usize, hi: usize, n: usize) -> usize {
    SpinPair::Same { no: n, nv: 0 }.row_start(lo) + hi - lo - 1
}

/// A residual panel of one spin block.
enum Panel<'r> {
    Same(SpinIdx, StrictPanel<'r>),
    Mixed(SlabPanel<'r>),
}

/// The blocks of the free occupied indices `l` of a ring product with `ny`
/// virtual ones each.
fn ring_items(nl: usize, ny: usize) -> Grid {
    Grid::of_items(nl, ny, MIN_FREE_EXTENT)
}

/// The ring product `t · kern[:, (l, y)]` over the free indices `l0..l1`,
/// `ny` the extent of `y`, in the GEMMs of the whole product
/// ([`Grid::gemm_cols_of`]).
pub(crate) fn ring_product(
    t: ArrayView2<'_, f64>,
    kern: &Array2<f64>,
    ny: usize,
    (l0, l1): (usize, usize),
) -> Array2<f64> {
    let mut x = Array2::zeros((t.nrows(), (l1 - l0) * ny));
    let items = ring_items(kern.ncols() / ny.max(1), ny);
    let cols = Grid::new(kern.ncols(), items.block() * ny);
    cols.gemm_cols_of(l0 * ny, 1.0, &t, &kern.view(), 0.0, x.view_mut());
    x
}

/// Add `X_i = t · kern`, a same-spin ring of spin `s` at fixed `i`, to its
/// panels (`P(ij)P(ab)` applied).
fn add_same(
    panels: &mut [Panel<'_>],
    (s, i): (SpinIdx, usize),
    t: ArrayView2<'_, f64>,
    kern: &Array2<f64>,
) {
    for p in panels.iter_mut() {
        let Panel::Same(spin, p) = p else { continue };
        if *spin != s {
            continue;
        }
        if let Some(l) = p.columns_of(i) {
            let x = ring_product(t, kern, p.nv, l);
            p.add(i, l.0, x.view());
        }
    }
}

/// Add `f · t · kern` to the αβ panels: the occupied index `fixed` of its spin
/// is held, `t`'s row index is a virtual of spin `x`, and `kern`'s columns are
/// the other occupied and the other virtual index.
fn add_mixed(
    panels: &mut [Panel<'_>],
    fixed: (SpinIdx, usize),
    (x, f): (SpinIdx, f64),
    t: ArrayView2<'_, f64>,
    kern: &Array2<f64>,
) {
    let at = match fixed {
        (ALPHA, i) => Fixed::First(i),
        (_, j) => Fixed::Second(j),
    };
    for p in panels.iter_mut() {
        let Panel::Mixed(p) = p else { continue };
        let ny = if x == ALPHA { p.nv.1 } else { p.nv.0 };
        if let Some(l) = p.columns_of(at) {
            let src = ring_product(t, kern, ny, l);
            p.add(at, x == BETA, f, src.view());
        }
    }
}

/// The kernels of one `k` of spin `σ` (`τ` the other spin), each `[c, (l y)]`.
struct RingKernels {
    /// `(kc|jb) − (kj|bc)`, all of spin `σ`.
    m: Option<Array2<f64>>,
    /// `(kc|JB)`, `J, B` of spin `τ`.
    g: Option<Array2<f64>>,
    /// `(ki|BC)` as `[C, (i B)]`, `B, C` of spin `τ`.
    j: Option<Array2<f64>>,
}

/// Which residual blocks the panels of a sweep hold, for `k` of spin `σ`.
#[derive(Clone, Copy)]
struct RingNeeds {
    /// A panel of `X^σσ`.
    same_s: bool,
    /// A panel of `X^ττ`.
    same_t: bool,
    /// A panel of `R^στ`.
    mixed: bool,
}

impl RingNeeds {
    fn of(panels: &[Panel<'_>], s: SpinIdx) -> Self {
        let same = |spin| {
            let is = |p: &Panel<'_>| matches!(p, Panel::Same(x, _) if *x == spin);
            panels.iter().any(is)
        };
        RingNeeds {
            same_s: same(s),
            same_t: same(1 - s),
            mixed: panels.iter().any(|p| matches!(p, Panel::Mixed(_))),
        }
    }

    /// Whether the kernels `M_k` are needed.
    fn m(self) -> bool {
        self.same_s || self.mixed
    }

    /// Whether the kernels `g_k` are needed.
    fn g(self) -> bool {
        self.same_t || self.mixed
    }
}

/// The rings of one `k` of spin `s` with `T^σσ`, `t1` its block over `(no, nv)`
/// orbitals; `buf` and `slab` are scratch.
fn add_same_spin_rings(
    (t1, dims): (&PanelStore, (usize, usize)),
    (s, k): (SpinIdx, usize),
    (kern, need): (&RingKernels, RingNeeds),
    (buf, slab): (&mut Vec<f64>, &mut Array2<f64>),
    panels: &mut [Panel<'_>],
) -> Result<(), FerricError> {
    for i in 0..dims.0 {
        if !strict_slab(t1, dims, (i, k), buf, slab)? {
            continue;
        }
        if let Some(m) = kern.m.as_ref().filter(|_| need.same_s) {
            add_same(panels, (s, i), slab.view(), m);
        }
        if let Some(g) = kern.g.as_ref().filter(|_| need.mixed) {
            add_mixed(panels, (s, i), (s, 1.0), slab.view(), g);
        }
    }
    Ok(())
}

/// The rings of one `k` of spin `s` with `T^στ`, `t1` its block over the
/// orbitals `(no, nv)` of both spins; `buf` is scratch.
fn add_mixed_spin_rings(
    (t1, no, nv): (&PanelStore, [usize; 2], [usize; 2]),
    (s, k): (SpinIdx, usize),
    (kern, need): (&RingKernels, RingNeeds),
    buf: &mut Vec<f64>,
    panels: &mut [Panel<'_>],
) -> Result<(), FerricError> {
    let t = 1 - s;
    for j in 0..no[t] {
        let row = if s == ALPHA {
            k * no[1] + j
        } else {
            j * no[1] + k
        };
        t1.with_rows(row, 1, buf, |v| {
            let v = v
                .into_shape_with_order((nv[0], nv[1]))
                .expect("one row is one slab");
            // [c, C]: the virtual of k's spin first.
            let v = if s == ALPHA { v } else { v.reversed_axes() };
            if let Some(g) = kern.g.as_ref().filter(|_| need.same_t) {
                add_same(panels, (t, j), v.t(), g);
            }
            if let Some(m) = kern.m.as_ref().filter(|_| need.mixed) {
                add_mixed(panels, (t, j), (t, 1.0), v.t(), m);
            }
            if let Some(jx) = &kern.j {
                add_mixed(panels, (t, j), (s, -1.0), v, jx);
            }
        })?;
    }
    Ok(())
}

/// What divides a row of a spin block by `D = ε_i + ε_j − ε_a − ε_b`.
#[derive(Clone, Copy)]
struct RowDenominators<'e> {
    e_a: &'e [f64],
    e_b: &'e [f64],
    /// Strict pairs `a < b`.
    strict: bool,
}

impl RowDenominators<'_> {
    /// `x ← x / D` for a row whose occupied energies add to `e_occ`.
    fn divide(&self, e_occ: f64, row: &mut [f64]) {
        let mut r = 0;
        for (a, &e_a) in self.e_a.iter().enumerate() {
            let first = if self.strict { a + 1 } else { 0 };
            for &e_b in &self.e_b[first..] {
                row[r] /= e_occ - e_a - e_b;
                r += 1;
            }
        }
    }
}

/// The spin-blocked amplitude stage: integrals, widths, stores and orbital
/// energies of a run.
struct OpenRun<'a> {
    job: OpenJob,
    ints: Integrals<'a>,
    /// `[α, β]` occupied and virtual orbital energies.
    eps: [(&'a [f64], &'a [f64]); 2],
    widths: Widths,
    tiers: UMp3Tiers,
}

impl<'a> OpenRun<'a> {
    fn new(
        job: OpenJob,
        (obs, op, eri): (&'a PreparedBasis, Operator, UMp3Eri<'a>),
        orbs: &'a [SpinOrbitals; 2],
        widths: Widths,
        tiers: UMp3Tiers,
    ) -> Result<Self, FerricError> {
        let ints = match eri {
            UMp3Eri::Exact => {
                let at = (tiers.ao, tiers.mo);
                Integrals::Exact(Box::new(ExactIntegrals::new((obs, op), orbs, widths, at)?))
            }
            UMp3Eri::Ri { aux } => {
                let vv = tiers.b_vv.map(|tier| Residency {
                    tier,
                    panel_rows: widths.vv_rows,
                });
                Integrals::ri((obs, aux, op), orbs, widths, &vv)?
            }
        };
        Ok(OpenRun {
            job,
            ints,
            eps: [0, 1].map(|s| (&orbs[s].e_occ[..], &orbs[s].e_vir[..])),
            widths,
            tiers,
        })
    }

    /// The virtual energies behind a row of block `q`.
    fn row_denominators(&self, q: usize) -> RowDenominators<'a> {
        let (s, t) = BLOCKS[q];
        RowDenominators {
            e_a: self.eps[s].1,
            e_b: self.eps[t].1,
            strict: s == t,
        }
    }

    /// The integrals of block `q` with one occupied index held, a row per
    /// value of the other: `K_kj` for every `j` of a same-spin block (always
    /// the first index held; row `k` zero), `K_iJ` for every `J`, or for every
    /// `i`.
    fn integral_rows(&self, q: usize, at: Fixed) -> Result<Array2<f64>, FerricError> {
        let (s, t) = BLOCKS[q];
        let (nv, cols) = (self.job.nv(), self.job.pair(q).cols());
        let (k, g, free) = match at {
            Fixed::First(k) => (k, self.ints.ov_ov((s, k), t)?, t),
            Fixed::Second(k) => (k, self.ints.ov_ov((t, k), s)?, s),
        };
        let mut out = Array2::zeros((self.job.no()[free], cols));
        let rows = out.as_slice_mut().expect("fresh");
        rows.par_chunks_mut(cols.max(1))
            .enumerate()
            .for_each(|(l, row)| {
                if s == t {
                    if l == k {
                        return;
                    }
                    let n = nv[s];
                    let mut r = 0;
                    for a in 0..n {
                        for b in a + 1..n {
                            row[r] = g[[a, l * n + b]] - g[[b, l * n + a]];
                            r += 1;
                        }
                    }
                    return;
                }
                for a in 0..nv[s] {
                    for b in 0..nv[t] {
                        row[a * nv[t] + b] = match at {
                            Fixed::First(_) => g[[a, l * nv[t] + b]],
                            Fixed::Second(_) => g[[b, l * nv[s] + a]],
                        };
                    }
                }
            });
        Ok(out)
    }

    /// The rows of the amplitudes `c` of block `q` in the arrangement of
    /// [`integral_rows`](Self::integral_rows), over the denominators when
    /// `divide` (a residual).
    fn amplitude_rows(
        &self,
        c: &PanelStore,
        q: usize,
        at: Fixed,
        divide: bool,
    ) -> Result<Array2<f64>, FerricError> {
        let (s, t) = BLOCKS[q];
        let no = self.job.no();
        let d = self.row_denominators(q);
        let (k, k_spin, free) = match at {
            Fixed::First(k) => (k, s, t),
            Fixed::Second(k) => (k, t, s),
        };
        let mut out = Array2::zeros((no[free], self.job.pair(q).cols()));
        for (l, mut row) in out.outer_iter_mut().enumerate() {
            let row = row.as_slice_mut().expect("a standard-layout row");
            let store_row = match (s == t, at) {
                (true, _) if l == k => continue,
                (true, _) => strict_index(l.min(k), l.max(k), no[s]),
                (false, Fixed::First(_)) => k * no[1] + l,
                (false, Fixed::Second(_)) => l * no[1] + k,
            };
            c.read_rows(store_row, row)?;
            if s == t && l < k {
                row.iter_mut().for_each(|x| *x = -*x);
            }
            if divide {
                d.divide(self.eps[k_spin].0[k] + self.eps[free].0[l], row);
            }
        }
        Ok(out)
    }

    /// `T1` of every block, and the second-order energy by channel.
    fn first_order(&self) -> Result<([PanelStore; 3], UMp3Channels), FerricError> {
        let mut energy = [0.0; 3];
        let mut blocks = Vec::with_capacity(3);
        for q in 0..3 {
            let pair = self.job.pair(q);
            let (n, cols) = (pair.rows(), pair.cols());
            let r = Residency {
                tier: self.tiers.t1[q],
                panel_rows: self.widths.t1_rows.clamp(1, n.max(1)),
            };
            let mut t1 = PanelStore::new(n, cols, T1_LABELS[q], &placed(n, cols, r))?;
            let (s, t) = BLOCKS[q];
            for i in 0..if pair.is_empty() { 0 } else { pair.first() } {
                let k = self.integral_rows(q, Fixed::First(i))?;
                // The stored pairs of i: every J, or j > i.
                let first = if s == t { i + 1 } else { 0 };
                let k = k.slice(s![first.., ..]);
                if k.nrows() == 0 {
                    continue;
                }
                let k = k.to_slice().expect("whole rows are contiguous");
                let mut row = k.to_vec();
                let (d, e_i, e_j) = (self.row_denominators(q), self.eps[s].0[i], self.eps[t].0);
                row.par_chunks_mut(cols)
                    .zip(&e_j[first..])
                    .for_each(|(row, &e_j)| d.divide(e_i + e_j, row));
                energy[q] += rows_dot(cols, k, &row);
                t1.write_rows(pair.row_start(i), &row)?;
            }
            t1.finish_writes()?;
            blocks.push(t1);
        }
        let blocks = blocks.try_into().map_err(|_| three_blocks())?;
        Ok((blocks, channels(energy)))
    }

    /// The hh ladder of a residual panel of block `q`, rows
    /// `[r0, r0 + data.len() / cols)`.
    fn hole_ladder(
        &self,
        q: usize,
        t1: &PanelStore,
        r0: usize,
        data: &mut [f64],
    ) -> Result<(), FerricError> {
        let (s, t) = BLOCKS[q];
        let v = hole_matrix(self.job.pair(q), self.ints.oo_oo(s, t).view());
        hole_ladder_panel_into(v.view(), t1, r0, data)
    }

    /// The hh ladder and the rings of the residual panels `sweep`, added into
    /// `data` (one zeroed buffer each).
    fn form_panels(
        &mut self,
        t1: &[PanelStore; 3],
        sweep: &[(usize, (usize, usize))],
        data: Vec<&mut [f64]>,
    ) -> Result<(), FerricError> {
        let (no, nv) = (self.job.no(), self.job.nv());
        let mut panels = Vec::with_capacity(sweep.len());
        for (&(q, range), data) in sweep.iter().zip(data) {
            let r0 = self.job.pair(q).row_start(range.0);
            self.hole_ladder(q, &t1[q], r0, data)?;
            panels.push(match q {
                AB => Panel::Mixed(SlabPanel {
                    range,
                    n2: no[1],
                    nv: (nv[0], nv[1]),
                    data,
                }),
                s => Panel::Same(
                    s,
                    StrictPanel {
                        range,
                        no: no[s],
                        nv: nv[s],
                        data,
                    },
                ),
            });
        }
        for s in [ALPHA, BETA] {
            self.ring_sweep(t1, s, &mut panels)?;
        }
        Ok(())
    }

    /// The ring terms of every `k` of spin `s` (`σ`; `τ` the other spin):
    ///
    /// ```text
    /// X^σσ_i  += T^σσ_ik M_k          R^στ_iJ[a, B] += T^σσ_ik g_k
    /// X^ττ_J  += (T^στ_kJ)ᵀ g_k       R^στ_iJ[a, B] += ((T^στ_kJ)ᵀ M_k)ᵀ
    ///                                 R^στ_iJ[a, B] −= T^στ_kJ J_k
    /// ```
    ///
    /// Only the kernels the panels need are formed.
    fn ring_sweep(
        &mut self,
        t1: &[PanelStore; 3],
        s: SpinIdx,
        panels: &mut [Panel<'_>],
    ) -> Result<(), FerricError> {
        let t = 1 - s;
        let (no, nv) = (self.job.no(), self.job.nv());
        let need = RingNeeds::of(panels, s);
        if !(need.m() || need.g()) {
            return Ok(());
        }
        let (has_same, has_mixed) = (!self.job.pair(s).is_empty(), !self.job.pair(AB).is_empty());
        let kb = ring_batch(no[s], &self.widths);
        let block = self.widths.k_block;
        let mut buf = Vec::new();
        let mut slab = Array2::zeros((nv[s], nv[s]));
        for k0 in (0..no[s]).step_by(kb) {
            let ks = (s, (k0, (k0 + kb).min(no[s])));
            let mut j_of = |wanted: bool, spin| {
                let j = || self.ints.oo_vv(ks, spin, block);
                wanted.then(j).transpose()
            };
            let (jm, jx) = (j_of(need.m(), s)?, j_of(need.mixed, t)?);
            for k in k0..ks.1 .1 {
                let rows = s![(k - k0) * no[s]..(k - k0 + 1) * no[s], ..];
                let j_k = |j: &Array2<f64>, n: usize| last_first(j.slice(rows), (no[s], n, n));
                let m = match &jm {
                    Some(j) => {
                        let mut m = self.ints.ov_ov((s, k), s)?;
                        m -= &j_k(j, nv[s]);
                        Some(m)
                    }
                    None => None,
                };
                let g = need.g().then(|| self.ints.ov_ov((s, k), t)).transpose()?;
                let j = jx.as_ref().map(|j| j_k(j, nv[t]));
                let kern = RingKernels { m, g, j };
                if has_same {
                    let t1 = (&t1[s], (no[s], nv[s]));
                    let scratch = (&mut buf, &mut slab);
                    add_same_spin_rings(t1, (s, k), (&kern, need), scratch, panels)?;
                }
                if has_mixed {
                    let t1 = (&t1[AB], no, nv);
                    add_mixed_spin_rings(t1, (s, k), (&kern, need), &mut buf, panels)?;
                }
            }
        }
        Ok(())
    }

    /// The third-order energy by channel, `Σ R·T1` over the stored pairs, with
    /// neither the residual nor its ladders kept.
    fn third_order_energy(&mut self, t1: &[PanelStore; 3]) -> Result<UMp3Channels, FerricError> {
        let mut energy = [0.0; 3];
        for (q, e) in energy.iter_mut().enumerate() {
            let (pair, rows, (s, t)) = (self.job.pair(q), self.widths.pp_rows, BLOCKS[q]);
            if !pair.is_empty() {
                let out = LadderOut::Overlap(e);
                self.ints
                    .with_vv(s, t, |vv| spin_ladder(vv, pair, &t1[q], rows, out))?;
            }
        }
        let mut data = vec![0.0f64; self.job.sweep_len(self.widths)];
        let mut buf = Vec::new();
        for sweep in self.job.sweeps(self.widths) {
            data.fill(0.0);
            let parts = self.split_sweep(&sweep, &mut data);
            self.form_panels(t1, &sweep, parts)?;
            let mut at = 0;
            for &(q, (i0, i1)) in &sweep {
                let pair = self.job.pair(q);
                for i in i0..i1 {
                    let (r0, n) = (pair.row_start(i), pair.row_start(i + 1));
                    let len = (n - r0) * pair.cols();
                    if len == 0 {
                        continue;
                    }
                    let r = &data[at..at + len];
                    at += len;
                    energy[q] += t1[q].with_rows(r0, n - r0, &mut buf, |t| {
                        let t = t.to_slice().expect("whole rows are contiguous");
                        rows_dot(pair.cols(), t, r)
                    })?;
                }
            }
        }
        Ok(channels(energy))
    }

    /// One buffer cut into the panels of `sweep`.
    fn split_sweep<'d>(
        &self,
        sweep: &[(usize, (usize, usize))],
        mut data: &'d mut [f64],
    ) -> Vec<&'d mut [f64]> {
        sweep
            .iter()
            .map(|&p| {
                let (head, rest) = std::mem::take(&mut data).split_at_mut(self.job.panel_len(p));
                data = rest;
                head
            })
            .collect()
    }

    /// The residual of `T1`, every block kept as a store.
    fn residual(&mut self, t1: &[PanelStore; 3]) -> Result<[PanelStore; 3], FerricError> {
        let sweeps = self.job.sweeps(self.widths);
        let rows = self.widths.pp_rows;
        if !self.job.keeps_z(self.widths) {
            // Every block whole, in memory: the ladders go straight in.
            let mut data = [0, 1, 2].map(|q| vec![0.0f64; self.job.pair(q).len()]);
            for sweep in &sweeps {
                let parts = data
                    .iter_mut()
                    .filter(|d| !d.is_empty())
                    .map(|d| &mut d[..])
                    .collect();
                self.form_panels(t1, sweep, parts)?;
            }
            let mut blocks = Vec::with_capacity(3);
            for (q, mut data) in data.into_iter().enumerate() {
                let (pair, (s, t)) = (self.job.pair(q), BLOCKS[q]);
                if !pair.is_empty() {
                    let out = &mut data[..];
                    self.ints
                        .with_vv(s, t, |vv| spin_ladder_into(vv, pair, &t1[q], rows, out))?;
                }
                let (n, cols) = (pair.rows(), pair.cols());
                blocks.push(PanelStore::from_vec(n, cols, 1, R_LABELS[q], data)?);
            }
            return blocks.try_into().map_err(|_| three_blocks());
        }
        let mut ladders = Vec::with_capacity(3);
        for q in 0..3 {
            let (pair, (s, t)) = (self.job.pair(q), BLOCKS[q]);
            let what = (self.tiers.z[q], Z_LABELS[q]);
            ladders.push(if pair.is_empty() {
                None
            } else {
                Some(
                    self.ints
                        .with_vv(s, t, |vv| SpinLadder::build(vv, pair, &t1[q], rows, what))?,
                )
            });
        }
        let mut blocks = Vec::with_capacity(3);
        for q in 0..3 {
            let (n, cols) = (self.job.pair(q).rows(), self.job.pair(q).cols());
            let r = Residency {
                tier: self.tiers.r[q],
                panel_rows: 1,
            };
            blocks.push(PanelStore::new(n, cols, R_LABELS[q], &placed(n, cols, r))?);
        }
        let mut buf = Vec::new();
        for sweep in &sweeps {
            for &(q, (i0, i1)) in sweep {
                let pair = self.job.pair(q);
                let (r0, r1) = (pair.row_start(i0), pair.row_start(i1));
                form_rows(&mut blocks[q], (r0, r1 - r0), &mut buf, |data| {
                    if let Some(z) = &ladders[q] {
                        z.add_into(r0, data)?;
                    }
                    self.form_panels(t1, &[(q, (i0, i1))], vec![data])
                })?;
            }
        }
        blocks.try_into().map_err(|_| three_blocks())
    }

    /// The channels of `W` of the amplitudes `c` (over the denominators when
    /// `divide`): `¼ Σ_k (Y_k + Y_kᵀ)` with `Y_k,ij` the product of the rows of
    /// `c` and of the integrals at fixed `k`. A spin with fewer than two
    /// occupied orbitals has no same-spin pair: exact zeros.
    fn w(&self, c: &[PanelStore; 3], divide: bool) -> Result<WChannels, FerricError> {
        let no = self.job.no();
        let channel = |q: usize, n: usize, fixed: Vec<Fixed>| -> Result<Array2<f64>, FerricError> {
            let mut y = Array2::zeros((n, n));
            if !self.job.pair(q).is_empty() {
                for at in fixed {
                    let k = self.integral_rows(q, at)?;
                    let c = self.amplitude_rows(&c[q], q, at, divide)?;
                    gemm_acc(1.0, c.view(), k.t(), &mut y.view_mut());
                }
            }
            Ok((&y + &y.t()) * 0.25)
        };
        let first = |n: usize| (0..n).map(Fixed::First).collect::<Vec<_>>();
        let second = |n: usize| (0..n).map(Fixed::Second).collect::<Vec<_>>();
        Ok(WChannels {
            ss: [
                channel(0, no[0], first(no[0]))?,
                channel(1, no[1], first(no[1]))?,
            ],
            os: [
                channel(AB, no[0], second(no[1]))?,
                channel(AB, no[1], first(no[0]))?,
            ],
        })
    }

    /// The energies alone.
    fn energies(&mut self) -> Result<[UMp3Channels; 2], FerricError> {
        let (t1, e2) = self.first_order()?;
        Ok([e2, self.third_order_energy(&t1)?])
    }

    /// The `W` matrices.
    fn w_matrices(&mut self) -> Result<WMatrices, FerricError> {
        let (t1, _) = self.first_order()?;
        let w2 = self.w(&t1, false)?;
        let r = self.residual(&t1)?;
        drop(t1);
        let w3 = self.w(&r, true)?;
        Ok(WMatrices { w2, w3 })
    }

    /// A stored block with every index run in full, `f(D, x)` applied.
    fn dense(
        &self,
        q: usize,
        c: &PanelStore,
        f: impl Fn(f64, f64) -> f64,
    ) -> Result<Array4<f64>, FerricError> {
        let ((s, t), no, nv) = (BLOCKS[q], self.job.no(), self.job.nv());
        let mut out = Array4::zeros((no[s], no[t], nv[s], nv[t]));
        for i in 0..no[s] {
            let rows = self.amplitude_rows_or_empty(c, q, i)?;
            for (j, row) in rows.outer_iter().enumerate() {
                let e = self.eps[s].0[i] + self.eps[t].0[j];
                let mut r = 0;
                for a in 0..nv[s] {
                    for b in if s == t { a + 1 } else { 0 }..nv[t] {
                        let x = f(e - self.eps[s].1[a] - self.eps[t].1[b], row[r]);
                        out[[i, j, a, b]] = x;
                        if s == t {
                            out[[i, j, b, a]] = -x;
                        }
                        r += 1;
                    }
                }
            }
        }
        Ok(out)
    }

    fn amplitude_rows_or_empty(
        &self,
        c: &PanelStore,
        q: usize,
        i: usize,
    ) -> Result<Array2<f64>, FerricError> {
        if self.job.pair(q).is_empty() {
            let (_, t) = BLOCKS[q];
            return Ok(Array2::zeros((self.job.no()[t], self.job.pair(q).cols())));
        }
        self.amplitude_rows(c, q, Fixed::First(i), false)
    }
}

fn three_blocks() -> FerricError {
    FerricError::General("u_mp3: three spin blocks expected".into())
}

fn channels([aa, bb, ab]: [f64; 3]) -> UMp3Channels {
    UMp3Channels { aa, bb, ab }
}

/// `x[i,j,a,b] ↦ f(D, x)` over the blocks of a store set.
fn dense_blocks(
    run: &OpenRun<'_>,
    c: &[PanelStore; 3],
    f: impl Fn(f64, f64) -> f64 + Copy,
) -> Result<SpinBlockedDoubles, FerricError> {
    Ok(SpinBlockedDoubles {
        aa: run.dense(0, &c[0], f)?,
        bb: run.dense(1, &c[1], f)?,
        ab: run.dense(AB, &c[AB], f)?,
    })
}

/// One spin of a reference determinant handed to [`u_mp3_from_orbitals`].
#[derive(Debug, Clone, Copy)]
pub struct UMp3SpinReference<'a> {
    /// MO coefficients `(nbas, nmo)`, occupied first.
    pub mos: &'a ndarray::Array2<f64>,
    /// Orbital energies used in the denominators, at least `nmo` of them.
    pub eps: &'a [f64],
    /// Occupied orbitals of this spin (frozen core included).
    pub nocc: usize,
}

/// The active orbitals of both spins, the operator and the integrals of a run.
struct Inputs<'a> {
    obs: &'a PreparedBasis,
    op: Operator,
    eri: UMp3Eri<'a>,
    orbs: [SpinOrbitals; 2],
    frozen_core: usize,
}

impl<'a> Inputs<'a> {
    fn from_orbitals(
        obs: &'a PreparedBasis,
        op: Operator,
        [a, b]: [UMp3SpinReference<'_>; 2],
        eri: UMp3Eri<'a>,
        frozen_core: usize,
    ) -> Result<Self, FerricError> {
        Ok(Inputs {
            obs,
            op,
            eri,
            orbs: [
                spin_orbitals(a.mos, a.eps, a.nocc, frozen_core)?,
                spin_orbitals(b.mos, b.eps, b.nocc, frozen_core)?,
            ],
            frozen_core,
        })
    }

    fn kind(&self) -> UMp3EriKind {
        match self.eri {
            UMp3Eri::Exact => UMp3EriKind::Exact,
            UMp3Eri::Ri { .. } => UMp3EriKind::Ri,
        }
    }

    fn job(&self, output: Output) -> OpenJob {
        let [a, b] = &self.orbs;
        OpenJob {
            dims: UMp3Dims {
                no_a: a.n(Space::Occ),
                no_b: b.n(Space::Occ),
                nv_a: a.n(Space::Vir),
                nv_b: b.n(Space::Vir),
                nbas: self.obs.nbasis(),
                naux: match self.eri {
                    UMp3Eri::Exact => 0,
                    UMp3Eri::Ri { aux } => aux.nbasis(),
                },
                frozen_core: self.frozen_core,
            },
            exact: self.kind() == UMp3EriKind::Exact,
            output,
        }
    }

    fn run_at(
        &self,
        job: OpenJob,
        widths: Widths,
        tiers: UMp3Tiers,
    ) -> Result<OpenRun<'_>, FerricError> {
        OpenRun::new(
            job,
            (self.obs, self.op, self.eri),
            &self.orbs,
            widths,
            tiers,
        )
    }

    /// Plan, charge and run `f` on the amplitude stage; its peak beside the
    /// result.
    fn planned<R>(
        &self,
        output: Output,
        (memory_budget_bytes, held): (Option<usize>, usize),
        f: impl FnOnce(&mut OpenRun<'_>) -> Result<R, FerricError>,
    ) -> Result<(R, usize), FerricError> {
        let job = self.job(output);
        let d = decide_run_beside(&job, job.name(), memory_budget_bytes, held)?;
        let peak = d.plan.peak_bytes();
        let _charge = crate::rimp2::charge_mo_side(d.plan.label(), peak)?;
        let tiers = job.tiers(d.widths, &d.tiers);
        let out = f(&mut self.run_at(job, d.widths, tiers)?)?;
        Ok((out, peak))
    }

    fn energies(&self, e_ref: f64, budget: Option<usize>) -> Result<UMp3Result, FerricError> {
        let ([e2, e3], peak_bytes) =
            self.planned(Output::Energies, (budget, 0), |r| r.energies())?;
        Ok(UMp3Result {
            e_ref,
            e2,
            e3,
            e_total: e_ref + (e2.total() + e3.total()),
            dims: self.job(Output::Energies).dims,
            eri: self.kind(),
            peak_bytes,
        })
    }
}

/// Spin-blocked MP2 + MP3 energies per spin channel from an RHF, UHF or
/// ROHF/ROKS reference.
///
/// `op` is the two-electron operator of the correlation integrals (Coulomb
/// for MP3). Errors before any large allocation when even the narrowest plan
/// ([`u_mp3_plan`]) exceeds the budget.
pub fn u_mp3(
    mol: &Molecule,
    obs: &PreparedBasis,
    op: Operator,
    scf: &ScfResult,
    eri: UMp3Eri<'_>,
    config: &UMp3Config,
) -> Result<UMp3Result, FerricError> {
    let inputs = Inputs {
        obs,
        op,
        eri,
        orbs: reference_orbitals(mol, scf, config.frozen_core)?,
        frozen_core: config.frozen_core,
    };
    inputs.energies(scf.energy, config.memory_budget_bytes)
}

/// The open-shell MP3 of the CLI and Python drivers, the sibling of
/// [`crate::mp3::mp3_energy_on`]: RI [`u_mp3`] (Coulomb operator, the
/// system's) on the system `aux` was prepared on, `scf` checked against it
/// ([`PreparedAux::check_reference`]).
///
/// The reference must be a converged UHF result
/// ([`ferric_scf::semicanonical::require_converged_uhf`]). [`u_mp3`] itself
/// also takes RHF and ROHF/ROKS orbitals (the doubles-only energy of those is
/// not the MP3 of their determinant), and a Kohn-Sham result is no
/// Hartree-Fock reference: this entry refuses all three.
pub fn u_mp3_on(
    aux: &PreparedAux<'_>,
    scf: &ScfResult,
    config: &UMp3Config,
) -> Result<UMp3Result, FerricError> {
    let sys = aux.system();
    aux.check_reference(scf)?;
    ferric_scf::semicanonical::require_converged_uhf(scf, "U-MP3")?;
    u_mp3(
        sys.mol(),
        sys.basis(),
        sys.op(),
        scf,
        UMp3Eri::Ri { aux: aux.basis() },
        config,
    )
}

/// [`u_mp3`] on explicitly given per-spin orbitals `[α, β]` and reference
/// energy `e_ref`, for a caller that built its own (semi)canonical orbitals.
///
/// The orbitals are used as given: the denominators take `eps`, and nothing
/// is semicanonicalized. `config.frozen_core` drops the first occupied
/// orbitals of each spin.
pub fn u_mp3_from_orbitals(
    obs: &PreparedBasis,
    op: Operator,
    spins: [UMp3SpinReference<'_>; 2],
    e_ref: f64,
    eri: UMp3Eri<'_>,
    config: &UMp3Config,
) -> Result<UMp3Result, FerricError> {
    Inputs::from_orbitals(obs, op, spins, eri, config.frozen_core)?
        .energies(e_ref, config.memory_budget_bytes)
}

/// `W^(2)`, `W^(3)` and the channel energies on the orbitals `[α, β]`, used as
/// given ([`u_mp3_from_orbitals`]).
pub fn u_mp3_w(
    obs: &PreparedBasis,
    op: Operator,
    spins: [UMp3SpinReference<'_>; 2],
    eri: UMp3Eri<'_>,
    config: &UMp3Config,
) -> Result<UMp3W, FerricError> {
    let inputs = Inputs::from_orbitals(obs, op, spins, eri, config.frozen_core)?;
    let budget = (config.memory_budget_bytes, 0);
    let (w, peak_bytes) = inputs.planned(Output::W, budget, |r| r.w_matrices())?;
    Ok(UMp3W {
        e2: w.w2.energies(),
        e3: w.w3.energies(),
        w,
        dims: inputs.job(Output::W).dims,
        peak_bytes,
    })
}

/// The channel energies `[E2, E3]` and the `W` matrices at fixed `widths` with
/// the stores at `tiers`, without a budget, a plan or a pool charge: each
/// output by its own path. The same widths give the same bits on any tiers.
pub fn u_mp3_at(
    obs: &PreparedBasis,
    op: Operator,
    spins: [UMp3SpinReference<'_>; 2],
    eri: UMp3Eri<'_>,
    frozen_core: usize,
    (widths, tiers): (Widths, UMp3Tiers),
) -> Result<([UMp3Channels; 2], WMatrices), FerricError> {
    let inputs = Inputs::from_orbitals(obs, op, spins, eri, frozen_core)?;
    let run = |output| inputs.run_at(inputs.job(output), widths, tiers);
    let energies = run(Output::Energies)?.energies()?;
    let w = run(Output::W)?.w_matrices()?;
    Ok((energies, w))
}

/// The one-panel widths of a spin-blocked run at `dims`.
pub fn u_mp3_full_widths(dims: UMp3Dims, eri: UMp3EriKind) -> Widths {
    let exact = eri == UMp3EriKind::Exact;
    let output = Output::Energies;
    let job = OpenJob {
        dims,
        exact,
        output,
    };
    Widths::full(job.extents())
}

/// The integrals, `c^(1)` and `c^(2)` of a reference as dense spin blocks: nine
/// four-index tensors in memory beside the run that forms them, for
/// prototypes and tests on small systems. The methods never hold them.
pub fn u_mp3_doubles(
    mol: &Molecule,
    obs: &PreparedBasis,
    op: Operator,
    scf: &ScfResult,
    eri: UMp3Eri<'_>,
    config: &UMp3Config,
) -> Result<UMp3Doubles, FerricError> {
    let inputs = Inputs {
        obs,
        op,
        eri,
        orbs: reference_orbitals(mol, scf, config.frozen_core)?,
        frozen_core: config.frozen_core,
    };
    let d = inputs.job(Output::W).dims;
    let block = |o1: usize, o2: usize, v1: usize, v2: usize| {
        [o2, v1, v2].iter().fold(o1, |p, &x| p.saturating_mul(x))
    };
    let held = block(d.no_a, d.no_a, d.nv_a, d.nv_a)
        .saturating_add(block(d.no_b, d.no_b, d.nv_b, d.nv_b))
        .saturating_add(block(d.no_a, d.no_b, d.nv_a, d.nv_b))
        .saturating_mul(3 * 8);
    let budget = ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes);
    ferric_core::memory::check_alloc("U-MP3 dense doubles", held, budget)?;
    let charge = crate::rimp2::charge_mo_side("U-MP3 dense doubles", held)?;
    let beside = (config.memory_budget_bytes, held);
    let ((ints, c1, c2), _) = inputs.planned(Output::W, beside, |run| {
        let (t1, _) = run.first_order()?;
        let r = run.residual(&t1)?;
        Ok((
            dense_blocks(run, &t1, |d, x| x * d)?,
            dense_blocks(run, &t1, |_, x| x)?,
            dense_blocks(run, &r, |d, x| x / d)?,
        ))
    })?;
    Ok(UMp3Doubles {
        ints,
        c1,
        c2,
        _charge: charge,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ring product formed in panels of the free index has the bits of the
    /// whole one, whether or not a panel cuts a block, for amplitude slabs in
    /// either memory order (the rings pass `t` and `tᵀ`).
    #[test]
    fn ring_products_do_not_depend_on_the_panel() {
        let mat = |m: usize, n: usize, seed: f64| {
            Array2::from_shape_fn((m, n), |(i, j)| {
                ((i * 37 + j * 11) as f64 * 0.731 + seed).sin() / (1.0 + (i + j) as f64)
            })
        };
        let (nl, k) = (53, 41);
        // Free rows of one block: 128 / 19 rounded up to 8; 128 / 3 to 64, over the axis.
        for (ny, m, block) in [(19, 37, 8), (3, 37, 64), (19, 1, 8)] {
            assert_eq!(ring_items(nl, ny).block(), block);
            let kern = mat(k, nl * ny, 1.1);
            let rows = mat(m, k, 0.3);
            let turned = rows.t().as_standard_layout().into_owned();
            for (order, t) in [("row-major", rows.view()), ("column-major", turned.t())] {
                let whole = ring_product(t, &kern, ny, (0, nl));
                let off = (&whole - &rows.dot(&kern)).mapv(f64::abs).sum();
                assert!(off < 1e-11, "{order} t, ny {ny}, m {m}: off by {off:e}");
                for w in [1, 3, 8, 13, 16, 40] {
                    for l0 in (0..nl).step_by(w) {
                        let l1 = (l0 + w).min(nl);
                        let part = ring_product(t, &kern, ny, (l0, l1));
                        assert!(
                            part == whole.slice(s![.., l0 * ny..l1 * ny]),
                            "{order} t, ny {ny}, m {m}: panel {l0}..{l1}"
                        );
                    }
                }
            }
        }
    }
}
