//! The free atom of the Tkatchenko–Scheffler and MBD@rsSCS volume ratios.
//!
//! A TS ratio divides the volume an atom has in a molecule by the volume of the
//! free atom, so it needs a convention for the free atom. This one is
//! FHI-aims' (manual, species keyword `valence`): "the radially symmetric,
//! non-spinpolarized free atom", with a fixed number of electrons in each
//! `(n, l)` shell of the ground-state configuration, spread evenly over the
//! `2l+1` orbitals and both spins. Carbon is `1s² 2s² 2p²` with 1/3 of an
//! electron in each 2p spin orbital.
//!
//! The density is the self-consistent solution of `F_l C = S_l C ε` in every
//! angular channel `l`, where `F_l` is the Kohn–Sham matrix averaged over the
//! `2l+1` components. Each channel fills its lowest orbitals with the electrons
//! of its shells, so the occupation never depends on orbital energies and
//! nothing can swap between iterations.

use ferric_core::basis::BasisSet;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_dft::libxc::{k_mix_from_xc_def, xc_def_from_name};
use ferric_dft::xc_trait::{KMix, XcContribution};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::oneelectron;
use ferric_integrals::operator::Operator;
use ferric_solve::diis::Diis;
use ndarray::Array2;

use crate::fock::JBuilder;
use crate::rhf::RhfConfig;

/// Largest element of the orthonormalised commutator `Xᵀ(FDS − SDF)X` (Eh) at
/// convergence. It moves the volume by at most 2e-7 relative against 1e-11 (H,
/// Li, C, Fe and I, PBE/def2-SVP, PySCF prototype).
const COMMUTATOR_TOL: f64 = 1e-8;
/// H to Xe took at most 14 iterations in PBE/def2-SVP (PySCF prototype), and
/// the elements tried in def2-TZVPD at most 20.
const MAX_ITERATIONS: usize = 200;
const DIIS_SIZE: usize = 8;
/// The functional of the free atom when the run's has exact exchange and no
/// parent in [`PARENT_FUNCTIONALS`]: Slater exchange with VWN5. FHI-aims uses the PW92 correlation, which changes
/// the volume by at most 5.2e-4 relative (H, Li, C, O, Cl, Fe).
const NO_PARENT_XC: &str = "LDA";

/// `(n, l)` in the order the shells of a neutral atom fill.
const FILLING_ORDER: [(usize, usize); 17] = [
    (1, 0),
    (2, 0),
    (2, 1),
    (3, 0),
    (3, 1),
    (4, 0),
    (3, 2),
    (4, 1),
    (5, 0),
    (4, 2),
    (5, 1),
    (6, 0),
    (4, 3),
    (5, 2),
    (6, 1),
    (7, 0),
    (5, 3),
];

/// Ground states that do not follow [`FILLING_ORDER`] (NIST Atomic Spectra
/// Database): the shells whose electron number differs.
fn configuration_exceptions(z: i32) -> &'static [((usize, usize), usize)] {
    match z {
        24 => &[((4, 0), 1), ((3, 2), 5)],
        29 => &[((4, 0), 1), ((3, 2), 10)],
        41 => &[((5, 0), 1), ((4, 2), 4)],
        42 => &[((5, 0), 1), ((4, 2), 5)],
        44 => &[((5, 0), 1), ((4, 2), 7)],
        45 => &[((5, 0), 1), ((4, 2), 8)],
        46 => &[((5, 0), 0), ((4, 2), 10)],
        47 => &[((5, 0), 1), ((4, 2), 10)],
        57 => &[((4, 3), 0), ((5, 2), 1)],
        58 => &[((4, 3), 1), ((5, 2), 1)],
        64 => &[((4, 3), 7), ((5, 2), 1)],
        78 => &[((6, 0), 1), ((5, 2), 9)],
        79 => &[((6, 0), 1), ((5, 2), 10)],
        _ => &[],
    }
}

/// How many shells of `s, p, d, f` an ECP that replaces `n_core` electrons
/// removes, lowest first.
fn core_shells(n_core: i32) -> Option<[usize; 4]> {
    Some(match n_core {
        0 => [0, 0, 0, 0],
        2 => [1, 0, 0, 0],
        10 => [2, 1, 0, 0],
        18 => [3, 2, 0, 0],
        28 => [3, 2, 1, 0],
        36 => [4, 3, 1, 0],
        46 => [4, 3, 2, 0],
        60 => [4, 3, 2, 1],
        78 => [5, 4, 3, 1],
        _ => return None,
    })
}

/// Electrons in each occupied shell of the neutral atom `z` (1 to 86) that an
/// ECP of `n_core` electrons leaves, indexed `[l][k]` with `k` counting the
/// shells of angular momentum `l` from the lowest.
fn shell_electrons(z: i32, n_core: i32) -> Result<[Vec<usize>; 4], FerricError> {
    let core = core_shells(n_core);
    let (true, Some(core)) = ((1..=86).contains(&z), core) else {
        return Err(FerricError::General(format!(
            "spherical free atom: no ground-state configuration for Z={z} with a \
             {n_core}-electron ECP"
        )));
    };
    let mut left = usize::try_from(z).unwrap_or(0);
    let mut filled: Vec<((usize, usize), usize)> = Vec::new();
    for shell in FILLING_ORDER {
        let n = left.min(2 * (2 * shell.1 + 1));
        left -= n;
        let n = configuration_exceptions(z)
            .iter()
            .find(|(s, _)| *s == shell)
            .map_or(n, |&(_, n)| n);
        if n > 0 {
            filled.push((shell, n));
        }
    }
    filled.sort_unstable();
    let mut out: [Vec<usize>; 4] = Default::default();
    for ((_, l), n) in filled {
        out[l].push(n);
    }
    for (shells, k) in out.iter_mut().zip(core) {
        if k > shells.len() {
            return Err(FerricError::General(format!(
                "spherical free atom: a {n_core}-electron ECP does not fit Z={z}"
            )));
        }
        shells.drain(..k);
    }
    Ok(out)
}

/// The semi-local parent of each hybrid that has one, as `(hybrid, parent)`.
/// Hybrids are named as [`parent_functional`] normalises them.
///
/// Fitted hybrids without a semi-local form of their own (M06-2X, the wB97
/// family) and the DSD double hybrids have no entry.
const PARENT_FUNCTIONALS: [(&str, &str); 11] = [
    ("PBE0", "PBE"),
    ("PBEH", "PBE"),
    ("HSE03", "PBE"),
    ("HSE06", "PBE"),
    ("SRSHPBE", "PBE"),
    ("B3LYP", "BLYP"),
    ("CAMB3LYP", "BLYP"),
    ("B2PLYP", "BLYP"),
    ("TPSSH", "TPSS"),
    ("SCAN0", "SCAN"),
    ("R2SCAN0", "r2SCAN"),
];

/// The [`PARENT_FUNCTIONALS`] entry of `name`: a friendly name or a libxc
/// identifier, in any case and with or without `-` and `_`. Parameters in
/// parentheses (`SRSH-PBE(...)`) are ignored.
fn parent_functional(name: &str) -> Option<&'static str> {
    let key: String = name
        .chars()
        .take_while(|c| *c != '(')
        .filter(|c| !matches!(c, '-' | '_') && !c.is_whitespace())
        .collect::<String>()
        .to_uppercase();
    let key = ["HYBGGAXC", "HYBMGGAXC", "HYBMGGAX"]
        .iter()
        .find_map(|prefix| key.strip_prefix(prefix))
        .unwrap_or(&key);
    PARENT_FUNCTIONALS
        .iter()
        .find(|(hybrid, _)| *hybrid == key)
        .map(|&(_, parent)| parent)
}

/// The functional of the free atoms of a run with `config`:
///
/// | the run | its free atoms |
/// |---|---|
/// | semi-local functional | the same functional |
/// | hybrid with a semi-local parent ([`PARENT_FUNCTIONALS`]) | the parent |
/// | any other hybrid, Hartree–Fock | LDA |
///
/// Codes agree on the first row only. For hybrids Quantum ESPRESSO takes the
/// density in the pseudopotential file, so its generating functional; libmbd's
/// PySCF interface solves the atom with the hybrid itself and refuses
/// Hartree–Fock; FHI-aims' manual gives an LDA atom under `valence` and says
/// under `atomic_solver_xc` that the choice for hybrids varies.
///
/// # Errors
///
/// A functional name libxc does not resolve.
pub fn free_atom_functional(config: &RhfConfig) -> Result<String, FerricError> {
    let Some(name) = config.xc.as_deref() else {
        return Ok(NO_PARENT_XC.to_string());
    };
    let def = xc_def_from_name(name).map_err(|e| {
        FerricError::General(format!("spherical free atom: functional {name}: {e}"))
    })?;
    let mix = k_mix_from_xc_def(&def);
    let semilocal = mix.sr == 0.0 && mix.lr == 0.0;
    let atom = if semilocal {
        name
    } else {
        parent_functional(name).unwrap_or(NO_PARENT_XC)
    };
    Ok(atom.to_string())
}

/// One angular momentum of the atom's basis.
struct Channel {
    l: usize,
    /// First function of each shell of this `l`.
    offsets: Vec<usize>,
    /// Electrons in the lowest orbitals of this `l`, one entry per shell.
    electrons: Vec<usize>,
    /// Orthogonalizer of the radial overlap.
    x: Array2<f64>,
}

impl Channel {
    /// `(1/(2l+1)) Σ_m a[(shell i, m), (shell j, m)]`.
    fn radial_block(&self, a: &Array2<f64>) -> Array2<f64> {
        let nm = 2 * self.l + 1;
        let n = self.offsets.len();
        Array2::from_shape_fn((n, n), |(i, j)| {
            let (oi, oj) = (self.offsets[i], self.offsets[j]);
            (0..nm).map(|m| a[(oi + m, oj + m)]).sum::<f64>() / nm as f64
        })
    }

    /// Write `block` into every `m` of this channel of `out`.
    fn spread(&self, block: &Array2<f64>, out: &mut Array2<f64>) {
        for ((i, j), &v) in block.indexed_iter() {
            for m in 0..2 * self.l + 1 {
                out[(self.offsets[i] + m, self.offsets[j] + m)] = v;
            }
        }
    }
}

/// The self-consistent spherical, non-spin-polarised free atom (see the module
/// doc).
#[derive(Debug, Clone)]
pub struct SphericalFreeAtom {
    /// The atom at the origin, with the basis set's ECP.
    pub molecule: Molecule,
    /// The basis of `density`: the caller's, with Cartesian shells replaced by
    /// spherical-harmonic ones (a Cartesian d shell holds an s function, which
    /// has no place in a d channel).
    pub basis: BasisSet,
    /// Total AO density matrix.
    pub density: Array2<f64>,
}

impl SphericalFreeAtom {
    /// Solve neutral element `z` in basis `bs` with the numerical settings of
    /// `config` (grid, density fitting of J, thresholds, relativity, memory)
    /// and the functional [`free_atom_functional`] picks. The molecule's
    /// environment, starting density and convergence aids are not used.
    ///
    /// # Errors
    ///
    /// An element without shells in `bs` or with fewer shells of some `l` than
    /// it occupies, one outside Z = 1–86, an unknown functional, a failed
    /// integral or grid set-up, or an SCF that does not converge.
    pub fn solve(
        ctx: &ParallelContext,
        z: i32,
        bs: &BasisSet,
        op: Operator,
        config: &RhfConfig,
    ) -> Result<Self, FerricError> {
        // One thread: rayon's coordination costs far more than a one-atom Fock
        // build.
        crate::guess::run_serial_pool(|| Self::solve_here(ctx, z, bs, op, config))
    }

    fn solve_here(
        ctx: &ParallelContext,
        z: i32,
        bs: &BasisSet,
        op: Operator,
        config: &RhfConfig,
    ) -> Result<Self, FerricError> {
        let sym = ferric_core::elements::z_to_symbol(z).ok_or_else(|| {
            FerricError::General(format!("spherical free atom: unknown element Z={z}"))
        })?;
        let mut basis = bs.clone();
        for shell in basis.shells.get_mut(&z).into_iter().flatten() {
            shell.pure = true;
        }
        // The multiplicity only has to fit the electron count; the occupation is
        // spin-paired whatever it is.
        let multiplicity = if z % 2 == 0 { 1 } else { 2 };
        let mut molecule =
            Molecule::parse_xyz(&format!("1\n{sym}\n{sym} 0 0 0\n"), 0, multiplicity)?;
        molecule.apply_ecp(&basis);
        let electrons = shell_electrons(z, molecule.atoms[0].n_core_ecp)?;
        let prep = PreparedBasis::new(&molecule, &basis)?;
        let s = oneelectron::overlap(&prep);
        let channels = channels(sym, &prep, &s, electrons)?;

        let mut atom_config = config.clone();
        atom_config.xc = Some(free_atom_functional(config)?);
        atom_config.xc_omega = None;
        let xc = crate::rhf::molecular_ks_xc(&molecule, &basis, &atom_config, None)?
            .ok_or_else(|| FerricError::General("spherical free atom: no functional".into()))?;
        let h = crate::x2c::reference_hcore(&prep, &molecule, &basis, None, config.relativistic)?;
        let bounds = crate::screening::SchwarzBounds::compute(op, &prep)?;
        let budget = crate::rhf::resolve_three_index_budget(config.three_index_budget_bytes);
        let no_exchange = crate::fock_assembly::JkExchange {
            functional: true,
            k_mix: KMix {
                sr: 0.0,
                lr: 0.0,
                omega: 0.0,
            },
        };
        let aux = crate::fock_assembly::resolve_jk_route(&atom_config, no_exchange)?
            .j_aux
            .map(|a| a.prepare(&molecule))
            .transpose()?;
        let mut coulomb: Box<dyn JBuilder + '_> = match &aux {
            Some(aux) => Box::new(crate::df_j::DfJ::new(op, &prep, aux, budget)?),
            None => Box::new(crate::direct_j::DirectJ::new(
                ctx,
                &prep,
                &bounds,
                config.integral_thresh,
                budget,
            )),
        };

        let x = crate::rhf::canonical_orthogonalizer(&s)?;
        let mut diis = Diis::new(DIIS_SIZE);
        let mut scratch = crate::diis::CommutatorScratch::default();
        let mut density = aufbau(&channels, &h)?;
        let mut worst = f64::INFINITY;
        for _ in 0..MAX_ITERATIONS {
            let mut two_electron = Array2::zeros(h.raw_dim());
            coulomb.build(&density, &mut two_electron)?;
            xc.add_xc(&density, &mut two_electron);
            two_electron += &h;
            let mut fock = Array2::zeros(h.raw_dim());
            for c in &channels {
                c.spread(&c.radial_block(&two_electron), &mut fock);
            }
            let mut commutator = Array2::zeros(h.raw_dim());
            crate::diis::fds_commutator(&fock, &s, &density, None, &mut scratch, &mut commutator);
            let error = x.t().dot(&commutator).dot(&x);
            worst = error.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
            if worst < COMMUTATOR_TOL {
                return Ok(Self {
                    molecule,
                    basis,
                    density,
                });
            }
            if !worst.is_finite() {
                break;
            }
            density = aufbau(&channels, &diis.try_step(&fock, &error)?)?;
        }
        Err(FerricError::Convergence(format!(
            "spherical free atom {sym} ({}, basis {}): SCF not converged, commutator {worst:.1e} \
             Eh (needs {COMMUTATOR_TOL:.0e})",
            atom_config.xc.as_deref().unwrap_or("?"),
            basis.name
        )))
    }
}

/// The channels of a one-atom basis, each with the electrons it holds.
fn channels(
    sym: &str,
    prep: &PreparedBasis,
    s: &Array2<f64>,
    electrons: [Vec<usize>; 4],
) -> Result<Vec<Channel>, FerricError> {
    let mut offsets: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for (&dim, &offset) in prep.shell_dims().iter().zip(prep.shell_offsets()) {
        // Spherical shells: dim = 2l + 1.
        offsets.entry(dim / 2).or_default().push(offset);
    }
    let mut out = Vec::new();
    for (l, electrons) in electrons.into_iter().enumerate() {
        if electrons.is_empty() {
            continue;
        }
        let mut channel = Channel {
            l,
            offsets: offsets.remove(&l).unwrap_or_default(),
            electrons,
            x: Array2::zeros((0, 0)),
        };
        channel.x = crate::rhf::canonical_orthogonalizer(&channel.radial_block(s))?;
        if channel.x.ncols() < channel.electrons.len() {
            return Err(FerricError::General(format!(
                "spherical free atom {sym}: the basis has {} independent shells of l = {l}, the \
                 ground state occupies {}",
                channel.x.ncols(),
                channel.electrons.len()
            )));
        }
        out.push(channel);
    }
    Ok(out)
}

/// The density of the lowest orbitals of `fock` in each channel, holding that
/// channel's electrons. Channels without electrons have no density.
fn aufbau(channels: &[Channel], fock: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
    let mut density = Array2::zeros(fock.raw_dim());
    for c in channels {
        let (_, orbitals) = crate::driver::diagonalize_rect(&c.radial_block(fock), &c.x)?;
        let n = c.offsets.len();
        let nm = (2 * c.l + 1) as f64;
        let block = Array2::from_shape_fn((n, n), |(i, j)| {
            let occupied = c.electrons.iter().enumerate();
            occupied
                .map(|(p, &e)| e as f64 / nm * orbitals[(i, p)] * orbitals[(j, p)])
                .sum::<f64>()
        });
        c.spread(&block, &mut density);
    }
    Ok(density)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Electron counts per shell against the ground states of the NIST Atomic
    /// Spectra Database.
    #[test]
    fn shells_follow_the_ground_state_configuration() {
        let of = |z, core| shell_electrons(z, core).unwrap();
        assert_eq!(of(6, 0), [vec![2, 2], vec![2], vec![], vec![]]);
        assert_eq!(of(24, 0), [vec![2, 2, 2, 1], vec![6, 6], vec![5], vec![]]);
        assert_eq!(of(26, 0), [vec![2, 2, 2, 2], vec![6, 6], vec![6], vec![]]);
        assert_eq!(of(46, 28), [vec![2], vec![6], vec![10], vec![]]);
        assert_eq!(of(53, 28), [vec![2, 2], vec![6, 5], vec![10], vec![]]);
        assert_eq!(of(79, 60), [vec![2, 1], vec![6], vec![10], vec![]]);
        for z in 1..=86 {
            let n: usize = of(z, 0).iter().flatten().sum();
            assert_eq!(n, z as usize, "Z={z}");
        }
        assert!(shell_electrons(6, 28).is_err());
        assert!(shell_electrons(87, 0).is_err());
        assert!(shell_electrons(53, 7).is_err());
    }

    /// Each run's free-atom functional, under every spelling of a name, and
    /// every name in the table resolves.
    #[test]
    fn hybrids_take_their_parents_atom() {
        let xc = |name: Option<&str>| {
            let c = RhfConfig {
                xc: name.map(str::to_string),
                ..RhfConfig::default()
            };
            free_atom_functional(&c).unwrap()
        };
        for (run, atom) in [
            ("PBE", "PBE"),
            ("r2SCAN", "r2SCAN"),
            ("PBE0", "PBE"),
            ("pbe0", "PBE"),
            ("HYB_GGA_XC_PBEH", "PBE"),
            ("HSE06", "PBE"),
            ("HYB_GGA_XC_HSE06", "PBE"),
            ("SRSH-PBE(alpha=0.35, eps=37.5, omega=0.192)", "PBE"),
            ("B3LYP", "BLYP"),
            ("TPSSh", "TPSS"),
            ("SCAN0", "SCAN"),
            ("M06-2X", "LDA"),
            ("wB97X-V", "LDA"),
        ] {
            assert_eq!(xc(Some(run)), atom, "{run}");
        }
        assert_eq!(xc(None), "LDA");
        for (_, parent) in PARENT_FUNCTIONALS {
            assert_eq!(xc(Some(parent)), parent, "{parent} is not semi-local");
        }
    }

    /// The density holds the atom's electrons and is spherical by
    /// construction: every component of a p shell has the same weight.
    #[test]
    fn the_density_holds_the_electrons_evenly() {
        let bs = ferric_core::basis::bundled("6-31g").unwrap();
        let ctx = ParallelContext::default();
        let config = RhfConfig::default().with_xc("PBE");
        let atom = SphericalFreeAtom::solve(&ctx, 6, &bs, Operator::coulomb(), &config).unwrap();
        let prep = PreparedBasis::new(&atom.molecule, &atom.basis).unwrap();
        let s = oneelectron::overlap(&prep);
        let n: f64 = (&atom.density * &s).sum();
        assert!((n - 6.0).abs() < 1e-10, "{n} electrons");
        for (&dim, &o) in prep.shell_dims().iter().zip(prep.shell_offsets()) {
            for m in 1..dim {
                let (a, b) = (atom.density[(o, o)], atom.density[(o + m, o + m)]);
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }
}
