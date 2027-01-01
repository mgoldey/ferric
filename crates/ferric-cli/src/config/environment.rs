//! What surrounds the molecule: `[external_potential]`, `[pcm]` and `[qmmm]`, with
//! the PQR reader.

use serde::Deserialize;

/// One `[[external_potential.point_charges]]` entry: a fixed classical charge
/// (units: e for `q`, Bohr for coordinates) contributing to the one-electron
/// Hamiltonian and nuclear-repulsion-like energy term.
///
/// With `width` set, the charge is Gaussian-SMEARED instead of a point:
/// density `q (ζ/π)^{3/2} exp(-ζ r²)` with `ζ = 1/width²`, potential
/// `q·erf(r/width)/r` (PySCF `mm_charge(radii=)` convention; the same
/// `(q, x, y, z, width)` Bohr/Bohr tuples as the Python `smeared_charges=`
/// kwarg, `ferric_core::external_potential::SmearedCharge`). `width` is in
/// **Bohr** and must be finite and `> 0`: `width → 0` is the point-charge
/// limit, which is spelled by omitting the key, so `width = 0` is an error
/// rather than a second way to write a point charge.
#[derive(Deserialize, Default, Debug)]
#[serde(deny_unknown_fields)]
pub struct PointChargeCfg {
    pub q: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    /// Gaussian width in Bohr (`ζ = 1/width²`). Absent = point charge.
    pub width: Option<f64>,
}

/// The `[external_potential]` TOML section: an array of fixed point (or
/// Gaussian-smeared, see [`PointChargeCfg::width`]) charges plus an optional
/// uniform external electric field (a.u.).
#[derive(Deserialize, Default, Debug)]
#[serde(deny_unknown_fields)]
pub struct ExternalPotentialCfg {
    #[serde(default)]
    pub point_charges: Vec<PointChargeCfg>,
    pub field: Option<[f64; 3]>,
}

impl ExternalPotentialCfg {
    /// Refuse a smeared-charge `width` that is not finite and `> 0`, naming
    /// the offending entry (zero-based) so a long charge list can be fixed.
    pub fn validate(&self) -> Result<(), String> {
        for (i, pc) in self.point_charges.iter().enumerate() {
            if let Some(w) = pc.width {
                if !w.is_finite() || w <= 0.0 {
                    return Err(format!(
                        "[external_potential] point_charges[{i}]: width = {w} must be finite \
                         and > 0 (Bohr). Omit `width` for a point charge."
                    ));
                }
            }
        }
        Ok(())
    }

    /// Convert into the solver-facing type. Returns `None` when both
    /// `point_charges` is empty and `field` is unset (a true no-op,
    /// matching `RhfConfig.external_potential`'s `None` default). Entries
    /// with a `width` go to `smeared_charges`, the rest to `point_charges`,
    /// each in file order. Widths are validated by [`Self::validate`], which
    /// [`load_config`](super::load_config) runs.
    pub fn to_external_potential(
        &self,
    ) -> Option<ferric_core::external_potential::ExternalPotential> {
        if self.point_charges.is_empty() && self.field.is_none() {
            return None;
        }
        Some(ferric_core::external_potential::ExternalPotential {
            point_charges: self
                .point_charges
                .iter()
                .filter_map(PointChargeCfg::as_point)
                .collect(),
            smeared_charges: self
                .point_charges
                .iter()
                .filter_map(PointChargeCfg::as_smeared)
                .collect(),
            field: self.field,
        })
    }
}

impl PointChargeCfg {
    /// This entry as a point charge, or `None` when it carries a `width`.
    fn as_point(&self) -> Option<ferric_core::external_potential::PointCharge> {
        let (q, x, y, z) = (self.q, self.x, self.y, self.z);
        match self.width {
            None => Some(ferric_core::external_potential::PointCharge { q, x, y, z }),
            Some(_) => None,
        }
    }

    /// This entry as a Gaussian-smeared charge, or `None` without a `width`.
    fn as_smeared(&self) -> Option<ferric_core::external_potential::SmearedCharge> {
        let (q, x, y, z) = (self.q, self.x, self.y, self.z);
        self.width
            .map(|width| ferric_core::external_potential::SmearedCharge { q, x, y, z, width })
    }
}

/// The `[pcm]` TOML section: IEF-PCM implicit solvent (`ferric_pcm`),
/// threaded into `RhfConfig.pcm`.
///
/// Exactly one of `epsilon` (a dielectric constant, finite and > 1) or
/// `solvent` (a name from `ferric_pcm::NAMED_SOLVENTS`, the same table the
/// Python `solvent=` kwarg reads) is required; `lebedev_order` (one of
/// `ferric_pcm::SUPPORTED_LEBEDEV_ORDERS`; default 110) sets the tesserae per atomic sphere. The
/// remaining `PcmConfig` knobs (Bondi scale 1.2, Gaussian-smeared S/D) stay
/// at the library defaults, as they do in Python.
///
/// Which kinds/tasks honour it is decided by
/// [`Config::validate_cli_wired_keys`](super::Config::validate_cli_wired_keys): the reaction field enters the SCF, so
/// kinds whose reported number is the SCF (or, for `pdep-rpa`, an SCF-plus-
/// correlation total on that reference) accept it; `task = "optimize"` is
/// accepted for the SCF kinds, whose gradients carry the analytic IEF-PCM
/// term; every other task refuses it.
#[derive(Deserialize, Default, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct PcmCfg {
    /// Solvent dielectric constant (finite, > 1). Mutually exclusive with
    /// `solvent`.
    pub epsilon: Option<f64>,
    /// Named solvent (case-insensitive), e.g. `"water"` (ε = 78.4). Mutually
    /// exclusive with `epsilon`. An unknown name is an error, never vacuum.
    pub solvent: Option<String>,
    /// Lebedev order per atomic sphere. Default 110.
    pub lebedev_order: Option<usize>,
    /// Optical dielectric constant (`n²`) of the nonequilibrium TDDFT
    /// response. Read by `tda` / `tddft` only; default `n²` of a named
    /// `solvent`, required with a numeric `epsilon`.
    pub eps_optical: Option<f64>,
}

/// A `FerricError`'s message without the variant's "General error: " prefix.
pub(super) fn ferric_msg(e: ferric_core::FerricError) -> String {
    match e {
        ferric_core::FerricError::General(m) => m,
        other => other.to_string(),
    }
}

impl PcmCfg {
    /// Build the library config, strictly: both or neither of
    /// `epsilon`/`solvent`, a non-physical dielectric, an unknown solvent or
    /// an unsupported Lebedev order is an error.
    pub fn to_pcm_config(&self) -> Result<ferric_pcm::PcmConfig, String> {
        use ferric_pcm::PcmConfig;
        let base = match (self.epsilon, self.solvent.as_deref()) {
            (Some(_), Some(_)) => {
                return Err("[pcm] sets both epsilon and solvent; give exactly one \
                            (a solvent name IS a dielectric constant)"
                    .to_string())
            }
            (None, None) => {
                return Err("[pcm] needs epsilon (a dielectric constant) or solvent \
                            (a name such as \"water\"); remove the section for vacuum"
                    .to_string())
            }
            (Some(eps), None) => PcmConfig::with_epsilon(eps)
                .map_err(|e| format!("[pcm] epsilon: {}", ferric_msg(e)))?,
            (None, Some(name)) => PcmConfig::for_solvent(name)
                .map_err(|e| format!("[pcm] solvent: {}", ferric_msg(e)))?,
        };
        match self.lebedev_order {
            Some(order) => base
                .with_lebedev_order(order)
                .map_err(|e| format!("[pcm] lebedev_order: {}", ferric_msg(e))),
            None => Ok(base),
        }
    }
}

/// `[qmmm]` -- QM/MM embedding driven from TOML.
///
/// Until now QM/MM was reachable only from the Rust and Python APIs, so a CLI
/// user could not run an embedded calculation at all. This wires
/// [`ferric_scf::qmmm::QmmmSystem`] to the same `[method]` machinery every other
/// run uses: the QM region becomes the molecule that is solved, and the MM
/// region becomes the external potential it is solved in.
///
/// GEOMETRY AND CHARGES COME FROM A PQR, not from `[molecule].xyz`. An xyz has
/// no partial charges, and an MM region without charges is not an MM region --
/// it is a set of ignored coordinates. When `[qmmm]` is present, `pqr` supplies
/// BOTH the full-system geometry and the per-atom MM charges;
/// `[molecule].charge` and `.multiplicity` still apply, to the QM REGION.
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct QmmmCfg {
    /// PQR file: geometry (Angstrom) plus per-atom MM partial charges (e).
    /// PQR is the one common format carrying both, which is why it is the
    /// input here rather than xyz-plus-a-separate-charge-list.
    pub pqr: String,
    /// Zero-based indices of the atoms forming the QM region. Mutually
    /// exclusive with `qm_seeds`/`qm_radius_angstrom`.
    #[serde(default)]
    pub qm_indices: Vec<usize>,
    /// Seed atoms for a radial selection ("the ligand"). Requires
    /// `qm_radius_angstrom`.
    #[serde(default)]
    pub qm_seeds: Vec<usize>,
    /// Radius in ANGSTROM around `qm_seeds`, converted to Bohr internally.
    /// Stated in Angstrom because that is the unit a PQR is written in and the
    /// unit a pocket radius is quoted in.
    pub qm_radius_angstrom: Option<f64>,
    /// Bonds crossing the QM/MM boundary, as `[qm_atom, mm_atom]` index pairs.
    /// A covalent cut REQUIRES these -- without a link atom the QM region has
    /// a dangling valence.
    #[serde(default)]
    pub link_bonds: Vec<[usize; 2]>,
    /// Boundary-charge scheme for the `link_bonds` hosts: `"keep"`,
    /// `"delete-host"`, `"rc"` or `"rcd"`. Parsed by
    /// [`ferric_scf::qmmm::BoundaryChargeScheme::parse_config_str`], so an
    /// unknown value is a hard error rather than a silent default.
    ///
    /// **Defaults to `"delete-host"`, not `"keep"`.** Keeping the host charge
    /// puts a bare point charge inside the link atom's bond length (MEASURED
    /// 0.443 A on an ethane C-C cut) and a geometry optimization in that field
    /// then DIVERGES rather than failing loudly. `"keep"` stays selectable and
    /// is the right choice when the cut is not covalent.
    #[serde(default = "default_boundary_scheme")]
    pub boundary_scheme: String,
    /// Thole-damped polarizable embedding: the isotropic polarizability of
    /// each PQR atom in Angstrom^3, ONE ENTRY PER PQR ATOM in file order
    /// (0.0 = not a polarizable site), the CLI form of Python
    /// `QmmmSystem(polarizabilities_angstrom3=...)`. Atoms in the QM region
    /// are ignored, exactly as their `charge` is. Empty (the default) is the
    /// plain non-polarizable embedding, bit for bit. A nonempty list with no
    /// positive entry on an MM atom is an error (nothing would polarize).
    /// Energy runs on `rhf`, `uhf` and `ksdft` only; see
    /// [`Config::validate_cli_wired_keys`](super::Config::validate_cli_wired_keys).
    #[serde(default)]
    pub polarizabilities_angstrom3: Vec<f64>,
    /// Thole damping parameter `a` of the polarizable sites (dimensionless).
    /// Absent = `ferric_scf::polarizable::DEFAULT_THOLE_A` (2.1304); `0.0`
    /// disables damping (the bare dipole-dipole tensor), the convention of
    /// Python `run_qmmm(thole_a=0.0)`. Needs `polarizabilities_angstrom3`.
    pub thole_a: Option<f64>,
    /// Which charges and sites a polarizable site ignores: `"molecule"`
    /// (default) = its own PQR residue (the residue sequence number), so a
    /// water's sites are not polarized by that water's own charges; `"none"`
    /// = no exclusions, right only for isolated sites such as ions. Parsed by
    /// [`ferric_scf::qmmm::PolarizationExclusions::parse_config_str`]. Needs
    /// `polarizabilities_angstrom3`.
    pub polarization_exclusions: Option<String>,
}

pub(super) fn default_boundary_scheme() -> String {
    "delete-host".to_string()
}

/// One `ATOM`/`HETATM` record from a PQR file.
///
/// PQR is PDB with the occupancy and B-factor columns replaced by charge and
/// radius. It is whitespace-delimited in practice (the format has no strict
/// column spec once the charge/radius fields widen), which is how
/// `tools/active_site/pqr_parser.py` reads it and how this reader does too --
/// the two must agree, so they parse the same way.
#[derive(Debug, Clone)]
pub struct PqrAtom {
    pub name: String,
    /// The residue sequence field as written (`resSeq`), the molecule label
    /// of same-molecule polarization exclusion.
    pub res_seq: String,
    pub q: f64,
    /// Angstrom, as written in the file.
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

/// Element symbol from a PDB/PQR atom name (`CA` -> C, `HB2` -> H, `1HG1` -> H).
///
/// PDB naming puts a leading digit on some hydrogens, and the element is the
/// leading alphabetic run of what remains. Two-letter elements common in
/// biomolecular files are recognised explicitly; everything else takes the
/// first letter, which is right for C/N/O/S/P/H.
pub(super) fn element_from_pqr_name(name: &str) -> String {
    let t = name.trim_start_matches(|c: char| c.is_ascii_digit());
    let alpha: String = t.chars().take_while(|c| c.is_ascii_alphabetic()).collect();
    let upper = alpha.to_ascii_uppercase();
    for two in ["CL", "BR", "NA", "MG", "ZN", "FE", "CA", "MN", "CU", "SE"] {
        // `CA` is ambiguous: an alpha carbon in a protein, calcium as an ion.
        // A 2-character NAME that is exactly the symbol is the ion; `CA` as a
        // backbone atom appears in a residue with other backbone atoms and is
        // 2 characters too, so this is genuinely ambiguous in PQR and we
        // resolve it as CARBON, which is overwhelmingly the common case in a
        // protein file. An ion-heavy system needs an explicit element column,
        // which PQR does not have.
        if upper == two && two != "CA" {
            let mut c = two.chars();
            let first = c.next().unwrap();
            return format!("{first}{}", c.next().unwrap().to_ascii_lowercase());
        }
    }
    upper
        .chars()
        .next()
        .map(|c| c.to_string())
        .unwrap_or_default()
}

/// Parse the `ATOM`/`HETATM` records of a PQR file.
///
/// Deliberately strict: a record whose field count is not 10 is an ERROR, not
/// a skipped line. A silently dropped atom changes the MM field without
/// changing anything a user would look at.
/// Molecule labels from the PQR residue field, numbered in order of first
/// appearance (read by same-molecule polarization exclusion).
fn pqr_residue_ids(atoms: &[PqrAtom]) -> Vec<usize> {
    let mut seen: Vec<&str> = Vec::new();
    atoms
        .iter()
        .map(|a| match seen.iter().position(|r| *r == a.res_seq) {
            Some(k) => k,
            None => {
                seen.push(&a.res_seq);
                seen.len() - 1
            }
        })
        .collect()
}

pub fn parse_pqr(path: &str) -> Result<Vec<PqrAtom>, ferric_core::FerricError> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        ferric_core::FerricError::General(format!("[qmmm] pqr: cannot read {path}: {e}"))
    })?;
    let mut out = Vec::new();
    for (lineno, line) in text.lines().enumerate() {
        if !(line.starts_with("ATOM") || line.starts_with("HETATM")) {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() != 10 {
            return Err(ferric_core::FerricError::General(format!(
                "[qmmm] pqr {path}:{}: expected 10 whitespace-separated fields \
                 (record serial name resName resSeq x y z charge radius), got {}: {line:?}",
                lineno + 1,
                f.len()
            )));
        }
        let num = |s: &str, what: &str| -> Result<f64, ferric_core::FerricError> {
            s.parse::<f64>().map_err(|_| {
                ferric_core::FerricError::General(format!(
                    "[qmmm] pqr {path}:{}: {what} {s:?} is not a number",
                    lineno + 1
                ))
            })
        };
        out.push(PqrAtom {
            name: f[2].to_string(),
            res_seq: f[4].to_string(),
            x: num(f[5], "x")?,
            y: num(f[6], "y")?,
            z: num(f[7], "z")?,
            q: num(f[8], "charge")?,
        });
    }
    if out.is_empty() {
        return Err(ferric_core::FerricError::General(format!(
            "[qmmm] pqr {path}: no ATOM/HETATM records"
        )));
    }
    Ok(out)
}

impl QmmmCfg {
    /// `polarizabilities_angstrom3` as one Bohr^3 entry per PQR atom (all
    /// 0.0 when the key is absent). A wrong length, or a negative or
    /// non-finite entry, is an error.
    fn polarizabilities_bohr3(&self, n_atoms: usize) -> Result<Vec<f64>, ferric_core::FerricError> {
        use ferric_core::units::ANGSTROM_TO_BOHR;
        if self.polarizabilities_angstrom3.is_empty() {
            if self.thole_a.is_some() {
                return Err(ferric_core::FerricError::General(
                    "[qmmm] thole_a needs polarizabilities_angstrom3: with no polarizable \
                     site it would be silently ignored"
                        .to_string(),
                ));
            }
            return Ok(vec![0.0; n_atoms]);
        }
        if let Some(a) = self.thole_a {
            if !(a.is_finite() && a >= 0.0) {
                return Err(ferric_core::FerricError::General(format!(
                    "[qmmm] thole_a must be finite and >= 0 (0.0 disables damping), got {a}"
                )));
            }
        }
        if self.polarizabilities_angstrom3.len() != n_atoms {
            return Err(ferric_core::FerricError::General(format!(
                "[qmmm] polarizabilities_angstrom3 has {} entries but {} has {n_atoms} atoms; \
                 give one per PQR atom (0.0 = not polarizable)",
                self.polarizabilities_angstrom3.len(),
                self.pqr
            )));
        }
        if let Some((i, a)) = self
            .polarizabilities_angstrom3
            .iter()
            .enumerate()
            .find(|(_, a)| !(a.is_finite() && **a >= 0.0))
        {
            return Err(ferric_core::FerricError::General(format!(
                "[qmmm] polarizabilities_angstrom3[{i}] = {a} must be finite and >= 0"
            )));
        }
        Ok(self
            .polarizabilities_angstrom3
            .iter()
            .map(|a| a * ANGSTROM_TO_BOHR.powi(3))
            .collect())
    }

    /// The Thole polarizable sites of `sys` (built by [`QmmmCfg::to_system`]
    /// from this section), or `None` for the plain embedding. The same
    /// construction as Python `run_qmmm`: `thole_a` absent is the default
    /// damping, `0.0` is no damping, the dipole p-shell exponent and the
    /// dense-solve ceiling are the library defaults.
    pub fn polarizable_embedding(
        &self,
        sys: &ferric_scf::qmmm::QmmmSystem,
    ) -> Result<Option<ferric_scf::polarizable::PolarizableSites>, String> {
        use ferric_scf::polarizable::DEFAULT_THOLE_A;
        use ferric_scf::qmmm::PolarizationExclusions;
        if self.polarizabilities_angstrom3.is_empty() {
            return Ok(None);
        }
        let thole_a = match self.thole_a {
            None => Some(DEFAULT_THOLE_A),
            Some(a) if a > 0.0 => Some(a),
            Some(_) => None,
        };
        let scheme = PolarizationExclusions::parse_config_str(
            self.polarization_exclusions
                .as_deref()
                .unwrap_or("molecule"),
        )
        .map_err(|e| format!("[qmmm] {e}"))?;
        let ids = sys
            .polarization_molecule_ids(scheme, None)
            .map_err(|e| format!("[qmmm] {e}"))?;
        sys.polarizable_embedding(thole_a, ids.as_deref())
            .map_err(|e| format!("[qmmm] {e}"))?
            .map(Some)
            .ok_or_else(|| {
                "[qmmm] polarizabilities_angstrom3 has no positive entry on an MM atom (entries \
                 on QM-region atoms are ignored), so nothing would polarize. Remove the key or \
                 give an MM atom a polarizability."
                    .to_string()
            })
    }

    /// Build the `QmmmSystem` this section describes.
    ///
    /// `qm_charge`/`qm_multiplicity` come from `[molecule]` and apply to the QM
    /// REGION, not the whole structure -- the MM atoms carry their own partial
    /// charges and are not part of the SCF.
    /// The QM region: explicit `qm_indices`, or every atom within
    /// `qm_radius_angstrom` of a `qm_seeds` atom.
    fn qm_selection(
        &self,
        have_indices: bool,
    ) -> Result<ferric_scf::qmmm::QmSelection, ferric_core::FerricError> {
        use ferric_core::units::ANGSTROM_TO_BOHR;
        use ferric_core::FerricError;
        use ferric_scf::qmmm::QmSelection;
        if have_indices {
            return Ok(QmSelection::Indices(self.qm_indices.clone()));
        }
        let r = self.qm_radius_angstrom.ok_or_else(|| {
            FerricError::General("[qmmm]: qm_seeds needs qm_radius_angstrom".to_string())
        })?;
        if self.qm_seeds.is_empty() {
            return Err(FerricError::General(
                "[qmmm]: qm_radius_angstrom needs qm_seeds to measure from".to_string(),
            ));
        }
        if !(r.is_finite() && r > 0.0) {
            return Err(FerricError::General(format!(
                "[qmmm]: qm_radius_angstrom must be finite and > 0, got {r}"
            )));
        }
        Ok(QmSelection::WithinRadius {
            seeds: self.qm_seeds.clone(),
            radius: r * ANGSTROM_TO_BOHR,
        })
    }

    pub fn to_system(
        &self,
        qm_charge: i32,
        qm_multiplicity: usize,
    ) -> Result<ferric_scf::qmmm::QmmmSystem, ferric_core::FerricError> {
        use ferric_core::FerricError;
        use ferric_scf::qmmm::{BoundaryChargeScheme, QmmmAtom, QmmmSystem};

        use ferric_core::units::ANGSTROM_TO_BOHR;

        let have_indices = !self.qm_indices.is_empty();
        let have_radial = !self.qm_seeds.is_empty() || self.qm_radius_angstrom.is_some();
        if have_indices && have_radial {
            return Err(FerricError::General(
                "[qmmm]: give EITHER qm_indices OR qm_seeds+qm_radius_angstrom, not both -- \
                 two selections would silently disagree about which atoms are quantum"
                    .to_string(),
            ));
        }
        if !have_indices && !have_radial {
            return Err(FerricError::General(
                "[qmmm]: no QM region selected; set qm_indices, or qm_seeds with \
                 qm_radius_angstrom"
                    .to_string(),
            ));
        }

        let atoms_pqr = parse_pqr(&self.pqr)?;
        let n = atoms_pqr.len();
        let alpha_bohr3 = self.polarizabilities_bohr3(n)?;
        // An atom name whose element cannot be resolved is a HARD ERROR, not
        // a Z = 0 atom. `unwrap_or(0)` used to be silent, and what it did
        // depended on where the atom landed: in the QM region the basis
        // lookup happened to catch it ("no basis shells for Z=0"), but in the
        // MM region nothing did -- MM atoms enter only through charge and
        // position, so a typo'd or unsupported element ran to completion and
        // printed an energy with no indication that a record was malformed.
        // Silently accepting one contradicts the strict-parse convention the
        // rest of this file follows.
        let atoms: Vec<QmmmAtom> = atoms_pqr
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let sym = element_from_pqr_name(&a.name);
                let z = ferric_core::elements::symbol_to_z(&sym).ok_or_else(|| {
                    FerricError::General(format!(
                        "[qmmm]: atom {i} in {} has name {:?}, whose element \
                         symbol {sym:?} is not a known element. PQR carries no \
                         element column, so the element is read from the atom \
                         name; rename the atom or use a format with an element \
                         column.",
                        self.pqr, a.name
                    ))
                })? as i32;
                Ok(QmmmAtom::new(
                    sym,
                    z,
                    a.x * ANGSTROM_TO_BOHR,
                    a.y * ANGSTROM_TO_BOHR,
                    a.z * ANGSTROM_TO_BOHR,
                    a.q,
                )
                .with_alpha(alpha_bohr3[i]))
            })
            .collect::<Result<Vec<_>, FerricError>>()?;

        let check = |label: &str, idx: usize| -> Result<(), FerricError> {
            if idx >= n {
                Err(FerricError::General(format!(
                    "[qmmm]: {label} index {idx} is out of range ({n} atoms in {})",
                    self.pqr
                )))
            } else {
                Ok(())
            }
        };
        for &i in &self.qm_indices {
            check("qm_indices", i)?;
        }
        for &i in &self.qm_seeds {
            check("qm_seeds", i)?;
        }

        let selection = self.qm_selection(have_indices)?;
        let mut sys = QmmmSystem::new(&atoms, selection, qm_charge, qm_multiplicity)?
            .with_residue_ids(pqr_residue_ids(&atoms_pqr))?;

        if !self.link_bonds.is_empty() {
            for b in &self.link_bonds {
                check("link_bonds", b[0])?;
                check("link_bonds", b[1])?;
            }
            let bonds: Vec<(usize, usize)> = self.link_bonds.iter().map(|b| (b[0], b[1])).collect();
            sys = sys.with_link_atoms(&bonds, ferric_scf::qmmm::DEFAULT_LINK_SCALE)?;
            let scheme = BoundaryChargeScheme::parse_config_str(&self.boundary_scheme)?;
            sys = sys.with_boundary_charges(&bonds, scheme)?;
        } else if self.boundary_scheme != "delete-host" {
            return Err(FerricError::General(format!(
                "[qmmm]: boundary_scheme = {:?} but no link_bonds were given. A boundary \
                 charge scheme only acts on the hosts of a covalent cut, so this setting \
                 would do nothing -- which is worse than an error, because it reads as \
                 though it did something.",
                self.boundary_scheme
            )));
        }
        Ok(sys)
    }
}
