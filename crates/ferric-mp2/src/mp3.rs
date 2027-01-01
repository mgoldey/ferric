//! Closed-shell RI-MP3: the thin method on the shared third-order engine.
//!
//! `E(MP2)` and `E(MP3)` are the channel traces of the first-order amplitudes
//! `T1` and their MP3 residual, which
//! [`crate::opmp3_closed_shell::cs_mp3_energies`] forms from tensor stores in
//! memory, on disk or recomputed. OP-MP3 forms the same `T1` and residual and
//! goes on to the `W` matrices; MP3 does none of that work and holds none of
//! its memory. Unrestricted and ROHF references: [`crate::u_mp3`].
//!
//! Equations: `book/src/10-mp2/09-mp3.md`. Validated against PySCF
//! spin-orbital references (`testdata/reference/*_mp3.json`) and against a
//! dense spin-orbital contraction (`tests/common/spin_orbital_mp3.rs`).

use crate::opmp3_closed_shell::cs_mp3_energies;
use crate::u_mp3::UMp3SpinReference;
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::PreparedAux;
use ferric_scf::ScfResult;

/// Energies of a closed-shell MP3 calculation.
#[derive(Debug, Clone)]
#[must_use]
pub struct Mp3Result {
    /// Reference (RHF) total energy.
    pub e_hf: f64,
    /// MP2 correlation energy.
    pub e_mp2: f64,
    /// MP3 correlation energy (third-order increment).
    pub e_mp3: f64,
    /// Total correlation energy: e_mp2 + e_mp3.
    pub e_corr: f64,
    /// Total energy: e_hf + e_corr.
    pub e_total: f64,
}

impl std::fmt::Display for Mp3Result {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "MP3 total: {:.10} Ha (MP2: {:.10}, MP3: {:.10})",
            self.e_total, self.e_mp2, self.e_mp3
        )
    }
}

/// [`mp3_energy`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `rhf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
/// The reference must be a closed-shell restricted (RHF / RKS) result
/// ([`PreparedAux::check_restricted_reference`]).
pub fn mp3_energy_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
) -> Result<Mp3Result, FerricError> {
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    mp3_energy(
        sys.mol(),
        sys.basis(),
        aux.basis(),
        sys.op(),
        rhf,
        frozen_core,
        memory_budget_bytes,
    )
}

/// The closed-shell MP2 and MP3 correlation energies from RI integrals over
/// `dfbs` and the operator `op`, dropping `frozen_core` lowest orbitals.
///
/// The run is planned from its shape and `memory_budget_bytes` (`None`: the
/// resolved budget): amplitudes and virtual-pair factors leave memory for
/// scratch disk when they do not fit, and only a budget below the narrowest
/// such plan is refused, before the first large allocation.
pub fn mp3_energy(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
) -> Result<Mp3Result, FerricError> {
    ferric_scf::occupations::check_perturbative_reference(mol, rhf, frozen_core, "MP3")?;
    // The orbitals the SCF retained (not the lindep-padded zero columns).
    let space = rhf.closed_shell_space(mol, frozen_core)?;
    let mos = ferric_core::orbitals::leading_columns(rhf.mos_r(), space.nmo());
    let spin = UMp3SpinReference {
        mos: &mos,
        eps: rhf.eps_r(),
        nocc: space.nocc_total,
    };
    let r = cs_mp3_energies(obs, dfbs, op, spin, frozen_core, memory_budget_bytes)?;
    let (e_mp2, e_mp3) = (r.e2.total(), r.e3.total());
    let e_corr = e_mp2 + e_mp3;
    Ok(Mp3Result {
        e_hf: rhf.energy,
        e_mp2,
        e_mp3,
        e_corr,
        e_total: rhf.energy + e_corr,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::basis;
    use ferric_core::mol::Molecule;
    use ferric_core::parallel::ParallelContext;
    use ferric_integrals::basis_bridge::PreparedBasis;
    use ferric_integrals::operator::Operator;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;

    fn run_mp3(xyz: &str, obs_name: &str, dfbs_name: &str) -> Mp3Result {
        // mp3_energy reads the process-global FERRIC_MEM_BUDGET_GB internally;
        // hold ENV_LOCK so callers can't observe
        // mp3_fails_fast_under_tiny_env_budget's temporary tiny-budget
        // mutation under cargo test's default parallelism (found 2026-07-18,
        // same class of bug as gto_eval.rs).
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let obs_bs = basis::bundled(obs_name).unwrap();
        let dfbs_bs = basis::bundled(dfbs_name).unwrap();
        let op = Operator::coulomb();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let dfbs = PreparedBasis::new(&mol, &dfbs_bs).unwrap();
        let ctx = ParallelContext::default();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
        mp3_energy(&mol, &obs, &dfbs, op, &rhf, 0, None).unwrap()
    }

    // FERRIC_MEM_BUDGET_GB is process-global; serialize env-mutating tests.
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn mp3_fails_fast_under_tiny_env_budget() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // cc-pVDZ (nv2=18 → ~1.7 MB VVVV peak) so the ~1 KB budget actually
        // trips (H2/STO-3G's VVVV is only 256 bytes — under even a 1 KB budget).
        let mol = Molecule::parse_xyz("2\n\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n", 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default(),
        )
        .unwrap();
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var("FERRIC_MEM_BUDGET_GB", "0.000001") };
        let res = mp3_energy(&mol, &obs, &dfbs, op, &rhf, 0, None);
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var("FERRIC_MEM_BUDGET_GB") };
        let err = res.unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("MP3") && msg.contains("budget is"),
            "unexpected: {msg}"
        );
    }

    #[test]
    fn mp3_frozen_core_exceeding_nocc_errors_not_panics() {
        // H2/STO-3G has nocc_total = 1; frozen_core = 2 must Err (not underflow
        // `nocc_total - frozen_core` as a usize and panic).
        // mp3_energy reads the process-global FERRIC_MEM_BUDGET_GB internally;
        // hold ENV_LOCK so this can't observe
        // mp3_fails_fast_under_tiny_env_budget's temporary tiny-budget
        // mutation under cargo test's default parallelism (found 2026-07-18,
        // same class of bug as gto_eval.rs).
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::parse_xyz("2\n\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n", 0, 1).unwrap();
        let obs_bs = basis::bundled("sto-3g").unwrap();
        let dfbs_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let op = Operator::coulomb();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let dfbs = PreparedBasis::new(&mol, &dfbs_bs).unwrap();
        let ctx = ParallelContext::default();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
        let res = mp3_energy(&mol, &obs, &dfbs, op, &rhf, 2, None);
        assert!(
            res.is_err(),
            "expected Err for frozen_core > nocc_total, got {res:?}"
        );
    }

    // Tolerances reflect the RI density-fitting error vs the exact-integral
    // PySCF spin-orbital references (cc-pVDZ-RI aux): ~2e-6 for H2/STO-3G and
    // ~1.5e-4 for H2O/cc-pVDZ. These are large enough to pass under RI yet tight
    // enough to catch any physics/sign/index regression in the MP3 terms.
    #[test]
    fn h2_sto3g_mp3_matches_reference() {
        let xyz = "2\n\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n";
        let r = run_mp3(xyz, "sto-3g", "cc-pvdz-ri");
        assert!((r.e_mp2 - (-0.0131380736)).abs() < 5e-6, "mp2 {}", r.e_mp2);
        assert!((r.e_mp3 - (-0.0048360726)).abs() < 5e-6, "mp3 {}", r.e_mp3);
    }

    #[test]
    fn h2o_ccpvdz_mp3_matches_reference() {
        let xyz = "3\n\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n";
        let r = run_mp3(xyz, "cc-pvdz", "cc-pvdz-ri");
        assert!((r.e_mp2 - (-0.2040035637)).abs() < 5e-5, "mp2 {}", r.e_mp2);
        assert!((r.e_mp3 - (-0.0067894117)).abs() < 5e-4, "mp3 {}", r.e_mp3);
    }
}
