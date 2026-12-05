//! The optimizer resume file and the per-step bookkeeping of the BFGS loops.

use super::{
    bits, bits_vec, check_identity, field, fnv1a, molecule_at, molecule_fields, record_point,
    resume_error, step_record, unbits, unbits_vec, write_atomic, ResumeSpec,
};
use crate::checkpoint::{BuildStamp, CheckpointError, FieldClass, IdentityField};
use crate::optimize::OptimizeConfig;
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ndarray::Array2;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

const FORMAT: &str = "ferric-optimize-resume";
const VERSION: u64 = 1;

/// Which coordinates the stored inverse Hessian lives in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum SearchSpace {
    /// Cartesian BFGS; the Hessian is `3N x 3N`.
    Cartesian,
    /// Redundant internals; the Hessian is over the primitives, which are
    /// regenerated from the (identical) starting geometry on resume.
    Internal,
}

/// The whole state of a BFGS loop at the top of an iteration: what the loop
/// variables hold after `step_idx += 1`. Restoring it and entering the loop
/// gives the same remaining steps as the run that wrote it, given the same
/// energies and gradients at the same geometries.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct OptState {
    pub space: SearchSpace,
    /// Cartesian coordinates of the current (accepted) point, Bohr.
    pub x: Vec<f64>,
    pub energy: f64,
    /// Cartesian gradient at `x`.
    pub grad: Vec<f64>,
    /// Inverse Hessian estimate in `space`.
    pub h_inv: Array2<f64>,
    pub prev_energy: f64,
    pub step_idx: usize,
    pub rejected: usize,
    pub fresh_point: bool,
    /// Trust radius (Cartesian, Bohr) or trust scale (internal).
    pub trust: f64,
    /// Every evaluated energy so far, in order.
    pub energy_trace: Vec<f64>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StateBits {
    space: SearchSpace,
    x: Vec<String>,
    energy: String,
    grad: Vec<String>,
    h_dim: usize,
    /// Row-major.
    h_inv: Vec<String>,
    prev_energy: String,
    step_idx: usize,
    rejected: usize,
    fresh_point: bool,
    trust: String,
    energy_trace: Vec<String>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Body {
    format: String,
    version: u64,
    build: BuildStamp,
    identity: Vec<IdentityField>,
    state: StateBits,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileJson {
    /// FNV-1a of the compact JSON of `body`, hex.
    checksum: String,
    body: Body,
}

fn encode(state: &OptState) -> StateBits {
    StateBits {
        space: state.space,
        x: bits_vec(&state.x),
        energy: bits(state.energy),
        grad: bits_vec(&state.grad),
        h_dim: state.h_inv.nrows(),
        h_inv: state.h_inv.iter().copied().map(bits).collect(),
        prev_energy: bits(state.prev_energy),
        step_idx: state.step_idx,
        rejected: state.rejected,
        fresh_point: state.fresh_point,
        trust: bits(state.trust),
        energy_trace: bits_vec(&state.energy_trace),
    }
}

fn decode(s: &StateBits) -> Result<OptState, CheckpointError> {
    let h = unbits_vec(&s.h_inv, "h_inv")?;
    let h_inv =
        Array2::from_shape_vec((s.h_dim, s.h_dim), h).map_err(|_| CheckpointError::Shape {
            array: "h_inv".to_string(),
            expected: format!("{0} x {0}", s.h_dim),
            found: format!("{} values", s.h_inv.len()),
        })?;
    Ok(OptState {
        space: s.space,
        x: unbits_vec(&s.x, "x")?,
        energy: unbits(&s.energy, "energy")?,
        grad: unbits_vec(&s.grad, "grad")?,
        h_inv,
        prev_energy: unbits(&s.prev_energy, "prev_energy")?,
        step_idx: s.step_idx,
        rejected: s.rejected,
        fresh_point: s.fresh_point,
        trust: unbits(&s.trust, "trust")?,
        energy_trace: unbits_vec(&s.energy_trace, "energy_trace")?,
    })
}

fn checksum(body: &Body) -> Result<String, CheckpointError> {
    let bytes = serde_json::to_vec(body)
        .map_err(|e| CheckpointError::Format(format!("cannot encode the state: {e}")))?;
    Ok(format!("{:016x}", fnv1a(&bytes)))
}

/// Encode a resume file.
fn to_bytes(
    identity: &[IdentityField],
    build: &BuildStamp,
    state: &OptState,
) -> Result<Vec<u8>, CheckpointError> {
    let body = Body {
        format: FORMAT.to_string(),
        version: VERSION,
        build: build.clone(),
        identity: identity.to_vec(),
        state: encode(state),
    };
    let file = FileJson {
        checksum: checksum(&body)?,
        body,
    };
    serde_json::to_vec(&file)
        .map_err(|e| CheckpointError::Format(format!("cannot encode the state: {e}")))
}

/// Decode and verify a resume file's bytes: format, version, checksum,
/// identity, build. Shapes are checked by [`OptPersist::take_restored`].
fn from_bytes(
    bytes: &[u8],
    identity: &[IdentityField],
    build: &BuildStamp,
) -> Result<OptState, CheckpointError> {
    let file: FileJson = serde_json::from_slice(bytes)
        .map_err(|e| CheckpointError::Format(format!("not an optimizer resume file: {e}")))?;
    let body = &file.body;
    if body.format != FORMAT {
        return Err(CheckpointError::Format(format!(
            "format {:?}, expected {FORMAT:?}",
            body.format
        )));
    }
    if body.version != VERSION {
        return Err(CheckpointError::Version {
            found: body.version,
        });
    }
    let computed = checksum(body)?;
    if computed != file.checksum {
        return Err(CheckpointError::Checksum {
            stored: u64::from_str_radix(&file.checksum, 16).unwrap_or(0),
            computed: u64::from_str_radix(&computed, 16).unwrap_or(0),
        });
    }
    check_identity(&body.identity, &body.build, identity, build)?;
    decode(&body.state)
}

/// The fields the optimizer adds to the caller's identity: the atoms, the
/// starting coordinates and the settings that decide the step sequence.
fn optimizer_fields(mol: &Molecule, opt: &OptimizeConfig) -> Vec<IdentityField> {
    let search = opt.requested_search();
    let mut out = vec![field(
        "geometry_driver",
        FieldClass::Method,
        "minimize".into(),
    )];
    out.extend(molecule_fields(mol, "start_coordinates"));
    for (name, value) in [
        ("optimize.trust_radius", bits(opt.trust_radius)),
        ("optimize.coordinates", format!("{:?}", search.coord_system)),
        (
            "optimize.initial_hessian",
            format!("{:?}", search.initial_hessian),
        ),
        (
            "optimize.trust_update",
            format!("{:?}", search.trust_update),
        ),
        ("optimize.scf_warm_start", opt.scf_warm_start.to_string()),
    ] {
        out.push(field(name, FieldClass::Method, value));
    }
    out
}

/// What a BFGS loop does with its state: the per-step record, the last
/// geometry, the resume file, and the state it starts from.
pub(crate) struct OptPersist {
    /// For the XYZ file and the record's coordinates; `None` for a loop over
    /// a coordinate vector that is not a molecule (periodic cells).
    template: Option<Molecule>,
    last_geometry: Option<PathBuf>,
    resume: Option<(PathBuf, Vec<IdentityField>, BuildStamp)>,
    restored: Option<OptState>,
}

impl OptPersist {
    /// The record only: no files, nothing restored.
    pub(crate) fn records_only() -> Self {
        Self {
            template: None,
            last_geometry: None,
            resume: None,
            restored: None,
        }
    }

    /// The bookkeeping `opt.restart` asks for an optimization starting at
    /// `mol`. With a resume file that exists, it is read and verified here,
    /// before any energy is evaluated.
    pub(crate) fn for_molecule(mol: &Molecule, opt: &OptimizeConfig) -> Result<Self, FerricError> {
        let mut out = Self {
            template: Some(mol.clone()),
            last_geometry: opt.restart.last_geometry.clone(),
            resume: None,
            restored: None,
        };
        let Some(ResumeSpec {
            path,
            identity,
            build,
        }) = opt.restart.resume.as_ref()
        else {
            return Ok(out);
        };
        let mut identity = identity.clone();
        identity.extend(optimizer_fields(mol, opt));
        match std::fs::read(path) {
            Ok(bytes) => {
                let state = from_bytes(&bytes, &identity, build)
                    .map_err(|e| resume_error(path, "optimizer resume file", &e))?;
                println!(
                    "Resuming the optimization from {} at step {} (E = {:.10} Ha, {} \
                     evaluations so far)",
                    path.display(),
                    state.step_idx,
                    state.energy,
                    state.energy_trace.len()
                );
                out.restored = Some(state);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                println!(
                    "Optimizer resume file {} does not exist yet; starting from the \
                     input geometry and writing it after every step",
                    path.display()
                );
            }
            Err(e) => {
                let err = CheckpointError::Io {
                    path: path.display().to_string(),
                    detail: e.to_string(),
                };
                return Err(resume_error(path, "optimizer resume file", &err));
            }
        }
        out.resume = Some((path.clone(), identity, build.clone()));
        Ok(out)
    }

    /// The restored state, checked against this loop's shape. Taken once.
    pub(crate) fn take_restored(
        &mut self,
        space: SearchSpace,
        n_coord: usize,
        n_hess: usize,
    ) -> Result<Option<OptState>, FerricError> {
        let Some(state) = self.restored.take() else {
            return Ok(None);
        };
        let path = self
            .resume
            .as_ref()
            .map_or_else(|| Path::new("?").to_path_buf(), |r| r.0.clone());
        let bad = |what: String| {
            resume_error(
                &path,
                "optimizer resume file",
                &CheckpointError::Format(what),
            )
        };
        if state.space != space {
            return Err(bad(format!(
                "it holds a {:?} search, this run is {:?} (internal coordinates that \
                 could not be built fall back to Cartesian)",
                state.space, space
            )));
        }
        if state.x.len() != n_coord
            || state.grad.len() != n_coord
            || state.h_inv.nrows() != n_hess
            || state.energy_trace.is_empty()
        {
            return Err(bad(format!(
                "its state has {} coordinates, {} gradient components and a {}x{} \
                 Hessian; this run needs {n_coord}, {n_coord} and {n_hess}x{n_hess}",
                state.x.len(),
                state.grad.len(),
                state.h_inv.nrows(),
                state.h_inv.ncols()
            )));
        }
        Ok(Some(state))
    }

    /// Record an evaluated point (and write it as the last geometry when it
    /// was accepted).
    pub(crate) fn evaluated(
        &self,
        step: usize,
        x: &[f64],
        energy: f64,
        grad: &[f64],
        step_norm: f64,
        accepted: bool,
    ) {
        match &self.template {
            Some(t) => record_point(
                "optimize",
                self.last_geometry.as_deref(),
                &molecule_at(t, x),
                step,
                energy,
                grad,
                step_norm,
                accepted,
            ),
            None => step_record("optimize", step, energy, grad, step_norm, accepted, x),
        }
    }

    /// Whether [`OptPersist::save`] writes anything (so the caller can skip
    /// building the state).
    pub(crate) fn saving(&self) -> bool {
        self.resume.is_some()
    }

    /// Replace the resume file with `state`. A failure is an error: the run
    /// was asked to be resumable.
    pub(crate) fn save(&self, state: &OptState) -> Result<(), FerricError> {
        let Some((path, identity, build)) = &self.resume else {
            return Ok(());
        };
        let bytes = to_bytes(identity, build, state)
            .map_err(|e| resume_error(path, "optimizer resume file", &e))?;
        write_atomic(path, &bytes).map_err(|e| {
            FerricError::General(format!(
                "could not write the optimizer resume file {}: {e}",
                path.display()
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build() -> BuildStamp {
        BuildStamp {
            version: "0.0.0".into(),
            commit: Some("abc".into()),
            dirty: Some(false),
        }
    }

    fn state() -> OptState {
        OptState {
            space: SearchSpace::Cartesian,
            x: vec![0.1, -0.0, f64::MIN_POSITIVE],
            energy: -1.5,
            grad: vec![1e-300, 2.0, -3.0],
            h_inv: Array2::from_shape_fn((3, 3), |(i, j)| (i * 3 + j) as f64 / 7.0),
            prev_energy: -1.25,
            step_idx: 4,
            rejected: 1,
            fresh_point: false,
            trust: 0.05,
            energy_trace: vec![-1.0, -1.25, -1.5, -1.4],
        }
    }

    fn id() -> Vec<IdentityField> {
        vec![field("method", FieldClass::Method, "rhf".into())]
    }

    #[test]
    fn a_state_round_trips_bit_for_bit() {
        let bytes = to_bytes(&id(), &build(), &state()).unwrap();
        let back = from_bytes(&bytes, &id(), &build()).unwrap();
        let s = state();
        assert_eq!(back.x.len(), 3);
        for (a, b) in back.x.iter().zip(&s.x) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(back, s);
    }

    #[test]
    fn a_flipped_digit_fails_the_checksum() {
        let mut text = String::from_utf8(to_bytes(&id(), &build(), &state()).unwrap()).unwrap();
        let at = text.find("\"energy\":\"").unwrap() + 12;
        let c = text.as_bytes()[at];
        let swapped = if c == b'0' { "1" } else { "0" };
        text.replace_range(at..=at, swapped);
        let err = from_bytes(text.as_bytes(), &id(), &build()).unwrap_err();
        assert!(matches!(err, CheckpointError::Checksum { .. }), "{err}");
    }

    #[test]
    fn another_identity_or_build_is_refused() {
        let bytes = to_bytes(&id(), &build(), &state()).unwrap();
        let other = vec![field("method", FieldClass::Method, "uhf".into())];
        let err = from_bytes(&bytes, &other, &build()).unwrap_err();
        assert!(matches!(err, CheckpointError::Identity(_)), "{err}");
        assert!(err.to_string().contains("method"), "{err}");
        let b2 = BuildStamp {
            commit: Some("def".into()),
            ..build()
        };
        let err = from_bytes(&bytes, &id(), &b2).unwrap_err();
        assert!(matches!(err, CheckpointError::OtherBuild { .. }), "{err}");
    }
}
