//! The finite-difference Hessian's sidecar of completed gradient rows.
//!
//! A JSON Lines file: one header line (format, version, build, identity),
//! then one line per displaced gradient (`coordinate`, `sign`, the `3N`
//! components as bit patterns), each line `{"checksum": .., "body": ..}` with
//! FNV-1a over the compact JSON of its body. Rows are appended and fsynced
//! as they are computed, so a kill loses at most the row in flight.

use super::{
    bits, bits_vec, check_identity, field, fnv1a, molecule_fields, resume_error, unbits_vec,
    write_atomic, ResumeSpec,
};
use crate::checkpoint::{BuildStamp, CheckpointError, FieldClass, IdentityField};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

const FORMAT: &str = "ferric-fd-hessian-rows";
const VERSION: u64 = 1;
const WHAT: &str = "finite-difference Hessian resume file";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    format: String,
    version: u64,
    build: BuildStamp,
    identity: Vec<IdentityField>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    /// The displaced Cartesian coordinate, `3 * atom + xyz`.
    coordinate: usize,
    /// `"+"` or `"-"`.
    sign: String,
    /// The gradient at that displacement, flat `3N`, row-major `(atom, xyz)`.
    gradient: Vec<String>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Line<T> {
    checksum: String,
    body: T,
}

fn line_of<T: Serialize>(body: T) -> Result<Vec<u8>, CheckpointError> {
    let enc = |e: serde_json::Error| CheckpointError::Format(format!("cannot encode: {e}"));
    let checksum = format!("{:016x}", fnv1a(&serde_json::to_vec(&body).map_err(enc)?));
    let mut out = serde_json::to_vec(&Line { checksum, body }).map_err(enc)?;
    out.push(b'\n');
    Ok(out)
}

fn parse_line<T: Serialize + DeserializeOwned>(
    text: &[u8],
    lineno: usize,
) -> Result<T, CheckpointError> {
    let line: Line<T> = serde_json::from_slice(text)
        .map_err(|e| CheckpointError::Format(format!("line {lineno} does not parse: {e}")))?;
    let bytes = serde_json::to_vec(&line.body)
        .map_err(|e| CheckpointError::Format(format!("line {lineno}: {e}")))?;
    let computed = fnv1a(&bytes);
    let stored = u64::from_str_radix(&line.checksum, 16).unwrap_or(!computed);
    if stored != computed {
        return Err(CheckpointError::Checksum { stored, computed });
    }
    Ok(line.body)
}

fn sign_str(plus: bool) -> &'static str {
    if plus {
        "+"
    } else {
        "-"
    }
}

/// The completed rows of one stencil, and the open file new rows go to.
pub(crate) struct FdRows {
    path: PathBuf,
    n_coord: usize,
    rows: BTreeMap<(usize, bool), Vec<f64>>,
    file: File,
}

impl FdRows {
    /// Open (or create) the sidecar for the stencil of `delta` around `mol`.
    /// An existing file must carry this identity and build; its complete rows
    /// are loaded, a torn last line is cut off.
    pub(crate) fn open(spec: &ResumeSpec, mol: &Molecule, delta: f64) -> Result<Self, FerricError> {
        let n_coord = 3 * mol.atoms.len();
        let mut identity = spec.identity.clone();
        identity.push(field(
            "geometry_driver",
            FieldClass::Method,
            "fd-hessian".into(),
        ));
        identity.extend(molecule_fields(mol, "reference_coordinates"));
        identity.push(field("fd.delta", FieldClass::Method, bits(delta)));
        let path = spec.path.clone();
        let err = |e: CheckpointError| resume_error(&path, WHAT, &e);
        let io = |e: std::io::Error| {
            err(CheckpointError::Io {
                path: path.display().to_string(),
                detail: e.to_string(),
            })
        };
        let rows = match std::fs::read(&path) {
            Ok(bytes) => load(&path, &bytes, &identity, &spec.build, n_coord).map_err(err)?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let header = Header {
                    format: FORMAT.to_string(),
                    version: VERSION,
                    build: spec.build.clone(),
                    identity,
                };
                write_atomic(&path, &line_of(header).map_err(err)?).map_err(io)?;
                BTreeMap::new()
            }
            Err(e) => return Err(io(e)),
        };
        let file = OpenOptions::new().append(true).open(&path).map_err(io)?;
        if !rows.is_empty() {
            println!(
                "Finite-difference Hessian: {} of {} displaced gradients restored from {}",
                rows.len(),
                2 * n_coord,
                path.display()
            );
        }
        Ok(Self {
            path,
            n_coord,
            rows,
            file,
        })
    }

    /// The stored gradient of displacement `(coordinate, plus)`, if any.
    pub(crate) fn get(&self, coordinate: usize, plus: bool) -> Option<&[f64]> {
        self.rows.get(&(coordinate, plus)).map(Vec::as_slice)
    }

    /// Append a computed row and make it durable.
    pub(crate) fn append(
        &mut self,
        coordinate: usize,
        plus: bool,
        gradient: &[f64],
    ) -> Result<(), FerricError> {
        debug_assert_eq!(gradient.len(), self.n_coord);
        let row = Row {
            coordinate,
            sign: sign_str(plus).to_string(),
            gradient: bits_vec(gradient),
        };
        let bytes = line_of(row).map_err(|e| resume_error(&self.path, WHAT, &e))?;
        self.file
            .write_all(&bytes)
            .and_then(|()| self.file.sync_data())
            .map_err(|e| {
                FerricError::General(format!(
                    "could not append to the {WHAT} {}: {e}",
                    self.path.display()
                ))
            })?;
        self.rows.insert((coordinate, plus), gradient.to_vec());
        Ok(())
    }
}

/// Parse a sidecar's bytes; cut a torn final line off the file at `path`.
fn load(
    path: &Path,
    bytes: &[u8],
    identity: &[IdentityField],
    build: &BuildStamp,
    n_coord: usize,
) -> Result<BTreeMap<(usize, bool), Vec<f64>>, CheckpointError> {
    let complete = bytes.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
    let mut lines = bytes[..complete]
        .split(|&b| b == b'\n')
        .filter(|l| !l.is_empty());
    let first = lines
        .next()
        .ok_or_else(|| CheckpointError::Format("the file has no header line".into()))?;
    let header: Header = parse_line(first, 1)?;
    if header.format != FORMAT {
        return Err(CheckpointError::Format(format!(
            "format {:?}, expected {FORMAT:?}",
            header.format
        )));
    }
    if header.version != VERSION {
        return Err(CheckpointError::Version {
            found: header.version,
        });
    }
    check_identity(&header.identity, &header.build, identity, build)?;
    let mut rows = BTreeMap::new();
    for (k, text) in lines.enumerate() {
        let lineno = k + 2;
        let row: Row = parse_line(text, lineno)?;
        let plus = match row.sign.as_str() {
            "+" => true,
            "-" => false,
            other => {
                return Err(CheckpointError::Format(format!(
                    "line {lineno}: sign {other:?}"
                )))
            }
        };
        if row.coordinate >= n_coord || row.gradient.len() != n_coord {
            return Err(CheckpointError::Format(format!(
                "line {lineno}: coordinate {} with {} components, for {n_coord} coordinates",
                row.coordinate,
                row.gradient.len()
            )));
        }
        let g = unbits_vec(&row.gradient, "gradient")?;
        if rows.insert((row.coordinate, plus), g).is_some() {
            return Err(CheckpointError::Format(format!(
                "line {lineno}: displacement {}{} is stored twice",
                row.coordinate,
                sign_str(plus)
            )));
        }
    }
    // Only now, with the file known to be this run's: cut off what a kill
    // during an append leaves, a last line with no newline (the header's
    // first write is atomic, so never that).
    if complete < bytes.len() {
        println!(
            "note: {} ends in an incomplete line ({} bytes, an interrupted append); \
             it is dropped and that row recomputed",
            path.display(),
            bytes.len() - complete
        );
        let f = OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(|e| CheckpointError::Io {
                path: path.display().to_string(),
                detail: e.to_string(),
            })?;
        f.set_len(complete as u64)
            .and_then(|()| f.sync_all())
            .map_err(|e| CheckpointError::Io {
                path: path.display().to_string(),
                detail: e.to_string(),
            })?;
    }
    Ok(rows)
}
