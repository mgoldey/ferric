//! Reader for the packed bundled basis sets written by `build.rs`.
//!
//! The blob holds a deflated index (per bundled file stem, each element's
//! list of shell-pool indices and ECP; the ECP pool; where each pool shell
//! sits) and the pool of distinct BSE shells as independently deflated
//! chunks of JSON. The index is inflated and parsed once per process, on the
//! first [`super::bundled`] call; a shell is inflated (its chunk, once),
//! parsed and converted to ferric [`Shell`]s the first time a set that uses
//! it is requested, and cloned out of that cache afterwards. So a run that
//! asks for cc-pVDZ pays for cc-pVDZ's shells, not for all 64 sets'
//! (MEASURED 2026-12-05: inflating, parsing and converting the whole pool
//! took 94 ms of the CLI's ~0.15 s fixed cost). The shell conversion is the
//! same [`super::convert_bse_shell`] that [`super::load_bse_json`] uses, so a
//! bundled set and the same JSON loaded from disk produce identical
//! [`BasisSet`]s (tested).

use super::{convert_bse_shell, parse_ecp_block, BasisSet, BseEcpPotential, BseShell, Shell};
use crate::FerricError;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::OnceLock;

static BLOB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/bundled_bases.bin"));

#[derive(Deserialize)]
struct PackedEcp {
    ecp_electrons: i32,
    ecp_potentials: Vec<BseEcpPotential>,
}

#[derive(Deserialize)]
struct PackedElement {
    /// Indices into the shell pool, in the source file's order.
    s: Vec<usize>,
    /// Index into the ECP pool, if the element carries an ECP.
    e: Option<usize>,
}

#[derive(Deserialize)]
struct PackedSet {
    elements: HashMap<String, PackedElement>,
}

/// The deflated index at the head of the blob.
#[derive(Deserialize)]
struct PackedIndex {
    ecps: Vec<PackedEcp>,
    sets: HashMap<String, PackedSet>,
    /// Pool shell i: `[chunk, offset, length]` of its JSON in the chunk.
    shells: Vec<[usize; 3]>,
    /// Chunk j: `[offset in the chunk area, deflated length, raw length]`.
    chunks: Vec<[usize; 3]>,
}

struct Library {
    index: PackedIndex,
    /// The deflated chunks, after the index.
    chunk_area: &'static [u8],
    /// Chunk j inflated, on first use.
    chunks: Vec<OnceLock<Result<Vec<u8>, String>>>,
    /// Pool shell i converted to ferric shells (an SP shell gives two), on
    /// first use.
    shells: Vec<OnceLock<Result<Vec<Shell>, String>>>,
}

fn library() -> Result<&'static Library, FerricError> {
    static LIB: OnceLock<Result<Library, String>> = OnceLock::new();
    LIB.get_or_init(|| load().map_err(|e| e.to_string()))
        .as_ref()
        .map_err(|e| FerricError::Basis(e.clone()))
}

fn blob_error(what: impl std::fmt::Display) -> FerricError {
    FerricError::Basis(format!("bundled basis blob: {what}"))
}

fn load() -> Result<Library, FerricError> {
    let (len, rest) = BLOB
        .split_at_checked(8)
        .ok_or_else(|| blob_error("truncated"))?;
    let len = u64::from_le_bytes(len.try_into().expect("8 bytes")) as usize;
    let (index, chunk_area) = rest
        .split_at_checked(len)
        .ok_or_else(|| blob_error("index runs past the end"))?;
    let raw = miniz_oxide::inflate::decompress_to_vec(index)
        .map_err(|e| blob_error(format!("index inflate failed: {e:?}")))?;
    let index: PackedIndex = serde_json::from_slice(&raw).map_err(blob_error)?;
    Ok(Library {
        chunks: (0..index.chunks.len()).map(|_| OnceLock::new()).collect(),
        shells: (0..index.shells.len()).map(|_| OnceLock::new()).collect(),
        index,
        chunk_area,
    })
}

impl Library {
    /// Chunk `j`, inflated.
    fn chunk(&self, j: usize) -> Result<&[u8], FerricError> {
        let cell = self
            .chunks
            .get(j)
            .ok_or_else(|| blob_error(format!("no chunk {j}")))?;
        cell.get_or_init(|| {
            let [at, len, raw_len] = self.index.chunks[j];
            let bytes = self
                .chunk_area
                .get(at..at + len)
                .ok_or_else(|| format!("bundled basis blob: chunk {j} runs past the end"))?;
            let raw = miniz_oxide::inflate::decompress_to_vec(bytes)
                .map_err(|e| format!("bundled basis blob: chunk {j} inflate failed: {e:?}"))?;
            if raw.len() != raw_len {
                return Err(format!(
                    "bundled basis blob: chunk {j} inflated to the wrong size"
                ));
            }
            Ok(raw)
        })
        .as_deref()
        .map_err(|e| FerricError::Basis(e.clone()))
    }

    /// Pool shell `i` as ferric shells.
    fn shell(&self, i: usize) -> Result<&[Shell], FerricError> {
        let cell = self
            .shells
            .get(i)
            .ok_or_else(|| blob_error(format!("no shell {i}")))?;
        let convert = || -> Result<Vec<Shell>, FerricError> {
            let [j, off, len] = self.index.shells[i];
            let text = self
                .chunk(j)?
                .get(off..off + len)
                .ok_or_else(|| blob_error(format!("shell {i} runs past its chunk")))?;
            let sh: BseShell = serde_json::from_slice(text).map_err(blob_error)?;
            let mut out = Vec::with_capacity(1);
            convert_bse_shell(&sh, &mut out)?;
            Ok(out)
        };
        cell.get_or_init(|| convert().map_err(|e| e.to_string()))
            .as_deref()
            .map_err(|e| FerricError::Basis(e.clone()))
    }
}

/// Stems of every packed file (every bundled JSON but the ones build.rs skips).
#[cfg(test)]
pub(super) fn packed_stems() -> Vec<String> {
    let mut v: Vec<String> = library().unwrap().index.sets.keys().cloned().collect();
    v.sort();
    v
}

/// Build the [`BasisSet`] for bundled file `stem`, named `name`.
pub(super) fn basis_set(stem: &str, name: &str) -> Result<BasisSet, FerricError> {
    let lib = library()?;
    let set = lib.index.sets.get(stem).ok_or_else(|| {
        FerricError::Basis(format!(
            "bundled basis file {stem}.json is not in the packed library"
        ))
    })?;
    let corrupt = |what: &str, i: usize| {
        FerricError::Basis(format!(
            "bundled basis {stem}: {what} index {i} out of range"
        ))
    };
    let mut shells: HashMap<i32, Vec<Shell>> = HashMap::new();
    let mut ecps = HashMap::new();
    for (z_str, el) in &set.elements {
        let z: i32 = z_str
            .parse()
            .map_err(|e| FerricError::Basis(format!("bad element key {z_str:?}: {e}")))?;
        for &i in &el.s {
            if i >= lib.shells.len() {
                return Err(corrupt("shell", i));
            }
            shells
                .entry(z)
                .or_default()
                .extend(lib.shell(i)?.iter().cloned());
        }
        if let Some(i) = el.e {
            let ecp = lib.index.ecps.get(i).ok_or_else(|| corrupt("ECP", i))?;
            ecps.insert(
                z,
                parse_ecp_block(z, ecp.ecp_electrons, &ecp.ecp_potentials)?,
            );
        }
    }
    Ok(BasisSet {
        name: name.to_string(),
        shells,
        ecps,
    })
}
