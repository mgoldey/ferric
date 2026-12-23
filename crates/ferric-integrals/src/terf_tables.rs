//! Where the terf/terfc interpolation tables are read from.
//!
//! One lookup serves every terf/terfc engine. The first of these that is set
//! wins, whether or not it holds usable tables:
//!
//! 1. an explicit directory argument;
//! 2. the environment variable [`TABLE_DIR_ENV`](crate::terf_tables::TABLE_DIR_ENV);
//! 3. the process-wide default of [`set_default_table_dir`](crate::terf_tables::set_default_table_dir), which
//!    `import ferric` points at the `ferric-terf-tables` package when that is
//!    installed.
//!
//! The shim only ever sees the resolved directory; it reads no variable of its
//! own for it, and caches the last table set it loaded by that directory.

use ferric_core::FerricError;
use std::ffi::{CString, OsString};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

/// Names the table directory; wins over [`set_default_table_dir`].
pub const TABLE_DIR_ENV: &str = "FERRIC_TERF_TABLE_DIR";

/// The files a table directory holds, finest grid first (the shim's `specs`).
pub const TABLE_FILES: [&str; 4] = ["16_4_2.bin", "8_10_5.bin", "4_20_20.bin", "2_20_80.bin"];

/// How to get the tables: the one hint every terf/terfc table error ends with.
const INSTALL_HINT: &str = "Install the tables with `pip install \"ferric[terf]\"`, or set \
     FERRIC_TERF_TABLE_DIR to a directory that holds them (terf-tables/ in the ferric repository)";

static DEFAULT_DIR: RwLock<Option<PathBuf>> = RwLock::new(None);

/// Set (or with `None` clear) the directory used when neither an explicit
/// argument nor [`TABLE_DIR_ENV`] names one. Process-wide; nothing is read or
/// checked here, and engines that exist keep the tables they have.
pub fn set_default_table_dir(dir: Option<PathBuf>) {
    *DEFAULT_DIR.write().unwrap_or_else(|e| e.into_inner()) = dir;
}

/// The directory an engine created now, with no explicit argument, reads its
/// tables from; `None` if there is none. The directory is not checked.
pub fn table_dir() -> Option<PathBuf> {
    lookup(None).map(|(dir, _)| dir)
}

/// Which rule of the lookup named a directory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    Argument,
    Environment,
    Default,
}

impl Source {
    fn label(self) -> &'static str {
        match self {
            Source::Argument => "the table_dir argument",
            Source::Environment => TABLE_DIR_ENV,
            Source::Default => "the installed ferric-terf-tables package",
        }
    }
}

/// The lookup order. An empty path counts as not set.
fn pick(
    explicit: Option<PathBuf>,
    env: Option<OsString>,
    default: Option<PathBuf>,
) -> Option<(PathBuf, Source)> {
    [
        (explicit, Source::Argument),
        (env.map(PathBuf::from), Source::Environment),
        (default, Source::Default),
    ]
    .into_iter()
    .find_map(|(dir, source)| {
        dir.filter(|d| !d.as_os_str().is_empty())
            .map(|d| (d, source))
    })
}

fn lookup(explicit: Option<&Path>) -> Option<(PathBuf, Source)> {
    let default = DEFAULT_DIR
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    pick(
        explicit.map(Path::to_path_buf),
        std::env::var_os(TABLE_DIR_ENV),
        default,
    )
}

/// A resolved table directory, ready to hand to the shim.
pub(crate) struct TableDir {
    path: PathBuf,
    source: Source,
    c_path: CString,
}

impl TableDir {
    /// Apply the lookup order. `what` names the caller in the error.
    pub(crate) fn resolve(explicit: Option<&Path>, what: &str) -> Result<Self, FerricError> {
        let Some((path, source)) = lookup(explicit) else {
            return Err(FerricError::Libint(format!(
                "{what} needs the terf/terfc interpolation tables, and no table directory was \
                 found. {INSTALL_HINT}"
            )));
        };
        let c_path = c_path(&path).ok_or_else(|| {
            FerricError::Libint(format!(
                "{what}: the terf/terfc table directory {} (from {}) is not a usable path",
                path.display(),
                source.label()
            ))
        })?;
        Ok(TableDir {
            path,
            source,
            c_path,
        })
    }

    /// NUL-terminated path for the shim; valid while `self` lives.
    pub(crate) fn as_ptr(&self) -> *const std::os::raw::c_char {
        self.c_path.as_ptr()
    }

    /// The error for a shim that could not make an engine from this directory:
    /// it names the first missing or corrupt file.
    pub(crate) fn load_error(&self, what: &str) -> FerricError {
        let place = format!("{} (from {})", self.path.display(), self.source.label());
        FerricError::Libint(match first_defect(&self.path) {
            Some(defect) => format!(
                "{what}: the terf/terfc interpolation tables in {place} cannot be used: \
                 {defect}. {INSTALL_HINT}"
            ),
            None => format!(
                "{what}: the integral engine could not be created; the terf/terfc \
                 interpolation tables in {place} look complete"
            ),
        })
    }
}

#[cfg(unix)]
fn c_path(path: &Path) -> Option<CString> {
    use std::os::unix::ffi::OsStrExt;
    CString::new(path.as_os_str().as_bytes()).ok()
}

/// UTF-8, which the shim opens as such on Windows.
#[cfg(not(unix))]
fn c_path(path: &Path) -> Option<CString> {
    CString::new(path.to_str()?).ok()
}

/// The first file of [`TABLE_FILES`] in `dir` that is missing or whose length
/// does not match its header, described; `None` if all four pass. Values are
/// not checked.
fn first_defect(dir: &Path) -> Option<String> {
    TABLE_FILES
        .iter()
        .find_map(|name| file_defect(&dir.join(name)).map(|d| format!("{name} {d}")))
}

fn file_defect(path: &Path) -> Option<String> {
    let mut file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Some("is missing".into()),
        Err(e) => return Some(format!("cannot be opened ({e})")),
    };
    // Header: four little-endian i32 (nS, ns, m depth, n depth), then that
    // many f64.
    let mut header = [0u8; 16];
    if file.read_exact(&mut header).is_err() {
        return Some("is corrupt (no complete header)".into());
    }
    let expected = header.as_chunks::<4>().0.iter().try_fold(8u64, |acc, b| {
        u64::try_from(i32::from_le_bytes(*b))
            .ok()
            .filter(|&n| n > 0)
            .and_then(|n| acc.checked_mul(n))
    });
    let Some(expected) = expected.and_then(|data| data.checked_add(16)) else {
        return Some("is corrupt (bad header)".into());
    };
    match file.metadata() {
        Ok(m) if m.len() == expected => None,
        Ok(m) => Some(format!(
            "is corrupt ({} bytes, its header says {expected})",
            m.len()
        )),
        Err(e) => Some(format!("cannot be read ({e})")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &str) -> Option<PathBuf> {
        Some(PathBuf::from(s))
    }

    fn e(s: &str) -> Option<OsString> {
        Some(OsString::from(s))
    }

    #[test]
    fn explicit_then_environment_then_default() {
        let got = |a, b, c| pick(a, b, c).map(|(d, s)| (d.to_str().unwrap().to_owned(), s));
        let is = |s: &str, src: Source| Some((s.to_owned(), src));
        assert_eq!(got(p("a"), e("b"), p("c")), is("a", Source::Argument));
        assert_eq!(got(None, e("b"), p("c")), is("b", Source::Environment));
        assert_eq!(got(None, None, p("c")), is("c", Source::Default));
        assert_eq!(got(None, None, None), None);
        // Set but empty is not set.
        assert_eq!(got(p(""), e(""), p("c")), is("c", Source::Default));
        assert_eq!(got(p(""), e(""), p("")), None);
    }

    #[test]
    fn the_committed_tables_have_no_defect() {
        let repo = ferric_testkit::paths::workspace_root().join("terf-tables");
        assert_eq!(first_defect(&repo), None);
    }

    #[test]
    fn a_defect_names_the_file_and_what_is_wrong() {
        let dir = tempfile::tempdir().unwrap();
        let write = |name: &str, bytes: &[u8]| std::fs::write(dir.path().join(name), bytes);
        let table = |dims: [i32; 4], n: usize| {
            let mut b: Vec<u8> = dims.iter().flat_map(|d| d.to_le_bytes()).collect();
            b.resize(16 + 8 * n, 0);
            b
        };
        let defect = || first_defect(dir.path());
        assert_eq!(defect().unwrap(), "16_4_2.bin is missing");
        for name in TABLE_FILES {
            write(name, &table([2, 2, 3, 1], 12)).unwrap();
        }
        assert_eq!(defect(), None);
        write("8_10_5.bin", &table([2, 2, 3, 1], 11)).unwrap();
        assert_eq!(
            defect().unwrap(),
            "8_10_5.bin is corrupt (104 bytes, its header says 112)"
        );
        write("8_10_5.bin", &[1, 0, 0]).unwrap();
        assert!(defect().unwrap().contains("no complete header"));
        write("8_10_5.bin", &table([2, -2, 3, 1], 12)).unwrap();
        assert!(defect().unwrap().contains("bad header"));
    }

    #[test]
    fn the_file_names_are_the_shims() {
        let shim = include_str!("../shim/shim.cc");
        for name in TABLE_FILES {
            assert!(shim.contains(&format!("\"{name}\"")), "{name}");
        }
    }
}
