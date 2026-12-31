//! Raw FFI declarations for the libecpint ECP shim (`shim/ecp_shim.cc`).
//!
//! Independent of the libint2 shim FFI ([`crate::ffi`]). Computes the dense
//! Cartesian ECP matrix `V_ECP` for a molecule with ECP centers.
//!
//! libecpint applies no internal normalization to the Gaussian contraction
//! coefficients, so the caller must supply fully-normalized coefficients
//! (primitive normalization folded in, contraction normalized).

use std::os::raw::{c_double, c_int};

/// One Gaussian basis shell (Cartesian), flattened for the ECP shim.
#[repr(C)]
pub struct CEcpGShell {
    /// Angular momentum of the shell (always treated as Cartesian).
    pub l: c_int,
    /// Number of primitives: the length of `exponents` and `coefficients`.
    pub nprim: c_int,
    /// Shell centre x coordinate, Bohr.
    pub x: c_double,
    /// Shell centre y coordinate, Bohr.
    pub y: c_double,
    /// Shell centre z coordinate, Bohr.
    pub z: c_double,
    /// Primitive exponents, `nprim` doubles.
    pub exponents: *const c_double,
    /// Contraction coefficients, `nprim` doubles, with the primitive
    /// normalization already folded in (libecpint applies none; see the
    /// module docs).
    pub coefficients: *const c_double,
}

impl std::fmt::Debug for CEcpGShell {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CEcpGShell")
            .field("l", &self.l)
            .field("nprim", &self.nprim)
            .field("x", &self.x)
            .field("y", &self.y)
            .field("z", &self.z)
            .finish_non_exhaustive()
    }
}

/// One ECP center: a flat list of `nterm` semilocal primitives.
#[repr(C)]
pub struct CEcpCenter {
    /// ECP centre x coordinate, Bohr.
    pub x: c_double,
    /// ECP centre y coordinate, Bohr.
    pub y: c_double,
    /// ECP centre z coordinate, Bohr.
    pub z: c_double,
    /// Number of semilocal primitives across all angular-momentum channels.
    pub nterm: c_int,
    /// Angular momentum of each primitive, `nterm` ints. The channel with the
    /// largest value is the local term (libecpint decides this internally).
    pub ams: *const c_int,
    /// Power of r of each primitive (the literal BSE `r_exponents` value), `nterm` ints.
    pub ns: *const c_int,
    /// Gaussian exponent of each primitive, `nterm` doubles.
    pub exponents: *const c_double,
    /// Coefficient of each primitive, `nterm` doubles.
    pub coefficients: *const c_double,
}

impl std::fmt::Debug for CEcpCenter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CEcpCenter")
            .field("x", &self.x)
            .field("y", &self.y)
            .field("z", &self.z)
            .field("nterm", &self.nterm)
            .finish_non_exhaustive()
    }
}

unsafe extern "C" {
    /// Compute the dense Cartesian ECP matrix into `out_vecp` (ncart*ncart, row-major).
    /// Returns 0 on success, negative on error.
    pub fn ferric_ecp_matrix(
        shells: *const CEcpGShell,
        nshell: c_int,
        ecps: *const CEcpCenter,
        necp: c_int,
        out_vecp: *mut c_double,
    ) -> c_int;

    /// Total number of Cartesian functions for the given shells.
    pub fn ferric_ecp_ncart(shells: *const CEcpGShell, nshell: c_int) -> c_int;

    /// Number of distinct atomic centers libecpint infers from these shells +
    /// ECPs (dedup by 1e-4 Bohr, shells first then ECP centers). Needed to size
    /// the derivative buffer and to map libecpint atom ids back onto the
    /// caller's own atom list. Negative on error.
    pub fn ferric_ecp_natoms(
        shells: *const CEcpGShell,
        nshell: c_int,
        ecps: *const CEcpCenter,
        necp: c_int,
    ) -> c_int;

    /// Compute first derivatives of the Cartesian ECP matrix w.r.t. every atomic
    /// coordinate into `out_derivs` (3*natoms*ncart*ncart, row-major, ordered
    /// `{A_x, A_y, A_z, B_x, ...}` over libecpint's inferred atom ids).
    /// `out_natoms` receives the inferred natoms. Returns 0 on success.
    pub fn ferric_ecp_matrix_deriv(
        shells: *const CEcpGShell,
        nshell: c_int,
        ecps: *const CEcpCenter,
        necp: c_int,
        out_derivs: *mut c_double,
        out_natoms: *mut c_int,
    ) -> c_int;

    /// Rectangular Cartesian ECP block between two independent shell lists
    /// at arbitrary centres (periodic ECP): `out[ncart(bra)][ncart(ket)]`
    /// (row-major, zeroed first) `= Σ_{(a,b,u) enabled by mask} ⟨a|U_u|b⟩`.
    /// `mask` is null (every triple) or `nbra*nket*necp` bytes indexed
    /// `(a*nket + b)*necp + u`. `out_len` must equal
    /// `ncart(bra) * ncart(ket)` (checked; mismatch = error, nothing
    /// written). No internal distance screening. Returns 0 on success.
    pub fn ferric_ecp_block(
        bra: *const CEcpGShell,
        nbra: c_int,
        ket: *const CEcpGShell,
        nket: c_int,
        ecps: *const CEcpCenter,
        necp: c_int,
        mask: *const u8,
        out: *mut c_double,
        out_len: i64,
    ) -> c_int;

    /// First derivatives of the [`ferric_ecp_block`] block with respect to
    /// the bra-shell, ket-shell and ECP-centre positions, per enabled triple
    /// (the TRUE partials, also for a shell sitting on the ECP centre — see
    /// `ecp_shim.h`): `out_bra[3][ncb][nck]`, `out_ket[3][ncb][nck]`,
    /// `out_centre[ngroup][3][ncb][nck]` accumulated under
    /// `centre_group[u] ∈ [0, ngroup)` (checked), centre `= −(bra + ket)` per
    /// triple. All outputs zeroed first; `out_len` must equal
    /// `ncart(bra) * ncart(ket)` (checked). Returns 0 on success.
    pub fn ferric_ecp_block_deriv(
        bra: *const CEcpGShell,
        nbra: c_int,
        ket: *const CEcpGShell,
        nket: c_int,
        ecps: *const CEcpCenter,
        necp: c_int,
        mask: *const u8,
        centre_group: *const c_int,
        ngroup: c_int,
        out_bra: *mut c_double,
        out_ket: *mut c_double,
        out_centre: *mut c_double,
        out_len: i64,
    ) -> c_int;
}

/// Success status code from the ECP C shim.
pub const FERRIC_ECP_OK: c_int = 0;
