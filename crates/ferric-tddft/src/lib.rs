#![allow(rustdoc::broken_intra_doc_links, rustdoc::private_intra_doc_links)]
//! Linear-response TDDFT: Tamm-Dancoff approximation (TDA/CIS) and
//! full Casida equations for closed-shell references (singlets or triplets)
//! and spin-conserving excitations of UHF/UKS references, including
//! range-separated hybrids, by a dense or a matrix-free Davidson eigensolver.

pub mod certificate;
pub mod character;
/// The settings, start vectors and outcome of the response eigensolves
/// (`ferric_core::davidson`; the BSE drivers in `ferric-gw` use them too),
/// re-exported here under their original path. The solvers are
/// [`ferric_solve::response::davidson_tda`] and
/// [`ferric_solve::casida::davidson_casida`].
pub use ferric_core::davidson;
mod matvec;
mod pcm;
pub mod tddft;
mod unrestricted;
mod vv_store;

pub use character::AtomPartitioner;
pub use tddft::{
    run_tddft, run_tddft_on, AtomCharacter, AtomCharacterSet, AtomPartition, Excitation, PairSpin,
    PcmResponseRecord, PcmSolvation, ResponseKernel, ResponseMemory, ResponseSpin, RootAmplitudes,
    TddftConfig, TddftMethod, TddftPcm, TddftResult, TddftSolver,
};
