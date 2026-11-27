//! Linear-response TDDFT: Tamm-Dancoff approximation (TDA/CIS) and
//! full Casida equations for closed-shell references (singlets or triplets)
//! and spin-conserving excitations of UHF/UKS references, including
//! range-separated hybrids, by a dense or a matrix-free Davidson eigensolver.

pub mod certificate;
pub mod character;
pub mod davidson;
mod matvec;
mod pcm;
pub mod tddft;
mod unrestricted;

pub use tddft::{
    run_tddft, run_tddft_on, Excitation, PairSpin, PcmResponseRecord, PcmSolvation, ResponseSpin,
    RootAmplitudes, TddftConfig, TddftMethod, TddftPcm, TddftResult, TddftSolver,
};
