//! Sumcheck proof and error types.

#![allow(unused_imports)]

extern crate alloc;

use crate::field::SumcheckField;
use alloc::vec::Vec;
use core::fmt;

/// Output of the sumcheck protocol (Thaler Proposition 4.1).
///
/// Contains the prover's round polynomials, the verifier's challenges,
/// and the prover's claimed final evaluation. The verifier reconstructs
/// consistency checks from this data; the final oracle check (verifying
/// `final_value == g(r_1, ..., r_v)`) is the caller's responsibility.
#[derive(Clone, Debug)]
pub struct SumcheckProof<F: SumcheckField> {
    /// Round polynomial values, EvalsInfty wire format: `round_polys[j]`
    /// contains `d = degree` values per round.
    ///
    /// - `d == 1`: `[g_j(0)]`. `g_j(1)` is derived from the consistency
    ///   check `g_j(0) + g_j(1) = claim`.
    /// - `d >= 2`: `[g_j(0), g_j(∞), g_j(2), g_j(3), ..., g_j(d-1)]` where
    ///   `g_j(∞)` is the leading coefficient (coefficient of `x^d`).
    ///   `g_j(1)` is derived from the consistency check as above.
    ///
    /// If the finite nodes repeat, slots 2 through d-1 carry coefficients
    /// of those powers instead. See [`crate::sumcheck_prover::encode_round`].
    pub round_polys: Vec<Vec<F>>,

    /// Verifier challenges `r_1, ..., r_v`.
    pub challenges: Vec<F>,

    /// Prover's claimed value `g(r_1, ..., r_v)`.
    pub final_value: F,
}

/// Sumcheck verification error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SumcheckError {
    /// Round `j` consistency check failed: `g_j(0) + g_j(1) != claim`.
    ConsistencyCheck { round: usize },
    /// Round polynomial has wrong degree.
    DegreeMismatch {
        round: usize,
        expected: usize,
        got: usize,
    },
    /// Final evaluation mismatch.
    FinalEvaluation,
    /// Transcript error (e.g., malformed prover message).
    TranscriptError { round: usize },
    /// Per-round hook failed (e.g., proof-of-work verification).
    HookError { round: usize },
}

impl fmt::Display for SumcheckError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SumcheckError::ConsistencyCheck { round } => {
                write!(f, "round {round}: consistency check failed")
            }
            SumcheckError::DegreeMismatch {
                round,
                expected,
                got,
            } => write!(
                f,
                "round {round}: degree mismatch: expected <= {expected}, got {got}"
            ),
            SumcheckError::FinalEvaluation => {
                write!(f, "final evaluation mismatch")
            }
            SumcheckError::TranscriptError { round } => {
                write!(f, "round {round}: transcript error")
            }
            SumcheckError::HookError { round } => {
                write!(f, "round {round}: hook error")
            }
        }
    }
}
