//! Sumcheck verifier (Thaler Proposition 4.1).
//!
//! [`sumcheck_verify()`] checks a sumcheck proof against a claimed sum
//! and returns the challenges along with the final claim.
//!
//! The verifier handles round checks (consistency, Lagrange interpolation).
//! The **oracle check** — verifying `final_claim == g(r)` — is the caller's
//! responsibility. This separation matches the textbook decomposition and
//! every real-world usage pattern:
//!
//! - **Standalone:** evaluate the known polynomial at `result.challenges` and compare with `result.final_claim`
//! - **Composed (WHIR, GKR):** pass `result.final_claim` to the next layer
//! - **Custom (WARP):** compute the expected value from `result.challenges`
//!
//! # Wire format
//!
//! Round polynomials are communicated in the **EvalsInfty** format (see
//! [`crate::sumcheck_prover::SumcheckProver::round`]). The prover sends
//! `d = degree` values per round:
//!
//! - `d == 1`: `[h(0)]` — verifier derives `h(1) = claim - h(0)`.
//! - `d >= 2`: `[h(0), h(∞), h(2), ..., h(d-1)]`, where `h(∞)` is the
//!   leading coefficient. Verifier derives `h(1) = claim - h(0)` from the
//!   consistency constraint `h(0) + h(1) = claim`.
//!
//! If the finite nodes repeat, slots 2 through d-1 carry coefficients
//! of those powers instead. See [`crate::sumcheck_prover::encode_round`].

extern crate alloc;
use crate::field::SumcheckField;
use crate::polynomial::{eval_horner, BarycentricWeights};
use crate::proof::SumcheckError;
use crate::transcript::VerifierTranscript;
use alloc::vec::Vec;

/// Output of [`sumcheck_verify`]: the verifier challenges and final claim.
///
/// The caller **must** verify `final_claim` — either by direct comparison,
/// PCS opening, or delegation to the next protocol layer.
#[derive(Clone, Debug)]
pub struct SumcheckResult<F: SumcheckField> {
    /// Verifier challenges `r_1, ..., r_v`.
    pub challenges: Vec<F>,
    /// The reduced claim after all rounds: `g_v(r_v)`.
    ///
    /// The caller must verify this equals `g(r_1, ..., r_v)` via an
    /// oracle query, polynomial commitment opening, or delegation.
    pub final_claim: F,
}

/// Verify a sum-check proof against a claimed sum.
///
/// For each round j:
/// 1. Reads `degree` values from the transcript (EvalsInfty wire format).
/// 2. Derives `h_j(1) = claim - h_j(0)` from the consistency constraint.
/// 3. Invokes `hook(round, transcript)`.
/// 4. Reads the verifier challenge `r_j`.
/// 5. Updates `claim = h_j(r_j)` via a polynomial reconstruction that
///    combines the given finite-point values with the leading coefficient.
///
/// Returns [`SumcheckResult`] containing the challenges and final claim.
/// The caller is responsible for the oracle check — verifying that
/// `final_claim == g(r_1, ..., r_v)`.
pub fn sumcheck_verify<F: SumcheckField, T: VerifierTranscript<F>>(
    claimed_sum: F,
    expected_degree: usize,
    num_rounds: usize,
    transcript: &mut T,
    mut hook: impl FnMut(usize, &mut T) -> Result<(), SumcheckError>,
) -> Result<SumcheckResult<F>, SumcheckError> {
    let mut claim = claimed_sum;
    let mut challenges = Vec::with_capacity(num_rounds);
    let d = expected_degree;

    let weights = if d >= 3 && num_rounds > 0 {
        BarycentricWeights::<F>::try_new(d - 1)
    } else {
        None
    };

    for round in 0..num_rounds {
        // EvalsInfty wire format: receive `d` values per round (min 1).
        let n_wire = d.max(1);
        let mut recv = Vec::with_capacity(n_wire);
        for _ in 0..n_wire {
            let v = transcript
                .receive()
                .map_err(|_| SumcheckError::TranscriptError { round })?;
            recv.push(v);
        }

        let h0 = recv[0];
        let h1 = claim - h0;

        if d == 0 && h0 != h1 {
            return Err(SumcheckError::ConsistencyCheck { round });
        }

        // Per-round hook (e.g., PoW verification for WHIR).
        hook(round, transcript)?;

        // Squeeze verifier challenge.
        let r = transcript.challenge();
        challenges.push(r);

        // Update claim: h_j(r_j).
        claim = match d {
            0 => h0,
            1 => h0 + r * (h1 - h0),
            2 => h0 + r * (h1 - h0 - recv[1] + r * recv[1]),
            _ => {
                let leading = recv[1];
                if let Some(weights) = &weights {
                    // Strip the leading monomial, then interpolate the remainder.
                    recv[1] = h1 - leading;
                    for (i, value) in recv.iter_mut().enumerate().skip(2) {
                        let x = F::from_u64(i as u64);
                        *value -= leading * power(x, d);
                    }
                    weights.eval(&recv, r) + leading * power(r, d)
                } else {
                    // Wire order is [c0, cd, c2, ..., c(d-1)].
                    recv[1] = h1 - h0 - leading - recv[2..].iter().copied().sum::<F>();
                    recv.push(leading);
                    eval_horner(&recv, r)
                }
            }
        };
    }

    Ok(SumcheckResult {
        challenges,
        final_claim: claim,
    })
}

fn power<F: SumcheckField>(x: F, d: usize) -> F {
    (0..d).fold(F::ONE, |acc, _| acc * x)
}
