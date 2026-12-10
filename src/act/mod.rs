// Copyright 2026 The vole-mole Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! VOLE-ACT: An Anonymous Credit Token (ACT) from VOLE-in-the-Head and UOV.
//!
//! An ACT is a moderator credential: a Client obtains a credential holding an initial number of
//! credits that the Moderator assigns. Spending credits consumes the credential and returns an
//! updated credential with the new balance. The Moderator learns how many credits were spent, but
//! not the balance, and can't link spends to each other or to issuance. The Moderator can also
//! refund credits into the updated credential.
//!
//! Credentials are bound to a credential context `ctx_cred`, for example to limit the epoch in
//! which they were issued. Contexts are application-defined 16-byte values that the parties agree
//! on out of band. Each spend is also bound to a 32-byte `challenge_digest` (e.g., the hash of a
//! request or spend challenge) so a spend proof cannot be substituted against a different
//! challenge.
//!
//! To prevent double spends, the Moderator must record the nullifier of each accepted spend and
//! reject repeats for as long as it accepts credentials under that key and credential context. In a
//! concurrent Moderator, checking and recording a verified nullifier must be atomic.
//!
//! # Example
//!
//! ```
//! use std::collections::HashSet;
//! use getrandom::{SysRng, rand_core::UnwrapErr};
//! use vole_mole::act;
//!
//! let mut rng = UnwrapErr(SysRng);
//!
//! let ctx_cred: act::Context = *b"epoch 2026-10-06";
//!
//! // Setup: The Moderator generates a key pair and publishes its verification key. It remembers
//! // the nullifier of every credential that's spent, for as long as it accepts credentials for
//! // this key and credential context.
//! let sk = act::IssueKey::generate(&mut rng);
//! // Clients expand the published verification key.
//! let vk = &act::VerifyKey::new(sk.verify_key().as_bytes());
//! let mut spent = HashSet::new();
//!
//! // Issue.
//! //
//! // Client: Request a credential.
//! let (pending_credential, request) = act::issue_request(&ctx_cred, &mut rng);
//! // Moderator: Respond to a valid request, assigning 100 credits.
//! let response = act::issue_response(&sk, &request, &ctx_cred, 100).expect("valid request");
//! // Client: Finalize the credential.
//! let credential = pending_credential.finalize_issue(vk, &response).unwrap();
//! assert_eq!(credential.balance(), Some(100));
//!
//! // Spend.
//! //
//! // Client and Moderator agree on the digest of the challenge that triggered the spend.
//! let challenge_digest = [1; act::CHALLENGE_DIGEST_BYTES];
//! // Client: Request to spend 30 credits.
//! let (pending_spend, request) =
//!     credential.spend_request(vk, 30, &ctx_cred, &challenge_digest, &mut rng).unwrap();
//! // Moderator: Accept a valid spend of the expected price, record the nullifier, and refund 5
//! // credits.
//! let pending_refund = act::verify_spend(vk, &request, &ctx_cred, &challenge_digest).expect("valid request");
//! assert_eq!(pending_refund.spend_amount(), 30);
//! assert!(spent.insert(*pending_refund.nullifier()));
//! let response = pending_refund.issue_refund(&sk, 5).unwrap();
//! // Client: Finalize the spend and keep the updated credential.
//! let credential = pending_spend.finalize_spend(vk, &response).unwrap();
//! assert_eq!(credential.balance(), Some(75));
//!
//! // A replayed request has the same nullifier, so the Moderator rejects it.
//! let pending_refund = act::verify_spend(vk, &request, &ctx_cred, &challenge_digest).unwrap();
//! assert!(spent.contains(pending_refund.nullifier()));
//! ```

mod issue;
mod spend;

pub use issue::{ISSUE_REQUEST_BYTES, issue_request, issue_response};
pub use spend::{SPEND_REQUEST_BYTES, SPEND_RESPONSE_BYTES, verify_spend};

use crate::circuit::keccak800::{
    self, COMMITTED_STATES_BYTES, InputMap, OUTPUT_DEGREE, State, input_map, qs_byte, qs_input, qs_keccak,
};
use crate::circuit::uov::{Combination, qs_eval_combined_public_map};
use crate::circuit::{add_bit_constraints, add_output_constraints};
use crate::uov::{self, M, N, Preimage};
use crate::voleith::block::Block;
use crate::voleith::hash::Shake128;
use crate::voleith::params::QS_CHALLENGE_BYTES;
use crate::voleith::qs::Qs;
use crate::voleith::{self, Dst, PROVE_SEED_BYTES, ProveSeed, Relation, make_dst};
use crate::{read_array, write_slice};
use rand_core::CryptoRng;
use zeroize::{Zeroize, ZeroizeOnDrop};

/// The VOLEitH parameter set of the proofs. Changing it changes the proof sizes and the wire
/// format, and so requires a new [`VERSION`].
type VoleithParams = voleith::Em128f;

crate::keypair::define_keypair!("A Moderator");

pub const VERSION: u8 = 0;
pub type Credits = u64;
const CREDIT_BYTES: usize = 8;
const CREDIT_BITS: usize = 64;
pub const NF_BYTES: usize = 24;
pub const CTX_BYTES: usize = 16;
pub const CHALLENGE_DIGEST_BYTES: usize = 32;
const COMMITMENT_BYTES: usize = 32;
const SEED_BYTES: usize = 32;
const R_BYTES: usize = 16;

pub type Nullifier = [u8; NF_BYTES];
pub type Context = [u8; CTX_BYTES];
pub type ChallengeDigest = [u8; CHALLENGE_DIGEST_BYTES];
type Seed = [u8; SEED_BYTES];
type Commitment = [u8; COMMITMENT_BYTES];
/// Length of an issue response.
pub const ISSUE_RESPONSE_BYTES: usize = CREDIT_BYTES + N;
pub type IssueResponse = [u8; ISSUE_RESPONSE_BYTES];
pub type SpendResponse = [u8; SPEND_RESPONSE_BYTES];
/// Length of a serialized [`Credential`].
pub const CREDENTIAL_BYTES: usize = NF_BYTES + CREDIT_BYTES + R_BYTES + CREDIT_BYTES + N;
/// Length of a serialized [`PendingCredential`].
pub const PENDING_CREDENTIAL_BYTES: usize = NF_BYTES + R_BYTES;
/// Length of a serialized [`PendingSpend`].
pub const PENDING_SPEND_BYTES: usize = NF_BYTES + CREDIT_BYTES + R_BYTES;
type Opening = [u8; R_BYTES];

const COM_DST: Dst = make_dst(b"rata", VERSION, b'c', b'0');
const ISSUE_PROOF_DST: Dst = make_dst(b"rata", VERSION, b'i', b'0');
const ISSUE_SEED_DST: Dst = make_dst(b"rata", VERSION, b's', b'0');
const SPEND_COMBINE_DST: Dst = make_dst(b"rata", VERSION, b'l', b'0');
const SPEND_PROOF_DST: Dst = make_dst(b"rata", VERSION, b'p', b'0');
const SPEND_SEED_DST: Dst = make_dst(b"rata", VERSION, b's', b'1');
const TAG_DST: Dst = make_dst(b"rata", VERSION, b't', b'0');

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    WrongModerator,
    InsufficientBalance,
    ChangeOverflow,
    InvalidRequest,
    InvalidResponse,
    SigningFailed,
    InvalidEncoding,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Error::WrongModerator => "VOLE-ACT: credential wasn't issued by this Moderator for this credential context",
            Error::InsufficientBalance => "VOLE-ACT: insufficient balance",
            Error::ChangeOverflow => "VOLE-ACT: change exceeds the largest credit value",
            Error::InvalidRequest => "VOLE-ACT: invalid request",
            Error::InvalidResponse => "VOLE-ACT: invalid response",
            Error::SigningFailed => "VOLE-ACT: failed to derive signature",
            Error::InvalidEncoding => "VOLE-ACT: invalid serialized encoding",
        })
    }
}

impl std::error::Error for Error {}

// Commitment and tag.

const COM_OFF_R: usize = 7;
const COM_OFF_CTX: usize = COM_OFF_R + 25;
const COM_OFF_T: usize = COM_OFF_CTX + CTX_BYTES;
const COM_OFF_NF: usize = COM_OFF_T + CREDIT_BYTES;
const TAG_OFF_C: usize = 7 + 25;
const TAG_OFF_X: usize = TAG_OFF_C + COMMITMENT_BYTES;

fn com_state(nf: &Nullifier, ctx_cred: &Context, t: Credits, r: &Opening) -> State {
    let mut s = [0u8; 100];
    s[..7].copy_from_slice(&COM_DST);
    s[COM_OFF_R..][..R_BYTES].copy_from_slice(r);
    s[COM_OFF_CTX..][..CTX_BYTES].copy_from_slice(ctx_cred);
    s[COM_OFF_T..][..CREDIT_BYTES].copy_from_slice(&t.to_le_bytes());
    s[COM_OFF_NF..][..NF_BYTES].copy_from_slice(nf);
    s
}

fn tag_state(c: &Commitment, x: Credits) -> State {
    let mut s = [0u8; 100];
    s[..7].copy_from_slice(&TAG_DST);
    s[TAG_OFF_C..][..COMMITMENT_BYTES].copy_from_slice(c);
    s[TAG_OFF_X..][..CREDIT_BYTES].copy_from_slice(&x.to_le_bytes());
    s
}

/// The commitment to a credential's state: a prefix of Keccak-p[800, 12], the permutation of
/// [MiniSHAKE](https://eprint.iacr.org/2026/2363), applied to the encoded state.
fn commit(nf: &Nullifier, ctx_cred: &Context, t: Credits, r: &Opening) -> Commitment {
    keccak800::keccak_p800(com_state(nf, ctx_cred, t, r))[..COMMITMENT_BYTES].try_into().unwrap()
}

/// The UOV target signed for a commitment and refund: a prefix of Keccak-p[800, 12] (the
/// MiniSHAKE permutation) applied to the encoded commitment and refund.
fn tag(c: &Commitment, x: Credits) -> uov::Target {
    keccak800::keccak_p800(tag_state(c, x))[..M].try_into().unwrap()
}

// Credentials.

/// Expand a seed into (nf, r, rho).
fn expand_seed(dst: &[u8], seed: &Seed) -> (Nullifier, Opening, ProveSeed) {
    let mut h = Shake128::new();
    h.update(dst).update(seed);
    let (mut nf, mut r, mut rho) = ([0u8; NF_BYTES], [0u8; R_BYTES], [0u8; PROVE_SEED_BYTES]);
    h.squeeze(&mut nf);
    h.squeeze(&mut r);
    h.squeeze(&mut rho);
    (nf, r, rho)
}

/// A VOLE-ACT credential with a spendable [`balance`](Credential::balance). A newly issued
/// credential starts with the credits assigned by the Moderator; an updated credential's balance
/// includes any refund.
///
/// Each credential can only be spent once: after sending a spend request, keep the credential only
/// as long as needed to retry sending the same request (see [`Credential::spend_request`]).
pub struct Credential {
    nf: Nullifier,
    t: Credits,
    r: Opening,
    x: Credits,
    s: Preimage,
}

impl Drop for Credential {
    fn drop(&mut self) {
        self.nf.zeroize();
        self.t.zeroize();
        self.r.zeroize();
        self.x.zeroize();
        self.s.zeroize();
    }
}

impl ZeroizeOnDrop for Credential {}

impl core::fmt::Debug for Credential {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Credential").finish_non_exhaustive()
    }
}

/// Client state while awaiting the Moderator's issue response.
///
/// Discard the pending credential once [`PendingCredential::finalize_issue`] succeeds. Finalizing
/// it again would produce a duplicate copy of a one-shot [`Credential`].
pub struct PendingCredential {
    nf: Nullifier,
    r: Opening,
    c: Commitment,
}

impl Drop for PendingCredential {
    fn drop(&mut self) {
        self.nf.zeroize();
        self.r.zeroize();
    }
}

impl ZeroizeOnDrop for PendingCredential {}

impl core::fmt::Debug for PendingCredential {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PendingCredential").finish_non_exhaustive()
    }
}

/// Client state while awaiting the Moderator's spend response.
///
/// Discard the pending spend once [`PendingSpend::finalize_spend`] succeeds. Finalizing it again
/// would produce a duplicate copy of a one-shot [`Credential`].
pub struct PendingSpend {
    nf: Nullifier,
    t: Credits,
    r: Opening,
    c: Commitment,
}

impl Drop for PendingSpend {
    fn drop(&mut self) {
        self.nf.zeroize();
        self.t.zeroize();
        self.r.zeroize();
    }
}

impl ZeroizeOnDrop for PendingSpend {}

impl core::fmt::Debug for PendingSpend {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PendingSpend").finish_non_exhaustive()
    }
}

/// Moderator state for a spend request whose proof [`verify_spend`] has verified, awaiting
/// [`PendingRefund::issue_refund`].
///
/// Issue at most one refund per spend (see [`PendingRefund::issue_refund`]).
#[derive(Debug, PartialEq, Eq)]
pub struct PendingRefund {
    nf: Nullifier,
    d: Credits,
    c_next: Commitment,
    vk_digest: [u8; uov::PUBLIC_KEY_DIGEST_BYTES],
}

impl PendingRefund {
    /// The nullifier of the spent credential.
    pub fn nullifier(&self) -> &Nullifier {
        &self.nf
    }

    /// The number of credits spent.
    pub fn spend_amount(&self) -> Credits {
        self.d
    }
}

impl Credential {
    /// The total balance available to spend, including any refund, or `None` if the balance
    /// exceeds `Credits::MAX`.
    ///
    /// When this returns `None`, a spend must spend enough credits that the remaining change fits
    /// in [`Credits`]; otherwise [`Credential::spend_request`] returns [`Error::ChangeOverflow`].
    pub fn balance(&self) -> Option<Credits> {
        self.t.checked_add(self.x)
    }

    /// Serialize the credential into a fixed-size byte array for persistent client storage.
    ///
    /// The output contains secret credential material and must be stored securely. When spending a
    /// persisted credential, atomically delete or replace its stored bytes (for example, with the
    /// serialized [`PendingSpend`]) so a crash or retry cannot spend the same credential twice.
    pub fn to_bytes(&self) -> [u8; CREDENTIAL_BYTES] {
        let mut out = [0u8; CREDENTIAL_BYTES];
        let mut dst = out.as_mut_slice();
        write_slice(&mut dst, &self.nf);
        write_slice(&mut dst, &self.t.to_le_bytes());
        write_slice(&mut dst, &self.r);
        write_slice(&mut dst, &self.x.to_le_bytes());
        write_slice(&mut dst, &self.s);
        debug_assert!(dst.is_empty());
        out
    }

    /// Deserialize a credential previously produced by [`Credential::to_bytes`].
    ///
    /// This does not verify the credential's UOV signature against a Moderator verification key;
    /// only deserialize bytes from trusted, authenticated local storage.
    ///
    /// Returns [`Error::InvalidEncoding`] if `bytes.len() != CREDENTIAL_BYTES`.
    pub fn from_bytes(mut bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() != CREDENTIAL_BYTES {
            return Err(Error::InvalidEncoding);
        }
        let nf = read_array(&mut bytes);
        let t = u64::from_le_bytes(read_array(&mut bytes));
        let r = read_array(&mut bytes);
        let x = u64::from_le_bytes(read_array(&mut bytes));
        let s = read_array(&mut bytes);
        debug_assert!(bytes.is_empty());
        Ok(Self { nf, t, r, x, s })
    }
}

impl PendingCredential {
    /// Serialize the pending credential into a fixed-size byte array for persistent client storage.
    ///
    /// The credential context is not included in the serialized bytes and must be supplied by the
    /// application to [`PendingCredential::from_bytes`].
    ///
    /// The output contains secret credential material and must be stored securely. Do not
    /// deserialize and finalize the same bytes more than once, as that would produce duplicate
    /// copies of a one-shot [`Credential`].
    pub fn to_bytes(&self) -> [u8; PENDING_CREDENTIAL_BYTES] {
        let mut out = [0u8; PENDING_CREDENTIAL_BYTES];
        let mut dst = out.as_mut_slice();
        write_slice(&mut dst, &self.nf);
        write_slice(&mut dst, &self.r);
        debug_assert!(dst.is_empty());
        out
    }

    /// Deserialize a pending credential previously produced by [`PendingCredential::to_bytes`] for
    /// the application-supplied credential context `ctx_cred`, recomputing the commitment from the
    /// opening so inconsistent state is unrepresentable.
    ///
    /// Returns [`Error::InvalidEncoding`] if `bytes.len() != PENDING_CREDENTIAL_BYTES`.
    pub fn from_bytes(mut bytes: &[u8], ctx_cred: &Context) -> Result<Self, Error> {
        if bytes.len() != PENDING_CREDENTIAL_BYTES {
            return Err(Error::InvalidEncoding);
        }
        let nf = read_array(&mut bytes);
        let r = read_array(&mut bytes);
        debug_assert!(bytes.is_empty());
        let c = commit(&nf, ctx_cred, 0, &r);
        Ok(Self { nf, r, c })
    }
}

impl PendingSpend {
    /// Serialize the pending spend into a fixed-size byte array for persistent client storage (for
    /// example, crash recovery while awaiting a spend response).
    ///
    /// The credential context is not included in the serialized bytes and must be supplied by the
    /// application to [`PendingSpend::from_bytes`].
    ///
    /// The output contains secret credential material and must be stored securely. Do not
    /// deserialize and finalize the same bytes more than once, as that would produce duplicate
    /// copies of a one-shot [`Credential`].
    pub fn to_bytes(&self) -> [u8; PENDING_SPEND_BYTES] {
        let mut out = [0u8; PENDING_SPEND_BYTES];
        let mut dst = out.as_mut_slice();
        write_slice(&mut dst, &self.nf);
        write_slice(&mut dst, &self.t.to_le_bytes());
        write_slice(&mut dst, &self.r);
        debug_assert!(dst.is_empty());
        out
    }

    /// Deserialize a pending spend previously produced by [`PendingSpend::to_bytes`] for the
    /// application-supplied credential context `ctx_cred`, recomputing the commitment from the
    /// opening so inconsistent state is unrepresentable.
    ///
    /// Returns [`Error::InvalidEncoding`] if `bytes.len() != PENDING_SPEND_BYTES`.
    pub fn from_bytes(mut bytes: &[u8], ctx_cred: &Context) -> Result<Self, Error> {
        if bytes.len() != PENDING_SPEND_BYTES {
            return Err(Error::InvalidEncoding);
        }
        let nf = read_array(&mut bytes);
        let t = u64::from_le_bytes(read_array(&mut bytes));
        let r = read_array(&mut bytes);
        debug_assert!(bytes.is_empty());
        let c = commit(&nf, ctx_cred, t, &r);
        Ok(Self { nf, t, r, c })
    }
}

#[cfg(test)]
mod tests;
