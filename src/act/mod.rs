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
//! A Client obtains a token holding an initial number of credits that the Issuer knows. Spending
//! credits consumes the token and returns a change token with the updated balance. The Issuer
//! learns how many credits were spent, but not the balance, and can't link spends to each other or
//! to issuance. The Issuer can also refund credits into the change token.
//!
//! Tokens are bound to an issuance context `ctx_iss`, for example to limit the epoch in which they
//! were issued. Contexts are application-defined 16-byte values that the parties agree on out of
//! band.
//!
//! # Example
//!
//! ```
//! use std::collections::HashSet;
//! use getrandom::{SysRng, rand_core::{Rng, UnwrapErr}};
//! use vole_mole::act;
//!
//! let mut rng = UnwrapErr(SysRng);
//!
//! let ctx_iss: act::Context = *b"epoch 2026-10-06";
//!
//! // Setup: The Issuer generates a key pair and publishes its public key. It remembers the
//! // nullifier of every token that's spent, for as long as it accepts tokens for this key and
//! // issuance context.
//! let mut sk_bytes = [0; act::SECRET_KEY_BYTES];
//! rng.fill_bytes(&mut sk_bytes);
//! let sk = act::SecretKey::new(&sk_bytes);
//! // Clients expand the published public key.
//! let pk = &act::PublicKey::new(sk.public_key().as_bytes());
//! let mut spent = HashSet::new();
//!
//! // Issue.
//! //
//! // Client: Request a token with 100 credits.
//! let (pending, request) = act::issue_request(100, &ctx_iss, &mut rng).unwrap();
//! // Issuer: Check the initial balance and respond to a valid request.
//! let response = act::issue_response(&sk, &request, 100, &ctx_iss).expect("valid request");
//! // Client: Finalize the token.
//! let token = pending.finalize_issue(pk, &response).unwrap();
//!
//! // Spend.
//! //
//! // Client: Request to spend 30 credits.
//! let (pending, request) = token.spend_request(pk, 30, &ctx_iss, &mut rng).unwrap();
//! // Issuer: Inspect the unverified nullifier and spend amount before verifying the proof, then
//! // accept a valid spend of the expected price, record the nullifier, and refund 5 credits.
//! let (nf, d) = act::parse_unverified_spend_request(&request).expect("valid request length");
//! assert_eq!(d, 30);
//! assert!(!spent.contains(&nf));
//! let pending_refund = act::verify_spend(&sk, &request, &ctx_iss).expect("valid request");
//! assert_eq!(pending_refund.spent(), 30);
//! assert!(spent.insert(*pending_refund.nf()));
//! let response = pending_refund.issue_refund(&sk, 5).unwrap();
//! // Client: Finalize the spend and keep the change token.
//! let token = pending.finalize_spend(pk, &response).unwrap();
//! assert_eq!(token.balance(), Some(75));
//!
//! // A replayed request has the same nullifier, so the Issuer rejects it before verifying.
//! let (nf, _) = act::parse_unverified_spend_request(&request).unwrap();
//! assert!(spent.contains(&nf));
//! ```

mod issue;
mod spend;

pub use issue::{ISSUE_PROOF_BYTES, ISSUE_REQUEST_BYTES, issue_request, issue_response};
pub use spend::{
    SPEND_PROOF_BYTES, SPEND_REQUEST_BYTES, SPEND_RESPONSE_BYTES, parse_unverified_spend_request, verify_spend,
};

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

/// The VOLEitH parameter set of the proofs. Changing it changes the proof sizes and the wire
/// format, and so requires a new [`VERSION`].
type VoleithParams = voleith::Em128f;

crate::keypair::define_keypair!("Issuer");

pub const VERSION: u8 = 0;
pub type Credits = u64;
pub const CREDIT_BYTES: usize = 8;
const CREDIT_BITS: usize = 64;
pub const NF_BYTES: usize = 24;
pub const CTX_BYTES: usize = 16;
pub const COMMITMENT_BYTES: usize = 32;
pub const SEED_BYTES: usize = 32;
const R_BYTES: usize = 16;

pub type Nullifier = [u8; NF_BYTES];
pub type Context = [u8; CTX_BYTES];
pub type Seed = [u8; SEED_BYTES];
pub type Commitment = [u8; COMMITMENT_BYTES];
/// Length of an issue response.
pub const ISSUE_RESPONSE_BYTES: usize = N;
pub type IssueResponse = [u8; ISSUE_RESPONSE_BYTES];
pub type SpendResponse = [u8; SPEND_RESPONSE_BYTES];
/// Length of a serialized [`Token`].
pub const TOKEN_BYTES: usize = NF_BYTES + CREDIT_BYTES + R_BYTES + CREDIT_BYTES + N;
/// Length of a serialized [`PendingToken`].
pub const PENDING_TOKEN_BYTES: usize = NF_BYTES + R_BYTES + CREDIT_BYTES;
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
    ZeroInitialCredit,
    WrongIssuer,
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
            Error::ZeroInitialCredit => "VOLE-ACT: initial credit must be positive",
            Error::WrongIssuer => "VOLE-ACT: token wasn't issued by this Issuer for this issuance context",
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

fn com_state(nf: &Nullifier, ctx_iss: &Context, t: Credits, r: &Opening) -> State {
    let mut s = [0u8; 100];
    s[..7].copy_from_slice(&COM_DST);
    s[COM_OFF_R..][..R_BYTES].copy_from_slice(r);
    s[COM_OFF_CTX..][..CTX_BYTES].copy_from_slice(ctx_iss);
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

/// The commitment to a token's state: a prefix of Keccak-p[800, 12], the permutation of
/// [MiniSHAKE](https://eprint.iacr.org/2026/2363), applied to the encoded state.
pub(crate) fn commit(nf: &Nullifier, ctx_iss: &Context, t: Credits, r: &Opening) -> Commitment {
    keccak800::keccak_p800(com_state(nf, ctx_iss, t, r))[..COMMITMENT_BYTES].try_into().unwrap()
}

/// The UOV target signed for a commitment and refund: a prefix of Keccak-p[800, 12] (the
/// MiniSHAKE permutation) applied to the encoded commitment and refund.
pub(crate) fn tag(c: &Commitment, x: Credits) -> uov::Target {
    keccak800::keccak_p800(tag_state(c, x))[..M].try_into().unwrap()
}

// Tokens.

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

/// A VOLE-ACT token. It holds [`credit`](Token::credit) credits and a refund of
/// [`refund`](Token::refund) credits, for a total balance of `credit() + refund()`. (The sum may
/// exceed `Credits::MAX`, in which case [`Token::balance`] returns `None` and the change of a
/// spend must be at most `Credits::MAX`.)
///
/// This type intentionally does not implement `Clone` because each token can only be spent once.
pub struct Token {
    nf: Nullifier,
    t: Credits,
    r: Opening,
    x: Credits,
    s: Preimage,
}

impl core::fmt::Debug for Token {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Token").finish_non_exhaustive()
    }
}

/// Client state while awaiting the Issuer's issue response.
///
/// This type intentionally does not implement `Clone` to discourage finalizing the same pending
/// token more than once.
pub struct PendingToken {
    nf: Nullifier,
    r: Opening,
    t_init: Credits,
    c: Commitment,
}

impl core::fmt::Debug for PendingToken {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PendingToken").finish_non_exhaustive()
    }
}

/// Client state while awaiting the Issuer's spend response.
///
/// This type intentionally does not implement `Clone` to discourage finalizing the same pending
/// spend more than once.
pub struct PendingSpend {
    nf: Nullifier,
    t: Credits,
    r: Opening,
    c: Commitment,
}

impl core::fmt::Debug for PendingSpend {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PendingSpend").finish_non_exhaustive()
    }
}

/// Issuer state for a spend request whose proof [`verify_spend`] has verified, awaiting
/// [`PendingRefund::issue_refund`].
///
/// This type intentionally does not implement `Clone` to discourage issuing more than one refund
/// for the same spend.
#[derive(Debug, PartialEq, Eq)]
pub struct PendingRefund {
    nf: Nullifier,
    d: Credits,
    c_next: Commitment,
}

impl PendingRefund {
    /// The nullifier of the spent token.
    pub fn nf(&self) -> &Nullifier {
        &self.nf
    }

    /// The number of credits spent.
    pub fn spent(&self) -> Credits {
        self.d
    }
}

impl Token {
    /// The credits held by the token.
    pub fn credit(&self) -> Credits {
        self.t
    }

    /// The refund carried by the token.
    pub fn refund(&self) -> Credits {
        self.x
    }

    /// The total balance available to spend (`credit() + refund()`), or `None` if the sum
    /// overflows [`Credits`].
    ///
    /// When this returns `None`, a spend must spend enough credits that the remaining change fits
    /// in [`Credits`]; otherwise [`Token::spend_request`] returns [`Error::ChangeOverflow`].
    pub fn balance(&self) -> Option<Credits> {
        self.t.checked_add(self.x)
    }

    /// Serialize the token into a fixed-size byte array for persistent client storage.
    ///
    /// The output contains secret token material and must be stored securely. When spending a
    /// persisted token, atomically delete or replace its stored bytes (for example, with the
    /// serialized [`PendingSpend`]) so a crash or retry cannot spend the same token twice.
    pub fn to_bytes(&self) -> [u8; TOKEN_BYTES] {
        let mut out = [0u8; TOKEN_BYTES];
        let mut dst = out.as_mut_slice();
        write_slice(&mut dst, &self.nf);
        write_slice(&mut dst, &self.t.to_le_bytes());
        write_slice(&mut dst, &self.r);
        write_slice(&mut dst, &self.x.to_le_bytes());
        write_slice(&mut dst, &self.s);
        debug_assert!(dst.is_empty());
        out
    }

    /// Deserialize a token previously produced by [`Token::to_bytes`].
    ///
    /// This does not verify the token's UOV signature against an Issuer public key; only
    /// deserialize bytes from trusted, authenticated local storage.
    ///
    /// Returns [`Error::InvalidEncoding`] if `bytes.len() != TOKEN_BYTES`.
    pub fn from_bytes(mut bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() != TOKEN_BYTES {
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

impl PendingToken {
    /// Serialize the pending token into a fixed-size byte array for persistent client storage.
    ///
    /// The issuance context is not included in the serialized bytes and must be supplied by the
    /// application to [`PendingToken::from_bytes`].
    ///
    /// The output contains secret token material and must be stored securely. Do not deserialize
    /// and finalize the same bytes more than once, as that would produce duplicate copies of a
    /// one-shot [`Token`].
    pub fn to_bytes(&self) -> [u8; PENDING_TOKEN_BYTES] {
        let mut out = [0u8; PENDING_TOKEN_BYTES];
        let mut dst = out.as_mut_slice();
        write_slice(&mut dst, &self.nf);
        write_slice(&mut dst, &self.r);
        write_slice(&mut dst, &self.t_init.to_le_bytes());
        debug_assert!(dst.is_empty());
        out
    }

    /// Deserialize a pending token previously produced by [`PendingToken::to_bytes`] for the
    /// application-supplied issuance context `ctx_iss`, recomputing the commitment from the
    /// opening so inconsistent state is unrepresentable.
    ///
    /// Returns [`Error::InvalidEncoding`] if `bytes.len() != PENDING_TOKEN_BYTES`, or
    /// [`Error::ZeroInitialCredit`] if the encoded initial credit is 0.
    pub fn from_bytes(mut bytes: &[u8], ctx_iss: &Context) -> Result<Self, Error> {
        if bytes.len() != PENDING_TOKEN_BYTES {
            return Err(Error::InvalidEncoding);
        }
        let nf = read_array(&mut bytes);
        let r = read_array(&mut bytes);
        let t_init = u64::from_le_bytes(read_array(&mut bytes));
        debug_assert!(bytes.is_empty());
        if t_init == 0 {
            return Err(Error::ZeroInitialCredit);
        }
        let c = commit(&nf, ctx_iss, t_init, &r);
        Ok(Self { nf, r, t_init, c })
    }
}

impl PendingSpend {
    /// Serialize the pending spend into a fixed-size byte array for persistent client storage (for
    /// example, crash recovery while awaiting a spend response).
    ///
    /// The issuance context is not included in the serialized bytes and must be supplied by the
    /// application to [`PendingSpend::from_bytes`].
    ///
    /// The output contains secret token material and must be stored securely. Do not deserialize
    /// and finalize the same bytes more than once, as that would produce duplicate copies of a
    /// one-shot [`Token`].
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
    /// application-supplied issuance context `ctx_iss`, recomputing the commitment from the
    /// opening so inconsistent state is unrepresentable.
    ///
    /// Returns [`Error::InvalidEncoding`] if `bytes.len() != PENDING_SPEND_BYTES`.
    pub fn from_bytes(mut bytes: &[u8], ctx_iss: &Context) -> Result<Self, Error> {
        if bytes.len() != PENDING_SPEND_BYTES {
            return Err(Error::InvalidEncoding);
        }
        let nf = read_array(&mut bytes);
        let t = u64::from_le_bytes(read_array(&mut bytes));
        let r = read_array(&mut bytes);
        debug_assert!(bytes.is_empty());
        let c = commit(&nf, ctx_iss, t, &r);
        Ok(Self { nf, t, r, c })
    }
}

#[cfg(test)]
mod tests;
