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

//! VOLE-AT: An Anonymous Token (AT) from the [PomFRIT] blind signature.
//!
//! This token is most analogous to a Privacy Pass BlindRSA token. A Client obtains a token from an
//! Issuer, then redeems it once with a Verifier, which verifies it with the Issuer's public key.
//! Redemption is unlinkable to issuance.
//!
//! A token is a blind signature on a nullifier `nf`, chosen uniformly at random by the Client.
//! Redemption reveals `nf`, which the Verifier records to prevent double redemption.
//!
//! # Security Considerations
//!
//! Unlike VOLE-IHAT and VOLE-ACT, redemption is not bound to the challenge that triggers it: a
//! token is a bearer token, valid for any redemption until its nullifier is recorded. An attacker
//! that obtains a redemption request, e.g., by relaying a challenge to the Client, can redeem the
//! token in its place. Applications that need to bind redemption to a challenge or session must do
//! so by other means, e.g., at the transport layer.
//!
//! PomFRIT is the optimized signature of Algorithm 2 of the paper, which avoids evaluating the
//! commitment in the VOLEitH circuit. Security relies on the one-more preimage resistance of UOV.
//!
//! # Example
//!
//! ```
//! use std::collections::HashSet;
//! use getrandom::{SysRng, rand_core::{Rng, UnwrapErr}};
//! use vole_mole::at;
//!
//! let mut rng = UnwrapErr(SysRng);
//!
//! // Setup: The Issuer generates a key pair and publishes its public key. Verifiers remember the
//! // nullifier of every token they accept.
//! let mut sk_bytes = [0; at::SECRET_KEY_BYTES];
//! rng.fill_bytes(&mut sk_bytes);
//! let sk = at::SecretKey::new(&sk_bytes);
//! let pk = at::PublicKey::new(sk.public_key().as_bytes());
//!
//! // Issue.
//! let (pending_token, request) = at::issue_request(&pk, &mut rng);
//! let response = at::issue_response(&sk, &request).unwrap();
//! let token = pending_token.finalize_issue(&pk, &response).unwrap();
//!
//! // Redeem.
//! let request = token.redeem_request();
//! let nf = at::finalize_redeem(&pk, &request).expect("valid request");
//! ```
//!
//! [PomFRIT]: https://ia.cr/2026/109

mod issue;
mod redeem;

pub use issue::{issue_request, issue_response};
pub use redeem::finalize_redeem;

use crate::circuit::add_bit_constraints;
use crate::circuit::uov::{Combination, qs_eval_combined_public_map};
use crate::uov::{self, M, N, Preimage, Target};
use crate::voleith::block::Block;
use crate::voleith::gf128::{EMBED_BASIS, mul};
use crate::voleith::hash::Shake128;
use crate::voleith::params::{Layout, QS_CHALLENGE_BYTES};
use crate::voleith::qs::Qs;
use crate::voleith::{self, Binding, Dst, PROVE_SEED_BYTES, PendingProof, ProveSeed, Relation, make_dst};
use crate::{read_array, write_slice};
use rand_core::CryptoRng;

/// The VOLEitH parameter set of the proofs. Changing it changes the token size and the wire
/// format, and so requires a new [`VERSION`].
type VoleithParams = voleith::Em128f;

crate::keypair::define_keypair!("Issuer");

pub const VERSION: u8 = 0;
pub const NF_BYTES: usize = 24;
pub const SEED_BYTES: usize = 32;
pub const ISSUE_REQUEST_BYTES: usize = M;
pub const ISSUE_RESPONSE_BYTES: usize = N;
pub const PENDING_TOKEN_BYTES: usize = SEED_BYTES + NF_BYTES;

pub type Nullifier = [u8; NF_BYTES];
pub type Seed = [u8; SEED_BYTES];
pub type IssueRequest = [u8; ISSUE_REQUEST_BYTES];
pub type IssueResponse = [u8; ISSUE_RESPONSE_BYTES];

const REFRESHER_BYTES: usize = 32;
type Refresher = [u8; REFRESHER_BYTES];

const COMBINE_DST: Dst = make_dst(b"pomf", VERSION, b'l', b'0');
const PROOF_DST: Dst = make_dst(b"pomf", VERSION, b'p', b'0');
const REFRESHER_DST: Dst = make_dst(b"pomf", VERSION, b'r', b'0');
const SEED_DST: Dst = make_dst(b"pomf", VERSION, b's', b'0');
const TARGET_DST: Dst = make_dst(b"pomf", VERSION, b'h', b'0');

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    InvalidRequest,
    InvalidResponse,
    SigningFailed,
    InvalidEncoding,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Error::InvalidRequest => "VOLE-AT: invalid request",
            Error::InvalidResponse => "VOLE-AT: invalid response",
            Error::SigningFailed => "VOLE-AT: failed to derive signature",
            Error::InvalidEncoding => "VOLE-AT: invalid serialized encoding",
        })
    }
}

impl std::error::Error for Error {}

// The PomFRIT relation (Algorithm 2):
//
//   Instance: h (UOV target), P (UOV public key)
//   Witness:  r (target mask), s (UOV preimage)
//   Constraint: P(s) = h + r
//
// We evaluate P directly on the committed GF(256) elements of s. Rather than checking each of the
// M components, we check a random linear combination l of them, with coefficients in GF(2^128)
// derived from the QuickSilver challenge (Section 8). Since P is quadratic, this constraint has
// degree 2. We also check that each bit of the witness is a bit.

const WIT_OFF_R: usize = 0;
const WIT_OFF_S: usize = WIT_OFF_R + M;
const WITNESS_BYTES: usize = WIT_OFF_S + N;

struct SigRelation<'a> {
    pk: &'a uov::PublicKey,
    h: Target,
}

impl Relation for SigRelation<'_> {
    type Params = VoleithParams;
    const DST: Dst = PROOF_DST;
    const QS_DEGREE: usize = 2;

    // The witness begins with the target mask r, which the Issuer can derive once it knows the
    // target h. Reusing the witness VOLEs for the CRT masks would let it link redemption to
    // issuance.
    const REUSE_CRT_WITNESS: bool = false;

    fn witness_bytes(&self) -> usize {
        WITNESS_BYTES
    }

    // The witness is r || s. The target mask r is committed in VOLE generation, since its
    // correction is hashed into the target h, which fixes r before h is known. The signature s
    // is a preimage of h + r, so it's only known after VOLE generation and the Issuer's response.
    fn witness_prefix_bytes(&self) -> usize {
        M
    }

    fn hash_instance(&self, h: &mut Shake128) {
        h.update(self.pk.digest()).update(&self.h);
    }

    fn constraints<Q: Qs>(&self, q: &mut Q, chal2: &[u8; QS_CHALLENGE_BYTES]) {
        add_bit_constraints(q, 8 * WITNESS_BYTES);

        // l(P(s)) + l(h) + l(r) = 0.
        let l = Combination::new(chal2, &COMBINE_DST);
        let s: [Q::Val<1>; N] = core::array::from_fn(|i| q.witness_byte(WIT_OFF_S + i));
        let lp = qs_eval_combined_public_map(q, self.pk, &s, &l);
        let mut lr = q.val_const::<1>(Block::ZERO);
        let mut lh = Block::ZERO;
        for k in 0..M {
            let r_k = q.witness_byte(WIT_OFF_R + k);
            lr = q.val_add(&lr, &q.val_scale(l.coeff(k), &r_k));
            lh ^= mul(l.coeff(k), embed(self.h[k]));
        }
        let lrh = q.val_add(&lr, &q.val_const::<1>(lh));
        let x = q.val_add(&lp, &q.val_lift::<1, 2>(&lrh));
        q.add_constraint::<2>(&x);
    }
}

/// Embed a public GF(256) element into GF(2^128).
fn embed(a: u8) -> Block {
    (0..8).filter(|j| (a >> j) & 1 == 1).fold(Block::ZERO, |acc, j| acc ^ EMBED_BASIS[j])
}

const PROOF_LAYOUT: Layout = voleith::layout::<SigRelation>(WITNESS_BYTES);
const PROOF_BYTES: usize = PROOF_LAYOUT.proof_bytes;
const DELAYED: Binding<'static, SigRelation<'static>> = Binding::Delayed { witness_bytes: WITNESS_BYTES };

// The PomFRIT signature consists of the VOLEitH proof, the commitment to the refresher (denoted
// rand_com in the paper), and the refresher (rand).
const SIG_OFF_PROOF: usize = 0;
const SIG_OFF_REFRESHER_COM: usize = SIG_OFF_PROOF + PROOF_BYTES;
const SIG_OFF_REFRESHER: usize = SIG_OFF_REFRESHER_COM + REFRESHER_BYTES;
const SIGNATURE_BYTES: usize = SIG_OFF_REFRESHER + REFRESHER_BYTES;
const _: () = assert!(SIGNATURE_BYTES == 5643);

/// Length of a serialized [`Token`], which is also the redemption request.
pub const TOKEN_BYTES: usize = NF_BYTES + SIGNATURE_BYTES;

/// Appendix D.3: rand_com = H(rand)
fn commit_to_refresher(refresher: &Refresher) -> Refresher {
    let mut h = Shake128::new();
    h.update(&REFRESHER_DST).update(refresher);
    h.finalize()
}

/// Algorithm 2: h <- H(pk, pi1, msg), where pi1 is the output of VOLE generation (`chal1` and the
/// partial `proof`), including the correction of the target mask.
///
/// Unlike the paper, the Client samples r for the instance P(s) = h + r rather than borrowing it
/// from the VOLE generator. This simplifies PomFRIT by not treating the borrowed VOLEs as a special
/// case, at the cost of sending M additional corrections in the proof. On the other hand, the
/// additional corrections must be bound to h, or the Client could easily forge many signatures for
/// the same target.
fn hash_to_target(pk: &uov::PublicKey, chal1: &[u8], proof: &[u8], msg: &[u8]) -> Target {
    let p = &PROOF_LAYOUT;
    let mut h = Shake128::new();
    h.update(&TARGET_DST)
        .update(pk.digest())
        .update(chal1)
        .update(&proof[p.off_vole_check..p.off_correction])
        .update(&proof[p.off_correction..p.off_correction + M])
        .update(msg);
    h.finalize()
}

/// The Client's state for the first step of signing, which is a deterministic function of the
/// public key, the message, and the Client's seed.
struct SigState {
    r: Target,
    h: Target,
    refresher: Refresher,
    refresher_com: Refresher,
    pending: PendingProof<SigRelation<'static>>,
}

/// Algorithm 2, Sig1(), up to the masking of the target.
fn sign_start(pk: &uov::PublicKey, msg: &[u8], seed: &Seed) -> SigState {
    // Expand the seed into the prover seed (rho), the refresher, and the target mask (r). pk and
    // msg are absorbed, too: the VOLE commitment depends only on (r, rho), so the same seed for
    // another message or key would otherwise reuse it.
    let mut rho: ProveSeed = [0; PROVE_SEED_BYTES];
    let mut refresher: Refresher = [0; REFRESHER_BYTES];
    let mut r: Target = [0; M];
    let mut x = Shake128::new();
    x.update(&SEED_DST).update(seed).update(pk.digest()).update(msg);
    x.squeeze(&mut rho);
    x.squeeze(&mut refresher);
    x.squeeze(&mut r);

    // Line 4: Step 1 of proof generation (pi1). The witness prefix (r) is known; the instance
    // depends on pi1, and the witness suffix (s) comes from the Issuer's response.
    let refresher_com = commit_to_refresher(&refresher);
    let pending = voleith::vole_gen(DELAYED, &r, &rho, &refresher_com);

    // Line 5: Compute the target, binding it to pi1.
    let h = hash_to_target(pk, pending.chal1(), pending.partial_proof(), msg);
    SigState { r, h, refresher, refresher_com, pending }
}

/// Client state while awaiting the Issuer's issue response.
///
/// This type intentionally does not implement `Clone` to discourage finalizing the same pending
/// token more than once.
pub struct PendingToken {
    seed: Seed,
    nf: Nullifier,
}

impl core::fmt::Debug for PendingToken {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PendingToken").finish_non_exhaustive()
    }
}

impl PendingToken {
    /// Serialize the pending token into a fixed-size byte array for persistent client storage.
    ///
    /// The output contains secret token material and must be stored securely.
    pub fn to_bytes(&self) -> [u8; PENDING_TOKEN_BYTES] {
        let mut out = [0u8; PENDING_TOKEN_BYTES];
        let mut dst = out.as_mut_slice();
        write_slice(&mut dst, &self.seed);
        write_slice(&mut dst, &self.nf);
        debug_assert!(dst.is_empty());
        out
    }

    /// Deserialize a pending token previously produced by [`PendingToken::to_bytes`].
    ///
    /// Returns [`Error::InvalidEncoding`] if `bytes.len() != PENDING_TOKEN_BYTES`.
    pub fn from_bytes(mut bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() != PENDING_TOKEN_BYTES {
            return Err(Error::InvalidEncoding);
        }
        let seed = read_array(&mut bytes);
        let nf = read_array(&mut bytes);
        debug_assert!(bytes.is_empty());
        Ok(Self { seed, nf })
    }
}

/// A VOLE-AT token, which can be redeemed once.
///
/// This type intentionally does not implement `Clone` to discourage redeeming the same token more
/// than once.
pub struct Token {
    nf: Nullifier,
    sig: Vec<u8>,
}

impl core::fmt::Debug for Token {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Token").finish_non_exhaustive()
    }
}

impl Token {
    /// Serialize the token into [`TOKEN_BYTES`] bytes for persistent client storage.
    ///
    /// Anyone holding the output can redeem the token, so it must be stored securely.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(TOKEN_BYTES);
        out.extend_from_slice(&self.nf);
        out.extend_from_slice(&self.sig);
        debug_assert_eq!(out.len(), TOKEN_BYTES);
        out
    }

    /// Deserialize a token previously produced by [`Token::to_bytes`].
    ///
    /// This does not verify the token; only deserialize bytes from trusted, authenticated local
    /// storage.
    ///
    /// Returns [`Error::InvalidEncoding`] if `bytes.len() != TOKEN_BYTES`.
    pub fn from_bytes(mut bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() != TOKEN_BYTES {
            return Err(Error::InvalidEncoding);
        }
        let nf = read_array(&mut bytes);
        Ok(Self { nf, sig: bytes.to_vec() })
    }
}

#[cfg(test)]
mod tests;
