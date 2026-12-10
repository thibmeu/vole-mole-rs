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

//! Token redemption, with the nullifier derived from the redemption context and show index.

use super::*;

const REDEEM_WIT_OFF_R: usize = 0;
const REDEEM_WIT_OFF_NF_KEY: usize = REDEEM_WIT_OFF_R + R_BYTES;
pub(super) const REDEEM_WIT_OFF_SHOW_INDEX: usize = REDEEM_WIT_OFF_NF_KEY + NF_KEY_BYTES;
const REDEEM_WIT_OFF_S: usize = REDEEM_WIT_OFF_SHOW_INDEX + SHOW_INDEX_BYTES;
const REDEEM_WIT_OFF_COM_STATES: usize = REDEEM_WIT_OFF_S + N;
const REDEEM_WIT_OFF_DERIVE_STATES: usize = REDEEM_WIT_OFF_COM_STATES + COMMITTED_STATES_BYTES;
const REDEEM_WIT_OFF_B: usize = REDEEM_WIT_OFF_DERIVE_STATES + COMMITTED_STATES_BYTES;
/// Offset of the show index range equality byte in the redemption witness for an Anchor Set of
/// `num_anchors` Anchors.
pub(super) const fn redeem_wit_off_eq(num_anchors: usize) -> usize {
    REDEEM_WIT_OFF_B + selector_bytes(num_anchors)
}
/// Length of the redemption witness for an Anchor Set of `num_anchors` Anchors.
pub(super) const fn redeem_witness_bytes(num_anchors: usize) -> usize {
    redeem_wit_off_eq(num_anchors) + 1
}
const REDEEM_COM_TO_WIT: InputMap =
    input_map(&[(COM_OFF_R, REDEEM_WIT_OFF_R, R_BYTES), (COM_OFF_NF_KEY, REDEEM_WIT_OFF_NF_KEY, NF_KEY_BYTES)]);
const REDEEM_DERIVE_TO_WIT: InputMap = input_map(&[
    (DERIVE_OFF_NF_KEY, REDEEM_WIT_OFF_NF_KEY, NF_KEY_BYTES),
    (DERIVE_OFF_SHOW_INDEX, REDEEM_WIT_OFF_SHOW_INDEX, SHOW_INDEX_BYTES),
]);

/// Combine the strict-less-than and equality flags of a higher and lower chunk of bits.
///
/// For mutually exclusive `(lt, eq)` pairs in `{0, 1}` (never both 1), `hi_lt ^ (hi_eq & lo_lt)`
/// equals `1` iff the concatenated witness chunk is strictly less than the public chunk, and
/// `hi_eq & lo_eq` equals `1` iff they are equal.
fn cmp_pair<Q: Qs, const D: usize, const E: usize>(
    q: &Q,
    (hi_lt, hi_eq): (Q::Bit<D>, Q::Bit<D>),
    (lo_lt, lo_eq): (Q::Bit<D>, Q::Bit<D>),
) -> (Q::Bit<E>, Q::Bit<E>) {
    let eq = q.bit_mul::<D, D, E>(&hi_eq, &lo_eq);
    let lt = q.bit_add(&q.bit_lift::<D, E>(&hi_lt), &q.bit_mul::<D, D, E>(&hi_eq, &lo_lt));
    (lt, eq)
}

/// Constrain the 16-bit witness show index at `wit_off_show_index` to satisfy
/// `show_index < max_shows`, using the 1-bit high-byte equality witness
/// `e = (show_index >> 8 == max_shows >> 8)` at bit 0 of `wit_off_eq` (with the remaining 7 bits
/// of that byte constrained to 0). Assumes the caller has already bit-constrained the 16 show
/// index bits at `wit_off_show_index`.
pub(super) fn add_range_constraints<Q: Qs>(
    q: &mut Q,
    wit_off_show_index: usize,
    wit_off_eq: usize,
    max_shows: ShowCount,
) {
    let lvl1: [(Q::Bit<1>, Q::Bit<1>); SHOW_INDEX_BITS] = core::array::from_fn(|i| {
        let c = q.witness_bit(8 * wit_off_show_index + i);
        if (max_shows >> i) & 1 == 1 { (q.bit_add_one(&c), c) } else { (q.bit_const::<1>(false), q.bit_add_one(&c)) }
    });
    let lvl2: [(Q::Bit<2>, Q::Bit<2>); 8] = core::array::from_fn(|i| cmp_pair(q, lvl1[2 * i + 1], lvl1[2 * i]));
    let lvl4: [(Q::Bit<4>, Q::Bit<4>); 4] = core::array::from_fn(|i| cmp_pair(q, lvl2[2 * i + 1], lvl2[2 * i]));
    let (lt_hi, eq_hi) = cmp_pair::<Q, 4, 8>(q, lvl4[3], lvl4[2]);
    let lt_lo = q.bit_add(&q.bit_lift::<4, 8>(&lvl4[1].0), &q.bit_mul::<4, 4, 8>(&lvl4[1].1, &lvl4[0].0));

    let e = q.witness_bit(8 * wit_off_eq);
    q.add_bit_constraint(&e);
    for bit in 1..8 {
        let z = q.witness_bit(8 * wit_off_eq + bit);
        let v = q.bit_to_val(&z);
        q.add_constraint::<1>(&v);
    }

    // Enforce e == eq_hi (degree 8).
    let eq_err = q.bit_add(&eq_hi, &q.bit_lift::<1, 8>(&e));
    let v = q.bit_to_val(&eq_err);
    q.add_constraint::<8>(&v);

    // Enforce lt_hi ^ (e & lt_lo) == 1 (degree 9).
    let lt = q.bit_add(&q.bit_lift::<8, 9>(&lt_hi), &q.bit_mul::<1, 8, 9>(&e, &lt_lo));
    let lt_err = q.bit_add_one(&lt);
    let v = q.bit_to_val(&lt_err);
    q.add_constraint::<9>(&v);
}

pub(super) struct RedeemRelation<'a>(pub(super) RedeemInstance<'a>);

impl Relation for RedeemRelation<'_> {
    type Params = VoleithParams;
    const DST: Dst = REDEEM_PROOF_DST;
    const QS_DEGREE: usize = 9;
    // The witness starts with the 16-byte uniform commitment opening `r` that is never revealed
    // and is thus safe to reuse for this purpose.
    const REUSE_CRT_WITNESS: bool = true;

    fn witness_bytes(&self) -> usize {
        redeem_witness_bytes(self.0.anchors.len())
    }

    fn hash_instance(&self, h: &mut Shake128) {
        self.0.hash(h);
    }

    fn constraints<Q: Qs>(&self, q: &mut Q, chal2: &[u8; QS_CHALLENGE_BYTES]) {
        let x = &self.0;
        add_bit_constraints(q, 8 * REDEEM_WIT_OFF_B);
        let b = add_selector_constraints(q, x.anchors.len(), REDEEM_WIT_OFF_B);
        add_range_constraints(q, REDEEM_WIT_OFF_SHOW_INDEX, redeem_wit_off_eq(x.anchors.len()), x.max_shows);
        let com_public = com_state(&[0; NF_KEY_BYTES], &x.ctx_iss, &[0; R_BYTES]);
        let com_in = qs_input(q, &com_public, &REDEEM_COM_TO_WIT);
        let com_out = qs_keccak(q, &com_in, REDEEM_WIT_OFF_COM_STATES, 8 * M);
        let der_public = derive_state(&[0; NF_KEY_BYTES], &x.ctx_red, 0);
        let der_in = qs_input(q, &der_public, &REDEEM_DERIVE_TO_WIT);
        let der_out = qs_keccak(q, &der_in, REDEEM_WIT_OFF_DERIVE_STATES, 8 * NF_BYTES);
        add_output_constraints(q, &der_out, &x.nf);
        add_signature_constraint(q, x.anchors, &b, REDEEM_WIT_OFF_S, &com_out, chal2, &REDEEM_COMBINE_DST);
    }
}

/// Encode the redemption witness for the token issued by Anchor `i` of an Anchor Set of
/// `num_anchors` Anchors.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_redeem_witness(
    nf_key: &NfKey,
    ctx_iss: &Context,
    ctx_red: &Context,
    r: &Opening,
    s: &Preimage,
    i: usize,
    num_anchors: usize,
    show_index: ShowIndex,
    max_shows: ShowCount,
) -> Vec<u8> {
    let mut w = vec![0u8; redeem_witness_bytes(num_anchors)];
    w[REDEEM_WIT_OFF_R..][..R_BYTES].copy_from_slice(r);
    w[REDEEM_WIT_OFF_NF_KEY..][..NF_KEY_BYTES].copy_from_slice(nf_key);
    w[REDEEM_WIT_OFF_SHOW_INDEX..][..SHOW_INDEX_BYTES].copy_from_slice(&show_index.to_le_bytes());
    w[REDEEM_WIT_OFF_S..][..N].copy_from_slice(s);
    keccak800::encode_committed_states(&mut w[REDEEM_WIT_OFF_COM_STATES..], com_state(nf_key, ctx_iss, r));
    keccak800::encode_committed_states(
        &mut w[REDEEM_WIT_OFF_DERIVE_STATES..],
        derive_state(nf_key, ctx_red, show_index),
    );
    encode_selector(&mut w[REDEEM_WIT_OFF_B..], num_anchors, i);
    w[redeem_wit_off_eq(num_anchors)] = ((show_index >> 8) as u8).ct_eq(&((max_shows >> 8) as u8)).unwrap_u8();
    w
}

/// Length of a redemption proof for an Anchor Set of `num_anchors` Anchors.
pub const fn redeem_proof_bytes(num_anchors: usize) -> usize {
    voleith::proof_bytes::<RedeemRelation>(redeem_witness_bytes(num_anchors))
}

/// Length of a redemption request for an Anchor Set of `num_anchors` Anchors.
pub const fn redeem_request_bytes(num_anchors: usize) -> usize {
    NF_BYTES + redeem_proof_bytes(num_anchors)
}

const _: () = assert!(redeem_proof_bytes(64) == 12474);

impl Token {
    /// Generate a redemption request for `config` and `show_index`. `challenge_digest` binds the
    /// challenge that triggered redemption to the proof; the Moderator must verify with the same
    /// `config` (whose [`AnchorSet`] must contain the same keys in the exact same order) and
    /// `challenge_digest`. The token isn't consumed, so it can be redeemed again with another show
    /// index (up to `config.max_shows()`) or in other redemption contexts.
    ///
    /// See [`RedeemConfig`] for privacy considerations when a Moderator can vary `anchors` or
    /// `max_shows`.
    ///
    /// Returns [`Error::ShowIndexOutOfRange`] if `show_index >= config.max_shows()`, and
    /// [`Error::InvalidToken`] if no Anchor in `config.anchors()` issued the token for
    /// `config.ctx_iss()`.
    pub fn redeem_request(
        &self,
        config: &RedeemConfig,
        challenge_digest: &ChallengeDigest,
        show_index: ShowIndex,
        rng: &mut (impl CryptoRng + ?Sized),
    ) -> Result<Vec<u8>, Error> {
        let mut seed = [0u8; SEED_BYTES];
        rng.fill_bytes(&mut seed);
        self.redeem_request_with_seed(config, challenge_digest, show_index, &seed)
    }

    pub(super) fn redeem_request_with_seed(
        &self,
        config: &RedeemConfig,
        challenge_digest: &ChallengeDigest,
        show_index: ShowIndex,
        seed: &Seed,
    ) -> Result<Vec<u8>, Error> {
        if show_index >= config.max_shows {
            return Err(Error::ShowIndexOutOfRange);
        }
        let i = config.anchors.find_issuer(&commit(&self.nf_key, &config.ctx_iss, &self.r), &self.s)?;
        let nf = derive(&self.nf_key, &config.ctx_red, show_index);
        let w = encode_redeem_witness(
            &self.nf_key,
            &config.ctx_iss,
            &config.ctx_red,
            &self.r,
            &self.s,
            i,
            config.anchors.len(),
            show_index,
            config.max_shows,
        );
        let rel = RedeemRelation(RedeemInstance {
            anchors: &config.anchors.keys,
            nf,
            ctx_iss: config.ctx_iss,
            ctx_red: config.ctx_red,
            challenge_digest: *challenge_digest,
            max_shows: config.max_shows,
        });
        let proof = voleith::prove(&rel, &w, &expand_redeem_seed(&REDEEM_SEED_DST, seed));
        let mut req = Vec::with_capacity(redeem_request_bytes(config.anchors.len()));
        req.extend_from_slice(&nf);
        req.extend_from_slice(&proof);
        Ok(req)
    }
}

/// Parse the unverified nullifier from a redemption request without running proof verification.
///
/// This lets a Moderator do a read-only lookup in its spent-nullifier store and reject replayed
/// requests before paying for VOLEitH verification in [`finalize_redeem`].
///
/// **Warning:** This function does not verify the redemption proof. Reading the spent-nullifier
/// store before verification is OK, but wait to write/record the nullifier until
/// [`finalize_redeem`] succeeds. Writing before verification lets unauthenticated requests DoS the
/// double-spend store or poison valid nullifiers.
///
/// Returns [`Error::InvalidRequest`] if
/// `request.len() != redeem_request_bytes(config.anchors().len())`.
pub fn parse_unverified_redeem_request(config: &RedeemConfig, request: &[u8]) -> Result<Nullifier, Error> {
    if request.len() != redeem_request_bytes(config.anchors.len()) {
        return Err(Error::InvalidRequest);
    }
    Ok(request[..NF_BYTES].try_into().unwrap())
}

/// Verify a redemption request for `config` and the digest of the challenge that triggered
/// redemption. Returns the nullifier of the redeemed token.
///
/// `config.anchors()` must contain the same keys in the exact same order as the [`AnchorSet`] used
/// by the Client in [`Token::redeem_request`].
///
/// Returns [`Error::InvalidRequest`] if the request has the wrong length or its proof doesn't
/// verify (including if `config` doesn't match, e.g., anchors in a different order, or
/// `challenge_digest` doesn't match).
///
/// Call [`parse_unverified_redeem_request`] beforehand to reject already-redeemed nullifiers
/// before verifying the proof.
///
/// It's the caller's responsibility to record the nullifier of every token it accepts for
/// `config.ctx_iss()` and `config.ctx_red()`, and to reject a request whose nullifier it has
/// already recorded. The record must cover every Anchor Set the caller accepts for these contexts,
/// since a token is valid under any Anchor Set that contains its Anchor. Records must be kept for
/// as long as tokens for these contexts are accepted (so contexts that expire, e.g., an issuance
/// epoch, bound the storage required).
pub fn finalize_redeem(
    config: &RedeemConfig,
    request: &[u8],
    challenge_digest: &ChallengeDigest,
) -> Result<Nullifier, Error> {
    let nf = parse_unverified_redeem_request(config, request)?;
    let rel = RedeemRelation(RedeemInstance {
        anchors: &config.anchors.keys,
        nf,
        ctx_iss: config.ctx_iss,
        ctx_red: config.ctx_red,
        challenge_digest: *challenge_digest,
        max_shows: config.max_shows,
    });
    if !voleith::verify(&rel, &request[NF_BYTES..]) {
        return Err(Error::InvalidRequest);
    }
    Ok(nf)
}
