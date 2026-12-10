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

//! Spending credit from a credential, and issuance of the updated credential.

use subtle::ConstantTimeEq;

use super::*;
use subtle::Choice;

const SPEND_WIT_OFF_R: usize = 0;
const SPEND_WIT_OFF_T: usize = SPEND_WIT_OFF_R + R_BYTES;
const SPEND_WIT_OFF_X: usize = SPEND_WIT_OFF_T + CREDIT_BYTES;
const SPEND_WIT_OFF_C: usize = SPEND_WIT_OFF_X + CREDIT_BYTES;
const SPEND_WIT_OFF_NF_NEXT: usize = SPEND_WIT_OFF_C + COMMITMENT_BYTES;
const SPEND_WIT_OFF_T_NEXT: usize = SPEND_WIT_OFF_NF_NEXT + NF_BYTES;
const SPEND_WIT_OFF_R_NEXT: usize = SPEND_WIT_OFF_T_NEXT + CREDIT_BYTES;
const SPEND_WIT_OFF_S: usize = SPEND_WIT_OFF_R_NEXT + R_BYTES;
const SPEND_WIT_OFF_K1: usize = SPEND_WIT_OFF_S + N;
const SPEND_WIT_OFF_K2: usize = SPEND_WIT_OFF_K1 + CREDIT_BYTES;
const SPEND_WIT_OFF_COM_STATES: usize = SPEND_WIT_OFF_K2 + CREDIT_BYTES;
const SPEND_WIT_OFF_TAG_STATES: usize = SPEND_WIT_OFF_COM_STATES + COMMITTED_STATES_BYTES;
const SPEND_WIT_OFF_COM_NEXT_STATES: usize = SPEND_WIT_OFF_TAG_STATES + COMMITTED_STATES_BYTES;
pub(super) const SPEND_WITNESS_BYTES: usize = SPEND_WIT_OFF_COM_NEXT_STATES + COMMITTED_STATES_BYTES;

const SPEND_COM_TO_WIT: InputMap =
    input_map(&[(COM_OFF_R, SPEND_WIT_OFF_R, R_BYTES), (COM_OFF_T, SPEND_WIT_OFF_T, CREDIT_BYTES)]);
const SPEND_TAG_TO_WIT: InputMap =
    input_map(&[(TAG_OFF_C, SPEND_WIT_OFF_C, COMMITMENT_BYTES), (TAG_OFF_X, SPEND_WIT_OFF_X, CREDIT_BYTES)]);
const SPEND_COM_NEXT_TO_WIT: InputMap = input_map(&[
    (COM_OFF_NF, SPEND_WIT_OFF_NF_NEXT, NF_BYTES),
    (COM_OFF_T, SPEND_WIT_OFF_T_NEXT, CREDIT_BYTES),
    (COM_OFF_R, SPEND_WIT_OFF_R_NEXT, R_BYTES),
]);

/// The carries k_1..k_64 of a + b, with k_(i+1) at bit i.
fn carries(a: u64, b: u64) -> u64 {
    let (mut k, mut out) = (0u64, 0u64);
    for i in 0..CREDIT_BITS {
        let (ai, bi) = ((a >> i) & 1, (b >> i) & 1);
        k = (ai & bi) | (ai & k) | (bi & k);
        out |= k << i;
    }
    out
}

/// Ripple-carry adder over committed bits, with carries from the witness. Returns 65 sum bits.
fn add_credits<Q: Qs>(
    q: &mut Q,
    a: impl Fn(&Q, usize) -> Q::Bit<1>,
    b: impl Fn(&Q, usize) -> Q::Bit<1>,
    wit_off_carries: usize,
) -> Vec<Q::Bit<1>> {
    let mut sum = Vec::with_capacity(CREDIT_BITS + 1);
    let mut k = q.bit_const::<1>(false);
    for i in 0..CREDIT_BITS {
        let (ai, bi) = (a(q, i), b(q, i));
        sum.push(q.bit_add(&q.bit_add(&ai, &bi), &k));
        let next = q.witness_bit(8 * wit_off_carries + i);
        let ab = q.bit_mul::<1, 1, 2>(&ai, &bi);
        let ak = q.bit_mul::<1, 1, 2>(&ai, &k);
        let bk = q.bit_mul::<1, 1, 2>(&bi, &k);
        let maj = q.bit_add(&q.bit_add(&ab, &ak), &bk);
        let x = q.bit_add(&maj, &q.bit_lift::<1, 2>(&next));
        let v = q.bit_to_val(&x);
        q.add_constraint::<2>(&v);
        k = next;
    }
    sum.push(k);
    sum
}

pub(super) struct SpendRelation<'a> {
    vk: &'a uov::PublicKey,
    nf: Nullifier,
    d: Credits,
    c_next: Commitment,
    ctx_cred: Context,
    challenge_digest: ChallengeDigest,
}

impl Relation for SpendRelation<'_> {
    type Params = VoleithParams;
    const DST: Dst = SPEND_PROOF_DST;
    const QS_DEGREE: usize = 9;
    // The witness starts with the 16-byte uniform commitment opening `r` that is never revealed
    // and is thus safe to reuse for this purpose.
    const REUSE_CRT_WITNESS: bool = true;

    fn witness_bytes(&self) -> usize {
        SPEND_WITNESS_BYTES
    }

    fn hash_instance(&self, h: &mut Shake128) {
        h.update(self.vk.digest())
            .update(&self.nf)
            .update(&self.d.to_le_bytes())
            .update(&self.c_next)
            .update(&self.ctx_cred)
            .update(&self.challenge_digest);
    }

    fn constraints<Q: Qs>(&self, q: &mut Q, chal2: &[u8; QS_CHALLENGE_BYTES]) {
        add_bit_constraints(q, 8 * SPEND_WITNESS_BYTES);

        let wit = |off: usize| move |q: &Q, i: usize| q.witness_bit(8 * off + i);
        let sum1 = add_credits(q, wit(SPEND_WIT_OFF_T), wit(SPEND_WIT_OFF_X), SPEND_WIT_OFF_K1);
        let d = self.d;
        let sum2 = add_credits(
            q,
            wit(SPEND_WIT_OFF_T_NEXT),
            move |q: &Q, i| q.bit_const::<1>((d >> i) & 1 == 1),
            SPEND_WIT_OFF_K2,
        );
        for (a, b) in sum1.iter().zip(&sum2) {
            let v = q.bit_to_val(&q.bit_add(a, b));
            q.add_constraint::<1>(&v);
        }

        // V1: Com() and Tag().
        let public = com_state(&self.nf, &self.ctx_cred, 0, &[0; R_BYTES]);
        let input = qs_input(q, &public, &SPEND_COM_TO_WIT);
        let com_out = qs_keccak(q, &input, SPEND_WIT_OFF_COM_STATES, 8 * COMMITMENT_BYTES);
        for (i, o) in com_out.iter().enumerate() {
            let ci = q.witness_bit(8 * SPEND_WIT_OFF_C + i);
            let x = q.bit_add(o, &q.bit_lift::<1, OUTPUT_DEGREE>(&ci));
            let v = q.bit_to_val(&x);
            q.add_constraint::<OUTPUT_DEGREE>(&v);
        }

        let input = qs_input(q, &tag_state(&[0; COMMITMENT_BYTES], 0), &SPEND_TAG_TO_WIT);
        let tag_out = qs_keccak(q, &input, SPEND_WIT_OFF_TAG_STATES, 8 * M);

        let l = Combination::new(chal2, &SPEND_COMBINE_DST);
        let s: [Q::Val<1>; N] = core::array::from_fn(|i| q.witness_byte(SPEND_WIT_OFF_S + i));
        let lp = qs_eval_combined_public_map(q, self.vk, &s, &l);
        let mut ly = q.val_const::<OUTPUT_DEGREE>(Block::ZERO);
        for k in 0..M {
            let byte = qs_byte::<Q, OUTPUT_DEGREE>(q, &tag_out, k);
            ly = q.val_add(&ly, &q.val_scale(l.coeff(k), &byte));
        }
        let x = q.val_add(&ly, &q.val_lift::<2, OUTPUT_DEGREE>(&lp));
        q.add_constraint::<OUTPUT_DEGREE>(&x);

        // V2: Com() of the updated state.
        let public = com_state(&[0; NF_BYTES], &self.ctx_cred, 0, &[0; R_BYTES]);
        let input = qs_input(q, &public, &SPEND_COM_NEXT_TO_WIT);
        let out = qs_keccak(q, &input, SPEND_WIT_OFF_COM_NEXT_STATES, 8 * COMMITMENT_BYTES);
        add_output_constraints(q, &out, &self.c_next);
    }
}

pub(super) struct SpendState {
    pub(super) nf: Nullifier,
    pub(super) t: Credits,
    pub(super) r: Opening,
    pub(super) x: Credits,
    pub(super) s: Preimage,
    pub(super) nf_next: Nullifier,
    pub(super) t_next: Credits,
    pub(super) r_next: Opening,
}

impl Drop for SpendState {
    fn drop(&mut self) {
        self.nf.zeroize();
        self.t.zeroize();
        self.r.zeroize();
        self.x.zeroize();
        self.s.zeroize();
        self.nf_next.zeroize();
        self.t_next.zeroize();
        self.r_next.zeroize();
    }
}

pub(super) fn encode_spend_witness(st: &SpendState, d: Credits, ctx_cred: &Context) -> Vec<u8> {
    let mut w = vec![0u8; SPEND_WITNESS_BYTES];
    let mut put = |off: usize, b: &[u8]| w[off..off + b.len()].copy_from_slice(b);
    let com_in = com_state(&st.nf, ctx_cred, st.t, &st.r);
    let c: Commitment = keccak800::keccak_p800(com_in)[..COMMITMENT_BYTES].try_into().unwrap();
    put(SPEND_WIT_OFF_R, &st.r);
    put(SPEND_WIT_OFF_T, &st.t.to_le_bytes());
    put(SPEND_WIT_OFF_X, &st.x.to_le_bytes());
    put(SPEND_WIT_OFF_C, &c);
    put(SPEND_WIT_OFF_NF_NEXT, &st.nf_next);
    put(SPEND_WIT_OFF_T_NEXT, &st.t_next.to_le_bytes());
    put(SPEND_WIT_OFF_R_NEXT, &st.r_next);
    put(SPEND_WIT_OFF_S, &st.s);
    put(SPEND_WIT_OFF_K1, &carries(st.t, st.x).to_le_bytes());
    put(SPEND_WIT_OFF_K2, &carries(st.t_next, d).to_le_bytes());
    keccak800::encode_committed_states(&mut w[SPEND_WIT_OFF_COM_STATES..], com_in);
    keccak800::encode_committed_states(&mut w[SPEND_WIT_OFF_TAG_STATES..], tag_state(&c, st.x));
    keccak800::encode_committed_states(
        &mut w[SPEND_WIT_OFF_COM_NEXT_STATES..],
        com_state(&st.nf_next, ctx_cred, st.t_next, &st.r_next),
    );
    w
}

pub(super) const SPEND_PROOF_BYTES: usize = voleith::proof_bytes::<SpendRelation>(SPEND_WITNESS_BYTES);
pub const SPEND_REQUEST_BYTES: usize = NF_BYTES + CREDIT_BYTES + COMMITMENT_BYTES + SPEND_PROOF_BYTES;
pub const SPEND_RESPONSE_BYTES: usize = CREDIT_BYTES + N;
const _: () = assert!(SPEND_PROOF_BYTES == 17319);

const REQ_OFF_D: usize = NF_BYTES;
const REQ_OFF_C_NEXT: usize = REQ_OFF_D + CREDIT_BYTES;
const REQ_OFF_PROOF: usize = REQ_OFF_C_NEXT + COMMITMENT_BYTES;

impl Credential {
    /// Generate a request to spend `d` of the credential's credits, where the credential was issued
    /// by the Moderator with verification key `vk` for the credential context. `challenge_digest`
    /// binds the challenge that triggered the spend to the proof; [`verify_spend`] must be called
    /// with the same digest. Returns the pending spend and the request to send to the Moderator.
    ///
    /// The request reveals the credential's nullifier, so once a request has been sent the
    /// credential must not be used for another spend request; doing so links the requests and will
    /// be rejected by the Moderator as a double spend. Keep the credential only as long as needed
    /// to retry sending the same request.
    ///
    /// Note that `d == 0` is permitted by the spend circuit (a zero-credit spend refreshes the
    /// credential and folds any pending refund into its credit balance); Moderators that do not
    /// wish to allow zero-credit spends must reject `d == 0`.
    ///
    /// Returns:
    /// - [`Error::WrongModerator`] if the credential wasn't issued by `vk` for `ctx_cred`,
    /// - [`Error::InsufficientBalance`] if `d` exceeds the credential's balance (including any
    ///   refund),
    /// - [`Error::ChangeOverflow`] if the change left over after applying the spend and refund
    ///   exceeds [`Credits::MAX`].
    pub fn spend_request(
        &self,
        vk: &VerifyKey,
        d: Credits,
        ctx_cred: &Context,
        challenge_digest: &ChallengeDigest,
        rng: &mut (impl CryptoRng + ?Sized),
    ) -> Result<(PendingSpend, Vec<u8>), Error> {
        let mut seed = [0u8; SEED_BYTES];
        rng.fill_bytes(&mut seed);
        let res = self.spend_request_with_seed(vk, d, ctx_cred, challenge_digest, &seed);
        seed.zeroize();
        res
    }

    pub(super) fn spend_request_with_seed(
        &self,
        vk: &VerifyKey,
        d: Credits,
        ctx_cred: &Context,
        challenge_digest: &ChallengeDigest,
        seed: &Seed,
    ) -> Result<(PendingSpend, Vec<u8>), Error> {
        if !bool::from(vk.uov().eval(&self.s).ct_eq(&tag(&commit(&self.nf, ctx_cred, self.t, &self.r), self.x))) {
            return Err(Error::WrongModerator);
        }
        let (lo, carry) = self.t.overflowing_add(self.x);
        let (t_next, borrow) = lo.overflowing_sub(d);
        let carry = Choice::from(u8::from(carry));
        let borrow = Choice::from(u8::from(borrow));
        if bool::from(carry ^ borrow) {
            return Err(if bool::from(carry) { Error::ChangeOverflow } else { Error::InsufficientBalance });
        }

        let (nf_next, r_next, mut rho) = expand_seed(&SPEND_SEED_DST, seed);
        let c_next = commit(&nf_next, ctx_cred, t_next, &r_next);
        let st = SpendState { nf: self.nf, t: self.t, r: self.r, x: self.x, s: self.s, nf_next, t_next, r_next };
        let mut w = encode_spend_witness(&st, d, ctx_cred);
        drop(st);
        let rel = SpendRelation {
            vk: vk.uov(),
            nf: self.nf,
            d,
            c_next,
            ctx_cred: *ctx_cred,
            challenge_digest: *challenge_digest,
        };
        let proof = voleith::prove(&rel, &w, &rho);
        w.zeroize();
        rho.zeroize();

        let mut req = Vec::with_capacity(SPEND_REQUEST_BYTES);
        req.extend_from_slice(&self.nf);
        req.extend_from_slice(&d.to_le_bytes());
        req.extend_from_slice(&c_next);
        req.extend_from_slice(&proof);
        Ok((PendingSpend { nf: nf_next, t: t_next, r: r_next, c: c_next }, req))
    }
}

/// Verify a spend request with the Moderator's verification key: check the spend proof for the
/// given key, credential context, and challenge digest. On success, returns the [`PendingRefund`]
/// holding the nullifier of the spent credential, the number of credits spent, and the state needed
/// to respond with [`PendingRefund::issue_refund`].
///
/// Returns [`Error::InvalidRequest`] if the request has the wrong length or its proof doesn't
/// verify (including if `ctx_cred` or `challenge_digest` doesn't match).
///
/// Note that `d == 0` satisfies the spend circuit; callers must enforce `d > 0` or
/// `d == expected_price` as required by the application.
///
/// It's the caller's responsibility to check that the number of credits spent is what it expects,
/// to record the nullifier of every credential spent under this key and credential context, and to
/// reject a request whose nullifier it has already recorded. Records must be kept for as long as
/// credentials for this key and credential context are accepted. The nullifier may be recorded once
/// this function succeeds, before calling [`PendingRefund::issue_refund`].
pub fn verify_spend(
    vk: &VerifyKey,
    request: &[u8],
    ctx_cred: &Context,
    challenge_digest: &ChallengeDigest,
) -> Result<PendingRefund, Error> {
    if request.len() != SPEND_REQUEST_BYTES {
        return Err(Error::InvalidRequest);
    }
    let nf: Nullifier = request[..NF_BYTES].try_into().unwrap();
    let d = u64::from_le_bytes(request[REQ_OFF_D..REQ_OFF_C_NEXT].try_into().unwrap());
    let c_next: Commitment = request[REQ_OFF_C_NEXT..REQ_OFF_PROOF].try_into().unwrap();
    let rel = SpendRelation { vk: vk.uov(), nf, d, c_next, ctx_cred: *ctx_cred, challenge_digest: *challenge_digest };
    if !voleith::verify(&rel, &request[REQ_OFF_PROOF..]) {
        return Err(Error::InvalidRequest);
    }
    let vk_digest = *vk.uov().digest();
    Ok(PendingRefund { nf, d, c_next, vk_digest })
}

impl PendingRefund {
    /// Respond to the verified spend request with the Moderator's issuance key: sign the updated
    /// state with the given refund. Returns the response to send to the Client.
    ///
    /// Issue at most one refund per spend: once a response has been sent, don't call this method
    /// again, as the Client could then choose between responses with different refunds.
    ///
    /// Returns [`Error::WrongModerator`] if `sk` doesn't correspond to the verification key used by
    /// [`verify_spend`] (for example after a key rotation), and [`Error::SigningFailed`] if signature
    /// derivation fails.
    pub fn issue_refund(&self, sk: &IssueKey, refund: Credits) -> Result<SpendResponse, Error> {
        if *sk.verify_key().uov().digest() != self.vk_digest {
            return Err(Error::WrongModerator);
        }
        let s = sk.derive_preimage(&tag(&self.c_next, refund)).map_err(|_| Error::SigningFailed)?;
        let mut response = [0u8; SPEND_RESPONSE_BYTES];
        response[..CREDIT_BYTES].copy_from_slice(&refund.to_le_bytes());
        response[CREDIT_BYTES..].copy_from_slice(&s);
        Ok(response)
    }
}

impl PendingSpend {
    /// Finalize the spend with the Moderator's verification key.
    ///
    /// Returns [`Error::InvalidResponse`] if `response` has the wrong length or isn't a valid
    /// signature of the updated state and the refund under `vk`. The pending spend is left intact
    /// so the caller can retry with a valid response.
    pub fn finalize_spend(&self, vk: &VerifyKey, response: &[u8]) -> Result<Credential, Error> {
        if response.len() != SPEND_RESPONSE_BYTES {
            return Err(Error::InvalidResponse);
        }
        let x = u64::from_le_bytes(response[..CREDIT_BYTES].try_into().unwrap());
        let s: Preimage = response[CREDIT_BYTES..].try_into().unwrap();
        if vk.uov().eval(&s) != tag(&self.c, x) {
            return Err(Error::InvalidResponse);
        }
        Ok(Credential { nf: self.nf, t: self.t, r: self.r, x, s })
    }
}
