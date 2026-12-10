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

//! Issuance of credentials with an initial credit assigned by the Moderator.

use super::*;

const ISSUE_WIT_OFF_R: usize = 0;
const ISSUE_WIT_OFF_NF: usize = ISSUE_WIT_OFF_R + R_BYTES;
const ISSUE_WIT_OFF_STATES: usize = ISSUE_WIT_OFF_NF + NF_BYTES;
pub(super) const ISSUE_WITNESS_BYTES: usize = ISSUE_WIT_OFF_STATES + COMMITTED_STATES_BYTES;
const ISSUE_COM_TO_WIT: InputMap =
    input_map(&[(COM_OFF_R, ISSUE_WIT_OFF_R, R_BYTES), (COM_OFF_NF, ISSUE_WIT_OFF_NF, NF_BYTES)]);

pub(super) struct IssueRelation {
    c: Commitment,
    ctx_cred: Context,
}

impl Relation for IssueRelation {
    type Params = VoleithParams;
    const DST: Dst = ISSUE_PROOF_DST;
    const QS_DEGREE: usize = 9;
    // The witness starts with the 16-byte uniform commitment opening `r` that is never revealed
    // and is thus safe to reuse for this purpose.
    const REUSE_CRT_WITNESS: bool = true;

    fn witness_bytes(&self) -> usize {
        ISSUE_WITNESS_BYTES
    }

    fn hash_instance(&self, h: &mut Shake128) {
        h.update(&self.c).update(&self.ctx_cred);
    }

    fn constraints<Q: Qs>(&self, q: &mut Q, _chal2: &[u8; QS_CHALLENGE_BYTES]) {
        add_bit_constraints(q, 8 * ISSUE_WITNESS_BYTES);
        let public = com_state(&[0; NF_BYTES], &self.ctx_cred, 0, &[0; R_BYTES]);
        let input = qs_input(q, &public, &ISSUE_COM_TO_WIT);
        let out = qs_keccak(q, &input, ISSUE_WIT_OFF_STATES, 8 * COMMITMENT_BYTES);
        add_output_constraints(q, &out, &self.c);
    }
}

pub(super) fn encode_issue_witness(nf: &Nullifier, ctx_cred: &Context, r: &Opening) -> Vec<u8> {
    let mut w = vec![0u8; ISSUE_WITNESS_BYTES];
    w[ISSUE_WIT_OFF_R..][..R_BYTES].copy_from_slice(r);
    w[ISSUE_WIT_OFF_NF..][..NF_BYTES].copy_from_slice(nf);
    keccak800::encode_committed_states(&mut w[ISSUE_WIT_OFF_STATES..], com_state(nf, ctx_cred, 0, r));
    w
}

pub(super) const ISSUE_PROOF_BYTES: usize = voleith::proof_bytes::<IssueRelation>(ISSUE_WITNESS_BYTES);
pub const ISSUE_REQUEST_BYTES: usize = COMMITMENT_BYTES + ISSUE_PROOF_BYTES;
const _: () = assert!(ISSUE_PROOF_BYTES == 7000);

/// Generate an issue request for the credential context. Returns the Client's pending credential
/// and the request to send to the Moderator.
///
/// The Moderator assigns the credential's initial balance in its response.
pub fn issue_request(ctx_cred: &Context, rng: &mut (impl CryptoRng + ?Sized)) -> (PendingCredential, Vec<u8>) {
    let mut seed = [0u8; SEED_BYTES];
    rng.fill_bytes(&mut seed);
    let out = issue_request_with_seed(ctx_cred, &seed);
    seed.zeroize();
    out
}

pub(super) fn issue_request_with_seed(ctx_cred: &Context, seed: &Seed) -> (PendingCredential, Vec<u8>) {
    let (nf, r, mut rho) = expand_seed(&ISSUE_SEED_DST, seed);
    let c = commit(&nf, ctx_cred, 0, &r);
    let mut w = encode_issue_witness(&nf, ctx_cred, &r);
    let proof = voleith::prove(&IssueRelation { c, ctx_cred: *ctx_cred }, &w, &rho);
    w.zeroize();
    rho.zeroize();
    let mut req = Vec::with_capacity(ISSUE_REQUEST_BYTES);
    req.extend_from_slice(&c);
    req.extend_from_slice(&proof);
    (PendingCredential { nf, r, c }, req)
}

/// Respond to an issue request for the credential context with the Moderator's issuance key,
/// assigning the credential an initial balance of `initial_credits`.
///
/// Returns [`Error::InvalidRequest`] if the request has the wrong length or its proof doesn't
/// verify for `ctx_cred`, and [`Error::SigningFailed`] if signature derivation fails.
pub fn issue_response(
    sk: &IssueKey,
    request: &[u8],
    ctx_cred: &Context,
    initial_credits: Credits,
) -> Result<IssueResponse, Error> {
    if request.len() != ISSUE_REQUEST_BYTES {
        return Err(Error::InvalidRequest);
    }
    let c: Commitment = request[..COMMITMENT_BYTES].try_into().unwrap();
    if !voleith::verify(&IssueRelation { c, ctx_cred: *ctx_cred }, &request[COMMITMENT_BYTES..]) {
        return Err(Error::InvalidRequest);
    }
    let s = sk.derive_preimage(&tag(&c, initial_credits)).map_err(|_| Error::SigningFailed)?;
    let mut response = [0u8; ISSUE_RESPONSE_BYTES];
    response[..CREDIT_BYTES].copy_from_slice(&initial_credits.to_le_bytes());
    response[CREDIT_BYTES..].copy_from_slice(&s);
    Ok(response)
}

impl PendingCredential {
    /// Finalize issuance with the Moderator's verification key. The credential's
    /// [`balance`](Credential::balance) is the initial number of credits assigned by the Moderator.
    ///
    /// Returns [`Error::InvalidResponse`] if `response` has the wrong length or isn't a valid
    /// signature of the Client's commitment and the initial credits under `vk`. The pending
    /// credential is left intact so the caller can retry with a valid response.
    pub fn finalize_issue(&self, vk: &VerifyKey, response: &[u8]) -> Result<Credential, Error> {
        if response.len() != ISSUE_RESPONSE_BYTES {
            return Err(Error::InvalidResponse);
        }
        let initial_credits = u64::from_le_bytes(response[..CREDIT_BYTES].try_into().unwrap());
        let s: Preimage = response[CREDIT_BYTES..].try_into().unwrap();
        if vk.uov().eval(&s) != tag(&self.c, initial_credits) {
            return Err(Error::InvalidResponse);
        }
        Ok(Credential { nf: self.nf, t: 0, r: self.r, x: initial_credits, s })
    }
}
