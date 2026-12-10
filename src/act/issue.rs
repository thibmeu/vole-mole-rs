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

//! Issuance of tokens with an initial credit.

use super::*;

const ISSUE_WIT_OFF_R: usize = 0;
const ISSUE_WIT_OFF_NF: usize = ISSUE_WIT_OFF_R + R_BYTES;
const ISSUE_WIT_OFF_STATES: usize = ISSUE_WIT_OFF_NF + NF_BYTES;
pub(super) const ISSUE_WITNESS_BYTES: usize = ISSUE_WIT_OFF_STATES + COMMITTED_STATES_BYTES;
const ISSUE_COM_TO_WIT: InputMap =
    input_map(&[(COM_OFF_R, ISSUE_WIT_OFF_R, R_BYTES), (COM_OFF_NF, ISSUE_WIT_OFF_NF, NF_BYTES)]);

pub(super) struct IssueRelation {
    c: Commitment,
    t_init: Credits,
    ctx_iss: Context,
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
        h.update(&self.c).update(&self.t_init.to_le_bytes()).update(&self.ctx_iss);
    }

    fn constraints<Q: Qs>(&self, q: &mut Q, _chal2: &[u8; QS_CHALLENGE_BYTES]) {
        add_bit_constraints(q, 8 * ISSUE_WITNESS_BYTES);
        let public = com_state(&[0; NF_BYTES], &self.ctx_iss, self.t_init, &[0; R_BYTES]);
        let input = qs_input(q, &public, &ISSUE_COM_TO_WIT);
        let out = qs_keccak(q, &input, ISSUE_WIT_OFF_STATES, 8 * COMMITMENT_BYTES);
        add_output_constraints(q, &out, &self.c);
    }
}

pub(super) fn encode_issue_witness(nf: &Nullifier, ctx_iss: &Context, t_init: Credits, r: &Opening) -> Vec<u8> {
    let mut w = vec![0u8; ISSUE_WITNESS_BYTES];
    w[ISSUE_WIT_OFF_R..][..R_BYTES].copy_from_slice(r);
    w[ISSUE_WIT_OFF_NF..][..NF_BYTES].copy_from_slice(nf);
    keccak800::encode_committed_states(&mut w[ISSUE_WIT_OFF_STATES..], com_state(nf, ctx_iss, t_init, r));
    w
}

pub const ISSUE_PROOF_BYTES: usize = voleith::proof_bytes::<IssueRelation>(ISSUE_WITNESS_BYTES);
pub const ISSUE_REQUEST_BYTES: usize = COMMITMENT_BYTES + ISSUE_PROOF_BYTES;
const _: () = assert!(ISSUE_PROOF_BYTES == 7000);

/// Generate an issue request for `t_init` credits and the issuance context. Returns the Client's
/// pending token and the request to send to the Issuer.
///
/// Returns [`Error::ZeroInitialCredit`] if `t_init` is 0.
pub fn issue_request(
    t_init: Credits,
    ctx_iss: &Context,
    rng: &mut (impl CryptoRng + ?Sized),
) -> Result<(PendingToken, Vec<u8>), Error> {
    let mut seed = [0u8; SEED_BYTES];
    rng.fill_bytes(&mut seed);
    issue_request_with_seed(t_init, ctx_iss, &seed)
}

pub(super) fn issue_request_with_seed(
    t_init: Credits,
    ctx_iss: &Context,
    seed: &Seed,
) -> Result<(PendingToken, Vec<u8>), Error> {
    if t_init == 0 {
        return Err(Error::ZeroInitialCredit);
    }
    let (nf, r, rho) = expand_seed(&ISSUE_SEED_DST, seed);
    let c = commit(&nf, ctx_iss, t_init, &r);
    let w = encode_issue_witness(&nf, ctx_iss, t_init, &r);
    let proof = voleith::prove(&IssueRelation { c, t_init, ctx_iss: *ctx_iss }, &w, &rho);
    let mut req = Vec::with_capacity(ISSUE_REQUEST_BYTES);
    req.extend_from_slice(&c);
    req.extend_from_slice(&proof);
    Ok((PendingToken { nf, r, t_init, c }, req))
}

/// Respond to an issue request for `t_init` credits and the issuance context with the Issuer's
/// secret key.
///
/// Returns [`Error::ZeroInitialCredit`] if `t_init` is 0, [`Error::InvalidRequest`] if the request
/// has the wrong length or its proof doesn't verify for `t_init` and `ctx_iss`, and
/// [`Error::SigningFailed`] if signature derivation fails.
pub fn issue_response(
    sk: &SecretKey,
    request: &[u8],
    t_init: Credits,
    ctx_iss: &Context,
) -> Result<IssueResponse, Error> {
    if t_init == 0 {
        return Err(Error::ZeroInitialCredit);
    }
    if request.len() != ISSUE_REQUEST_BYTES {
        return Err(Error::InvalidRequest);
    }
    let c: Commitment = request[..COMMITMENT_BYTES].try_into().unwrap();
    if !voleith::verify(&IssueRelation { c, t_init, ctx_iss: *ctx_iss }, &request[COMMITMENT_BYTES..]) {
        return Err(Error::InvalidRequest);
    }
    sk.derive_preimage(&tag(&c, 0)).map_err(|_| Error::SigningFailed)
}

impl PendingToken {
    /// Finalize issuance with the Issuer's public key.
    ///
    /// Returns `Err((self, Error::InvalidResponse))` if `response` has the wrong length or isn't a
    /// valid signature of the Client's commitment under `pk`, returning `self` so the caller can
    /// retry with a valid response.
    pub fn finalize_issue(self, pk: &PublicKey, response: &[u8]) -> Result<Token, (Self, Error)> {
        let Ok(s): Result<Preimage, _> = response.try_into() else {
            return Err((self, Error::InvalidResponse));
        };
        if pk.uov().eval(&s) != tag(&self.c, 0) {
            return Err((self, Error::InvalidResponse));
        }
        Ok(Token { nf: self.nf, t: self.t_init, r: self.r, x: 0, s })
    }
}
