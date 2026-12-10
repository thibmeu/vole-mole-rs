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

//! Token issuance: signing with PomFRIT (Algorithm 2, Sig1(), Sig2(), and Sig3()).

use super::*;

/// Generate an issue request for a token from the Issuer with public key `pk`. Returns the Client's
/// pending token and the request to send to the Issuer.
pub fn issue_request(pk: &PublicKey, rng: &mut (impl CryptoRng + ?Sized)) -> (PendingToken, IssueRequest) {
    let mut seed = [0u8; SEED_BYTES];
    let mut nf = [0u8; NF_BYTES];
    rng.fill_bytes(&mut seed);
    rng.fill_bytes(&mut nf);
    issue_request_with_seed(pk.uov(), &nf, &seed)
}

pub(super) fn issue_request_with_seed(
    pk: &uov::PublicKey,
    nf: &Nullifier,
    seed: &Seed,
) -> (PendingToken, IssueRequest) {
    let st = sign_start(pk, nf, seed);
    // Sig1(), line 6: Compute the masked target.
    let t: IssueRequest = core::array::from_fn(|i| st.h[i] ^ st.r[i]);
    (PendingToken { seed: *seed, nf: *nf }, t)
}

/// Respond to an issue request with the Issuer's secret key (Sig2()).
///
/// Returns [`Error::InvalidRequest`] if the request has the wrong length, and
/// [`Error::SigningFailed`] if signature derivation fails (which happens with negligible
/// probability).
pub fn issue_response(sk: &SecretKey, request: &[u8]) -> Result<IssueResponse, Error> {
    let t: &IssueRequest = request.try_into().map_err(|_| Error::InvalidRequest)?;
    sk.derive_preimage(t).map_err(|_| Error::SigningFailed) // Line 9
}

impl PendingToken {
    /// Finalize issuance with the Issuer's public key (Sig3()).
    ///
    /// This recomputes the first step of signing from the pending token, then completes the
    /// signature.
    ///
    /// Returns `Err((self, Error::InvalidResponse))` if `response` has the wrong length or isn't a
    /// valid signature of the request under `pk` (including if `pk` isn't the public key passed to
    /// [`issue_request`]), returning `self` so the caller can retry with a valid response.
    pub fn finalize_issue(self, pk: &PublicKey, response: &[u8]) -> Result<Token, (Self, Error)> {
        let pk = pk.uov();
        let Ok(s): Result<Preimage, _> = response.try_into() else {
            return Err((self, Error::InvalidResponse));
        };
        let st = sign_start(pk, &self.nf, &self.seed);

        // Line 12: Check that the signature (s) was produced by the Issuer.
        let t: IssueRequest = core::array::from_fn(|i| st.h[i] ^ st.r[i]);
        if pk.eval(&s) != t {
            return Err((self, Error::InvalidResponse));
        }

        // Lines 13-14: Step 2 of proof generation (pi2). Bind the instance and the witness suffix
        // (s); the witness prefix (r) was committed in step 1.
        let proof = voleith::prove_commit(&SigRelation { pk, h: st.h }, &s, st.pending, &st.refresher);
        let mut sig = Vec::with_capacity(SIGNATURE_BYTES);
        sig.extend_from_slice(&proof);
        sig.extend_from_slice(&st.refresher_com);
        sig.extend_from_slice(&st.refresher);
        Ok(Token { nf: self.nf, sig })
    }
}
