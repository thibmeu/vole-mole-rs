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

//! Token redemption: verifying the PomFRIT signature (Algorithm 2, Verify()).

use super::*;

impl Token {
    /// Generate the redemption request, consuming the token.
    ///
    /// The token can be redeemed only once: every redemption request reveals the same nullifier,
    /// and redemptions of the same token are linkable.
    pub fn redeem_request(self) -> Vec<u8> {
        self.to_bytes()
    }
}

/// Verify a redemption request for the Issuer's public key `pk`. Returns the nullifier of the
/// redeemed token.
///
/// Returns [`Error::InvalidRequest`] if the request has the wrong length or the token is invalid.
///
/// It's the caller's responsibility to record the nullifier of every token it accepts under `pk`,
/// and to reject a request whose nullifier it has already recorded.
pub fn finalize_redeem(pk: &PublicKey, request: &[u8]) -> Result<Nullifier, Error> {
    if request.len() != TOKEN_BYTES {
        return Err(Error::InvalidRequest);
    }
    let nf: Nullifier = request[..NF_BYTES].try_into().unwrap();
    let pk = pk.uov();
    let sig = &request[NF_BYTES..];
    let proof = &sig[SIG_OFF_PROOF..SIG_OFF_REFRESHER_COM];
    let refresher_com = &sig[SIG_OFF_REFRESHER_COM..SIG_OFF_REFRESHER];
    let refresher: &Refresher = sig[SIG_OFF_REFRESHER..].try_into().unwrap();

    if commit_to_refresher(refresher) != refresher_com {
        return Err(Error::InvalidRequest);
    }
    let pending = voleith::vole_reconstruct(proof, DELAYED, refresher_com).ok_or(Error::InvalidRequest)?;
    let h = hash_to_target(pk, pending.chal1(), proof, &nf);
    if !voleith::verify_commit(&SigRelation { pk, h }, pending, refresher) {
        return Err(Error::InvalidRequest);
    }
    Ok(nf)
}
