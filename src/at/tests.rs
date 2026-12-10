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

//! Known-answer and unit tests.

use std::sync::OnceLock;

use serde_json::{Value, json};

use super::issue::issue_request_with_seed;
use super::*;
use crate::kat::*;

const NF: Nullifier = [0x10; NF_BYTES];
const SEED: Seed = [0x80; SEED_BYTES];

fn key_pair() -> &'static SecretKey {
    static SK: OnceLock<SecretKey> = OnceLock::new();
    SK.get_or_init(|| SecretKey::new(&filled(0x60)))
}

fn other_key_pair() -> &'static SecretKey {
    static SK: OnceLock<SecretKey> = OnceLock::new();
    SK.get_or_init(|| SecretKey::new(&filled(0x61)))
}

fn issue(sk: &SecretKey, nf: &Nullifier, seed: &Seed) -> Token {
    let pk = sk.public_key();
    let (pending, request) = issue_request_with_seed(pk.uov(), nf, seed);
    let response = issue_response(sk, &request).unwrap();
    pending.finalize_issue(pk, &response).unwrap()
}

#[test]
fn issue_response_is_preimage_of_request() {
    let sk = key_pair();
    let t = [0x70; M];
    let s = issue_response(sk, &t).unwrap();
    assert_eq!(sk.public_key().uov().eval(&s), t);
}

#[test]
fn redeems() {
    let sk = key_pair();
    let request = issue(sk, &NF, &SEED).redeem_request();
    assert_eq!(request.len(), TOKEN_BYTES);
    assert_eq!(finalize_redeem(sk.public_key(), &request), Ok(NF));
}

#[test]
fn random_seed() {
    let sk = key_pair();
    let pk = sk.public_key();
    let mut rng = getrandom::rand_core::UnwrapErr(getrandom::SysRng);
    let (pending, request) = issue_request(pk, &mut rng);
    let token = pending.finalize_issue(pk, &issue_response(sk, &request).unwrap()).unwrap();
    let nf = finalize_redeem(pk, &token.redeem_request()).unwrap();
    // The nullifier is random.
    let (pending2, _) = issue_request(pk, &mut rng);
    assert_ne!(pending2.nf, nf);
}

#[test]
fn issue_request_is_deterministic() {
    let pk = key_pair().public_key().uov();
    let (_, request1) = issue_request_with_seed(pk, &NF, &SEED);
    let (_, request2) = issue_request_with_seed(pk, &NF, &SEED);
    assert_eq!(request1, request2);
    // Another seed, nullifier, or key yields another request.
    for (pk, nf, seed) in
        [(pk, NF, [0x81; SEED_BYTES]), (pk, [0x11; NF_BYTES], SEED), (other_key_pair().public_key().uov(), NF, SEED)]
    {
        assert_ne!(request1, issue_request_with_seed(pk, &nf, &seed).1);
    }
}

#[test]
fn rejects_wrong_nullifier() {
    let sk = key_pair();
    let mut request = issue(sk, &NF, &SEED).redeem_request();
    request[0] ^= 1;
    assert_eq!(finalize_redeem(sk.public_key(), &request), Err(Error::InvalidRequest));
}

#[test]
fn rejects_wrong_key() {
    let request = issue(key_pair(), &NF, &SEED).redeem_request();
    assert_eq!(finalize_redeem(other_key_pair().public_key(), &request), Err(Error::InvalidRequest));
}

#[test]
fn rejects_wrong_length() {
    let sk = key_pair();
    let pk = sk.public_key();
    let request = issue(sk, &NF, &SEED).redeem_request();
    let short = &request[..TOKEN_BYTES - 1];
    assert_eq!(finalize_redeem(pk, short), Err(Error::InvalidRequest));
    let mut long = request.clone();
    long.push(0);
    assert_eq!(finalize_redeem(pk, &long), Err(Error::InvalidRequest));
    assert_eq!(issue_response(sk, &[0; M - 1]), Err(Error::InvalidRequest));
}

/// Flipping a bit in any field of the signature invalidates the token.
#[test]
fn rejects_tampered_signature() {
    let sk = key_pair();
    let pk = sk.public_key();
    let request = issue(sk, &NF, &SEED).redeem_request();
    let p = &PROOF_LAYOUT;
    let fields = [
        ("vole_commitment_corrections", p.off_corrections),
        ("vole_commitment_corrections (label rows)", p.off_corrections + WITNESS_BYTES),
        ("vole_commitment_cmult", p.off_cmult),
        ("vole_check_proof", p.off_vole_check),
        ("correction of r", p.off_correction),
        ("correction of s", p.off_correction + M),
        ("qs_proof", p.off_qs_proof),
        ("veccom_open", p.off_open),
        ("delta", p.off_delta),
        ("iv_pre", p.off_iv_pre),
        ("grinding_ctr", p.off_ctr),
        ("refresher_com", SIG_OFF_REFRESHER_COM),
        ("refresher", SIG_OFF_REFRESHER),
    ];
    for (name, off) in fields {
        let mut tampered = request.clone();
        tampered[NF_BYTES + off] ^= 1;
        assert_eq!(finalize_redeem(pk, &tampered), Err(Error::InvalidRequest), "{name}");
    }
    let mut tampered = request.clone();
    *tampered.last_mut().unwrap() ^= 0x80;
    assert_eq!(finalize_redeem(pk, &tampered), Err(Error::InvalidRequest), "last byte");
}

/// The Client rejects a response that isn't a preimage of the request, or is for another public
/// key, and can retry with a valid one.
#[test]
fn rejects_invalid_response() {
    let sk = key_pair();
    let pk = sk.public_key();
    let (pending, request) = issue_request_with_seed(pk.uov(), &NF, &SEED);
    let mut other = request;
    other[0] ^= 1;
    let (pending, err) = pending.finalize_issue(pk, &issue_response(sk, &other).unwrap()).unwrap_err();
    assert_eq!(err, Error::InvalidResponse);
    let (pending, err) = pending.finalize_issue(pk, &[0; N - 1]).unwrap_err();
    assert_eq!(err, Error::InvalidResponse);
    let response = issue_response(sk, &request).unwrap();
    let (pending, err) = pending.finalize_issue(other_key_pair().public_key(), &response).unwrap_err();
    assert_eq!(err, Error::InvalidResponse);
    let token = pending.finalize_issue(pk, &response).unwrap();
    assert_eq!(finalize_redeem(pk, &token.redeem_request()), Ok(NF));
}

#[test]
fn serialization_roundtrip() {
    let sk = key_pair();
    let pk = sk.public_key();
    let (pending, request) = issue_request_with_seed(pk.uov(), &NF, &SEED);
    let pending_bytes = pending.to_bytes();
    let pending = PendingToken::from_bytes(&pending_bytes).unwrap();
    assert_eq!(pending.to_bytes(), pending_bytes);
    assert_eq!(PendingToken::from_bytes(&pending_bytes[1..]).unwrap_err(), Error::InvalidEncoding);

    let token = pending.finalize_issue(pk, &issue_response(sk, &request).unwrap()).unwrap();
    let token_bytes = token.to_bytes();
    let token2 = Token::from_bytes(&token_bytes).unwrap();
    assert_eq!(token2.to_bytes(), token_bytes);
    assert_eq!(token2.redeem_request(), token.redeem_request());
    assert_eq!(Token::from_bytes(&token_bytes[1..]).unwrap_err(), Error::InvalidEncoding);
}

/// pi1 is fresh for each token, even for the same nullifier.
#[test]
fn first_part_depends_on_seed() {
    let sk = key_pair();
    let sig1 = issue(sk, &NF, &SEED).sig;
    let sig2 = issue(sk, &NF, &[0x81; SEED_BYTES]).sig;
    let p = &PROOF_LAYOUT;
    for (start, len) in [
        (p.off_corrections, p.off_vole_check - p.off_corrections),
        (p.off_iv_pre, 16),
        // The correction of r, which is part of pi1 because it's hashed into h.
        (p.off_correction, M),
        (SIG_OFF_REFRESHER_COM, REFRESHER_BYTES),
    ] {
        assert_ne!(sig1[start..start + len], sig2[start..start + len]);
    }
}

#[test]
fn proof_layout() {
    const { assert!(!SigRelation::REUSE_CRT_WITNESS) };
    let p = &PROOF_LAYOUT;
    // The CRT VOLE masks use separate label rows directly after the witness.
    assert_eq!(p.label_row_offset, 8 * WITNESS_BYTES);
    assert_eq!(p.corr_bytes, WITNESS_BYTES + 16);
    // One QuickSilver mask for degree 2, plus 4 for the VOLE check.
    assert_eq!(p.n_mask(), 5);
    assert_eq!(p.off_open - p.off_qs_proof, 16);
    assert_eq!(PROOF_BYTES, 5579);
}

struct KatCase {
    issuer_sk: [u8; SECRET_KEY_BYTES],
    seed: Seed,
    nf: Nullifier,
}

fn kat_cases() -> Vec<KatCase> {
    vec![
        KatCase { issuer_sk: filled(0x60), seed: [0; SEED_BYTES], nf: [0; NF_BYTES] },
        KatCase { issuer_sk: filled(0x61), seed: filled(0x80), nf: filled(0x10) },
        KatCase { issuer_sk: filled(0x62), seed: [0xff; SEED_BYTES], nf: [0xff; NF_BYTES] },
    ]
}

fn generate_kat() -> Value {
    let cases: Vec<Value> = kat_cases()
        .iter()
        .enumerate()
        .map(|(i, kat)| {
            let sk = SecretKey::new(&kat.issuer_sk);
            let pk = sk.public_key();
            let (pending, request) = issue_request_with_seed(pk.uov(), &kat.nf, &kat.seed);
            let st = sign_start(pk.uov(), &kat.nf, &kat.seed);
            let response = issue_response(&sk, &request).unwrap();
            let token = pending.finalize_issue(pk, &response).unwrap_or_else(|_| panic!("case {i} finalizes"));
            let redeem_request = token.redeem_request();
            assert_eq!(finalize_redeem(pk, &redeem_request), Ok(kat.nf), "case {i} redeems");
            json!({
                "issuer_sk": hex(&kat.issuer_sk),
                "seed": hex(&kat.seed),
                "nf": hex(&kat.nf),
                "r": hex(&st.r),
                "h": hex(&st.h),
                "issue_request": hex(&request),
                "issue_response": hex(&response),
                "redeem_request": hex(&redeem_request),
            })
        })
        .collect();
    json!({
        "description": "VOLE-AT issuance and redemption known-answer tests, generated by src/at/tests.rs. \
            Byte strings are hex encoded. issuer_sk is the Issuer's compact secret key. The token is a \
            PomFRIT signature on the nullifier nf; these match the C++ PomFRIT implementation at \
            https://github.com/cloudflareresearch/vole-mole for that message. seed is the Client's \
            randomness for the issue request, r is the target mask derived from it, h is the target, and \
            issue_request is h + r. redeem_request is nf, followed by the signature: the VOLEitH proof, \
            the commitment to the refresher, and the refresher.",
        "version": VERSION,
        "voleith_params": params_name::<VoleithParams>(),
        "witness_bytes": WITNESS_BYTES,
        "proof_bytes": PROOF_BYTES,
        "token_bytes": TOKEN_BYTES,
        "cases": cases,
    })
}

#[test]
fn at_kat_is_generated() {
    crate::kat::check_or_regenerate("at_kat.json", &generate_kat(), &|key, _| {
        (key == "redeem_request").then_some((NF_BYTES, PROOF_LAYOUT))
    });
}
