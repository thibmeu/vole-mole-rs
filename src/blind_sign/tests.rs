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
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

const MSG: &[u8] = b"a message";
const SEED: Seed = [0x80; SEED_BYTES];
const CD: ChallengeDigest = [0x90; CHALLENGE_DIGEST_BYTES];

fn key_pair() -> &'static IssueKey {
    static SK: OnceLock<IssueKey> = OnceLock::new();
    SK.get_or_init(|| IssueKey::new(&filled(0x60)))
}

fn other_key_pair() -> &'static IssueKey {
    static SK: OnceLock<IssueKey> = OnceLock::new();
    SK.get_or_init(|| IssueKey::new(&filled(0x61)))
}

fn sign(sk: &IssueKey, msg: &[u8], seed: &Seed) -> Vec<u8> {
    let vk = sk.verify_key();
    let (pending, request) = issue_request_with_seed(vk.uov(), msg, seed);
    let response = issue_response(sk, &request).unwrap();
    pending.finalize_issue(vk, &response, &CD).unwrap()
}

#[test]
fn issue_response_is_preimage_of_request() {
    let sk = key_pair();
    let t = [0x70; M];
    let s = issue_response(sk, &t).unwrap();
    assert_eq!(sk.verify_key().uov().eval(&s), t);
}

#[test]
fn verifies() {
    let sk = key_pair();
    for msg in [&[][..], MSG, &[0xab; 1000]] {
        let sig = sign(sk, msg, &SEED);
        assert_eq!(sig.len(), SIGNATURE_BYTES);
        assert_eq!(verify(sk.verify_key(), msg, &sig, &CD), Ok(()));
    }
}

#[test]
fn random_seed() {
    let sk = key_pair();
    let vk = sk.verify_key();
    let mut rng = getrandom::rand_core::UnwrapErr(getrandom::SysRng);
    let (pending, request) = issue_request(vk, MSG, &mut rng);
    let sig = pending.finalize_issue(vk, &issue_response(sk, &request).unwrap(), &CD).unwrap();
    assert_eq!(verify(vk, MSG, &sig, &CD), Ok(()));
    // The request is randomized.
    let (_, request2) = issue_request(vk, MSG, &mut rng);
    assert_ne!(request, request2);
}

#[test]
fn issue_request_is_deterministic() {
    let vk = key_pair().verify_key().uov();
    let (_, request1) = issue_request_with_seed(vk, MSG, &SEED);
    let (_, request2) = issue_request_with_seed(vk, MSG, &SEED);
    assert_eq!(request1, request2);
    // Another seed, message, or key yields another request.
    for (vk, msg, seed) in [
        (vk, MSG, [0x81; SEED_BYTES]),
        (vk, &b"another message"[..], SEED),
        (other_key_pair().verify_key().uov(), MSG, SEED),
    ] {
        assert_ne!(request1, issue_request_with_seed(vk, msg, &seed).1);
    }
}

#[test]
fn rejects_wrong_message() {
    let sk = key_pair();
    let sig = sign(sk, MSG, &SEED);
    let mut msg = MSG.to_vec();
    msg[0] ^= 1;
    assert_eq!(verify(sk.verify_key(), &msg, &sig, &CD), Err(Error::InvalidSignature));
    assert_eq!(verify(sk.verify_key(), &MSG[1..], &sig, &CD), Err(Error::InvalidSignature));
}

#[test]
fn rejects_wrong_challenge_digest() {
    let sk = key_pair();
    let sig = sign(sk, MSG, &SEED);
    for i in [0, CD.len() - 1] {
        let mut cd = CD;
        cd[i] ^= 1;
        assert_eq!(verify(sk.verify_key(), MSG, &sig, &cd), Err(Error::InvalidSignature), "byte {i}");
    }
}

#[test]
fn rejects_wrong_key() {
    let sig = sign(key_pair(), MSG, &SEED);
    assert_eq!(verify(other_key_pair().verify_key(), MSG, &sig, &CD), Err(Error::InvalidSignature));
}

#[test]
fn rejects_wrong_length() {
    let sk = key_pair();
    let vk = sk.verify_key();
    let sig = sign(sk, MSG, &SEED);
    assert_eq!(verify(vk, MSG, &sig[..SIGNATURE_BYTES - 1], &CD), Err(Error::InvalidSignature));
    let mut long = sig.clone();
    long.push(0);
    assert_eq!(verify(vk, MSG, &long, &CD), Err(Error::InvalidSignature));
    assert_eq!(issue_response(sk, &[0; M - 1]), Err(Error::InvalidRequest));
}

/// Flipping a bit in any field of the signature invalidates it.
#[test]
fn rejects_tampered_signature() {
    let sk = key_pair();
    let vk = sk.verify_key();
    let sig = sign(sk, MSG, &SEED);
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
        ("refresher", SIG_OFF_REFRESHER),
    ];
    for (name, off) in fields {
        let mut tampered = sig.clone();
        tampered[off] ^= 1;
        assert_eq!(verify(vk, MSG, &tampered, &CD), Err(Error::InvalidSignature), "{name}");
    }
    let mut tampered = sig.clone();
    *tampered.last_mut().unwrap() ^= 0x80;
    assert_eq!(verify(vk, MSG, &tampered, &CD), Err(Error::InvalidSignature), "last byte");
}

/// The Client rejects a response that isn't a preimage of the request, or is for another public
/// key, and can retry with a valid one.
#[test]
fn rejects_invalid_response() {
    let sk = key_pair();
    let vk = sk.verify_key();
    let (pending, request) = issue_request_with_seed(vk.uov(), MSG, &SEED);
    let mut other = request;
    other[0] ^= 1;
    let (pending, err) = pending.finalize_issue(vk, &issue_response(sk, &other).unwrap(), &CD).unwrap_err();
    assert_eq!(err, Error::InvalidResponse);
    let (pending, err) = pending.finalize_issue(vk, &[0; N - 1], &CD).unwrap_err();
    assert_eq!(err, Error::InvalidResponse);
    let response = issue_response(sk, &request).unwrap();
    let (pending, err) = pending.finalize_issue(other_key_pair().verify_key(), &response, &CD).unwrap_err();
    assert_eq!(err, Error::InvalidResponse);
    let sig = pending.finalize_issue(vk, &response, &CD).unwrap();
    assert_eq!(verify(vk, MSG, &sig, &CD), Ok(()));
}

#[test]
fn serialization_roundtrip() {
    let sk = key_pair();
    let vk = sk.verify_key();
    let (pending, request) = issue_request_with_seed(vk.uov(), MSG, &SEED);
    let pending_bytes = pending.to_bytes();
    assert_eq!(pending_bytes.len(), PENDING_PREFIX_BYTES + MSG.len());
    assert_eq!(&pending_bytes[SEED_BYTES..PENDING_PREFIX_BYTES], vk.uov().digest());
    let pending = PendingBlindSignature::from_bytes(&pending_bytes).unwrap();
    assert_eq!(pending.to_bytes(), pending_bytes);
    assert_eq!(
        PendingBlindSignature::from_bytes(&pending_bytes[..PENDING_PREFIX_BYTES - 1]).unwrap_err(),
        Error::InvalidEncoding
    );

    assert!(pending.state.is_none());
    let sig = pending.finalize_issue(vk, &issue_response(sk, &request).unwrap(), &CD).unwrap();
    assert_eq!(verify(vk, MSG, &sig, &CD), Ok(()));
    // Recomputing the first step of signing yields the same signature as caching it.
    assert_eq!(sig, sign(sk, MSG, &SEED));
}

#[test]
fn restored_pending_signature_can_retry_after_wrong_key() {
    let sk = key_pair();
    let vk = sk.verify_key();
    let (pending, request) = issue_request_with_seed(vk.uov(), MSG, &SEED);
    let response = issue_response(sk, &request).unwrap();
    let pending = PendingBlindSignature::from_bytes(&pending.to_bytes()).unwrap();

    let (pending, err) = pending.finalize_issue(other_key_pair().verify_key(), &response, &CD).unwrap_err();
    assert_eq!(err, Error::InvalidResponse);
    assert!(pending.state.is_none());

    let sig = pending.finalize_issue(vk, &response, &CD).unwrap();
    assert_eq!(verify(vk, MSG, &sig, &CD), Ok(()));
}

/// pi1 is fresh for each signature, even for the same message.
#[test]
fn first_part_depends_on_seed() {
    let sk = key_pair();
    let sig1 = sign(sk, MSG, &SEED);
    let sig2 = sign(sk, MSG, &[0x81; SEED_BYTES]);
    let p = &PROOF_LAYOUT;
    for (start, len) in [
        (p.off_corrections, p.off_vole_check - p.off_corrections),
        (p.off_iv_pre, 16),
        // The correction of r, which is part of pi1 because it's hashed into h.
        (p.off_correction, M),
    ] {
        assert_ne!(sig1[start..start + len], sig2[start..start + len]);
    }
    let refresher1 = sig1[SIG_OFF_REFRESHER..].try_into().unwrap();
    let refresher2 = sig2[SIG_OFF_REFRESHER..].try_into().unwrap();
    assert_ne!(commit_to_refresher(refresher1), commit_to_refresher(refresher2));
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
    issuer_sk: [u8; ISSUE_KEY_BYTES],
    seed: Seed,
    msg: Vec<u8>,
    challenge_digest: ChallengeDigest,
}

fn kat_cases() -> Vec<KatCase> {
    vec![
        KatCase {
            issuer_sk: filled(0x60),
            seed: [0; SEED_BYTES],
            msg: vec![],
            challenge_digest: [0; CHALLENGE_DIGEST_BYTES],
        },
        KatCase {
            issuer_sk: filled(0x61),
            seed: filled(0x80),
            msg: filled::<24>(0x10).to_vec(),
            challenge_digest: filled(0x70),
        },
        KatCase {
            issuer_sk: filled(0x62),
            seed: [0xff; SEED_BYTES],
            msg: vec![0xff; 100],
            challenge_digest: [0xff; CHALLENGE_DIGEST_BYTES],
        },
    ]
}

fn generate_kat() -> Value {
    let cases: Vec<Value> = kat_cases()
        .iter()
        .enumerate()
        .map(|(i, kat)| {
            let sk = IssueKey::new(&kat.issuer_sk);
            let vk = sk.verify_key();
            let (pending, request) = issue_request_with_seed(vk.uov(), &kat.msg, &kat.seed);
            let st = sign_start(vk.uov(), &kat.msg, &kat.seed);
            let response = issue_response(&sk, &request).unwrap();
            let sig = pending
                .finalize_issue(vk, &response, &kat.challenge_digest)
                .unwrap_or_else(|_| panic!("case {i} finalizes"));
            assert_eq!(verify(vk, &kat.msg, &sig, &kat.challenge_digest), Ok(()), "case {i} verifies");
            json!({
                "issuer_sk": hex(&kat.issuer_sk),
                "seed": hex(&kat.seed),
                "msg": hex(&kat.msg),
                "challenge_digest": hex(&kat.challenge_digest),
                "r": hex(&st.r),
                "h": hex(&st.h),
                "issue_request": hex(&request),
                "issue_response": hex(&response),
                "signature": hex(&sig),
            })
        })
        .collect();
    json!({
        "description": "PoMFRIT blind signature known-answer tests.",
        "version": VERSION,
        "witness_bytes": WITNESS_BYTES,
        "proof_bytes": PROOF_BYTES,
        "signature_bytes": SIGNATURE_BYTES,
        "cases": cases,
    })
}

#[test]
fn blind_sign_kat_is_generated() {
    crate::kat::check_or_regenerate("blind_sign_kat.json", &generate_kat(), &|key, _| {
        (key == "signature").then_some((SIG_OFF_PROOF, PROOF_LAYOUT))
    });
}
