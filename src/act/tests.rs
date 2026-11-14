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

//! Known-answer tests.

use serde_json::{Value, json};

use super::*;
use crate::circuit::keccak800::{NUM_COMMITTED_STATES, SEGMENT_START};
use crate::kat::*;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

fn spend_witness(credential: &Credential, pending_spend: &PendingSpend, d: Credits, ctx_cred: &Context) -> Vec<u8> {
    let st = spend::SpendState {
        nf: credential.nf,
        t: credential.t,
        r: credential.r,
        x: credential.x,
        s: credential.s,
        nf_next: pending_spend.nf,
        t_next: pending_spend.t,
        r_next: pending_spend.r,
    };
    spend::encode_spend_witness(&st, d, ctx_cred)
}

struct KatSpend {
    seed: Seed,
    challenge_digest: ChallengeDigest,
    d: Credits,
    refund: Credits,
}

struct KatCase {
    issue_seed: Seed,
    ctx_cred: Context,
    t_init: Credits,
    issuer_sk: [u8; ISSUE_KEY_BYTES],
    spends: Vec<KatSpend>,
}

fn kat_cases() -> Vec<KatCase> {
    let spend = |seed, challenge_digest, d, refund| KatSpend { seed, challenge_digest, d, refund };
    vec![
        // Spend nothing, then spend the only credit.
        KatCase {
            issue_seed: [0; SEED_BYTES],
            ctx_cred: [0; CTX_BYTES],
            t_init: 1,
            issuer_sk: filled(0x60),
            spends: vec![
                spend([0; SEED_BYTES], [0; CHALLENGE_DIGEST_BYTES], 0, 0),
                spend([0x01; SEED_BYTES], filled(0x70), 1, 0),
            ],
        },
        // Spend with a refund, then spend the whole balance, including the refund.
        KatCase {
            issue_seed: filled(0x50),
            ctx_cred: filled(0x10),
            t_init: 100,
            issuer_sk: filled(0x61),
            spends: vec![spend(filled(0x90), filled(0x71), 30, 3), spend(filled(0xa0), filled(0x72), 73, 5)],
        },
        // Maximum credit values: t + x overflows 64 bits in the second spend.
        KatCase {
            issue_seed: [0xff; SEED_BYTES],
            ctx_cred: [0xff; CTX_BYTES],
            t_init: Credits::MAX,
            issuer_sk: filled(0x62),
            spends: vec![
                spend([0xff; SEED_BYTES], [0xff; CHALLENGE_DIGEST_BYTES], 1, Credits::MAX),
                spend([0xfe; SEED_BYTES], [0xfe; CHALLENGE_DIGEST_BYTES], Credits::MAX, Credits::MAX),
            ],
        },
    ]
}

fn generate_kat() -> Value {
    let mut cases = vec![];
    for (i, kat) in kat_cases().iter().enumerate() {
        let sk = IssueKey::new(&kat.issuer_sk);
        let vk = sk.verify_key();
        let (pending_credential, request) = issue::issue_request_with_seed(&kat.ctx_cred, &kat.issue_seed);
        let response = issue_response(&sk, &request, &kat.ctx_cred, kat.t_init)
            .unwrap_or_else(|e| panic!("issuance proof of case {i} verifies: {e}"));
        let (nf, r) = (pending_credential.nf, pending_credential.r);
        let mut credential = pending_credential.finalize_issue(vk, &response).expect("issuance finalizes");
        assert_eq!((credential.t, credential.x), (0, kat.t_init));

        // Each spend must use a distinct seed, so that no nullifier repeats.
        let mut nullifiers = std::collections::HashSet::from([nf]);
        let mut spends = vec![];
        for s in &kat.spends {
            let prev = Credential::from_bytes(&credential.to_bytes()).unwrap();
            let (pending_spend, request) =
                credential.spend_request_with_seed(vk, s.d, &kat.ctx_cred, &s.challenge_digest, &s.seed).unwrap();
            assert!(nullifiers.insert(pending_spend.nf), "repeated nullifier in case {i}");
            let witness = spend_witness(&prev, &pending_spend, s.d, &kat.ctx_cred);
            let pending_refund = verify_spend(vk, &request, &kat.ctx_cred, &s.challenge_digest)
                .unwrap_or_else(|e| panic!("spend proof of case {i} verifies: {e}"));
            assert!(pending_refund.nullifier() == &prev.nf && pending_refund.spend_amount() == s.d);
            let resp = pending_refund.issue_refund(&sk, s.refund).expect("refund issues");
            let (nf_next, t_next, r_next) = (pending_spend.nf, pending_spend.t, pending_spend.r);
            credential = pending_spend.finalize_spend(vk, &resp).expect("spend finalizes");
            assert!(credential.t == t_next && credential.x == s.refund);
            assert_eq!(credential.balance(), t_next.checked_add(s.refund));
            spends.push(json!({
                "spend_seed": hex(&s.seed),
                "challenge_digest": hex(&s.challenge_digest),
                "d": s.d,
                "refund": s.refund,
                "nf_next": hex(&nf_next),
                "t_next": t_next,
                "r_next": hex(&r_next),
                "spend_witness": hex(&witness),
                "spend_request": hex(&request),
                "spend_response": hex(&resp),
            }));
        }

        cases.push(json!({
            "issue_seed": hex(&kat.issue_seed),
            "ctx_cred": hex(&kat.ctx_cred),
            "t_init": kat.t_init,
            "issuer_sk": hex(&kat.issuer_sk),
            "nf": hex(&nf),
            "r": hex(&r),
            "commitment": hex(&commit(&nf, &kat.ctx_cred, 0, &r)),
            "issue_witness": hex(&issue::encode_issue_witness(&nf, &kat.ctx_cred, &r)),
            "issue_request": hex(&request),
            "issue_response": hex(&response),
            "spends": spends,
        }));
    }

    json!({
        "description": "VOLE-ACT issuance and spend known-answer tests, generated by src/act/tests.rs. Byte \
            strings are hex encoded, and credit amounts (t_init, d, refund, t_next) are numbers. issuer_sk is the \
            compact issuance key. The issue request commits to a credit of 0, and the Moderator \
            assigns t_init as the refund of the issued credential. The credential is spent once for each entry of spends, \
            and each spend after the first spends the updated credential of the previous one.",
        "version": VERSION,
        "voleith_params": params_name::<VoleithParams>(),
        "committed_states": &SEGMENT_START[1..=NUM_COMMITTED_STATES],
        "issue_witness_bytes": issue::ISSUE_WITNESS_BYTES,
        "issue_proof_bytes": issue::ISSUE_PROOF_BYTES,
        "spend_witness_bytes": spend::SPEND_WITNESS_BYTES,
        "spend_proof_bytes": spend::SPEND_PROOF_BYTES,
        "cases": cases,
    })
}

#[test]
fn act_kat_is_generated() {
    check_or_regenerate("act_kat.json", &generate_kat(), &|key, _| match key {
        "issue_request" => {
            Some((COMMITMENT_BYTES, voleith::layout::<issue::IssueRelation>(issue::ISSUE_WITNESS_BYTES)))
        }
        "spend_request" => Some((
            NF_BYTES + CREDIT_BYTES + COMMITMENT_BYTES,
            voleith::layout::<spend::SpendRelation>(spend::SPEND_WITNESS_BYTES),
        )),
        _ => None,
    });
}

fn issue_credential(sk: &IssueKey, initial_credits: Credits, ctx_cred: &Context, seed_byte: u8) -> Credential {
    let (pending_credential, req) = issue::issue_request_with_seed(ctx_cred, &[seed_byte; SEED_BYTES]);
    let resp = issue_response(sk, &req, ctx_cred, initial_credits).expect("valid issue request");
    pending_credential.finalize_issue(sk.verify_key(), &resp).expect("valid issue response")
}

#[test]
fn moderator_assigns_initial_credit() {
    let sk = IssueKey::new(&[1u8; ISSUE_KEY_BYTES]);
    let vk = sk.verify_key();
    let ctx: Context = *b"act-ctx-init-000";
    let challenge_digest = [1; CHALLENGE_DIGEST_BYTES];

    // The same request can be answered with any initial credit, including 0.
    for initial_credits in [0, 1, 10, Credits::MAX] {
        let (pending_credential, req) = issue::issue_request_with_seed(&ctx, &[2u8; SEED_BYTES]);
        let resp = issue_response(&sk, &req, &ctx, initial_credits).expect("valid issue request");
        let credential = pending_credential.finalize_issue(vk, &resp).expect("valid issue response");
        assert_eq!((credential.t, credential.x), (0, initial_credits));
        assert_eq!(credential.balance(), Some(initial_credits));
    }

    // A zero-credit credential can only be spent for 0 credits.
    let credential = issue_credential(&sk, 0, &ctx, 3);
    let err = credential.spend_request_with_seed(vk, 1, &ctx, &challenge_digest, &[4u8; SEED_BYTES]).unwrap_err();
    assert_eq!(err, Error::InsufficientBalance);
    let (pending_spend, sreq) =
        credential.spend_request_with_seed(vk, 0, &ctx, &challenge_digest, &[4u8; SEED_BYTES]).unwrap();
    let pending_refund = verify_spend(vk, &sreq, &ctx, &challenge_digest).expect("valid 0-spend");
    let sr = pending_refund.issue_refund(&sk, 0).unwrap();
    assert_eq!(pending_spend.finalize_spend(vk, &sr).unwrap().balance(), Some(0));
}

#[test]
fn issue_negative_cases() {
    let sk = IssueKey::new(&[10u8; ISSUE_KEY_BYTES]);
    let other_sk = IssueKey::new(&[11u8; ISSUE_KEY_BYTES]);
    let ctx: Context = *b"act-ctx-iss-0001";
    let wrong_ctx: Context = *b"act-ctx-iss-0002";
    let initial_credits = 100;

    let (pending_credential, req) = issue::issue_request_with_seed(&ctx, &[12u8; SEED_BYTES]);
    assert_eq!(req.len(), ISSUE_REQUEST_BYTES);

    // Malformed request lengths.
    assert_eq!(issue_response(&sk, &[], &ctx, initial_credits), Err(Error::InvalidRequest));
    assert_eq!(issue_response(&sk, &req[..ISSUE_REQUEST_BYTES - 1], &ctx, initial_credits), Err(Error::InvalidRequest));
    let mut too_long = req.clone();
    too_long.push(0);
    assert_eq!(issue_response(&sk, &too_long, &ctx, initial_credits), Err(Error::InvalidRequest));

    // Wrong credential context.
    assert_eq!(issue_response(&sk, &req, &wrong_ctx, initial_credits), Err(Error::InvalidRequest));

    // Commitment and proof byte tampering.
    for pos in
        [0, COMMITMENT_BYTES - 1, COMMITMENT_BYTES, COMMITMENT_BYTES + issue::ISSUE_PROOF_BYTES / 2, req.len() - 1]
    {
        let mut tampered = req.clone();
        tampered[pos] ^= 1;
        assert_eq!(
            issue_response(&sk, &tampered, &ctx, initial_credits),
            Err(Error::InvalidRequest),
            "tampered issue byte {pos}"
        );
    }

    // Wrong Moderator key, malformed or tampered response (including the initial credit) during
    // finalize_issue (preserving pending_credential on error).
    let resp = issue_response(&sk, &req, &ctx, initial_credits).unwrap();
    assert_eq!(pending_credential.finalize_issue(other_sk.verify_key(), &resp).unwrap_err(), Error::InvalidResponse);
    assert_eq!(pending_credential.finalize_issue(sk.verify_key(), &[]).unwrap_err(), Error::InvalidResponse);
    let err = pending_credential.finalize_issue(sk.verify_key(), &resp[..ISSUE_RESPONSE_BYTES - 1]).unwrap_err();
    assert_eq!(err, Error::InvalidResponse);
    let mut long_resp = resp.to_vec();
    long_resp.push(0);
    assert_eq!(pending_credential.finalize_issue(sk.verify_key(), &long_resp).unwrap_err(), Error::InvalidResponse);
    for pos in [0, CREDIT_BYTES - 1, CREDIT_BYTES, ISSUE_RESPONSE_BYTES - 1] {
        let mut bad_resp = resp;
        bad_resp[pos] ^= 1;
        assert_eq!(pending_credential.finalize_issue(sk.verify_key(), &bad_resp).unwrap_err(), Error::InvalidResponse);
    }
    assert!(pending_credential.finalize_issue(sk.verify_key(), &resp).is_ok());
}

#[test]
fn spend_negative_cases() {
    let sk = IssueKey::new(&[20u8; ISSUE_KEY_BYTES]);
    let other_sk = IssueKey::new(&[21u8; ISSUE_KEY_BYTES]);
    let vk = sk.verify_key();
    let ctx: Context = *b"act-ctx-spd-0001";
    let wrong_ctx: Context = *b"act-ctx-spd-0002";
    let cd: ChallengeDigest = [0x42; CHALLENGE_DIGEST_BYTES];

    let credential = issue_credential(&sk, 10, &ctx, 22);

    // Wrong Moderator key or credential context.
    let err = credential.spend_request_with_seed(other_sk.verify_key(), 1, &ctx, &cd, &[23u8; SEED_BYTES]).unwrap_err();
    assert_eq!(err, Error::WrongModerator);
    let err = credential.spend_request_with_seed(vk, 1, &wrong_ctx, &cd, &[23u8; SEED_BYTES]).unwrap_err();
    assert_eq!(err, Error::WrongModerator);

    // Insufficient balance (x == 0).
    let err = credential.spend_request_with_seed(vk, 11, &ctx, &cd, &[23u8; SEED_BYTES]).unwrap_err();
    assert_eq!(err, Error::InsufficientBalance);

    // Valid spend producing a credential with refund x = 5 (credit = 6, refund = 5, total = 11).
    let (pending_spend, sreq) = credential.spend_request_with_seed(vk, 4, &ctx, &cd, &[24u8; SEED_BYTES]).unwrap();
    assert_eq!(sreq.len(), SPEND_REQUEST_BYTES);

    // Malformed spend request lengths.
    assert_eq!(verify_spend(vk, &[], &ctx, &cd), Err(Error::InvalidRequest));
    assert_eq!(verify_spend(vk, &sreq[..SPEND_REQUEST_BYTES - 1], &ctx, &cd), Err(Error::InvalidRequest));
    let mut too_long = sreq.clone();
    too_long.push(0);
    assert_eq!(verify_spend(vk, &too_long, &ctx, &cd), Err(Error::InvalidRequest));

    // Wrong credential context, wrong challenge digest (first/last byte bit flip), or wrong verification key.
    assert_eq!(verify_spend(vk, &sreq, &wrong_ctx, &cd), Err(Error::InvalidRequest));
    for pos in [0, CHALLENGE_DIGEST_BYTES - 1] {
        let mut wrong_cd = cd;
        wrong_cd[pos] ^= 1;
        assert_eq!(verify_spend(vk, &sreq, &ctx, &wrong_cd), Err(Error::InvalidRequest));
    }
    assert_eq!(verify_spend(other_sk.verify_key(), &sreq, &ctx, &cd), Err(Error::InvalidRequest));

    // Spend request byte tampering across nf, d, c_next, and proof.
    let proof_off = NF_BYTES + CREDIT_BYTES + COMMITMENT_BYTES;
    for pos in [
        0,
        NF_BYTES,
        NF_BYTES + CREDIT_BYTES,
        proof_off,
        proof_off + spend::SPEND_PROOF_BYTES / 2,
        SPEND_REQUEST_BYTES - 1,
    ] {
        let mut tampered = sreq.clone();
        tampered[pos] ^= 1;
        assert_eq!(verify_spend(vk, &tampered, &ctx, &cd), Err(Error::InvalidRequest), "tampered spend byte {pos}");
    }

    // Issuing a refund with a different key than the one the spend was verified with.
    let pending_refund = verify_spend(vk, &sreq, &ctx, &cd).expect("valid spend");
    assert_eq!(pending_refund.issue_refund(&other_sk, 5), Err(Error::WrongModerator));
    let sr = pending_refund.issue_refund(&sk, 5).unwrap();
    assert_eq!(sr.len(), SPEND_RESPONSE_BYTES);

    // Malformed or tampered spend responses and wrong Moderator vk (preserving pending_spend on
    // error).
    assert_eq!(pending_spend.finalize_spend(other_sk.verify_key(), &sr).unwrap_err(), Error::InvalidResponse);
    assert_eq!(pending_spend.finalize_spend(vk, &[]).unwrap_err(), Error::InvalidResponse);
    assert_eq!(pending_spend.finalize_spend(vk, &sr[..SPEND_RESPONSE_BYTES - 1]).unwrap_err(), Error::InvalidResponse);
    let mut long_resp = sr.to_vec();
    long_resp.push(0);
    assert_eq!(pending_spend.finalize_spend(vk, &long_resp).unwrap_err(), Error::InvalidResponse);
    for pos in [0, CREDIT_BYTES, SPEND_RESPONSE_BYTES - 1] {
        let mut bad_resp = sr;
        bad_resp[pos] ^= 1;
        let err = pending_spend.finalize_spend(vk, &bad_resp).unwrap_err();
        assert_eq!(err, Error::InvalidResponse, "tampered spend response byte {pos}");
    }

    // Insufficient balance with non-zero refund (6 + 5 = 11 < 12).
    let next_credential = pending_spend.finalize_spend(vk, &sr).unwrap();
    assert_eq!((next_credential.t, next_credential.x), (6, 5));
    assert_eq!(next_credential.balance(), Some(11));
    let err = next_credential.spend_request_with_seed(vk, 12, &ctx, &cd, &[25u8; SEED_BYTES]).unwrap_err();
    assert_eq!(err, Error::InsufficientBalance);
}

#[test]
fn spend_u64_max_boundaries() {
    let sk = IssueKey::new(&[30u8; ISSUE_KEY_BYTES]);
    let vk = sk.verify_key();
    let ctx: Context = *b"act-ctx-max-0001";
    let cd: ChallengeDigest = [0x77; CHALLENGE_DIGEST_BYTES];

    // Start with t = 0, x = u64::MAX, and refresh to t = u64::MAX, x = 0.
    let credential = issue_credential(&sk, u64::MAX, &ctx, 31);
    assert_eq!(credential.balance(), Some(u64::MAX));
    let (pending_spend, sreq) = credential.spend_request_with_seed(vk, 0, &ctx, &cd, &[43u8; SEED_BYTES]).unwrap();
    let pending_refund = verify_spend(vk, &sreq, &ctx, &cd).expect("valid 0-spend");
    let sr = pending_refund.issue_refund(&sk, 0).unwrap();
    let credential = pending_spend.finalize_spend(vk, &sr).unwrap();
    assert_eq!((credential.t, credential.x), (u64::MAX, 0));

    // Obtain a credential with t = u64::MAX, x = u64::MAX via a 0-credit spend with refund =
    // u64::MAX.
    let (pending_spend, sreq) = credential.spend_request_with_seed(vk, 0, &ctx, &cd, &[32u8; SEED_BYTES]).unwrap();
    let pending_refund = verify_spend(vk, &sreq, &ctx, &cd).expect("valid 0-spend");
    let sr = pending_refund.issue_refund(&sk, u64::MAX).unwrap();
    let credential = pending_spend.finalize_spend(vk, &sr).unwrap();
    assert_eq!((credential.t, credential.x), (u64::MAX, u64::MAX));
    assert_eq!(credential.balance(), None);

    // t = u64::MAX, x = u64::MAX: d < u64::MAX overflows change, preserving credential.
    let err = credential.spend_request_with_seed(vk, 0, &ctx, &cd, &[33u8; SEED_BYTES]).unwrap_err();
    assert_eq!(err, Error::ChangeOverflow);
    let err = credential.spend_request_with_seed(vk, u64::MAX - 1, &ctx, &cd, &[33u8; SEED_BYTES]).unwrap_err();
    assert_eq!(err, Error::ChangeOverflow);
    // t = u64::MAX, x = u64::MAX, d = u64::MAX -> t_next = u64::MAX (carry = 1, borrow = 1).
    let (pending_spend, sreq) =
        credential.spend_request_with_seed(vk, u64::MAX, &ctx, &cd, &[34u8; SEED_BYTES]).unwrap();
    let pending_refund = verify_spend(vk, &sreq, &ctx, &cd).expect("max+max-max verifies");
    assert_eq!(pending_refund.spend_amount(), u64::MAX);
    let sr = pending_refund.issue_refund(&sk, 0).unwrap();
    let credential = pending_spend.finalize_spend(vk, &sr).unwrap();
    assert_eq!((credential.t, credential.x), (u64::MAX, 0));
    assert_eq!(credential.balance(), Some(u64::MAX));

    // Obtain a credential with t = u64::MAX, x = 1.
    let (pending_spend, sreq) = credential.spend_request_with_seed(vk, 0, &ctx, &cd, &[36u8; SEED_BYTES]).unwrap();
    let pending_refund = verify_spend(vk, &sreq, &ctx, &cd).expect("valid 0-spend with refund 1");
    let sr = pending_refund.issue_refund(&sk, 1).unwrap();
    let credential = pending_spend.finalize_spend(vk, &sr).unwrap();
    assert_eq!((credential.t, credential.x), (u64::MAX, 1));
    assert_eq!(credential.balance(), None);

    // t = u64::MAX, x = 1, d = 0 -> ChangeOverflow (carry = 1, borrow = 0).
    let err = credential.spend_request_with_seed(vk, 0, &ctx, &cd, &[37u8; SEED_BYTES]).unwrap_err();
    assert_eq!(err, Error::ChangeOverflow);
    // t = u64::MAX, x = 1, d = 1 -> t_next = u64::MAX (carry = 1, borrow = 1).
    let (pending_spend, sreq) = credential.spend_request_with_seed(vk, 1, &ctx, &cd, &[38u8; SEED_BYTES]).unwrap();
    let pending_refund = verify_spend(vk, &sreq, &ctx, &cd).expect("max+1-1 verifies");
    assert_eq!(pending_refund.spend_amount(), 1);
    let sr = pending_refund.issue_refund(&sk, 1).unwrap();
    let credential = pending_spend.finalize_spend(vk, &sr).unwrap();
    assert_eq!((credential.t, credential.x), (u64::MAX, 1));

    // t = u64::MAX, x = 1, d = 2 -> t_next = u64::MAX - 1 (carry = 1, borrow = 1).
    let (pending_spend, sreq) = credential.spend_request_with_seed(vk, 2, &ctx, &cd, &[39u8; SEED_BYTES]).unwrap();
    let pending_refund = verify_spend(vk, &sreq, &ctx, &cd).expect("max+1-2 verifies");
    assert_eq!(pending_refund.spend_amount(), 2);
    let sr = pending_refund.issue_refund(&sk, 0).unwrap();
    let credential = pending_spend.finalize_spend(vk, &sr).unwrap();
    assert_eq!((credential.t, credential.x), (u64::MAX - 1, 0));

    // Spend entire balance down to 0, then verify 0-balance credential rejects d = 1 and accepts d
    // = 0.
    let (pending_spend, sreq) =
        credential.spend_request_with_seed(vk, u64::MAX - 1, &ctx, &cd, &[40u8; SEED_BYTES]).unwrap();
    let pending_refund = verify_spend(vk, &sreq, &ctx, &cd).expect("max-1 - max-1 verifies");
    let sr = pending_refund.issue_refund(&sk, 0).unwrap();
    let credential = pending_spend.finalize_spend(vk, &sr).unwrap();
    assert_eq!((credential.t, credential.x), (0, 0));
    assert_eq!(credential.balance(), Some(0));
    let err = credential.spend_request_with_seed(vk, 1, &ctx, &cd, &[41u8; SEED_BYTES]).unwrap_err();
    assert_eq!(err, Error::InsufficientBalance);
    let (pending_spend, sreq) = credential.spend_request_with_seed(vk, 0, &ctx, &cd, &[42u8; SEED_BYTES]).unwrap();
    let pending_refund = verify_spend(vk, &sreq, &ctx, &cd).expect("0-0 verifies");
    let sr = pending_refund.issue_refund(&sk, 0).unwrap();
    let credential = pending_spend.finalize_spend(vk, &sr).unwrap();
    assert_eq!((credential.t, credential.x), (0, 0));
}

#[test]
fn serialization_roundtrip_and_validation() {
    let ctx_cred: Context = [0x11; CTX_BYTES];
    let wrong_ctx: Context = [0x99; CTX_BYTES];
    let cd: ChallengeDigest = [0x55; CHALLENGE_DIGEST_BYTES];
    let sk = IssueKey::new(&[0x22; ISSUE_KEY_BYTES]);
    let vk = sk.verify_key();

    // PendingCredential roundtrip, redacted Debug, validation, and tamper detection.
    assert_eq!(PENDING_CREDENTIAL_BYTES, 40);
    assert_eq!(PENDING_SPEND_BYTES, 48);
    let (pending_credential, req) = issue::issue_request_with_seed(&ctx_cred, &[0x33; SEED_BYTES]);
    assert_eq!(format!("{pending_credential:?}"), "PendingCredential { .. }");
    let pending_credential_bytes = pending_credential.to_bytes();
    assert_eq!(
        PendingCredential::from_bytes(&pending_credential_bytes[..PENDING_CREDENTIAL_BYTES - 1], &ctx_cred)
            .unwrap_err(),
        Error::InvalidEncoding
    );
    assert_eq!(
        PendingCredential::from_bytes(&[0u8; PENDING_CREDENTIAL_BYTES + 1], &ctx_cred).unwrap_err(),
        Error::InvalidEncoding
    );

    let pending_credential2 = PendingCredential::from_bytes(&pending_credential_bytes, &ctx_cred).unwrap();
    assert_eq!(pending_credential2.to_bytes(), pending_credential_bytes);
    let resp = issue_response(&sk, &req, &ctx_cred, 100).unwrap();
    // Deserializing with the wrong ctx_cred or flipping any field recomputes a different commitment.
    let bad_ctx_pending_credential = PendingCredential::from_bytes(&pending_credential_bytes, &wrong_ctx).unwrap();
    assert_eq!(bad_ctx_pending_credential.finalize_issue(vk, &resp).unwrap_err(), Error::InvalidResponse);
    for off in [0, NF_BYTES, PENDING_CREDENTIAL_BYTES - 1] {
        let mut tampered = pending_credential_bytes;
        tampered[off] ^= 1;
        let bad_pending_credential = PendingCredential::from_bytes(&tampered, &ctx_cred).unwrap();
        assert_eq!(bad_pending_credential.finalize_issue(vk, &resp).unwrap_err(), Error::InvalidResponse);
    }
    let credential = pending_credential2.finalize_issue(vk, &resp).unwrap();
    assert_eq!(format!("{credential:?}"), "Credential { .. }");

    // Credential roundtrip and validation.
    let credential_bytes = credential.to_bytes();
    assert_eq!(Credential::from_bytes(&credential_bytes[..CREDENTIAL_BYTES - 1]).unwrap_err(), Error::InvalidEncoding);
    assert_eq!(Credential::from_bytes(&[0u8; CREDENTIAL_BYTES + 1]).unwrap_err(), Error::InvalidEncoding);
    let credential2 = Credential::from_bytes(&credential_bytes).unwrap();
    assert_eq!(credential2.to_bytes(), credential_bytes);
    assert_eq!((credential2.t, credential2.x), (0, 100));
    assert_eq!(credential2.balance(), Some(100));

    // PendingSpend roundtrip, redacted Debug, validation (including t == 0 change), and tamper detection.
    let (pending_spend, sreq) =
        credential2.spend_request_with_seed(vk, 100, &ctx_cred, &cd, &[0x44; SEED_BYTES]).unwrap();
    assert_eq!(format!("{pending_spend:?}"), "PendingSpend { .. }");
    let pending_spend_bytes = pending_spend.to_bytes();
    assert_eq!(
        PendingSpend::from_bytes(&pending_spend_bytes[..PENDING_SPEND_BYTES - 1], &ctx_cred).unwrap_err(),
        Error::InvalidEncoding
    );
    assert_eq!(
        PendingSpend::from_bytes(&[0u8; PENDING_SPEND_BYTES + 1], &ctx_cred).unwrap_err(),
        Error::InvalidEncoding
    );
    let pending_spend2 = PendingSpend::from_bytes(&pending_spend_bytes, &ctx_cred).unwrap();
    assert_eq!(pending_spend2.to_bytes(), pending_spend_bytes);
    let pending_refund = verify_spend(vk, &sreq, &ctx_cred, &cd).unwrap();
    let sr = pending_refund.issue_refund(&sk, 25).unwrap();
    // Deserializing with the wrong ctx_cred or flipping any field recomputes a different commitment.
    let bad_ctx_pending_spend = PendingSpend::from_bytes(&pending_spend_bytes, &wrong_ctx).unwrap();
    assert_eq!(bad_ctx_pending_spend.finalize_spend(vk, &sr).unwrap_err(), Error::InvalidResponse);
    for off in [0, NF_BYTES, NF_BYTES + CREDIT_BYTES] {
        let mut tampered = pending_spend_bytes;
        tampered[off] ^= 1;
        let bad_pending_spend = PendingSpend::from_bytes(&tampered, &ctx_cred).unwrap();
        assert_eq!(bad_pending_spend.finalize_spend(vk, &sr).unwrap_err(), Error::InvalidResponse);
    }
    let updated_credential = pending_spend2.finalize_spend(vk, &sr).unwrap();
    assert_eq!(updated_credential.t, 0);
    assert_eq!(updated_credential.x, 25);
    assert_eq!(updated_credential.balance(), Some(25));
}

#[test]
fn zero_spend_and_error_variants() {
    let ctx_cred: Context = [0x61; CTX_BYTES];
    let cd: ChallengeDigest = [0x65; CHALLENGE_DIGEST_BYTES];
    let sk = IssueKey::new(&[0x62; ISSUE_KEY_BYTES]);
    let vk = sk.verify_key();

    // Spend with d == 0 satisfies the circuit; callers must check `spend_amount()` themselves.
    let credential = issue_credential(&sk, 40, &ctx_cred, 0x63);
    let expected_nf = credential.nf;
    let (pending_spend, mut sreq) =
        credential.spend_request_with_seed(vk, 0, &ctx_cred, &cd, &[0x64; SEED_BYTES]).unwrap();

    let pending_refund = verify_spend(vk, &sreq, &ctx_cred, &cd).unwrap();
    assert_eq!(pending_refund.nullifier(), &expected_nf);
    assert_eq!(pending_refund.spend_amount(), 0);
    let sr = pending_refund.issue_refund(&sk, 15).unwrap();
    let refreshed = pending_spend.finalize_spend(vk, &sr).unwrap();
    assert_eq!(refreshed.t, 40);
    assert_eq!(refreshed.x, 15);
    assert_eq!(refreshed.balance(), Some(55));

    // Corrupted proof fails verify_spend.
    sreq[NF_BYTES + CREDIT_BYTES + COMMITMENT_BYTES] ^= 1;
    assert_eq!(verify_spend(vk, &sreq, &ctx_cred, &cd).unwrap_err(), Error::InvalidRequest);
    assert_eq!(verify_spend(vk, &sreq[..10], &ctx_cred, &cd).unwrap_err(), Error::InvalidRequest);
}

#[test]
fn keypair_generate_debug_eq_and_hash() {
    use std::collections::HashSet;

    struct FixedRng(u8);
    impl rand_core::TryRng for FixedRng {
        type Error = core::convert::Infallible;
        fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
            let mut b = [0u8; 4];
            self.try_fill_bytes(&mut b)?;
            Ok(u32::from_le_bytes(b))
        }
        fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
            let mut b = [0u8; 8];
            self.try_fill_bytes(&mut b)?;
            Ok(u64::from_le_bytes(b))
        }
        fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Self::Error> {
            for byte in dst {
                *byte = self.0;
                self.0 = self.0.wrapping_add(1);
            }
            Ok(())
        }
    }
    impl rand_core::TryCryptoRng for FixedRng {}

    let mut rng = FixedRng(0x10);
    let sk = IssueKey::generate(&mut rng);
    let expected = IssueKey::new(&filled(0x10));
    let other = IssueKey::generate(&mut rng);

    assert_eq!(format!("{sk:?}"), "IssueKey { .. }");
    assert_eq!(format!("{:?}", sk.verify_key()), "VerifyKey { .. }");

    let vk = sk.verify_key();
    let vk_reexpanded = VerifyKey::new(vk.as_bytes());
    assert_eq!(vk, vk);
    assert_eq!(vk, expected.verify_key());
    assert_eq!(vk, &vk_reexpanded);
    assert_ne!(vk, other.verify_key());

    let mut bad_bytes = *vk.as_bytes();
    bad_bytes[VERIFY_KEY_BYTES - 1] ^= 1;
    let bad_vk = VerifyKey::new(&bad_bytes);
    assert_ne!(vk, &bad_vk);

    let mut set = HashSet::new();
    assert!(set.insert(vk));
    assert!(!set.insert(&vk_reexpanded));
    assert!(set.insert(&bad_vk));
}
