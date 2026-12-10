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
use crate::voleith::params::QS_DEGREE;

fn spend_witness(tok: &Token, p: &PendingSpend, d: Credits, ctx_iss: &Context) -> Vec<u8> {
    let st = spend::SpendState {
        nf: tok.nf,
        t: tok.t,
        r: tok.r,
        x: tok.x,
        s: tok.s,
        nf_next: p.nf,
        t_next: p.t,
        r_next: p.r,
    };
    spend::encode_spend_witness(&st, d, ctx_iss)
}

struct KatSpend {
    seed: Seed,
    d: Credits,
    refund: Credits,
}

struct KatCase {
    issue_seed: Seed,
    ctx_iss: Context,
    t_init: Credits,
    issuer_sk: [u8; SECRET_KEY_BYTES],
    spends: Vec<KatSpend>,
}

fn kat_cases() -> Vec<KatCase> {
    let spend = |seed, d, refund| KatSpend { seed, d, refund };
    vec![
        // Spend nothing, then spend the only credit.
        KatCase {
            issue_seed: [0; SEED_BYTES],
            ctx_iss: [0; CTX_BYTES],
            t_init: 1,
            issuer_sk: filled(0x60),
            spends: vec![spend([0; SEED_BYTES], 0, 0), spend([0x01; SEED_BYTES], 1, 0)],
        },
        // Spend with a refund, then spend the whole balance, including the refund.
        KatCase {
            issue_seed: filled(0x50),
            ctx_iss: filled(0x10),
            t_init: 100,
            issuer_sk: filled(0x61),
            spends: vec![spend(filled(0x90), 30, 3), spend(filled(0xa0), 73, 5)],
        },
        // Maximum credit values: t + x overflows 64 bits in the second spend.
        KatCase {
            issue_seed: [0xff; SEED_BYTES],
            ctx_iss: [0xff; CTX_BYTES],
            t_init: Credits::MAX,
            issuer_sk: filled(0x62),
            spends: vec![
                spend([0xff; SEED_BYTES], 1, Credits::MAX),
                spend([0xfe; SEED_BYTES], Credits::MAX, Credits::MAX),
            ],
        },
    ]
}

fn generate_kat() -> Value {
    let mut cases = vec![];
    for (i, kat) in kat_cases().iter().enumerate() {
        let sk = SecretKey::new(&kat.issuer_sk);
        let pk = sk.public_key();
        let (pending, request) = issue::issue_request_with_seed(kat.t_init, &kat.ctx_iss, &kat.issue_seed).unwrap();
        let response = issue_response(&sk, &request, kat.t_init, &kat.ctx_iss)
            .unwrap_or_else(|e| panic!("issuance proof of case {i} verifies: {e}"));
        let (nf, r) = (pending.nf, pending.r);
        let mut token = pending.finalize_issue(pk, &response).expect("issuance finalizes");

        // Each spend must use a distinct seed, so that no nullifier repeats.
        let mut nullifiers = std::collections::HashSet::from([nf]);
        let mut spends = vec![];
        for s in &kat.spends {
            let prev = Token::from_bytes(&token.to_bytes()).unwrap();
            let (pend, request) = token.spend_request_with_seed(pk, s.d, &kat.ctx_iss, &s.seed).unwrap();
            assert!(nullifiers.insert(pend.nf), "repeated nullifier in case {i}");
            let witness = spend_witness(&prev, &pend, s.d, &kat.ctx_iss);
            assert_eq!(parse_unverified_spend_request(&request).unwrap(), (prev.nf, s.d));
            let pending_refund = verify_spend(&sk, &request, &kat.ctx_iss)
                .unwrap_or_else(|e| panic!("spend proof of case {i} verifies: {e}"));
            assert!(pending_refund.nf() == &prev.nf && pending_refund.spent() == s.d);
            let resp = pending_refund.issue_refund(&sk, s.refund).expect("refund issues");
            let (nf_next, t_next, r_next) = (pend.nf, pend.t, pend.r);
            token = pend.finalize_spend(pk, &resp).expect("spend finalizes");
            assert!(token.credit() == t_next && token.refund() == s.refund);
            assert_eq!(token.balance(), t_next.checked_add(s.refund));
            spends.push(json!({
                "spend_seed": hex(&s.seed),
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
            "ctx_iss": hex(&kat.ctx_iss),
            "t_init": kat.t_init,
            "issuer_sk": hex(&kat.issuer_sk),
            "nf": hex(&nf),
            "r": hex(&r),
            "commitment": hex(&commit(&nf, &kat.ctx_iss, kat.t_init, &r)),
            "issue_witness": hex(&issue::encode_issue_witness(&nf, &kat.ctx_iss, kat.t_init, &r)),
            "issue_request": hex(&request),
            "issue_response": hex(&response),
            "spends": spends,
        }));
    }

    json!({
        "description": "VOLE-ACT issuance and spend known-answer tests, generated by src/act/tests.rs. Byte \
            strings are hex encoded, and credit amounts (t_init, d, refund, t_next) are numbers. issuer_sk is \
            the Issuer's compact secret key. The token is spent once for each entry of spends, and each spend \
            after the first spends the change token of the previous one.",
        "version": VERSION,
        "voleith_params": params_name::<VoleithParams>(),
        "qs_degree": QS_DEGREE,
        "committed_states": &SEGMENT_START[1..=NUM_COMMITTED_STATES],
        "issue_witness_bytes": issue::ISSUE_WITNESS_BYTES,
        "issue_proof_bytes": ISSUE_PROOF_BYTES,
        "spend_witness_bytes": spend::SPEND_WITNESS_BYTES,
        "spend_proof_bytes": SPEND_PROOF_BYTES,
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

fn issue_token(sk: &SecretKey, t_init: Credits, ctx_iss: &Context, seed_byte: u8) -> Token {
    let (pending, req) = issue::issue_request_with_seed(t_init, ctx_iss, &[seed_byte; SEED_BYTES]).unwrap();
    let resp = issue_response(sk, &req, t_init, ctx_iss).expect("valid issue request");
    pending.finalize_issue(sk.public_key(), &resp).expect("valid issue response")
}

#[test]
fn zero_initial_credit() {
    let sk = SecretKey::new(&[1u8; SECRET_KEY_BYTES]);
    let ctx: Context = *b"act-ctx-zero-000";
    assert_eq!(issue::issue_request_with_seed(0, &ctx, &[2u8; SEED_BYTES]).err(), Some(Error::ZeroInitialCredit));
    let (_, valid_req) = issue::issue_request_with_seed(10, &ctx, &[2u8; SEED_BYTES]).unwrap();
    assert_eq!(issue_response(&sk, &valid_req, 0, &ctx), Err(Error::ZeroInitialCredit));
    assert_eq!(issue_response(&sk, &[], 0, &ctx), Err(Error::ZeroInitialCredit));
}

#[test]
fn issue_negative_cases() {
    let sk = SecretKey::new(&[10u8; SECRET_KEY_BYTES]);
    let other_sk = SecretKey::new(&[11u8; SECRET_KEY_BYTES]);
    let ctx: Context = *b"act-ctx-iss-0001";
    let wrong_ctx: Context = *b"act-ctx-iss-0002";
    let t_init = 100;

    let (pending, req) = issue::issue_request_with_seed(t_init, &ctx, &[12u8; SEED_BYTES]).unwrap();
    assert_eq!(req.len(), ISSUE_REQUEST_BYTES);

    // Malformed request lengths.
    assert_eq!(issue_response(&sk, &[], t_init, &ctx), Err(Error::InvalidRequest));
    assert_eq!(issue_response(&sk, &req[..ISSUE_REQUEST_BYTES - 1], t_init, &ctx), Err(Error::InvalidRequest));
    let mut too_long = req.clone();
    too_long.push(0);
    assert_eq!(issue_response(&sk, &too_long, t_init, &ctx), Err(Error::InvalidRequest));

    // Wrong issuance context or initial credit.
    assert_eq!(issue_response(&sk, &req, t_init, &wrong_ctx), Err(Error::InvalidRequest));
    assert_eq!(issue_response(&sk, &req, t_init + 1, &ctx), Err(Error::InvalidRequest));
    assert_eq!(issue_response(&sk, &req, t_init - 1, &ctx), Err(Error::InvalidRequest));

    // Commitment and proof byte tampering.
    for pos in [0, COMMITMENT_BYTES - 1, COMMITMENT_BYTES, COMMITMENT_BYTES + ISSUE_PROOF_BYTES / 2, req.len() - 1] {
        let mut tampered = req.clone();
        tampered[pos] ^= 1;
        assert_eq!(
            issue_response(&sk, &tampered, t_init, &ctx),
            Err(Error::InvalidRequest),
            "tampered issue byte {pos}"
        );
    }

    // Wrong issuer key or tampered response during finalize_issue (preserving pending on error).
    let resp = issue_response(&sk, &req, t_init, &ctx).unwrap();
    let (mut pending, err) = pending.finalize_issue(other_sk.public_key(), &resp).unwrap_err();
    assert_eq!(err, Error::InvalidResponse);
    for pos in [0, ISSUE_RESPONSE_BYTES - 1] {
        let mut bad_resp = resp;
        bad_resp[pos] ^= 1;
        let (p, err) = pending.finalize_issue(sk.public_key(), &bad_resp).unwrap_err();
        assert_eq!(err, Error::InvalidResponse);
        pending = p;
    }
    assert!(pending.finalize_issue(sk.public_key(), &resp).is_ok());
}

#[test]
fn spend_negative_cases() {
    let sk = SecretKey::new(&[20u8; SECRET_KEY_BYTES]);
    let other_sk = SecretKey::new(&[21u8; SECRET_KEY_BYTES]);
    let pk = sk.public_key();
    let ctx: Context = *b"act-ctx-spd-0001";
    let wrong_ctx: Context = *b"act-ctx-spd-0002";

    let token = issue_token(&sk, 10, &ctx, 22);

    // Wrong issuer key or issuance context.
    let (token, err) = token.spend_request_with_seed(other_sk.public_key(), 1, &ctx, &[23u8; SEED_BYTES]).unwrap_err();
    assert_eq!(err, Error::WrongIssuer);
    let (token, err) = token.spend_request_with_seed(pk, 1, &wrong_ctx, &[23u8; SEED_BYTES]).unwrap_err();
    assert_eq!(err, Error::WrongIssuer);

    // Insufficient balance (x == 0).
    let (token, err) = token.spend_request_with_seed(pk, 11, &ctx, &[23u8; SEED_BYTES]).unwrap_err();
    assert_eq!(err, Error::InsufficientBalance);

    // Valid spend producing a token with refund x = 5 (credit = 6, refund = 5, total = 11).
    let (pend, sreq) = token.spend_request_with_seed(pk, 4, &ctx, &[24u8; SEED_BYTES]).unwrap();
    assert_eq!(sreq.len(), SPEND_REQUEST_BYTES);

    // Malformed spend request lengths.
    assert_eq!(verify_spend(&sk, &[], &ctx), Err(Error::InvalidRequest));
    assert_eq!(verify_spend(&sk, &sreq[..SPEND_REQUEST_BYTES - 1], &ctx), Err(Error::InvalidRequest));
    let mut too_long = sreq.clone();
    too_long.push(0);
    assert_eq!(verify_spend(&sk, &too_long, &ctx), Err(Error::InvalidRequest));

    // Wrong issuance context or wrong issuer secret key.
    assert_eq!(verify_spend(&sk, &sreq, &wrong_ctx), Err(Error::InvalidRequest));
    assert_eq!(verify_spend(&other_sk, &sreq, &ctx), Err(Error::InvalidRequest));

    // Spend request byte tampering across nf, d, c_next, and proof.
    let proof_off = NF_BYTES + CREDIT_BYTES + COMMITMENT_BYTES;
    for pos in
        [0, NF_BYTES, NF_BYTES + CREDIT_BYTES, proof_off, proof_off + SPEND_PROOF_BYTES / 2, SPEND_REQUEST_BYTES - 1]
    {
        let mut tampered = sreq.clone();
        tampered[pos] ^= 1;
        assert_eq!(verify_spend(&sk, &tampered, &ctx), Err(Error::InvalidRequest), "tampered spend byte {pos}");
    }

    let pending_refund = verify_spend(&sk, &sreq, &ctx).expect("valid spend");
    let sr = pending_refund.issue_refund(&sk, 5).unwrap();
    assert_eq!(sr.len(), SPEND_RESPONSE_BYTES);

    // Malformed or tampered spend responses and wrong issuer pk (preserving pend on error).
    let (pend, err) = pend.finalize_spend(other_sk.public_key(), &sr).unwrap_err();
    assert_eq!(err, Error::InvalidResponse);
    let (pend, err) = pend.finalize_spend(pk, &[]).unwrap_err();
    assert_eq!(err, Error::InvalidResponse);
    let (pend, err) = pend.finalize_spend(pk, &sr[..SPEND_RESPONSE_BYTES - 1]).unwrap_err();
    assert_eq!(err, Error::InvalidResponse);
    let mut long_resp = sr.to_vec();
    long_resp.push(0);
    let (mut pend, err) = pend.finalize_spend(pk, &long_resp).unwrap_err();
    assert_eq!(err, Error::InvalidResponse);
    for pos in [0, CREDIT_BYTES, SPEND_RESPONSE_BYTES - 1] {
        let mut bad_resp = sr;
        bad_resp[pos] ^= 1;
        let (p, err) = pend.finalize_spend(pk, &bad_resp).unwrap_err();
        assert_eq!(err, Error::InvalidResponse, "tampered spend response byte {pos}");
        pend = p;
    }

    // Insufficient balance with non-zero refund (6 + 5 = 11 < 12).
    let next_token = pend.finalize_spend(pk, &sr).unwrap();
    assert_eq!((next_token.credit(), next_token.refund()), (6, 5));
    assert_eq!(next_token.balance(), Some(11));
    let (_, err) = next_token.spend_request_with_seed(pk, 12, &ctx, &[25u8; SEED_BYTES]).unwrap_err();
    assert_eq!(err, Error::InsufficientBalance);
}

#[test]
fn spend_u64_max_boundaries() {
    let sk = SecretKey::new(&[30u8; SECRET_KEY_BYTES]);
    let pk = sk.public_key();
    let ctx: Context = *b"act-ctx-max-0001";

    // Start with t = u64::MAX, x = 0.
    let tok_max = issue_token(&sk, u64::MAX, &ctx, 31);
    assert_eq!(tok_max.balance(), Some(u64::MAX));

    // Obtain a token with t = u64::MAX, x = u64::MAX via a 0-credit spend with refund = u64::MAX.
    let (pend, sreq) = tok_max.spend_request_with_seed(pk, 0, &ctx, &[32u8; SEED_BYTES]).unwrap();
    let pending_refund = verify_spend(&sk, &sreq, &ctx).expect("valid 0-spend");
    let sr = pending_refund.issue_refund(&sk, u64::MAX).unwrap();
    let tok_max_max = pend.finalize_spend(pk, &sr).unwrap();
    assert_eq!((tok_max_max.credit(), tok_max_max.refund()), (u64::MAX, u64::MAX));
    assert_eq!(tok_max_max.balance(), None);

    // t = u64::MAX, x = u64::MAX: d < u64::MAX overflows change, preserving token.
    let (tok_max_max, err) = tok_max_max.spend_request_with_seed(pk, 0, &ctx, &[33u8; SEED_BYTES]).unwrap_err();
    assert_eq!(err, Error::ChangeOverflow);
    let (tok_max_max, err) =
        tok_max_max.spend_request_with_seed(pk, u64::MAX - 1, &ctx, &[33u8; SEED_BYTES]).unwrap_err();
    assert_eq!(err, Error::ChangeOverflow);
    // t = u64::MAX, x = u64::MAX, d = u64::MAX -> t_next = u64::MAX (carry = 1, borrow = 1).
    let (pend, sreq) = tok_max_max.spend_request_with_seed(pk, u64::MAX, &ctx, &[34u8; SEED_BYTES]).unwrap();
    let pending_refund = verify_spend(&sk, &sreq, &ctx).expect("max+max-max verifies");
    assert_eq!(pending_refund.spent(), u64::MAX);
    let sr = pending_refund.issue_refund(&sk, 0).unwrap();
    let after = pend.finalize_spend(pk, &sr).unwrap();
    assert_eq!((after.credit(), after.refund()), (u64::MAX, 0));
    assert_eq!(after.balance(), Some(u64::MAX));

    // Obtain a token with t = u64::MAX, x = 1.
    let tok_max2 = issue_token(&sk, u64::MAX, &ctx, 35);
    let (pend, sreq) = tok_max2.spend_request_with_seed(pk, 0, &ctx, &[36u8; SEED_BYTES]).unwrap();
    let pending_refund = verify_spend(&sk, &sreq, &ctx).expect("valid 0-spend with refund 1");
    let sr = pending_refund.issue_refund(&sk, 1).unwrap();
    let tok_max_1 = pend.finalize_spend(pk, &sr).unwrap();
    assert_eq!((tok_max_1.credit(), tok_max_1.refund()), (u64::MAX, 1));
    assert_eq!(tok_max_1.balance(), None);

    // t = u64::MAX, x = 1, d = 0 -> ChangeOverflow (carry = 1, borrow = 0).
    let (tok_max_1, err) = tok_max_1.spend_request_with_seed(pk, 0, &ctx, &[37u8; SEED_BYTES]).unwrap_err();
    assert_eq!(err, Error::ChangeOverflow);
    // t = u64::MAX, x = 1, d = 1 -> t_next = u64::MAX (carry = 1, borrow = 1).
    let (pend, sreq) = tok_max_1.spend_request_with_seed(pk, 1, &ctx, &[38u8; SEED_BYTES]).unwrap();
    let pending_refund = verify_spend(&sk, &sreq, &ctx).expect("max+1-1 verifies");
    assert_eq!(pending_refund.spent(), 1);
    let sr = pending_refund.issue_refund(&sk, 1).unwrap();
    let tok_max_1 = pend.finalize_spend(pk, &sr).unwrap();
    assert_eq!((tok_max_1.credit(), tok_max_1.refund()), (u64::MAX, 1));

    // t = u64::MAX, x = 1, d = 2 -> t_next = u64::MAX - 1 (carry = 1, borrow = 1).
    let (pend, sreq) = tok_max_1.spend_request_with_seed(pk, 2, &ctx, &[39u8; SEED_BYTES]).unwrap();
    let pending_refund = verify_spend(&sk, &sreq, &ctx).expect("max+1-2 verifies");
    assert_eq!(pending_refund.spent(), 2);
    let sr = pending_refund.issue_refund(&sk, 0).unwrap();
    let after = pend.finalize_spend(pk, &sr).unwrap();
    assert_eq!((after.credit(), after.refund()), (u64::MAX - 1, 0));

    // Spend entire balance down to 0, then verify 0-balance token rejects d = 1 and accepts d = 0.
    let (pend, sreq) = after.spend_request_with_seed(pk, u64::MAX - 1, &ctx, &[40u8; SEED_BYTES]).unwrap();
    let pending_refund = verify_spend(&sk, &sreq, &ctx).expect("max-1 - max-1 verifies");
    let sr = pending_refund.issue_refund(&sk, 0).unwrap();
    let tok_zero = pend.finalize_spend(pk, &sr).unwrap();
    assert_eq!((tok_zero.credit(), tok_zero.refund()), (0, 0));
    assert_eq!(tok_zero.balance(), Some(0));
    let (tok_zero, err) = tok_zero.spend_request_with_seed(pk, 1, &ctx, &[41u8; SEED_BYTES]).unwrap_err();
    assert_eq!(err, Error::InsufficientBalance);
    let (pend, sreq) = tok_zero.spend_request_with_seed(pk, 0, &ctx, &[42u8; SEED_BYTES]).unwrap();
    let pending_refund = verify_spend(&sk, &sreq, &ctx).expect("0-0 verifies");
    let sr = pending_refund.issue_refund(&sk, 0).unwrap();
    let tok_zero_next = pend.finalize_spend(pk, &sr).unwrap();
    assert_eq!((tok_zero_next.credit(), tok_zero_next.refund()), (0, 0));
}

#[test]
fn serialization_roundtrip_and_validation() {
    let ctx_iss: Context = [0x11; CTX_BYTES];
    let wrong_ctx: Context = [0x99; CTX_BYTES];
    let sk = SecretKey::new(&[0x22; SECRET_KEY_BYTES]);
    let pk = sk.public_key();

    // PendingToken roundtrip, redacted Debug, validation, and tamper detection.
    assert_eq!(PENDING_TOKEN_BYTES, 48);
    assert_eq!(PENDING_SPEND_BYTES, 48);
    let (pending, req) = issue::issue_request_with_seed(100, &ctx_iss, &[0x33; SEED_BYTES]).unwrap();
    assert_eq!(format!("{pending:?}"), "PendingToken { .. }");
    let pending_bytes = pending.to_bytes();
    assert_eq!(
        PendingToken::from_bytes(&pending_bytes[..PENDING_TOKEN_BYTES - 1], &ctx_iss).unwrap_err(),
        Error::InvalidEncoding
    );
    assert_eq!(
        PendingToken::from_bytes(&[0u8; PENDING_TOKEN_BYTES + 1], &ctx_iss).unwrap_err(),
        Error::InvalidEncoding
    );
    assert_eq!(PendingToken::from_bytes(&[0u8; PENDING_TOKEN_BYTES], &ctx_iss).unwrap_err(), Error::ZeroInitialCredit);
    let mut zero_t_init = pending_bytes;
    zero_t_init[NF_BYTES + R_BYTES..NF_BYTES + R_BYTES + CREDIT_BYTES].fill(0);
    assert_eq!(PendingToken::from_bytes(&zero_t_init, &ctx_iss).unwrap_err(), Error::ZeroInitialCredit);

    let pending2 = PendingToken::from_bytes(&pending_bytes, &ctx_iss).unwrap();
    assert_eq!(pending2.to_bytes(), pending_bytes);
    let resp = issue_response(&sk, &req, 100, &ctx_iss).unwrap();
    // Deserializing with the wrong ctx_iss or flipping any field recomputes a different commitment.
    let bad_ctx_pending = PendingToken::from_bytes(&pending_bytes, &wrong_ctx).unwrap();
    assert_eq!(bad_ctx_pending.finalize_issue(pk, &resp).unwrap_err().1, Error::InvalidResponse);
    for off in [0, NF_BYTES, NF_BYTES + R_BYTES] {
        let mut tampered = pending_bytes;
        tampered[off] ^= 1;
        let bad_pending = PendingToken::from_bytes(&tampered, &ctx_iss).unwrap();
        let (_, err) = bad_pending.finalize_issue(pk, &resp).unwrap_err();
        assert_eq!(err, Error::InvalidResponse);
    }
    let token = pending2.finalize_issue(pk, &resp).unwrap();
    assert_eq!(format!("{token:?}"), "Token { .. }");

    // Token roundtrip and validation.
    let token_bytes = token.to_bytes();
    assert_eq!(Token::from_bytes(&token_bytes[..TOKEN_BYTES - 1]).unwrap_err(), Error::InvalidEncoding);
    assert_eq!(Token::from_bytes(&[0u8; TOKEN_BYTES + 1]).unwrap_err(), Error::InvalidEncoding);
    let token2 = Token::from_bytes(&token_bytes).unwrap();
    assert_eq!(token2.to_bytes(), token_bytes);
    assert_eq!(token2.credit(), 100);
    assert_eq!(token2.refund(), 0);
    assert_eq!(token2.balance(), Some(100));

    // PendingSpend roundtrip, redacted Debug, validation (including t == 0 change), and tamper detection.
    let (pend_spend, sreq) = token2.spend_request_with_seed(pk, 100, &ctx_iss, &[0x44; SEED_BYTES]).unwrap();
    assert_eq!(format!("{pend_spend:?}"), "PendingSpend { .. }");
    let pend_bytes = pend_spend.to_bytes();
    assert_eq!(
        PendingSpend::from_bytes(&pend_bytes[..PENDING_SPEND_BYTES - 1], &ctx_iss).unwrap_err(),
        Error::InvalidEncoding
    );
    assert_eq!(
        PendingSpend::from_bytes(&[0u8; PENDING_SPEND_BYTES + 1], &ctx_iss).unwrap_err(),
        Error::InvalidEncoding
    );
    let pend_spend2 = PendingSpend::from_bytes(&pend_bytes, &ctx_iss).unwrap();
    assert_eq!(pend_spend2.to_bytes(), pend_bytes);
    let pending_refund = verify_spend(&sk, &sreq, &ctx_iss).unwrap();
    let sr = pending_refund.issue_refund(&sk, 25).unwrap();
    // Deserializing with the wrong ctx_iss or flipping any field recomputes a different commitment.
    let bad_ctx_pend = PendingSpend::from_bytes(&pend_bytes, &wrong_ctx).unwrap();
    assert_eq!(bad_ctx_pend.finalize_spend(pk, &sr).unwrap_err().1, Error::InvalidResponse);
    for off in [0, NF_BYTES, NF_BYTES + CREDIT_BYTES] {
        let mut tampered = pend_bytes;
        tampered[off] ^= 1;
        let bad_pend = PendingSpend::from_bytes(&tampered, &ctx_iss).unwrap();
        let (_, err) = bad_pend.finalize_spend(pk, &sr).unwrap_err();
        assert_eq!(err, Error::InvalidResponse);
    }
    let change = pend_spend2.finalize_spend(pk, &sr).unwrap();
    assert_eq!(change.credit(), 0);
    assert_eq!(change.refund(), 25);
    assert_eq!(change.balance(), Some(25));
}

#[test]
fn pre_verify_parsing_zero_spend_and_error_variants() {
    let ctx_iss: Context = [0x61; CTX_BYTES];
    let sk = SecretKey::new(&[0x62; SECRET_KEY_BYTES]);
    let pk = sk.public_key();

    // Spend with d == 0 satisfies the circuit; parse_unverified_spend_request lets callers inspect d beforehand.
    let token = issue_token(&sk, 40, &ctx_iss, 0x63);
    let expected_nf = token.nf;
    let (pend_spend, mut sreq) = token.spend_request_with_seed(pk, 0, &ctx_iss, &[0x64; SEED_BYTES]).unwrap();
    assert_eq!(parse_unverified_spend_request(&sreq[..SPEND_REQUEST_BYTES - 1]).unwrap_err(), Error::InvalidRequest);
    assert_eq!(parse_unverified_spend_request(&vec![0u8; SPEND_REQUEST_BYTES + 1]).unwrap_err(), Error::InvalidRequest);
    assert_eq!(parse_unverified_spend_request(&sreq).unwrap(), (expected_nf, 0));

    let pending_refund = verify_spend(&sk, &sreq, &ctx_iss).unwrap();
    assert_eq!(pending_refund.nf(), &expected_nf);
    assert_eq!(pending_refund.spent(), 0);
    let sr = pending_refund.issue_refund(&sk, 15).unwrap();
    let refreshed = pend_spend.finalize_spend(pk, &sr).unwrap();
    assert_eq!(refreshed.credit(), 40);
    assert_eq!(refreshed.refund(), 15);
    assert_eq!(refreshed.balance(), Some(55));

    // Corrupted proof still parses header via parse_unverified_spend_request, but fails verify_spend.
    sreq[NF_BYTES + CREDIT_BYTES + COMMITMENT_BYTES] ^= 1;
    assert_eq!(parse_unverified_spend_request(&sreq).unwrap(), (expected_nf, 0));
    assert_eq!(verify_spend(&sk, &sreq, &ctx_iss).unwrap_err(), Error::InvalidRequest);
    assert_eq!(verify_spend(&sk, &sreq[..10], &ctx_iss).unwrap_err(), Error::InvalidRequest);
}
