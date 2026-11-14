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

//! The KOS-style VOLE consistency check (with CRT masks).

use subtle::{Choice, ConditionallySelectable};

use crate::voleith::block::Block;
use crate::voleith::gf128::{HashKey, Hasher, Wide, mul};
use crate::voleith::hash::Shake128;
use crate::voleith::params::{VOLE_CHECK_MASKS, VOLE_CHECK_PROOF_BYTES};

struct Challenge {
    matrix: [Block; 4],
    keys: [HashKey; 5],
}

impl Challenge {
    fn load(chal: &[u8]) -> Challenge {
        let matrix = core::array::from_fn(|i| Block::load(&chal[16 * i..]));
        let keys = core::array::from_fn(|i| {
            if i < 4 {
                HashKey::new(Block::load(&chal[64 + 16 * i..]))
            } else {
                HashKey::new(Block::from_u64(u64::from_le_bytes(chal[128..136].try_into().unwrap()), 0))
            }
        });
        Challenge { matrix, keys }
    }

    fn combine(&self, s: [Block; 5], vole_hash_mask: &[Block]) -> [Block; 4] {
        core::array::from_fn(|i| {
            let mut acc = Wide::from(vole_hash_mask[i] ^ s[i + 1]);
            acc.add_mul(s[0], self.matrix[i]);
            acc.reduce()
        })
    }
}

/// Hash rows (a multiple of 8) followed by the `n_hash_extra` masks.
fn hash_rows(ch: &Challenge, rows: &[Block], hash_extra: &[Block]) -> [Block; 5] {
    let mut hs: [Hasher; 5] = Default::default();
    for (h, k) in hs.iter_mut().zip(&ch.keys) {
        for &r in rows.iter().chain(hash_extra) {
            h.update(k, r);
        }
    }
    core::array::from_fn(|i| hs[i].finalize(&ch.keys[i]))
}

/// Hash the bits of `u` (LSB first) followed by the `n_hash_extra` masks (between 1 and 8 of them).
fn hash_bits(ch: &Challenge, u: &[u8], hash_extra: &[Block]) -> [Block; 5] {
    // The challenge is public, but `u` is secret. Don't index a table with its bytes:
    // the proof publishes `u ^ witness`, so leaking `u` can expose witness bits.
    let n = hash_extra.len();
    assert!((1..=8).contains(&n));
    core::array::from_fn(|i| {
        let k = &ch.keys[i];
        let k8 = k.pow(8);
        let mut s = Block::ZERO;
        for &b in u {
            let mut byte_sum = Block::from_u64(((b >> 7) & 1) as u64, 0);
            for j in 0..7 {
                byte_sum ^= Block::conditional_select(&Block::ZERO, &k.pow(7 - j), Choice::from((b >> j) & 1));
            }
            s = mul(s, k8) ^ byte_sum;
        }
        let mut acc = Wide::mul(s, k.pow(n));
        for (j, &m) in hash_extra[..n - 1].iter().enumerate() {
            acc.add_mul(m, k.pow(n - 1 - j));
        }
        acc.add(hash_extra[n - 1]);
        acc.reduce()
    })
}

fn absorb(h: &[Block; 4], hasher: &mut Shake128) {
    for x in h {
        hasher.update(&x.to_bytes());
    }
}

/// Split the CRT VOLE masks as in faest-arch-opt's `kos_vole_check_both`: the first
/// `n_hash_extra` masks (those for QuickSilver) are hashed after the rows, and the rest
/// (`vole_hash_mask`) mask the VOLE check.
fn split_masks(mask: &[Block]) -> (&[Block], &[Block]) {
    mask.split_at(mask.len() - VOLE_CHECK_MASKS)
}

/// `u` is the corrected part of the first VOLE's u (`corr_rows` bits), `v` the `corr_rows` tags.
/// `u_mask` and `v_mask` are the CRT VOLE masks.
pub fn sender(
    chal: &[u8],
    u: &[u8],
    v: &[Block],
    u_mask: &[Block],
    v_mask: &[Block],
    proof: &mut [u8],
    hasher: &mut Shake128,
) {
    let ch = Challenge::load(chal);
    let (u_hash_extra, u_vole_hash_mask) = split_masks(u_mask);
    let hu = ch.combine(hash_bits(&ch, u, u_hash_extra), u_vole_hash_mask);
    for (i, x) in hu.iter().enumerate() {
        x.store(&mut proof[16 * i..]);
    }
    hasher.update(&proof[..VOLE_CHECK_PROOF_BYTES]);
    let (v_hash_extra, v_vole_hash_mask) = split_masks(v_mask);
    let hv = ch.combine(hash_rows(&ch, v, v_hash_extra), v_vole_hash_mask);
    absorb(&hv, hasher);
}

pub fn receiver(chal: &[u8], delta: Block, q: &[Block], q_mask: &[Block], proof: &[u8], hasher: &mut Shake128) {
    let ch = Challenge::load(chal);
    hasher.update(&proof[..VOLE_CHECK_PROOF_BYTES]);
    let (q_hash_extra, q_vole_hash_mask) = split_masks(q_mask);
    let mut hq = ch.combine(hash_rows(&ch, q, q_hash_extra), q_vole_hash_mask);
    for (i, x) in hq.iter_mut().enumerate() {
        *x ^= mul(delta, Block::load(&proof[16 * i..]));
    }
    absorb(&hq, hasher);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn hash_bits_matches_horner() {
        let mut chal = [0u8; 136];
        for (i, b) in chal.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37) ^ 0x5a;
        }
        let ch = Challenge::load(&chal);
        let u: Vec<u8> = (0..19u8).map(|i| i.wrapping_mul(73) ^ 0xa5).collect();
        for n_hash_extra in 1..=8 {
            let mask: Vec<Block> =
                (0..n_hash_extra).map(|i| Block::from_u64(i as u64 * 0x9e37_79b9, !i as u64)).collect();
            check_hash_bits(&ch, &u, &mask);
        }
    }

    fn check_hash_bits(ch: &Challenge, u: &[u8], mask: &[Block]) {
        let got = hash_bits(ch, u, mask);
        for (i, k) in ch.keys.iter().enumerate() {
            let k1 = k.pow(1);
            let mut want = Block::ZERO;
            for &b in u {
                for j in 0..8 {
                    want = mul(want, k1);
                    if (b >> j) & 1 == 1 {
                        want ^= Block::from_u128(1);
                    }
                }
            }
            for &m in mask {
                want = mul(want, k1) ^ m;
            }
            assert_eq!(got[i], want, "key {i}");
        }
    }
}
