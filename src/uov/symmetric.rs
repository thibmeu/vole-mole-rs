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

//! Symmetric primitives: SHAKE256, and the AES-128-CTR expansion of P1 || P2.

use super::*;
use aes::Aes128;
use aes::cipher::{Array, BlockCipherEncrypt, KeyInit, consts::U16};

pub(super) const SHAKE256_RATE: usize = 136;

/// Incremental SHAKE256 (pqov's `hash_ctx` with the bundled fips202).
#[derive(Clone)]
pub(super) struct Shake256 {
    st: [u64; 25],
    pos: usize,
    keccak: keccak::Keccak,
}

impl Shake256 {
    pub(super) fn new() -> Self {
        Self { st: [0; 25], pos: 0, keccak: keccak::Keccak::new() }
    }

    pub(super) fn absorb(&mut self, mut data: &[u8]) {
        let Self { st, pos, keccak } = self;
        keccak.with_f1600(|f| {
            while !data.is_empty() {
                if *pos == 0 && data.len() >= SHAKE256_RATE {
                    let (block, rest) = data.split_at(SHAKE256_RATE);
                    for (s, w) in st.iter_mut().zip(block.chunks_exact(8)) {
                        *s ^= u64::from_le_bytes(w.try_into().unwrap());
                    }
                    f(st);
                    data = rest;
                    continue;
                }
                let take = (SHAKE256_RATE - *pos).min(data.len());
                for (i, &b) in data[..take].iter().enumerate() {
                    let p = *pos + i;
                    st[p / 8] ^= (b as u64) << (8 * (p % 8));
                }
                *pos += take;
                data = &data[take..];
                if *pos == SHAKE256_RATE {
                    f(st);
                    *pos = 0;
                }
            }
        });
    }

    pub(super) fn finalize(mut self, out: &mut [u8]) {
        let Self { st, pos, keccak } = &mut self;
        let pos = *pos;
        st[pos / 8] ^= 0x1f << (8 * (pos % 8));
        st[(SHAKE256_RATE - 1) / 8] ^= 0x80 << (8 * ((SHAKE256_RATE - 1) % 8));
        keccak.with_f1600(|f| {
            for chunk in out.chunks_mut(SHAKE256_RATE) {
                f(st);
                for (i, b) in chunk.iter_mut().enumerate() {
                    *b = (st[i / 8] >> (8 * (i % 8))) as u8;
                }
            }
        });
    }
}

impl Drop for Shake256 {
    fn drop(&mut self) {
        self.st.zeroize();
    }
}

pub(crate) fn shake256(parts: &[&[u8]], out: &mut [u8]) {
    let mut h = Shake256::new();
    for p in parts {
        h.absorb(p);
    }
    h.finalize(out);
}

/// Expand P1 || P2 from the public seed: AES-128-CTR with a zero nonce and a 32-bit big-endian
/// block counter in the last four bytes, starting at zero (pqov's `prng_gen_publicinputs`).
pub(super) fn expand_p1p2(seed: &[u8; PK_SEED_BYTES], out: &mut [u8]) {
    let cipher = Aes128::new(&Array::from(*seed));
    let counter_block = |t: usize| {
        let mut b = [0u8; 16];
        b[12..].copy_from_slice(&(t as u32).to_be_bytes());
        b
    };
    let (blocks, rest) = out.as_chunks_mut::<16>();
    for (t, b) in blocks.iter_mut().enumerate() {
        *b = counter_block(t);
    }
    let n_blocks = blocks.len();
    cipher.encrypt_blocks(Array::<u8, U16>::cast_slice_from_core_mut(blocks));
    if !rest.is_empty() {
        let mut b = Array::from(counter_block(n_blocks));
        cipher.encrypt_block(&mut b);
        let len = rest.len();
        rest.copy_from_slice(&b[..len]);
    }
}
