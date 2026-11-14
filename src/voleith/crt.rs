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

//! Linear maps used by the CRT VOLE masks, and the bit-matrix transpose.

use subtle::{Choice, ConditionallySelectable};

use crate::voleith::block::Block;
use crate::voleith::params::{N_MULT, N_MULT_BYTES};

/// The constant matrices of the CRT VOLE masks for a parameter set (rows as little-endian words).
pub struct CrtTables {
    /// The moduli of the small VOLEs.
    pub m_i: &'static [u64],
    /// Barrett constants for `m_i`.
    pub div_x64_by_m_i: &'static [u64],
    pub m_tree: [u8; 16],
    /// DELTA_BITS x 128.
    pub w_crt_rows: &'static [[u64; 2]],
    /// DELTA_BITS x 128.
    pub w_tree_rows: &'static [[u64; 2]],
    /// N_MULT x 128.
    pub w_gate_rows: &'static [[u64; 2]],
    /// 128 x N_MULT.
    pub f_rows: &'static [[u64; 5]],
    /// DELTA_BITS x N_MULT.
    pub g_rows: &'static [[u64; 5]],
}

/// The CRT tables of a parameter set, with public column-index tables for applying them.
pub struct Crt {
    pub tables: &'static CrtTables,
    /// `w_crt_index[g][j]`: bits `4*g..4*g+4` of column `j` of `W_CRT`.
    w_crt_index: Vec<[u8; 128]>,
    /// `g_index[g][j]`: bits `8*g..8*g+8` of column `j` of `G`.
    g_index: Vec<[u8; N_MULT]>,
}

impl Crt {
    pub fn new(tables: &'static CrtTables) -> Crt {
        let mut w_crt_index = vec![[0u8; 128]; tables.w_crt_rows.len().div_ceil(4)];
        for (i, row) in tables.w_crt_rows.iter().enumerate() {
            for j in 0..128 {
                if (row[j / 64] >> (j % 64)) & 1 == 1 {
                    w_crt_index[i / 4][j] |= 1 << (i % 4);
                }
            }
        }
        let mut g_index = vec![[0u8; N_MULT]; tables.g_rows.len().div_ceil(8)];
        for (i, row) in tables.g_rows.iter().enumerate() {
            for j in 0..N_MULT {
                if (row[j / 64] >> (j % 64)) & 1 == 1 {
                    g_index[i / 8][j] |= 1 << (i % 8);
                }
            }
        }
        Crt { tables, w_crt_index, g_index }
    }

    /// Lift a row by `W_CRT` (`x · W_CRT`) in constant time.
    pub fn w_crt(&self, x: Block) -> Block {
        row_lift_128(x, self.tables.w_crt_rows)
    }

    /// Lift a tree mask row by `W_TREE` (`x · W_TREE`) in constant time.
    pub fn w_tree(&self, x: Block) -> Block {
        row_lift_128(x, self.tables.w_tree_rows)
    }

    /// Lift a gate-hash row by `W_GATE` (`row · W_GATE`) in constant time.
    pub fn w_gate(&self, row: &[u8; N_MULT_BYTES]) -> Block {
        let (chunks, rem) = self.tables.w_gate_rows.as_chunks::<8>();
        debug_assert!(rem.is_empty());
        debug_assert_eq!(chunks.len(), N_MULT_BYTES);
        let mut lo = 0u64;
        let mut hi = 0u64;
        for (&b, chunk) in row.iter().zip(chunks) {
            for (bit, r) in chunk.iter().enumerate() {
                let c = Choice::from((b >> bit) & 1);
                lo ^= u64::conditional_select(&0, &r[0], c);
                hi ^= u64::conditional_select(&0, &r[1], c);
            }
        }
        Block::from_u64(lo, hi)
    }

    /// Lift the first `n_blocks` column blocks by `W_CRT` (indexed strictly by the public matrix
    /// `W_CRT`) and transpose into `128 * n_blocks` rows.
    pub fn w_crt_lift_and_transpose(&self, cols: &[Block], cb: usize, n_blocks: usize) -> Vec<Block> {
        let delta_bits = self.tables.w_crt_rows.len();
        assert!(n_blocks <= cb);
        assert!(cols.len() >= delta_bits * cb);
        let full_groups = delta_bits / 4;
        let mut rows = crate::voleith::block::zeroed(128 * n_blocks);
        let mut a = [0u128; 128];
        for b in 0..n_blocks {
            let mut out = [Block::ZERO; 128];
            for (g, idx) in self.w_crt_index[..full_groups].iter().enumerate() {
                let c0 = cols[(4 * g) * cb + b];
                let c1 = cols[(4 * g + 1) * cb + b];
                let c2 = cols[(4 * g + 2) * cb + b];
                let c3 = cols[(4 * g + 3) * cb + b];
                let mut t = [Block::ZERO; 16];
                t[1] = c0;
                t[2] = c1;
                t[3] = c0 ^ c1;
                t[4] = c2;
                t[5] = c0 ^ c2;
                t[6] = c1 ^ c2;
                t[7] = t[3] ^ c2;
                t[8] = c3;
                t[9] = c0 ^ c3;
                t[10] = c1 ^ c3;
                t[11] = t[3] ^ c3;
                t[12] = c2 ^ c3;
                t[13] = t[5] ^ c3;
                t[14] = t[6] ^ c3;
                t[15] = t[7] ^ c3;
                for (o, &k) in out.iter_mut().zip(idx) {
                    *o ^= t[(k & 15) as usize];
                }
            }
            let rem = delta_bits - 4 * full_groups;
            if rem > 0 {
                let idx = &self.w_crt_index[full_groups];
                let mut t = [Block::ZERO; 16];
                for m in 1..(1usize << rem) {
                    let j = m.trailing_zeros() as usize;
                    t[m] = t[m & (m - 1)] ^ cols[(4 * full_groups + j) * cb + b];
                }
                for (o, &k) in out.iter_mut().zip(idx) {
                    *o ^= t[(k & 15) as usize];
                }
            }
            for c in 0..128 {
                a[c] = out[c].to_u128();
            }
            transpose128(&mut a);
            for r in 0..128 {
                rows[128 * b + r] = Block::from_u128(a[r]);
            }
        }
        rows
    }

    pub fn f_lift(&self, x: Block) -> [u64; 5] {
        row_lift_320(x, self.tables.f_rows)
    }

    pub fn g_lift(&self, x: Block) -> [u64; 5] {
        row_lift_320(x, self.tables.g_rows)
    }

    /// The gate labels: `out[j] = Σ_i G[i][j] · cols[i]` over the first DELTA_BITS columns.
    pub fn g_lift_columns(&self, cols: &[Block]) -> [Block; N_MULT] {
        let delta_bits = self.tables.g_rows.len();
        let mut out = [Block::ZERO; N_MULT];
        for (g, idx) in self.g_index.iter().enumerate() {
            let cols = &cols[8 * g..delta_bits.min(8 * g + 8)];
            let mut t = [Block::ZERO; 256];
            for b in 1..1usize << cols.len() {
                let j = b.trailing_zeros() as usize;
                t[b] = t[b & (b - 1)] ^ cols[j];
            }
            for j in 0..N_MULT {
                out[j] ^= t[idx[j] as usize];
            }
        }
        out
    }
}

/// The 128-bit row `x · M` for a matrix with 128-bit rows, `x` given by its first `rows.len()` bits.
fn row_lift_128(x: Block, rows: &[[u64; 2]]) -> Block {
    let mut lo = 0u64;
    let mut hi = 0u64;
    for (j, r) in rows.iter().enumerate() {
        let c = Choice::from(x.bit(j) as u8);
        lo ^= u64::conditional_select(&0, &r[0], c);
        hi ^= u64::conditional_select(&0, &r[1], c);
    }
    Block::from_u64(lo, hi)
}

/// The 320-bit row `x · M` for a matrix with 320-bit rows, `x` given by its first `rows.len()` bits.
fn row_lift_320(x: Block, rows: &[[u64; 5]]) -> [u64; 5] {
    let mut out = [0u64; 5];
    for (j, r) in rows.iter().enumerate() {
        let c = Choice::from(x.bit(j) as u8);
        for w in 0..5 {
            out[w] ^= u64::conditional_select(&0, &r[w], c);
        }
    }
    out
}

/// Transpose a 128x128 bit matrix: bit c of a[r] moves to bit r of a[c].
pub fn transpose128(a: &mut [u128; 128]) {
    let mut j = 64;
    let mut m: u128 = u64::MAX as u128;
    while j != 0 {
        let mut k = 0;
        while k < 128 {
            let t = ((a[k] >> j) ^ a[k + j]) & m;
            a[k] ^= t << j;
            a[k + j] ^= t;
            k = (k + j + 1) & !j;
        }
        j >>= 1;
        m ^= m << j;
    }
}

/// Transpose blocks `start_block..start_block + n_blocks` of 128 columns (column-major, stride
/// `cb`) into `128 * n_blocks` rows.
pub fn transpose_column_blocks(cols: &[Block], cb: usize, start_block: usize, n_blocks: usize) -> Vec<Block> {
    assert!(start_block.checked_add(n_blocks).is_some_and(|end| end <= cb));
    assert!(cols.len() >= 128 * cb);
    let mut rows = crate::voleith::block::zeroed(128 * n_blocks);
    let mut a = [0u128; 128];
    for b in 0..n_blocks {
        for c in 0..128 {
            a[c] = cols[c * cb + start_block + b].to_u128();
        }
        transpose128(&mut a);
        for r in 0..128 {
            rows[128 * b + r] = Block::from_u128(a[r]);
        }
    }
    rows
}

/// `x mod q` by Barrett reduction, as in faest-arch-opt.
#[inline(always)]
pub fn barrett_reduce(x: u64, q: u64, x64_div_q: u64) -> u64 {
    let xb = Block::from_u64(x, 0);
    let t = Block::clmul_ll(xb, Block::from_u64(x64_div_q, 0));
    x ^ Block::clmul_hl(t, Block::from_u64(q, 0)).lo()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voleith::params::{Em128f, Em128s, ParamSet};
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn transpose_matches_naive() {
        let mut a = [0u128; 128];
        let mut x = 0x0123456789abcdef_fedcba9876543210u128;
        for v in a.iter_mut() {
            x = x.wrapping_mul(0x2545f4914f6cdd1d_9e3779b97f4a7c15).wrapping_add(7);
            *v = x;
        }
        let orig = a;
        transpose128(&mut a);
        for r in 0..128 {
            for c in 0..128 {
                assert_eq!((a[c] >> r) & 1, (orig[r] >> c) & 1);
            }
        }
    }

    fn lifts_agree<P: ParamSet>() {
        let crt = P::crt();
        // Constant-time row lifts agree with naive bitwise row lifts, ignoring bits beyond DELTA_BITS.
        let x = Block::from_u64(0x1234_5678_9abc_def0, 0xffff_ee00_1122_3344);
        let naive_block = |rows: &[[u64; 2]]| {
            let mut want = Block::ZERO;
            for (j, r) in rows.iter().enumerate() {
                if x.bit(j) == 1 {
                    want ^= Block::from_u64(r[0], r[1]);
                }
            }
            want
        };
        assert_eq!(crt.w_crt(x), naive_block(crt.tables.w_crt_rows));
        assert_eq!(crt.w_tree(x), naive_block(crt.tables.w_tree_rows));

        let gate_in: [u8; N_MULT_BYTES] = core::array::from_fn(|i| (i as u8).wrapping_mul(53) ^ 0x3c);
        let mut want_gate = Block::ZERO;
        for (j, r) in crt.tables.w_gate_rows.iter().enumerate() {
            if (gate_in[j / 8] >> (j % 8)) & 1 == 1 {
                want_gate ^= Block::from_u64(r[0], r[1]);
            }
        }
        assert_eq!(crt.w_gate(&gate_in), want_gate);

        // Column lift + transpose of W_CRT matches transposing then lifting each row.
        let cb = 3;
        let full_cols: Vec<Block> =
            (0..128 * cb).map(|i| Block::from_u64((i as u64).wrapping_mul(0x9e37_79b9), !(i as u64) << 3)).collect();
        let lifted = crt.w_crt_lift_and_transpose(&full_cols, cb, 2);
        let raw = transpose_column_blocks(&full_cols, cb, 0, cb);
        for r in 0..256 {
            assert_eq!(lifted[r], crt.w_crt(raw[r]), "row {r}");
        }

        // Column lift of G is the transpose of the row lifts.
        let cols: Vec<Block> = (0..P::DELTA_BITS as u64).map(|i| Block::from_u64(i * 0x9e37_79b9, !i << 3)).collect();
        let out = crt.g_lift_columns(&cols);
        for r in [0usize, 5, 64, 127] {
            let mut row = 0u128;
            for (i, c) in cols.iter().enumerate() {
                row |= (c.bit(r) as u128) << i;
            }
            let lifted = crt.g_lift(Block::from_u128(row));
            for j in 0..N_MULT {
                assert_eq!(out[j].bit(r), (lifted[j / 64] >> (j % 64)) & 1);
            }
        }
    }

    #[test]
    fn lifts_agree_128f() {
        lifts_agree::<Em128f>();
    }

    #[test]
    fn lifts_agree_128s() {
        lifts_agree::<Em128s>();
    }
}
