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

//! VOLE commitment with CRT VOLE masks (FAEST v3): SoftSpoken small VOLEs over the BAVC leaves,
//! then lifted to a VOLE over GF(2^128).

use crate::voleith::aes::{RoundKeys, ctr_block, encrypt_many, keygen_ctr};
use crate::voleith::bavc::{self, ProverCommitment, leaf_pos, vole_key_leaf};
use crate::voleith::block::{Block, as_bytes, as_bytes_mut, zeroed};
use crate::voleith::crt::{Crt, barrett_reduce, transpose_column_blocks};
use crate::voleith::gf128;
use crate::voleith::hash::{Shake128, Shake128X4};
use crate::voleith::params::{Layout, N_MULT, N_MULT_BYTES, ParamSet};

/// Sum of the PRG outputs (index 0) and of those with bit c of the key index set (index c + 1).
#[inline(always)]
fn xor_reduce(x: &mut [Block; 8]) {
    let mut stride = 1;
    let mut i: usize = 0;
    while stride < 8 {
        let mut j = 0;
        while j < 8 {
            for d in 0..=i {
                x[j + d] = x[j + d] ^ x[j + d + stride];
            }
            x[j + i + 1] = x[j + stride];
            j += 2 * stride;
        }
        stride *= 2;
        i += 1;
    }
}

/// One small VOLE over 2^k keys. `vq` holds the k columns of `cb` blocks each, and must be
/// initialized by the caller. For the receiver, key 0 is a dummy.
fn small_vole(
    receiver: bool,
    k: usize,
    keys: &[Block],
    iv: Block,
    tweak: u32,
    cb: usize,
    vq: &mut [Block],
    accum: &mut [Block],
) {
    let mut i: usize = 0;
    if receiver {
        let k7: [Block; 7] = core::array::from_fn(|l| keys[1 + l]);
        let mut rks: [RoundKeys; 7] = core::array::from_fn(|_| RoundKeys::new(Block::ZERO));
        let mut out = [[Block::ZERO; 1]; 7];
        keygen_ctr(&k7, iv, &[tweak; 7], 0, Some(&mut rks), &mut out);
        for j in 0..cb {
            let y: [Block; 7] = if j == 0 {
                core::array::from_fn(|l| out[l][0])
            } else {
                encrypt_many(&rks, &[ctr_block(iv, j as u32, tweak); 7])
            };
            let mut x = [Block::ZERO; 8];
            x[1..].copy_from_slice(&y);
            xor_reduce(&mut x);
            for c in 0..3 {
                vq[c * cb + j] ^= x[c + 1];
            }
        }
        i = 8;
    }
    while i < 1 << k {
        let output_col = ((i + 8) | (1 << (k - 1))).trailing_zeros() as usize;
        let k8: [Block; 8] = core::array::from_fn(|l| keys[i + l]);
        let mut rks: [RoundKeys; 8] = core::array::from_fn(|_| RoundKeys::new(Block::ZERO));
        let mut out = [[Block::ZERO; 1]; 8];
        keygen_ctr(&k8, iv, &[tweak; 8], 0, Some(&mut rks), &mut out);
        for j in 0..cb {
            let mut x: [Block; 8] = if j == 0 {
                core::array::from_fn(|l| out[l][0])
            } else {
                encrypt_many(&rks, &[ctr_block(iv, j as u32, tweak); 8])
            };
            xor_reduce(&mut x);
            accum[j] ^= x[0];
            for c in 0..3 {
                vq[c * cb + j] ^= x[c + 1];
            }
            vq[output_col * cb + j] ^= accum[j];
        }
        i += 8;
    }
}

/// The gate hashes: the first 4 bytes of H(iv || e || L[e] || 5) for each gate e.
fn gate_hashes(iv: Block, labels: &[Block; N_MULT], offset: Block) -> [u32; N_MULT] {
    let mut out = [0u32; N_MULT];
    let ivb = iv.to_bytes();
    let mut e = 0;
    while e + 4 <= N_MULT {
        let mut h = Shake128X4::new();
        h.update_1(&ivb);
        let ctrs: [[u8; 4]; 4] = core::array::from_fn(|l| ((e + l) as u32).to_le_bytes());
        h.update(core::array::from_fn(|l| &ctrs[l][..]));
        let ls: [[u8; 16]; 4] = core::array::from_fn(|l| (labels[e + l] ^ offset).to_bytes());
        h.update(core::array::from_fn(|l| &ls[l][..]));
        h.update_1(&[5]);
        let mut o = [[0u8; 4]; 4];
        let [o0, o1, o2, o3] = &mut o;
        h.squeeze([o0, o1, o2, o3]);
        for l in 0..4 {
            out[e + l] = u32::from_le_bytes(o[l]);
        }
        e += 4;
    }
    for e in e..N_MULT {
        let mut h = Shake128::new();
        h.update(&ivb).update(&(e as u32).to_le_bytes());
        h.update(&(labels[e] ^ offset).to_bytes()).update_byte(5);
        out[e] = u32::from_le_bytes(h.finalize());
    }
    out
}

/// Row m: bit e is bit m of h[e].
fn transpose_hashes(h: &[u32; N_MULT], m: usize) -> [u8; N_MULT_BYTES] {
    let mut out = [0u8; N_MULT_BYTES];
    for (e, &x) in h.iter().enumerate() {
        out[e / 8] |= (((x >> m) & 1) as u8) << (e % 8);
    }
    out
}

#[inline(always)]
fn extract_bits(src: &[u8], pos: usize, n: usize) -> u64 {
    let mut chunk = [0u8; 8];
    let start = pos / 8;
    let len = (pos % 8 + n).div_ceil(8);
    chunk[..len].copy_from_slice(&src[start..start + len]);
    (u64::from_le_bytes(chunk) >> (pos % 8)) & ((1 << n) - 1)
}

/// r_tilde: for each mask and tree, the polynomial Σ_t row_t << t reduced mod M_i.
/// `mask_rows` starts at row `p.corr_rows` (unlifted).
fn r_tilde<P: ParamSet>(crt: &Crt, mask_rows: &[Block], m: usize) -> Block {
    let mut out = 0u128;
    for i in 0..P::TAU {
        let (k, col) = (P::tree_k(i), P::tree_col(i));
        let mut r = 0u64;
        for t in 0..k {
            let row = mask_rows[m * P::MAX_USED_K + t].to_u128();
            r ^= (((row >> col) as u64) & ((1 << k) - 1)) << t;
        }
        let r = barrett_reduce(r, crt.tables.m_i[i], crt.tables.div_x64_by_m_i[i]);
        out |= (r as u128) << col;
    }
    Block::from_u128(out)
}

/// Extract the 128 unlifted label rows of each of the first `DELTA_BITS` VOLE columns.
fn extract_label_cols<P: ParamSet>(p: &Layout, cols: &[Block]) -> Vec<Block> {
    let cb = p.col_blocks;
    let off = p.label_row_offset / 8;
    (0..P::DELTA_BITS).map(|c| Block::load(&as_bytes(&cols[c * cb..(c + 1) * cb])[off..])).collect()
}

/// Extract unlifted `r_tilde` rows starting at `p.corr_rows`, and lift + transpose rows
/// `0..p.corr_rows` via `W_CRT`.
fn lift_and_extract_masks<P: ParamSet>(p: &Layout, crt: &Crt, cols: &[Block]) -> (Vec<Block>, Vec<Block>) {
    let cb = p.col_blocks;
    let vole_rows = p.corr_rows + p.n_mask() * P::MAX_USED_K;
    let first_mask_block = p.corr_rows / 128;
    let mask_blocks = vole_rows.div_ceil(128) - first_mask_block;
    let tail = transpose_column_blocks(cols, cb, first_mask_block, mask_blocks);
    let mask_rows = &tail[p.corr_rows % 128..];
    let r_tildes = (0..p.n_mask()).map(|m| r_tilde::<P>(crt, mask_rows, m)).collect();
    let lifted = crt.w_crt_lift_and_transpose(cols, cb, p.corr_rows.div_ceil(128));
    (lifted, r_tildes)
}

pub struct ProverVole {
    pub com: ProverCommitment,
    pub u: Vec<Block>,
    /// The lifted VOLE tags, one per row.
    pub v: Vec<Block>,
    /// The CRT VOLE masks.
    pub u_mask: Vec<Block>,
    pub v_mask: Vec<Block>,
}

impl ProverVole {
    pub fn u_bytes(&self) -> &[u8] {
        as_bytes(&self.u)
    }
}

/// VOLE commitment. Writes the corrections and c_mult into `proof`, and returns the commitment
/// check.
pub fn commit<P: ParamSet>(p: &Layout, seed: Block, iv: Block, proof: &mut [u8]) -> (ProverVole, [u8; 32]) {
    let crt = P::crt();
    let cb = p.col_blocks;
    let com = bavc::commit::<P>(seed, iv);
    let check = bavc::hash_hashed_leaves::<P>(&com.hashed);

    let mut cols = zeroed(128 * cb);
    let mut u = zeroed(cb);
    // The bytes of each small VOLE but the first beyond the corrected rows.
    let mut u_extra = vec![0u8; (P::TAU - 1) * p.extra_bytes];
    let mut accum = zeroed(cb);
    let mut keys = vec![Block::ZERO; 1 << P::MAX_USED_K];
    for i in 0..P::TAU {
        let k = P::tree_k(i);
        for (j, key) in keys[..1 << k].iter_mut().enumerate() {
            *key = com.tree[leaf_pos::<P>(i, vole_key_leaf(j, 0))];
        }
        accum.fill(Block::ZERO);
        let col = P::tree_col(i);
        small_vole(false, k, &keys, iv, (1 << 31) + i as u32, cb, &mut cols[col * cb..(col + k) * cb], &mut accum);
        if i == 0 {
            u.copy_from_slice(&accum);
        } else {
            let a = as_bytes(&accum);
            let ub = as_bytes(&u);
            let out = &mut proof[p.off_corrections + (i - 1) * p.corr_bytes..][..p.corr_bytes];
            for (o, (x, y)) in out.iter_mut().zip(a.iter().zip(ub)) {
                *o = x ^ y;
            }
            u_extra[(i - 1) * p.extra_bytes..][..p.extra_bytes]
                .copy_from_slice(&a[p.corr_bytes..p.corr_bytes + p.extra_bytes]);
        }
    }

    // Gate hashes from the unlifted label rows (128 rows starting at row `p.label_row_offset`).
    let label_cols = extract_label_cols::<P>(p, &cols);
    let labels = crt.g_lift_columns(&label_cols);
    let u_label = Block::load(&as_bytes(&u)[p.label_row_offset / 8..]);
    let h0 = gate_hashes(iv, &labels, Block::ZERO);
    let h1 = gate_hashes(iv, &labels, u_label);

    let (v, r_tildes) = lift_and_extract_masks::<P>(p, crt, &cols);
    drop(cols);

    // u_mask: u_low lifted by W_CRT, plus u_hi · M_TREE, where u_hi takes the next
    // 128 - DELTA_BITS bits of PRG output for each mask.
    let hi_bits = 128 - P::DELTA_BITS;
    let prg = {
        let mut out = [[Block::ZERO; 1]; 1];
        keygen_ctr(&[seed], iv, &[(1 << 31) - 1], 0, None, &mut out);
        out[0][0].to_bytes()
    };
    let m_tree = Block::from_bytes(&crt.tables.m_tree);
    let ub = as_bytes(&u);
    let u_mask: Vec<Block> = (0..p.n_mask())
        .map(|m| {
            let mut low = 0u128;
            for i in 0..P::TAU {
                let src =
                    if i == 0 { &ub[p.corr_bytes..] } else { &u_extra[(i - 1) * p.extra_bytes..][..p.extra_bytes] };
                low |= (extract_bits(src, m * P::MAX_USED_K, P::tree_k(i)) as u128) << P::tree_col(i);
            }
            crt.w_crt(Block::from_u128(low))
                ^ gf128::mul(Block::from_u64(extract_bits(&prg, m * hi_bits, hi_bits), 0), m_tree)
        })
        .collect();

    // v_mask and c_mult
    let mut v_mask = vec![Block::ZERO; p.n_mask()];
    for m in 0..p.n_mask() {
        let t0 = transpose_hashes(&h0, m);
        v_mask[m] = crt.w_tree(r_tildes[m]) ^ crt.w_gate(&t0);
        let t1 = transpose_hashes(&h1, m);
        let f = crt.f_lift(u_mask[m]);
        let out = &mut proof[p.off_cmult + m * N_MULT_BYTES..][..N_MULT_BYTES];
        for b in 0..N_MULT_BYTES {
            out[b] = t0[b] ^ t1[b] ^ (f[b / 8] >> (8 * (b % 8))) as u8;
        }
    }

    (ProverVole { com, u, v, u_mask, v_mask }, check)
}

pub struct VerifierVole {
    /// The lifted VOLE keys, one per row (before applying the witness correction).
    pub q: Vec<Block>,
    /// The CRT VOLE masks.
    pub q_mask: Vec<Block>,
    /// The lifted Delta.
    pub delta: Block,
}

pub fn reconstruct<P: ParamSet>(p: &Layout, iv: Block, proof: &[u8]) -> Option<(VerifierVole, [u8; 32])> {
    let crt = P::crt();
    let cb = p.col_blocks;
    let delta_bytes: [u8; 16] = proof[p.off_delta..p.off_delta + 16].try_into().unwrap();
    let delta_raw = Block::from_bytes(&delta_bytes);
    let vc = bavc::verify::<P>(iv, &proof[p.off_open..p.off_open + P::OPEN_BYTES], &delta_bytes)?;
    let check = bavc::hash_hashed_leaves::<P>(&vc.hashed);

    let mut cols = zeroed(128 * cb);
    let mut keys = vec![Block::ZERO; 1 << P::MAX_USED_K];
    let mut accum = zeroed(cb);
    for i in 0..P::TAU {
        let k = P::tree_k(i);
        for (j, key) in keys[..1 << k].iter_mut().enumerate() {
            *key = vc.tree[leaf_pos::<P>(i, vole_key_leaf(j, vc.delta_i[i]))];
        }
        let col = P::tree_col(i);
        let q = &mut cols[col * cb..(col + k) * cb];
        if i > 0 {
            let corr = &proof[p.off_corrections + (i - 1) * p.corr_bytes..][..p.corr_bytes];
            for c in 0..k {
                if delta_raw.bit(col + c) == 1 {
                    as_bytes_mut(&mut q[c * cb..(c + 1) * cb])[..p.corr_bytes].copy_from_slice(corr);
                }
            }
        }
        accum.fill(Block::ZERO);
        small_vole(true, k, &keys, iv, (1 << 31) + i as u32, cb, q, &mut accum);
    }

    let label_cols = extract_label_cols::<P>(p, &cols);
    let labels = crt.g_lift_columns(&label_cols);
    let h = gate_hashes(iv, &labels, Block::ZERO);

    let (q, r_tildes) = lift_and_extract_masks::<P>(p, crt, &cols);
    drop(cols);

    let gamma = crt.g_lift(delta_raw);
    let cmult = &proof[p.off_cmult..p.off_vole_check];
    let q_mask: Vec<Block> = (0..p.n_mask())
        .map(|m| {
            let mut row = transpose_hashes(&h, m);
            for b in 0..N_MULT_BYTES {
                row[b] ^= (gamma[b / 8] >> (8 * (b % 8))) as u8 & cmult[m * N_MULT_BYTES + b];
            }
            crt.w_tree(r_tildes[m]) ^ crt.w_gate(&row)
        })
        .collect();

    let delta = crt.w_crt(delta_raw);
    Some((VerifierVole { q, q_mask, delta }, check))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voleith::params::{Em128f, Em128s, MAX_QS_DEGREE};

    fn find_openable_delta<P: ParamSet>(p: &Layout, pv: &ProverVole, proof: &mut [u8]) {
        let mut delta = [0u8; 16];
        let mut t = 0u32;
        loop {
            t += 1;
            for (i, b) in delta.iter_mut().enumerate().take(15) {
                *b = (t.wrapping_mul(2654435761) >> (i % 4 * 8)) as u8 ^ i as u8;
            }
            if bavc::open::<P>(&pv.com, &delta, &mut proof[p.off_open..p.off_open + P::OPEN_BYTES]) {
                proof[p.off_delta..p.off_delta + 16].copy_from_slice(&delta);
                return;
            }
        }
    }

    fn vole_correlation<P: ParamSet>(witness_bytes: usize, reuse_crt_witness: bool, qs_degree: usize) {
        let p = Layout::new::<P>(witness_bytes, reuse_crt_witness, qs_degree);
        let iv = Block::from_u64(11, 22);
        let seed = Block::from_u64(33, 44);
        let mut proof = vec![0u8; p.proof_bytes];
        let (pv, check) = commit::<P>(&p, seed, iv, &mut proof);
        find_openable_delta::<P>(&p, &pv, &mut proof);
        let (vv, check2) = reconstruct::<P>(&p, iv, &proof).unwrap();
        assert_eq!(check, check2);
        // q = v + u·Delta on all corrected rows (witness rows plus separate label rows, if any).
        let ub = pv.u_bytes();
        for r in 0..p.corr_rows {
            let ubit = (ub[r / 8] >> (r % 8)) & 1;
            let want = pv.v[r] ^ if ubit == 1 { vv.delta } else { Block::ZERO };
            assert_eq!(vv.q[r], want, "witness_bytes={witness_bytes}, reuse={reuse_crt_witness}, row {r}");
        }
        assert_eq!(vv.q_mask.len(), p.n_mask());
        for m in 0..p.n_mask() {
            assert_eq!(
                vv.q_mask[m],
                pv.v_mask[m] ^ gf128::mul(pv.u_mask[m], vv.delta),
                "witness_bytes={witness_bytes}, reuse={reuse_crt_witness}, mask {m}"
            );
        }
    }

    #[test]
    fn vole_correlation_128f_reuse() {
        for wit in [16, 19, 256, 343] {
            vole_correlation::<Em128f>(wit, true, MAX_QS_DEGREE);
        }
    }

    #[test]
    fn vole_correlation_128s_reuse() {
        for wit in [16, 19, 256, 343] {
            vole_correlation::<Em128s>(wit, true, MAX_QS_DEGREE);
        }
    }

    #[test]
    fn vole_correlation_128f_separate_labels() {
        for wit in [1, 8, 16, 19, 256, 343] {
            vole_correlation::<Em128f>(wit, false, MAX_QS_DEGREE);
            vole_correlation::<Em128f>(wit, false, 2);
        }
    }

    #[test]
    fn vole_correlation_128s_separate_labels() {
        for wit in [1, 8, 16, 19, 256, 343] {
            vole_correlation::<Em128s>(wit, false, MAX_QS_DEGREE);
            vole_correlation::<Em128s>(wit, false, 2);
        }
    }

    /// With `reuse_crt_witness = false`, the CRT gate labels come from the 128 separate label rows
    /// rather than the first 128 witness rows, producing a different `cmult` than reuse mode.
    #[test]
    fn separate_labels_change_cmult() {
        let wit = 32;
        let iv = Block::from_u64(11, 22);
        let seed = Block::from_u64(33, 44);
        let p_sep = Layout::new::<Em128f>(wit, false, MAX_QS_DEGREE);
        let p_reuse = Layout::new::<Em128f>(wit, true, MAX_QS_DEGREE);

        let mut proof_sep = vec![0u8; p_sep.proof_bytes];
        commit::<Em128f>(&p_sep, seed, iv, &mut proof_sep);
        let mut proof_reuse = vec![0u8; p_reuse.proof_bytes];
        commit::<Em128f>(&p_reuse, seed, iv, &mut proof_reuse);

        assert_ne!(
            &proof_sep[p_sep.off_cmult..p_sep.off_vole_check],
            &proof_reuse[p_reuse.off_cmult..p_reuse.off_vole_check]
        );
    }
}
