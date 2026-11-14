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

//! The one-tree batch all-but-one vector commitment of FAEST v3.

use crate::voleith::aes::keygen_ctr;
use crate::voleith::block::{Block, as_bytes};
use crate::voleith::hash::{Shake128, Shake128X4};
use crate::voleith::params::ParamSet;

/// Length of a leaf hash.
pub const HASH_LEN: usize = 32;

const fn commit_nodes<P: ParamSet>() -> usize {
    2 * P::COMMIT_LEAVES - 1
}

const fn first_leaf<P: ParamSet>() -> usize {
    P::COMMIT_LEAVES - 1
}

/// Position in the tree of leaf `leaf` of vector `vec`. The vectors are interleaved: first leaf 0
/// of every vector, then leaf 1, and so on, with only the longer vectors left at the end.
#[inline(always)]
pub fn leaf_pos<P: ParamSet>(vec: usize, leaf: usize) -> usize {
    let short = 1 << P::MIN_K;
    first_leaf::<P>()
        + if leaf < short { P::TAU * leaf + vec } else { (P::TAU - P::NUM_MAX_K) * short + P::NUM_MAX_K * leaf + vec }
}

/// Index of the hash of leaf `leaf` of vector `vec` (each hash is 2 blocks). The longer vectors
/// come first.
#[inline(always)]
pub fn hash_pos<P: ParamSet>(vec: usize, leaf: usize) -> usize {
    let start = if vec < P::NUM_MAX_K { vec << (P::MIN_K + 1) } else { (P::NUM_MAX_K + vec) << P::MIN_K };
    start + leaf
}

/// The VOLE key index permutation: Gray's code on the index of each chunk of 8 keys.
#[inline(always)]
pub fn vole_permute_key_index(i: usize) -> usize {
    i ^ ((i >> 1) & !7)
}

/// Leaf index in vector `vec` (with hidden leaf `delta_i`) used as the `j`th small VOLE key.
#[inline(always)]
pub fn vole_key_leaf(j: usize, delta_i: usize) -> usize {
    vole_permute_key_index(j) ^ delta_i
}

/// The leaf index hidden in each tree by Delta.
pub fn parse_delta<P: ParamSet>(delta: &[u8; 16]) -> Vec<usize> {
    let d = u128::from_le_bytes(*delta);
    (0..P::TAU).map(|i| ((d >> P::tree_col(i)) & ((1 << P::tree_k(i)) - 1)) as usize).collect()
}

#[inline(always)]
fn expand_nodes<const N: usize>(iv: Block, tree: &mut [Block], first: usize, revealed: Option<&[bool]>) {
    let keys: [Block; N] = core::array::from_fn(|l| tree[first + l]);
    let tweaks: [u32; N] = core::array::from_fn(|l| (first + l) as u32);
    let mut out = [[Block::ZERO; 2]; N];
    keygen_ctr(&keys, iv, &tweaks, 0, None, &mut out);
    for l in 0..N {
        let child = 2 * (first + l) + 1;
        match revealed {
            None => {
                tree[child] = out[l][0];
                tree[child + 1] = out[l][1];
            }
            Some(r) => {
                if !r[child] {
                    tree[child] = out[l][0];
                }
                if !r[child + 1] {
                    tree[child + 1] = out[l][1];
                }
            }
        }
    }
}

/// Expand all internal nodes from `start` (0 or 1) on.
fn expand_tree<P: ParamSet>(iv: Block, tree: &mut [Block], start: usize, revealed: Option<&[bool]>) {
    if start == 0 {
        expand_nodes::<1>(iv, tree, 0, revealed);
    }
    expand_nodes::<2>(iv, tree, 1, revealed);
    expand_nodes::<4>(iv, tree, 3, revealed);
    let mut i = 7;
    while i < first_leaf::<P>() {
        expand_nodes::<8>(iv, tree, i, revealed);
        i += 8;
    }
    debug_assert_eq!(i, first_leaf::<P>());
}

/// Hash every leaf: 2 blocks of PRG output under the leaf key.
fn hash_leaves<P: ParamSet>(iv: Block, tree: &[Block], hashed: &mut [Block]) {
    for vec in 0..P::TAU {
        let tweak = (vec + first_leaf::<P>()) as u32;
        for chunk in (0..1 << P::tree_k(vec)).step_by(8) {
            let keys: [Block; 8] = core::array::from_fn(|l| tree[leaf_pos::<P>(vec, chunk + l)]);
            let mut out = [[Block::ZERO; 2]; 8];
            keygen_ctr(&keys, iv, &[tweak; 8], 0, None, &mut out);
            for l in 0..8 {
                let h = hash_pos::<P>(vec, chunk + l);
                hashed[2 * h] = out[l][0];
                hashed[2 * h + 1] = out[l][1];
            }
        }
    }
}

pub struct ProverCommitment {
    pub tree: Vec<Block>,
    /// The leaf hashes, 2 blocks each, ordered by vector then leaf.
    pub hashed: Vec<Block>,
}

pub fn commit<P: ParamSet>(seed: Block, iv: Block) -> ProverCommitment {
    let mut tree = crate::voleith::block::zeroed(commit_nodes::<P>());
    tree[0] = seed;
    expand_tree::<P>(iv, &mut tree, 0, None);
    let mut hashed = crate::voleith::block::zeroed(2 * P::COMMIT_LEAVES);
    hash_leaves::<P>(iv, &tree, &mut hashed);
    ProverCommitment { tree, hashed }
}

/// Hash the leaf hashes of each of `num_vecs` vectors of `len` bytes, four at a time.
fn hash_vectors(outer: &mut Shake128, bytes: &[u8], num_vecs: usize, len: usize) {
    let mut vecs = bytes[..num_vecs * len].chunks_exact(len);
    for _ in 0..num_vecs / 4 {
        let mut h = Shake128X4::new();
        h.update(core::array::from_fn(|_| vecs.next().unwrap()));
        h.update_1(&[1]);
        let mut out = [[0u8; 32]; 4];
        let [o0, o1, o2, o3] = &mut out;
        h.squeeze([o0, o1, o2, o3]);
        for o in &out {
            outer.update(o);
        }
    }
    for v in vecs {
        let mut h = Shake128::new();
        h.update(v).update_byte(1);
        outer.update(&h.finalize::<32>());
    }
}

/// Hash of all leaf hashes, binding the commitment.
pub fn hash_hashed_leaves<P: ParamSet>(hashed: &[Block]) -> [u8; 32] {
    let bytes = as_bytes(hashed);
    let long = HASH_LEN << (P::MIN_K + 1);
    let short = HASH_LEN << P::MIN_K;
    let mut outer = Shake128::new();
    hash_vectors(&mut outer, bytes, P::NUM_MAX_K, long);
    hash_vectors(&mut outer, &bytes[P::NUM_MAX_K * long..], P::TAU - P::NUM_MAX_K, short);
    outer.update_byte(1);
    outer.finalize()
}

/// Mark the nodes on the paths to the hidden leaves. Returns the number of marked nodes.
fn mark_hidden<P: ParamSet>(delta_i: &[usize], hidden: &mut [bool]) -> usize {
    let mut count = 0;
    for (vec, &d) in delta_i.iter().enumerate() {
        let mut pos = leaf_pos::<P>(vec, d);
        hidden[pos] = true;
        count += 1;
        while pos > 0 && !hidden[(pos - 1) / 2] {
            pos = (pos - 1) / 2;
            hidden[pos] = true;
            count += 1;
        }
    }
    count
}

/// Open the commitment at Delta, or return false if the opening would be too large.
pub fn open<P: ParamSet>(com: &ProverCommitment, delta: &[u8; 16], opening: &mut [u8]) -> bool {
    let delta_i = parse_delta::<P>(delta);
    let mut hidden = vec![false; commit_nodes::<P>()];
    let count = mark_hidden::<P>(&delta_i, &mut hidden);
    if count + 1 - 2 * P::TAU > P::T_OPEN {
        return false;
    }
    let mut w = 0;
    for (vec, &d) in delta_i.iter().enumerate() {
        let h = hash_pos::<P>(vec, d);
        opening[w..w + HASH_LEN].copy_from_slice(as_bytes(&com.hashed[2 * h..2 * h + 2]));
        w += HASH_LEN;
    }
    for i in (0..first_leaf::<P>()).rev() {
        let (l, r) = (hidden[2 * i + 1], hidden[2 * i + 2]);
        if l ^ r {
            com.tree[2 * i + 1 + l as usize].store(&mut opening[w..]);
            w += 16;
        }
    }
    opening[w..P::OPEN_BYTES].fill(0);
    true
}

pub struct VerifierCommitment {
    /// The tree, with garbage on the paths to the hidden leaves (zero at the hidden leaves).
    pub tree: Vec<Block>,
    pub hashed: Vec<Block>,
    pub delta_i: Vec<usize>,
}

pub fn verify<P: ParamSet>(iv: Block, opening: &[u8], delta: &[u8; 16]) -> Option<VerifierCommitment> {
    let delta_i = parse_delta::<P>(delta);
    let mut tree = crate::voleith::block::zeroed(commit_nodes::<P>());
    let mut revealed = vec![false; commit_nodes::<P>()];
    {
        let mut hidden = vec![false; commit_nodes::<P>()];
        for (vec, &d) in delta_i.iter().enumerate() {
            hidden[leaf_pos::<P>(vec, d)] = true;
        }
        let mut pos = P::TAU * HASH_LEN;
        for i in (0..first_leaf::<P>()).rev() {
            let (l, r) = (hidden[2 * i + 1], hidden[2 * i + 2]);
            hidden[i] = l || r;
            if l ^ r {
                if pos >= P::OPEN_BYTES {
                    return None;
                }
                let node = 2 * i + 1 + l as usize;
                revealed[node] = true;
                tree[node] = Block::load(&opening[pos..]);
                pos += 16;
            }
        }
        if opening[pos..P::OPEN_BYTES].iter().any(|&b| b != 0) {
            return None;
        }
    }
    expand_tree::<P>(iv, &mut tree, 1, Some(&revealed));
    let mut hashed = crate::voleith::block::zeroed(2 * P::COMMIT_LEAVES);
    hash_leaves::<P>(iv, &tree, &mut hashed);
    for (vec, &d) in delta_i.iter().enumerate() {
        tree[leaf_pos::<P>(vec, d)] = Block::ZERO;
        let h = hash_pos::<P>(vec, d);
        hashed[2 * h] = Block::load(&opening[HASH_LEN * vec..]);
        hashed[2 * h + 1] = Block::load(&opening[HASH_LEN * vec + 16..]);
    }
    Some(VerifierCommitment { tree, hashed, delta_i })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voleith::params::{Em128f, Em128s};
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    /// faest-arch-opt's `vole_permute_key_index_inv`, with `MAX_K = DELTA_BITS / TAU + 1`.
    fn inv<P: ParamSet>(i: usize) -> usize {
        let max_k = P::DELTA_BITS / P::TAU + 1;
        let mut j = i;
        let mut shift = 1;
        while shift < max_k - 3 {
            j ^= j >> shift;
            shift <<= 1;
        }
        (j & !7) + (i % 8)
    }

    fn inv_increment(i: usize, offset: usize) -> usize {
        let diff_in = i ^ (i + offset);
        let even = diff_in & (0x5555 | 7);
        let odd = diff_in & (0xAAAA | 7);
        if odd > even { odd } else { even }
    }

    fn key_permutation<P: ParamSet>() {
        let n = 1 << P::MAX_USED_K;
        for d in (0..n).step_by(n / 256) {
            // The C++ walks leaf indices, writing leaf i to an incrementally computed position.
            let mut perm = inv::<P>(d);
            let mut pos = vec![usize::MAX; n];
            for i in 0..n {
                pos[perm] = i;
                perm ^= inv_increment(i, 1);
            }
            for j in 0..n {
                assert_eq!(pos[j], vole_key_leaf(j, d), "d={d} j={j}");
            }
        }
    }

    #[test]
    fn key_permutation_128f() {
        key_permutation::<Em128f>();
    }

    #[test]
    fn key_permutation_128s() {
        key_permutation::<Em128s>();
    }

    #[test]
    fn leaf_positions() {
        fn check<P: ParamSet>() {
            let mut tree = vec![false; P::COMMIT_LEAVES];
            let mut hash = vec![false; P::COMMIT_LEAVES];
            for vec in 0..P::TAU {
                for leaf in 0..1 << P::tree_k(vec) {
                    assert!(!core::mem::replace(&mut tree[leaf_pos::<P>(vec, leaf) - first_leaf::<P>()], true));
                    assert!(!core::mem::replace(&mut hash[hash_pos::<P>(vec, leaf)], true));
                }
            }
            assert!(tree.iter().chain(&hash).all(|&b| b));
        }
        check::<Em128f>();
        check::<Em128s>();
        // The FAEST-EM-128f layout: tree 0 has 256 leaves, the other 16 have 128.
        assert_eq!(leaf_pos::<Em128f>(3, 5), 2303 + 17 * 5 + 3);
        assert_eq!(leaf_pos::<Em128f>(0, 200), 2303 + 16 * 128 + 200);
        assert_eq!(hash_pos::<Em128f>(0, 200), 200);
        assert_eq!(hash_pos::<Em128f>(2, 5), 128 * 3 + 5);
    }

    fn open_verify_roundtrip<P: ParamSet>() {
        let iv = Block::from_u64(1, 2);
        let com = commit::<P>(Block::from_u64(3, 4), iv);
        let mut opening = vec![0u8; P::OPEN_BYTES];
        let mut delta = [0u8; 16];
        let mut found = 0;
        for t in 0..100u8 {
            for (i, b) in delta.iter_mut().enumerate().take(15) {
                *b = t.wrapping_mul(37).wrapping_add((i as u8).wrapping_mul(101)) ^ (i as u8);
            }
            if !open::<P>(&com, &delta, &mut opening) {
                continue;
            }
            found += 1;
            let v = verify::<P>(iv, &opening, &delta).unwrap();
            assert_eq!(hash_hashed_leaves::<P>(&v.hashed), hash_hashed_leaves::<P>(&com.hashed));
            for vec in 0..P::TAU {
                for leaf in 0..1 << P::tree_k(vec) {
                    if leaf != v.delta_i[vec] {
                        assert_eq!(v.tree[leaf_pos::<P>(vec, leaf)], com.tree[leaf_pos::<P>(vec, leaf)]);
                    }
                }
            }
        }
        assert!(found > 0);
    }

    #[test]
    fn open_verify_roundtrip_128f() {
        open_verify_roundtrip::<Em128f>();
    }

    #[test]
    fn open_verify_roundtrip_128s() {
        open_verify_roundtrip::<Em128s>();
    }
}
