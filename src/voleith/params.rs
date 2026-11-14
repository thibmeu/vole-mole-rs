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

//! The VOLEitH parameter sets, and the proof layout for a parameter set and witness length.

use std::sync::OnceLock;

use crate::voleith::bavc::HASH_LEN;
use crate::voleith::crt::Crt;
use crate::voleith::crt_tables::{em128f, em128s};

/// Maximum QuickSilver degree of a relation.
pub const MAX_QS_DEGREE: usize = 9;
/// Number of masks for the VOLE check.
pub const VOLE_CHECK_MASKS: usize = 4;
/// Number of CRT multiplication gates (the same for every parameter set).
pub const N_MULT: usize = 312;
pub const N_MULT_BYTES: usize = N_MULT.div_ceil(8);
pub const VOLE_CHECK_PROOF_BYTES: usize = 64;
pub const VOLE_CHECK_CHALLENGE_BYTES: usize = 8 * 16 + 8;
pub const QS_CHALLENGE_BYTES: usize = 3 * 16 + 8;
pub const COMMIT_CHECK_BYTES: usize = 32;

/// A FAEST v3 VOLEitH parameter set at the 128-bit security level, with CRT VOLE masks.
///
/// Delta is split among `TAU` small VOLEs (trees): the first `NUM_MAX_K` of them take `MIN_K + 1`
/// bits of Delta each, and the rest take `MIN_K` bits each.
pub trait ParamSet: 'static {
    /// Number of small VOLEs (trees).
    const TAU: usize;
    /// Number of bits of Delta. The remaining `128 - DELTA_BITS` are zero (grinding).
    const DELTA_BITS: usize;
    /// Maximum number of tree nodes revealed when opening the vector commitment.
    const T_OPEN: usize;

    /// Depth of the shorter trees.
    const MIN_K: usize = Self::DELTA_BITS / Self::TAU;
    /// Number of trees with depth `MIN_K + 1`.
    const NUM_MAX_K: usize = Self::DELTA_BITS % Self::TAU;
    /// Depth of the deepest tree.
    const MAX_USED_K: usize = Self::MIN_K + (Self::NUM_MAX_K > 0) as usize;
    /// Total number of leaves.
    const COMMIT_LEAVES: usize =
        (Self::NUM_MAX_K << (Self::MIN_K + 1)) + ((Self::TAU - Self::NUM_MAX_K) << Self::MIN_K);
    /// Size of the opening of the vector commitment.
    const OPEN_BYTES: usize = Self::TAU * HASH_LEN + Self::T_OPEN * 16;

    /// The CRT tables and the lookup tables built from them.
    fn crt() -> &'static Crt;

    /// Depth of tree `i`.
    #[inline(always)]
    fn tree_k(i: usize) -> usize {
        Self::MIN_K + (i < Self::NUM_MAX_K) as usize
    }

    /// First column (Delta bit) of tree `i`.
    #[inline(always)]
    fn tree_col(i: usize) -> usize {
        i * Self::MIN_K + i.min(Self::NUM_MAX_K)
    }
}

/// FAEST-EM-128f: faster proving and verification, larger proofs.
#[derive(Clone, Copy, Debug)]
pub struct Em128f;

/// FAEST-EM-128s: smaller proofs, slower proving and verification.
#[derive(Clone, Copy, Debug)]
pub struct Em128s;

impl ParamSet for Em128f {
    const TAU: usize = 17;
    const DELTA_BITS: usize = 120;
    const T_OPEN: usize = 105;

    fn crt() -> &'static Crt {
        static T: OnceLock<Crt> = OnceLock::new();
        T.get_or_init(|| Crt::new(&em128f::TABLES))
    }
}

impl ParamSet for Em128s {
    const TAU: usize = 11;
    const DELTA_BITS: usize = 121;
    const T_OPEN: usize = 103;

    fn crt() -> &'static Crt {
        static T: OnceLock<Crt> = OnceLock::new();
        T.get_or_init(|| Crt::new(&em128s::TABLES))
    }
}

const _: () = {
    assert!(em128f::TAU == Em128f::TAU && em128f::DELTA_BITS == Em128f::DELTA_BITS && em128f::N_MULT == N_MULT);
    assert!(em128s::TAU == Em128s::TAU && em128s::DELTA_BITS == Em128s::DELTA_BITS && em128s::N_MULT == N_MULT);
};

/// The layout of a proof for a parameter set, witness length, and QuickSilver degree.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub witness_bytes: usize,
    pub qs_degree: usize,
    pub witness_rows: usize,
    /// Rows corrected across trees (witness bits, plus 128 separate CRT label rows when
    /// `reuse_crt_witness` is `false`).
    pub corr_rows: usize,
    pub corr_bytes: usize,
    /// Row offset of the 128 CRT label rows in each VOLE column (`0` when reusing the witness
    /// prefix, `witness_rows` when using separate label rows).
    pub label_row_offset: usize,
    /// Length of a VOLE column in blocks.
    pub col_blocks: usize,
    /// Bytes of each small VOLE beyond the corrected rows.
    pub extra_bytes: usize,

    pub off_corrections: usize,
    pub off_cmult: usize,
    pub off_vole_check: usize,
    pub off_correction: usize,
    pub off_qs_proof: usize,
    pub off_open: usize,
    pub off_delta: usize,
    pub off_iv_pre: usize,
    pub off_ctr: usize,
    pub proof_bytes: usize,
}

/// Number of CRT VOLE masks: `qs_degree - 1` for QuickSilver plus 4 for the VOLE check.
const fn crt_num_masks(qs_degree: usize) -> usize {
    qs_degree - 1 + VOLE_CHECK_MASKS
}

impl Layout {
    /// Number of CRT VOLE masks: `qs_degree - 1` for QuickSilver plus 4 for the VOLE check.
    pub const fn n_mask(&self) -> usize {
        crt_num_masks(self.qs_degree)
    }

    pub const fn new<P: ParamSet>(witness_bytes: usize, reuse_crt_witness: bool, qs_degree: usize) -> Layout {
        assert!(2 <= qs_degree && qs_degree <= MAX_QS_DEGREE, "unsupported QuickSilver degree");
        let n_mask = crt_num_masks(qs_degree);
        assert!((128 - P::DELTA_BITS) * n_mask <= 128);
        if reuse_crt_witness {
            assert!(
                witness_bytes >= 16,
                "REUSE_CRT_WITNESS requires at least 16 witness bytes for the 128 CRT label rows"
            );
        }
        let witness_rows = witness_bytes * 8;
        let label_bytes = if reuse_crt_witness { 0 } else { 16 };
        let label_row_offset = if reuse_crt_witness { 0 } else { witness_rows };
        let corr_bytes = witness_bytes + label_bytes;
        let corr_rows = corr_bytes * 8;
        let vole_rows = corr_rows + n_mask * P::MAX_USED_K;
        let rows_padded = vole_rows.div_ceil(256) * 256;
        let col_blocks = rows_padded / 128;
        let extra_bytes = vole_rows.div_ceil(8) - corr_bytes;

        let off_corrections = 0;
        let off_cmult = off_corrections + corr_bytes * (P::TAU - 1);
        let off_vole_check = off_cmult + n_mask * N_MULT_BYTES;
        let off_correction = off_vole_check + VOLE_CHECK_PROOF_BYTES;
        let off_qs_proof = off_correction + witness_bytes;
        let off_open = off_qs_proof + (qs_degree - 1) * 16;
        let off_delta = off_open + P::OPEN_BYTES;
        let off_iv_pre = off_delta + 16;
        let off_ctr = off_iv_pre + 16;
        let proof_bytes = off_ctr + 4;
        Layout {
            witness_bytes,
            qs_degree,
            witness_rows,
            corr_rows,
            corr_bytes,
            label_row_offset,
            col_blocks,
            extra_bytes,
            off_corrections,
            off_cmult,
            off_vole_check,
            off_correction,
            off_qs_proof,
            off_open,
            off_delta,
            off_iv_pre,
            off_ctr,
            proof_bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn tree_shapes() {
        // FAEST-EM-128f: one tree of depth 8, then 16 of depth 7.
        assert_eq!((Em128f::tree_k(0), Em128f::tree_col(0)), (8, 0));
        for i in 1..17 {
            assert_eq!((Em128f::tree_k(i), Em128f::tree_col(i)), (7, 8 + 7 * (i - 1)));
        }
        assert_eq!((Em128f::MAX_USED_K, Em128f::COMMIT_LEAVES), (8, 2304));
        // FAEST-EM-128s: 11 trees of depth 11.
        for i in 0..11 {
            assert_eq!((Em128s::tree_k(i), Em128s::tree_col(i)), (11, 11 * i));
        }
        assert_eq!((Em128s::MAX_USED_K, Em128s::COMMIT_LEAVES), (11, 11 * 2048));
    }

    #[test]
    #[should_panic(expected = "REUSE_CRT_WITNESS requires at least 16 witness bytes")]
    fn reuse_requires_16_bytes() {
        let _ = Layout::new::<Em128f>(15, true, MAX_QS_DEGREE);
    }

    #[test]
    fn separate_label_rows_layout() {
        for wit in [1, 8, 16, 19, 343, 847] {
            let sep_f = Layout::new::<Em128f>(wit, false, MAX_QS_DEGREE);
            assert_eq!(sep_f.witness_rows, wit * 8);
            assert_eq!(sep_f.corr_bytes, wit + 16);
            assert_eq!(sep_f.corr_rows, (wit + 16) * 8);
            assert_eq!(sep_f.label_row_offset, wit * 8);
            assert_eq!(sep_f.off_qs_proof - sep_f.off_correction, wit);
            let sep_s = Layout::new::<Em128s>(wit, false, MAX_QS_DEGREE);
            assert_eq!(sep_s.witness_rows, wit * 8);
            assert_eq!(sep_s.corr_bytes, wit + 16);
            assert_eq!(sep_s.corr_rows, (wit + 16) * 8);
            assert_eq!(sep_s.label_row_offset, wit * 8);
            assert_eq!(sep_s.off_qs_proof - sep_s.off_correction, wit);
            if wit >= 16 {
                let reuse_f = Layout::new::<Em128f>(wit, true, MAX_QS_DEGREE);
                assert_eq!(reuse_f.label_row_offset, 0);
                assert_eq!(sep_f.proof_bytes - reuse_f.proof_bytes, (Em128f::TAU - 1) * 16);
                assert_eq!(sep_f.proof_bytes - reuse_f.proof_bytes, 256);

                let reuse_s = Layout::new::<Em128s>(wit, true, MAX_QS_DEGREE);
                assert_eq!(reuse_s.label_row_offset, 0);
                assert_eq!(sep_s.proof_bytes - reuse_s.proof_bytes, (Em128s::TAU - 1) * 16);
                assert_eq!(sep_s.proof_bytes - reuse_s.proof_bytes, 160);
            }
        }
    }
}
