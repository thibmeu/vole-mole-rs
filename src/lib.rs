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

//! Post-quantum anonymous credentials from the [UOV] signature scheme and the VOLE-in-the-Head
//! (VOLEitH) proof system of [FAEST].
//!
//! - [`ihat`]: [VOLE-IHAT], an issuer-hiding anonymous token. Like a blind signature, except that
//!   redemption also hides the issuer among an anonymity set.
//! - [`act`]: [VOLE-ACT], an anonymous credit token. The token carries a balance across spends,
//!   which the issuer updates without learning it.
//! - [`at`]: VOLE-AT, an anonymous token from the [PomFRIT] blind signature. Each token is redeemed
//!   once, and redemption isn't bound to a challenge.
//!
//! [UOV]: https://csrc.nist.gov/csrc/media/Projects/pqc-dig-sig/documents/UOV_Specification_R3.pdf
//! [FAEST]: https://faest.info
//! [PomFRIT]: https://ia.cr/2026/109
//! [VOLE-IHAT]: https://moderation-of-unlinkable-endorsements.github.io/internet-drafts/draft-authors-mole-vole-ihat.html
//! [VOLE-ACT]: https://moderation-of-unlinkable-endorsements.github.io/internet-drafts/draft-authors-mole-vole-act.html

// `Block::from_u128_const`, `as_bytes`/`as_bytes_mut`, and NEON `reduce` assume little-endian layout.
#[cfg(not(target_endian = "little"))]
compile_error!("vole-mole requires a little-endian target");

pub mod act;
pub mod at;
mod circuit;
pub mod ihat;
#[cfg(test)]
mod kat;
mod keypair;
pub(crate) mod uov;
pub(crate) mod voleith;

pub(crate) fn read_array<const K: usize>(bytes: &mut &[u8]) -> [u8; K] {
    let (head, tail) = bytes.split_at(K);
    *bytes = tail;
    head.try_into().unwrap()
}

pub(crate) fn write_slice(dst: &mut &mut [u8], src: &[u8]) {
    let (head, tail) = core::mem::take(dst).split_at_mut(src.len());
    head.copy_from_slice(src);
    *dst = tail;
}
