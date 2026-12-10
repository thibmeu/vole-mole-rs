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

//! UOV OV(256,119,45) with compressed public keys (pqov's `uov-Ip-pkc`).
//!
//! A port of the parts of pqov used by `src/uov/uov.cpp`: key generation from a seed, public key
//! expansion, preimage derivation (`ov_derive_preimage`), and constant-time evaluation of the
//! public map (`ov_publicmap_ct`). Outputs are byte-identical to pqov.
//!
//! [`SecretKey::derive_preimage`] signs whatever target it's given, so it's a building block for
//! the protocols in this crate, not a signing API. The protocols wrap these keys in their own key
//! types, so that a key can only be used with one protocol.

#![allow(clippy::needless_range_loop)]

mod backend;
mod keygen;
mod map;
mod preimage;
mod symmetric;

use backend::*;
use keygen::*;
use map::*;
use preimage::*;
pub(crate) use symmetric::shake256;
use symmetric::*;
use zeroize::{Zeroize, ZeroizeOnDrop};

/// Number of variables (preimage length).
pub const N: usize = 119;
/// Number of equations (target length).
pub const M: usize = 45;
/// Number of vinegar variables. The last `M` variables are the oil variables.
pub const V: usize = N - M;

pub const SECRET_KEY_BYTES: usize = 32;
pub const PUBLIC_KEY_BYTES: usize = PK_SEED_BYTES + P3_BYTES;
/// Size of the expanded public map: `M` coefficients for each monomial x_i * x_j with i <= j.
pub const EXPANDED_PUBLIC_KEY_BYTES: usize = M * N * (N + 1) / 2;
pub const PUBLIC_KEY_DIGEST_BYTES: usize = 32;

pub type Target = [u8; M];
pub type Preimage = [u8; N];

const O: usize = M;
const PK_SEED_BYTES: usize = 16;
const P1_BYTES: usize = M * V * (V + 1) / 2;
const P2_BYTES: usize = M * V * O;
const P3_BYTES: usize = M * O * (O + 1) / 2;
const MAX_ATTEMPT_VINEGAR: usize = 256;
const PREIMAGE_DST: &[u8] = b"pqov-derive-preimage";

const _: () = assert!(PUBLIC_KEY_BYTES == 46591);
const _: () = assert!(EXPANDED_PUBLIC_KEY_BYTES == P1_BYTES + P2_BYTES + P3_BYTES);

/// Key generation or preimage derivation failed.
#[derive(Debug)]
pub struct Error;

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("UOV operation failed")
    }
}

impl std::error::Error for Error {}

/// An expanded secret key.
pub struct SecretKey {
    sk_seed: [u8; SECRET_KEY_BYTES],
    /// The secret oil space, column-major: column j (oil variable j) is `o[j * V..(j + 1) * V]`.
    o: Box<[u8; V * O]>,
    /// S = (P1 + P1^T) O + P2, in the layout of P2.
    s: Box<[u8]>,
}

impl Drop for SecretKey {
    fn drop(&mut self) {
        self.sk_seed.zeroize();
        self.o[..].zeroize();
        self.s[..].zeroize();
    }
}

impl ZeroizeOnDrop for SecretKey {}

/// Expand the key pair from the compact secret key (pqov's `generate_keypair_pkc`).
pub fn key_pair(bytes: &[u8; SECRET_KEY_BYTES]) -> (SecretKey, PublicKey) {
    keygen::<Native>(bytes)
}

impl SecretKey {
    /// Derive the preimage of the given target under the key pair's public key `pk`, i.e.,
    /// P(preimage) = target, where P is the public map (pqov's `ov_derive_preimage`).
    ///
    /// WARNING: This can be used to construct a UOV signature for any message. The secret key must
    /// not be reused for applications that require full UOV signatures.
    pub fn derive_preimage(&self, pk: &PublicKey, target: &Target) -> Result<Preimage, Error> {
        derive_preimage::<Native>(self, pk, target)
    }
}

/// An expanded public key.
pub struct PublicKey {
    bytes: Box<[u8; PUBLIC_KEY_BYTES]>,
    expanded: Box<[u8]>,
    digest: [u8; PUBLIC_KEY_DIGEST_BYTES],
}

impl PublicKey {
    /// Expand the compressed public key (pqov's `expand_pk`).
    pub fn new(bytes: &[u8; PUBLIC_KEY_BYTES]) -> Self {
        let mut expanded = vec![0u8; EXPANDED_PUBLIC_KEY_BYTES].into_boxed_slice();
        let seed: &[u8; PK_SEED_BYTES] = bytes[..PK_SEED_BYTES].try_into().unwrap();
        expand_p1p2(seed, &mut expanded[..P1_BYTES + P2_BYTES]);
        expanded[P1_BYTES + P2_BYTES..].copy_from_slice(&bytes[PK_SEED_BYTES..]);
        let mut digest = [0u8; PUBLIC_KEY_DIGEST_BYTES];
        shake256(&[bytes], &mut digest);
        Self { bytes: bytes.to_vec().into_boxed_slice().try_into().unwrap(), expanded, digest }
    }

    /// The compressed public key.
    pub fn bytes(&self) -> &[u8; PUBLIC_KEY_BYTES] {
        &self.bytes
    }

    /// Evaluate the public map P at `preimage` in constant time (pqov's `ov_publicmap_ct`).
    pub fn eval(&self, preimage: &Preimage) -> Target {
        eval::<Native>(&self.expanded, preimage)
    }

    /// The expanded public map in pqov's layout (see [`for_each_monomial`]).
    pub fn expanded(&self) -> &[u8] {
        &self.expanded
    }

    /// A digest of the compressed public key (SHAKE256), which identifies the key.
    pub fn digest(&self) -> &[u8; PUBLIC_KEY_DIGEST_BYTES] {
        &self.digest
    }
}

/// Call `f(i, j, coeffs)` for each monomial x_i * x_j (i <= j) of the public map P, where `coeffs`
/// holds the coefficients of the monomial in each of the M components of P.
///
/// Monomials are visited in increasing order of i. The expanded public map is laid out as three
/// blocks, stored one after the other and each row by row: P1 (vinegar x vinegar, upper
/// triangular), P2 (vinegar x oil), and P3 (oil x oil, upper triangular).
pub fn for_each_monomial(pk: &[u8], mut f: impl FnMut(usize, usize, &[u8; M])) {
    assert_eq!(pk.len(), EXPANDED_PUBLIC_KEY_BYTES);
    let coeffs = |off: usize| -> &[u8; M] { pk[off..off + M].try_into().unwrap() };
    let mut p1 = 0;
    let mut p2 = P1_BYTES;
    let mut p3 = P1_BYTES + P2_BYTES;
    for i in 0..V {
        for j in i..V {
            f(i, j, coeffs(p1));
            p1 += M;
        }
        for j in V..N {
            f(i, j, coeffs(p2));
            p2 += M;
        }
    }
    for i in V..N {
        for j in i..N {
            f(i, j, coeffs(p3));
            p3 += M;
        }
    }
}

// Layout helpers.

/// Offset of the coefficients of x_i x_j (i <= j < V) in P1.
const fn p1_off(i: usize, j: usize) -> usize {
    M * (i * (2 * V - i + 1) / 2 + (j - i))
}

/// Offset of the coefficients of x_i x_{V+j} in P2 (relative to the start of P2).
const fn p2_off(i: usize, j: usize) -> usize {
    M * (i * O + j)
}

/// Offset of the coefficients of x_{V+a} x_{V+b} (a <= b) in P3 (relative to the start of P3).
const fn p3_off(a: usize, b: usize) -> usize {
    M * (a * (2 * O - a + 1) / 2 + (b - a))
}

#[cfg(test)]
mod tests;
