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

//! The key types of each protocol, which wrap UOV keys so that a key can only be used with one
//! protocol.

/// Define `ISSUE_KEY_BYTES`, `VERIFY_KEY_BYTES`, `IssueKey` and `VerifyKey` for a protocol whose
/// key holder is called `$holder`, including its article (e.g. "An Anchor").
macro_rules! define_keypair {
    ($holder:literal) => {
        /// Length of an encoded issuance key.
        pub const ISSUE_KEY_BYTES: usize = $crate::uov::SECRET_KEY_BYTES;
        /// Length of an encoded verification key.
        pub const VERIFY_KEY_BYTES: usize = $crate::uov::PUBLIC_KEY_BYTES;

        #[doc = concat!($holder, "'s secret issuance key, alongside its verification key.")]
        ///
        /// The encoded issuance key is [`ISSUE_KEY_BYTES`] bytes, which must be uniformly random,
        /// from a cryptographically secure random number generator. Store them securely. Before the
        /// key can be used, it must be expanded with [`IssueKey::new`], which is relatively
        /// expensive, so keep the expanded key for the lifetime of the process.
        ///
        /// Use different keys for different deployments.
        pub struct IssueKey {
            sk: $crate::uov::SecretKey,
            pk: VerifyKey,
        }

        impl IssueKey {
            /// Expand the key pair from the encoded issuance key.
            pub fn new(bytes: &[u8; ISSUE_KEY_BYTES]) -> Self {
                let (sk, pk) = $crate::uov::key_pair(bytes);
                Self { sk, pk: VerifyKey(pk) }
            }

            /// Generate a fresh key pair from a cryptographically secure random number generator.
            ///
            /// This produces an ephemeral key pair in memory; if you need to persist the issuance
            /// key, sample [`ISSUE_KEY_BYTES`] random bytes yourself and pass them to
            /// [`IssueKey::new`].
            pub fn generate(rng: &mut (impl rand_core::CryptoRng + ?Sized)) -> Self {
                let mut bytes = [0u8; ISSUE_KEY_BYTES];
                rand_core::Rng::fill_bytes(rng, &mut bytes);
                let sk = Self::new(&bytes);
                zeroize::Zeroize::zeroize(&mut bytes);
                sk
            }

            /// The corresponding verification key.
            pub fn verify_key(&self) -> &VerifyKey {
                &self.pk
            }

            pub(crate) fn derive_preimage(
                &self,
                target: &$crate::uov::Target,
            ) -> Result<$crate::uov::Preimage, $crate::uov::Error> {
                self.sk.derive_preimage(&self.pk.0, target)
            }
        }

        impl core::fmt::Debug for IssueKey {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.debug_struct("IssueKey").finish_non_exhaustive()
            }
        }

        #[doc = concat!($holder, "'s verification key. This is the UOV public key.")]
        ///
        /// The encoded verification key is [`VERIFY_KEY_BYTES`] (46,591) bytes. Before it can be
        /// used, it must be expanded with [`VerifyKey::new`], which is relatively expensive, so
        /// cache the expanded key across requests rather than expanding it per request.
        pub struct VerifyKey($crate::uov::PublicKey);

        impl core::fmt::Debug for VerifyKey {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.debug_struct("VerifyKey").finish_non_exhaustive()
            }
        }

        impl PartialEq for VerifyKey {
            fn eq(&self, other: &Self) -> bool {
                self.0.digest() == other.0.digest() && self.as_bytes() == other.as_bytes()
            }
        }

        impl Eq for VerifyKey {}

        impl core::hash::Hash for VerifyKey {
            fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
                core::hash::Hash::hash(self.0.digest(), state);
            }
        }

        impl VerifyKey {
            /// Expand the encoded verification key.
            ///
            /// Key expansion is relatively expensive; callers should cache the expanded
            /// [`VerifyKey`] and reuse it across requests rather than expanding per request.
            pub fn new(bytes: &[u8; VERIFY_KEY_BYTES]) -> Self {
                Self($crate::uov::PublicKey::new(bytes))
            }

            /// The encoded verification key.
            pub fn as_bytes(&self) -> &[u8; VERIFY_KEY_BYTES] {
                self.0.bytes()
            }

            pub(crate) fn uov(&self) -> &$crate::uov::PublicKey {
                &self.0
            }
        }
    };
}

pub(crate) use define_keypair;
