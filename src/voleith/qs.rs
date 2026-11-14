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

//! QuickSilver over GF(2^128), generic over prover and verifier so that each relation's constraints
//! are written once.
//!
//! A committed value of degree d is a polynomial p(X) of degree d whose top coefficient is the
//! value. The prover holds the coefficients; the verifier holds p(Delta). Committed bits are kept
//! separately: the prover holds the d lower coefficients and the bit, which makes products of bits
//! cheaper. Output degrees are explicit const parameters, and must equal the sum of the input
//! degrees (or exceed the input degree, for lifts).

use crate::voleith::block::Block;
use crate::voleith::gf128::{EMBED_BASIS, HashKey, Wide, mul};
use crate::voleith::params::MAX_QS_DEGREE;

pub trait Qs {
    type Bit<const D: usize>: Copy;
    type Val<const D: usize>: Copy;

    fn witness_bit(&self, i: usize) -> Self::Bit<1>;
    fn bit_const<const D: usize>(&self, b: bool) -> Self::Bit<D>;
    fn bit_add<const D: usize>(&self, a: &Self::Bit<D>, b: &Self::Bit<D>) -> Self::Bit<D>;
    fn bit_add_one<const D: usize>(&self, a: &Self::Bit<D>) -> Self::Bit<D>;
    fn bit_lift<const D: usize, const E: usize>(&self, a: &Self::Bit<D>) -> Self::Bit<E>;
    fn bit_mul<const A: usize, const B: usize, const C: usize>(
        &self,
        a: &Self::Bit<A>,
        b: &Self::Bit<B>,
    ) -> Self::Bit<C>;
    fn bit_to_val<const D: usize>(&self, a: &Self::Bit<D>) -> Self::Val<D>;
    fn bit_val_mul<const A: usize, const B: usize, const C: usize>(
        &self,
        a: &Self::Bit<A>,
        b: &Self::Val<B>,
    ) -> Self::Val<C>;

    fn val_const<const D: usize>(&self, c: Block) -> Self::Val<D>;
    fn val_add<const D: usize>(&self, a: &Self::Val<D>, b: &Self::Val<D>) -> Self::Val<D>;
    fn val_lift<const D: usize, const E: usize>(&self, a: &Self::Val<D>) -> Self::Val<E>;
    fn val_mul<const A: usize, const B: usize, const C: usize>(
        &self,
        a: &Self::Val<A>,
        b: &Self::Val<B>,
    ) -> Self::Val<C>;
    /// Multiply by a public constant.
    fn val_scale<const D: usize>(&self, c: Block, a: &Self::Val<D>) -> Self::Val<D>;

    /// A sum of public multiples of values, reduced once at the end: `acc_finish` of
    /// `acc_add_scaled(c_i, a_i)` over all i equals the sum of `val_scale(c_i, a_i)`.
    type Acc<const D: usize>: Copy;
    fn acc_zero<const D: usize>(&self) -> Self::Acc<D>;
    fn acc_add_scaled<const D: usize>(&self, acc: &mut Self::Acc<D>, c: Block, a: &Self::Val<D>);
    fn acc_finish<const D: usize>(&self, acc: &Self::Acc<D>) -> Self::Val<D>;

    /// Combine 8 bits into an element of the GF(256) subfield, bit j being the coefficient of x^j.
    fn combine8<const D: usize>(&self, bits: &[Self::Bit<D>; 8]) -> Self::Val<D>;

    /// Add the constraint x = 0.
    fn add_constraint<const D: usize>(&mut self, x: &Self::Val<D>);

    /// Load witness bits 8i..8i+8 and combine them.
    fn witness_byte(&self, i: usize) -> Self::Val<1> {
        let bits: [Self::Bit<1>; 8] = core::array::from_fn(|j| self.witness_bit(8 * i + j));
        self.combine8(&bits)
    }

    /// Add the constraint x (x + 1) = 0.
    fn add_bit_constraint(&mut self, x: &Self::Bit<1>) {
        let y = self.bit_add_one(x);
        let p = self.bit_mul::<1, 1, 2>(x, &y);
        let v = self.bit_to_val(&p);
        self.add_constraint(&v);
    }
}

/// Polynomial hashes of up to N coefficient streams under two keys, sharing positions. Only the
/// first `num_streams` streams are hashed, where `num_streams` is passed to [`Hashers::next`] and
/// [`Hashers::finalize`]; the rest stay zero.
struct Hashers<const N: usize> {
    k: HashKey,
    k64: HashKey,
    state: [Block; N],
    state64: [Block; N],
    buf: [[Block; 8]; N],
    used: [u8; N],
    n: usize,
}

impl<const N: usize> Hashers<N> {
    fn new(k: Block, k64: Block) -> Self {
        Hashers {
            k: HashKey::new(k),
            k64: HashKey::new(k64),
            state: [Block::ZERO; N],
            state64: [Block::ZERO; N],
            buf: [[Block::ZERO; 8]; N],
            used: [0; N],
            n: 0,
        }
    }

    #[inline(always)]
    fn set(&mut self, s: usize, x: Block) {
        self.buf[s][self.n] = x;
        self.used[s] |= 1 << self.n;
    }

    #[inline(always)]
    fn next(&mut self, num_streams: usize) {
        self.n += 1;
        if self.n == 8 {
            self.flush(8, num_streams);
            self.n = 0;
        }
    }

    #[inline(always)]
    fn flush(&mut self, r: usize, num_streams: usize) {
        debug_assert!(num_streams <= N);
        for s in 0..num_streams {
            let mut a = Wide::mul(self.state[s], self.k.pow(r));
            let mut a64 = Wide::mul(self.state64[s], self.k64.pow(r));
            let used = self.used[s];
            for j in 0..r {
                if used & (1 << j) != 0 {
                    let x = self.buf[s][j];
                    if j + 1 == r {
                        a.add(x);
                        a64.add(x);
                    } else {
                        a.add_mul(x, self.k.pow(r - 1 - j));
                        a64.add_mul(x, self.k64.pow(r - 1 - j));
                    }
                }
            }
            self.state[s] = a.reduce();
            self.state64[s] = a64.reduce();
            self.used[s] = 0;
        }
    }

    fn finalize(mut self, num_streams: usize) -> ([Block; N], [Block; N]) {
        if self.n > 0 {
            self.flush(self.n, num_streams);
        }
        (self.state, self.state64)
    }
}

/// The QuickSilver challenge: hash combination coefficients and the two hash keys.
fn parse_challenge(chal: &[u8]) -> (Block, Block, Block, Block) {
    let hc0 = Block::load(&chal[0..]);
    let hc1 = Block::load(&chal[16..]);
    let k = Block::load(&chal[32..]);
    let k64 = Block::from_u64(u64::from_le_bytes(chal[48..56].try_into().unwrap()), 0);
    (hc0, hc1, k, k64)
}

// Prover.

#[derive(Clone, Copy)]
pub struct PBit<const D: usize> {
    pub mac: [Block; D],
    /// All ones if the bit is set.
    pub v: Block,
}

#[derive(Clone, Copy)]
pub struct PVal<const D: usize> {
    /// Coefficients 0..D.
    pub c: [Block; D],
    /// Coefficient D, the value.
    pub top: Block,
}

#[derive(Clone, Copy)]
pub struct PAcc<const D: usize> {
    c: [Wide; D],
    top: Wide,
}

pub struct Prover<'a> {
    witness: &'a [u8],
    macs: &'a [Block],
    hc: [Block; 2],
    degree: usize,
    h: Hashers<MAX_QS_DEGREE>,
}

impl<'a> Prover<'a> {
    /// `degree` is the maximum degree of the constraints, between 2 and [`MAX_QS_DEGREE`].
    pub fn new(witness: &'a [u8], macs: &'a [Block], chal: &[u8], degree: usize) -> Self {
        assert!((2..=MAX_QS_DEGREE).contains(&degree));
        let (hc0, hc1, k, k64) = parse_challenge(chal);
        Prover { witness, macs, hc: [hc0, hc1], degree, h: Hashers::new(k, k64) }
    }

    /// Returns the check value and writes the proof (`degree - 1` blocks).
    pub fn prove(self, u_mask: &[Block], v_mask: &[Block], proof: &mut [u8]) -> [u8; 16] {
        let mut masks = [Block::ZERO; MAX_QS_DEGREE];
        for i in 0..self.degree - 1 {
            masks[i] ^= v_mask[i];
            masks[i + 1] = u_mask[i];
        }
        let hc = self.hc;
        let (h, h64) = self.h.finalize(self.degree);
        let mut check = [0u8; 16];
        for i in 0..self.degree {
            let mut acc = Wide::from(masks[i]);
            acc.add_mul(hc[0], h[i]);
            acc.add_mul(hc[1], h64[i]);
            let out = acc.reduce();
            if i == 0 {
                out.store(&mut check);
            } else {
                out.store(&mut proof[16 * (i - 1)..]);
            }
        }
        check
    }
}

/// out[k] = Σ_{i+j=k} a[i] b[j] for k < C.
#[inline(always)]
fn poly_mul_into<const C: usize>(a: &[Block], b: &[Block], acc: &mut [Wide; C]) {
    if !Block::HW_CLMUL && a.len() > 1 && b.len() > 1 && a.len() + b.len() - 1 <= C {
        poly_mul_karatsuba(a, b, acc);
        return;
    }
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            if i + j < C {
                acc[i + j].add_mul(x, y);
            }
        }
    }
}

/// out[k] += Σ_{i+j=k} a[i] b[j], with Karatsuba: for multiplication without a hardware
/// instruction, where trading multiplications for additions pays off. Needs
/// out.len() >= a.len() + b.len() - 1 and a, b of at most 16 coefficients.
fn poly_mul_karatsuba(a: &[Block], b: &[Block], out: &mut [Wide]) {
    let (n, m) = (a.len(), b.len());
    if n == 0 || m == 0 {
        return;
    }
    if n == 1 || m == 1 {
        for (i, &x) in a.iter().enumerate() {
            for (j, &y) in b.iter().enumerate() {
                out[i + j].add_mul(x, y);
            }
        }
        return;
    }
    if n != m {
        // Split the longer operand into pieces as long as the shorter one.
        if n < m {
            for (c, piece) in b.chunks(n).enumerate() {
                poly_mul_karatsuba(a, piece, &mut out[c * n..]);
            }
        } else {
            for (c, piece) in a.chunks(m).enumerate() {
                poly_mul_karatsuba(piece, b, &mut out[c * m..]);
            }
        }
        return;
    }
    if n == 3 {
        // Six multiplications instead of nine.
        let w = |x: Block, y: Block| Wide::mul(x, y);
        let (p0, p1, p2) = (w(a[0], b[0]), w(a[1], b[1]), w(a[2], b[2]));
        let p01 = w(a[0] ^ a[1], b[0] ^ b[1]);
        let p02 = w(a[0] ^ a[2], b[0] ^ b[2]);
        let p12 = w(a[1] ^ a[2], b[1] ^ b[2]);
        out[0].add_wide(&p0);
        for t in [&p01, &p0, &p1] {
            out[1].add_wide(t);
        }
        for t in [&p02, &p0, &p2, &p1] {
            out[2].add_wide(t);
        }
        for t in [&p12, &p1, &p2] {
            out[3].add_wide(t);
        }
        out[4].add_wide(&p2);
        return;
    }
    // a = a0 + x^h a1, with a0 of h and a1 of k >= h coefficients.
    let h = n / 2;
    let k = n - h;
    let mut sa = [Block::ZERO; 8];
    let mut sb = [Block::ZERO; 8];
    sa[..k].copy_from_slice(&a[h..]);
    sb[..k].copy_from_slice(&b[h..]);
    for i in 0..h {
        sa[i] ^= a[i];
        sb[i] ^= b[i];
    }
    let mut p0 = [Wide::zero(); 15];
    let mut p1 = [Wide::zero(); 15];
    let mut p2 = [Wide::zero(); 15];
    poly_mul_karatsuba(&a[..h], &b[..h], &mut p0);
    poly_mul_karatsuba(&a[h..], &b[h..], &mut p2);
    poly_mul_karatsuba(&sa[..k], &sb[..k], &mut p1);
    for i in 0..2 * h - 1 {
        out[i].add_wide(&p0[i]);
        out[h + i].add_wide(&p0[i]);
    }
    for i in 0..2 * k - 1 {
        out[2 * h + i].add_wide(&p2[i]);
        out[h + i].add_wide(&p2[i]);
        out[h + i].add_wide(&p1[i]);
    }
}

const ONE: Block = Block::from_u128_const(1);

impl Qs for Prover<'_> {
    type Bit<const D: usize> = PBit<D>;
    type Val<const D: usize> = PVal<D>;

    #[inline(always)]
    fn witness_bit(&self, i: usize) -> PBit<1> {
        PBit { mac: [self.macs[i]], v: Block::mask(((self.witness[i / 8] >> (i % 8)) & 1) as u64) }
    }

    #[inline(always)]
    fn bit_const<const D: usize>(&self, b: bool) -> PBit<D> {
        PBit { mac: [Block::ZERO; D], v: Block::mask(b as u64) }
    }

    #[inline(always)]
    fn bit_add<const D: usize>(&self, a: &PBit<D>, b: &PBit<D>) -> PBit<D> {
        PBit { mac: core::array::from_fn(|i| a.mac[i] ^ b.mac[i]), v: a.v ^ b.v }
    }

    #[inline(always)]
    fn bit_add_one<const D: usize>(&self, a: &PBit<D>) -> PBit<D> {
        PBit { mac: a.mac, v: a.v ^ Block::ONES }
    }

    #[inline(always)]
    fn bit_lift<const D: usize, const E: usize>(&self, a: &PBit<D>) -> PBit<E> {
        const { assert!(E >= D) };
        let s = E - D;
        PBit { mac: core::array::from_fn(|i| if i >= s { a.mac[i - s] } else { Block::ZERO }), v: a.v }
    }

    #[inline(always)]
    fn bit_mul<const A: usize, const B: usize, const C: usize>(&self, a: &PBit<A>, b: &PBit<B>) -> PBit<C> {
        const { assert!(C == A + B) };
        let mut acc = [Wide::zero(); C];
        poly_mul_into(&a.mac, &b.mac, &mut acc);
        for i in 0..A {
            acc[i + B].add(a.mac[i] & b.v);
        }
        for j in 0..B {
            acc[j + A].add(b.mac[j] & a.v);
        }
        PBit { mac: acc.map(|w| w.reduce()), v: a.v & b.v }
    }

    #[inline(always)]
    fn bit_to_val<const D: usize>(&self, a: &PBit<D>) -> PVal<D> {
        PVal { c: a.mac, top: a.v & ONE }
    }

    #[inline(always)]
    fn bit_val_mul<const A: usize, const B: usize, const C: usize>(&self, a: &PBit<A>, b: &PVal<B>) -> PVal<C> {
        const { assert!(C == A + B) };
        let mut acc = [Wide::zero(); C];
        poly_mul_into(&a.mac, &b.c, &mut acc);
        for i in 0..A {
            // a.mac[i] * b.top lands at i + B < C.
            acc[i + B].add_mul(a.mac[i], b.top);
        }
        for j in 0..B {
            acc[j + A].add(b.c[j] & a.v);
        }
        PVal { c: acc.map(|w| w.reduce()), top: b.top & a.v }
    }

    #[inline(always)]
    fn val_const<const D: usize>(&self, c: Block) -> PVal<D> {
        PVal { c: [Block::ZERO; D], top: c }
    }

    #[inline(always)]
    fn val_add<const D: usize>(&self, a: &PVal<D>, b: &PVal<D>) -> PVal<D> {
        PVal { c: core::array::from_fn(|i| a.c[i] ^ b.c[i]), top: a.top ^ b.top }
    }

    #[inline(always)]
    fn val_lift<const D: usize, const E: usize>(&self, a: &PVal<D>) -> PVal<E> {
        const { assert!(E >= D) };
        let s = E - D;
        PVal { c: core::array::from_fn(|i| if i >= s { a.c[i - s] } else { Block::ZERO }), top: a.top }
    }

    #[inline(always)]
    fn val_mul<const A: usize, const B: usize, const C: usize>(&self, a: &PVal<A>, b: &PVal<B>) -> PVal<C> {
        const { assert!(C == A + B) };
        let mut acc = [Wide::zero(); C];
        poly_mul_into(&a.c, &b.c, &mut acc);
        for i in 0..A {
            acc[i + B].add_mul(a.c[i], b.top);
        }
        for j in 0..B {
            acc[j + A].add_mul(b.c[j], a.top);
        }
        PVal { c: acc.map(|w| w.reduce()), top: mul(a.top, b.top) }
    }

    #[inline(always)]
    fn val_scale<const D: usize>(&self, c: Block, a: &PVal<D>) -> PVal<D> {
        PVal { c: a.c.map(|x| mul(c, x)), top: mul(c, a.top) }
    }

    type Acc<const D: usize> = PAcc<D>;

    #[inline(always)]
    fn acc_zero<const D: usize>(&self) -> PAcc<D> {
        PAcc { c: [Wide::zero(); D], top: Wide::zero() }
    }

    #[inline(always)]
    fn acc_add_scaled<const D: usize>(&self, acc: &mut PAcc<D>, c: Block, a: &PVal<D>) {
        for i in 0..D {
            acc.c[i].add_mul(c, a.c[i]);
        }
        acc.top.add_mul(c, a.top);
    }

    #[inline(always)]
    fn acc_finish<const D: usize>(&self, acc: &PAcc<D>) -> PVal<D> {
        PVal { c: acc.c.map(Wide::reduce), top: acc.top.reduce() }
    }

    #[inline(always)]
    fn combine8<const D: usize>(&self, bits: &[PBit<D>; 8]) -> PVal<D> {
        let c = core::array::from_fn(|i| {
            let mut acc = Wide::from(bits[0].mac[i]);
            for j in 1..8 {
                acc.add_mul(bits[j].mac[i], EMBED_BASIS[j]);
            }
            acc.reduce()
        });
        let mut top = bits[0].v & EMBED_BASIS[0];
        for j in 1..8 {
            top ^= bits[j].v & EMBED_BASIS[j];
        }
        PVal { c, top }
    }

    #[inline(always)]
    fn add_constraint<const D: usize>(&mut self, x: &PVal<D>) {
        assert!(D <= self.degree, "constraint degree exceeds the relation's QuickSilver degree");
        debug_assert!(x.top.is_zero(), "unsatisfied constraint");
        let s = self.degree - D;
        for i in 0..D {
            self.h.set(s + i, x.c[i]);
        }
        self.h.next(self.degree);
    }
}

// Verifier.

pub struct Verifier<'a> {
    keys: &'a [Block],
    /// delta_pow[k] = Delta^k.
    delta_pow: [Block; MAX_QS_DEGREE + 1],
    hc: [Block; 2],
    degree: usize,
    h: Hashers<1>,
}

impl<'a> Verifier<'a> {
    /// `keys` are the corrected, lifted VOLE keys of the witness rows. `degree` is the maximum
    /// degree of the constraints, between 2 and [`MAX_QS_DEGREE`].
    pub fn new(keys: &'a [Block], delta: Block, chal: &[u8], degree: usize) -> Self {
        assert!((2..=MAX_QS_DEGREE).contains(&degree));
        let (hc0, hc1, k, k64) = parse_challenge(chal);
        let mut delta_pow = [ONE; MAX_QS_DEGREE + 1];
        for i in 1..=MAX_QS_DEGREE {
            delta_pow[i] = mul(delta_pow[i - 1], delta);
        }
        Verifier { keys, delta_pow, hc: [hc0, hc1], degree, h: Hashers::new(k, k64) }
    }

    pub fn verify(self, q_mask: &[Block], proof: &[u8]) -> [u8; 16] {
        let dp = self.delta_pow;
        let mut mask = Wide::from(q_mask[0]);
        for i in 1..self.degree - 1 {
            mask.add_mul(Block::load(&proof[16 * (i - 1)..]) ^ q_mask[i], dp[i]);
        }
        mask.add_mul(Block::load(&proof[16 * (self.degree - 2)..]), dp[self.degree - 1]);
        let hc = self.hc;
        let (h, h64) = self.h.finalize(1);
        mask.add_mul(hc[0], h[0]);
        mask.add_mul(hc[1], h64[0]);
        mask.reduce().to_bytes()
    }
}

impl Qs for Verifier<'_> {
    type Bit<const D: usize> = Block;
    type Val<const D: usize> = Block;

    #[inline(always)]
    fn witness_bit(&self, i: usize) -> Block {
        self.keys[i]
    }

    #[inline(always)]
    fn bit_const<const D: usize>(&self, b: bool) -> Block {
        const { assert!(D <= MAX_QS_DEGREE) };
        self.delta_pow[D] & Block::mask(b as u64)
    }

    #[inline(always)]
    fn bit_add<const D: usize>(&self, a: &Block, b: &Block) -> Block {
        *a ^ *b
    }

    #[inline(always)]
    fn bit_add_one<const D: usize>(&self, a: &Block) -> Block {
        const { assert!(D <= MAX_QS_DEGREE) };
        *a ^ self.delta_pow[D]
    }

    #[inline(always)]
    fn bit_lift<const D: usize, const E: usize>(&self, a: &Block) -> Block {
        const { assert!(E >= D && E - D <= MAX_QS_DEGREE) };
        if E == D { *a } else { mul(*a, self.delta_pow[E - D]) }
    }

    #[inline(always)]
    fn bit_mul<const A: usize, const B: usize, const C: usize>(&self, a: &Block, b: &Block) -> Block {
        const { assert!(C == A + B) };
        mul(*a, *b)
    }

    #[inline(always)]
    fn bit_to_val<const D: usize>(&self, a: &Block) -> Block {
        *a
    }

    #[inline(always)]
    fn bit_val_mul<const A: usize, const B: usize, const C: usize>(&self, a: &Block, b: &Block) -> Block {
        const { assert!(C == A + B) };
        mul(*a, *b)
    }

    #[inline(always)]
    fn val_const<const D: usize>(&self, c: Block) -> Block {
        const { assert!(D <= MAX_QS_DEGREE) };
        if D == 0 { c } else { mul(c, self.delta_pow[D]) }
    }

    #[inline(always)]
    fn val_add<const D: usize>(&self, a: &Block, b: &Block) -> Block {
        *a ^ *b
    }

    #[inline(always)]
    fn val_lift<const D: usize, const E: usize>(&self, a: &Block) -> Block {
        const { assert!(E >= D && E - D <= MAX_QS_DEGREE) };
        if E == D { *a } else { mul(*a, self.delta_pow[E - D]) }
    }

    #[inline(always)]
    fn val_mul<const A: usize, const B: usize, const C: usize>(&self, a: &Block, b: &Block) -> Block {
        const { assert!(C == A + B) };
        mul(*a, *b)
    }

    #[inline(always)]
    fn val_scale<const D: usize>(&self, c: Block, a: &Block) -> Block {
        mul(c, *a)
    }

    type Acc<const D: usize> = Wide;

    #[inline(always)]
    fn acc_zero<const D: usize>(&self) -> Wide {
        Wide::zero()
    }

    #[inline(always)]
    fn acc_add_scaled<const D: usize>(&self, acc: &mut Wide, c: Block, a: &Block) {
        acc.add_mul(c, *a);
    }

    #[inline(always)]
    fn acc_finish<const D: usize>(&self, acc: &Wide) -> Block {
        acc.reduce()
    }

    #[inline(always)]
    fn combine8<const D: usize>(&self, bits: &[Block; 8]) -> Block {
        let mut acc = Wide::from(bits[0]);
        for j in 1..8 {
            acc.add_mul(bits[j], EMBED_BASIS[j]);
        }
        acc.reduce()
    }

    #[inline(always)]
    fn add_constraint<const D: usize>(&mut self, x: &Block) {
        assert!(D <= self.degree, "constraint degree exceeds the relation's QuickSilver degree");
        let y = if D == self.degree { *x } else { mul(*x, self.delta_pow[self.degree - D]) };
        self.h.set(0, y);
        self.h.next(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn karatsuba_matches_schoolbook() {
        let mut x = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128;
        let mut next = || {
            x = x.rotate_left(29) ^ (x >> 7) ^ 0x9e37_79b9_7f4a_7c15;
            Block::from_u128(x)
        };
        for n in 1..=16 {
            for m in 1..=16 {
                if n > 9 && m > 9 && n != m {
                    continue;
                }
                let a: Vec<Block> = (0..n).map(|_| next()).collect();
                let b: Vec<Block> = (0..m).map(|_| next()).collect();
                let mut want = vec![Wide::zero(); n + m];
                for i in 0..n {
                    for j in 0..m {
                        want[i + j].add_mul(a[i], b[j]);
                    }
                }
                let mut got = vec![Wide::zero(); n + m];
                poly_mul_karatsuba(&a, &b, &mut got);
                for k in 0..n + m {
                    assert_eq!(got[k].reduce(), want[k].reduce(), "{n}x{m} coefficient {k}");
                }
            }
        }
    }
}
