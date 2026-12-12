//! Authenticated $\mathbb{F}_{2^{128}}$ VOLE/GHASH primitives, degree-2 QuickSilver
//! multiplicative-triple verification, and malicious-sender-secure ($\tau = 3$)
//! QS-2-bound authenticated OLE-GHASH for TLS 1.3 AES-128-GCM.
//!
//! # Bit-Ordering & Field Isomorphism
//!
//! - **NIST SP 800-38D (AES-128-GCM GHASH)**: A 16-byte block `b: [u8; 16]` encodes the
//!   polynomial $\sum_{k=0}^{127} x_k X^k \pmod{X^{128} + X^7 + X^2 + X + 1}$, where
//!   $x_k = (b[k/8] \gg (7 - (k \bmod 8))) \& 1$ (MSB of `b[0]` is $X^0$, LSB of `b[15]`
//!   is $X^{127}$).
//! - **`mpz_core::Block::gfmul`**: Reduces modulo the same polynomial $X^{128} + X^7 + X^2 + X + 1$,
//!   with `Block::MONOMIAL[k]` equal to $X^k$ at bit `k` of `u128::from_le_bytes(block.0)`,
//!   i.e., coefficient of $X^k$ is $(c[k/8] \gg (k \bmod 8)) \& 1$.
//! - **Isomorphism**: Mapping NIST GHASH bytes `b` into `Block` is **per-byte bit reversal**
//!   (`b.map(u8::reverse_bits)`), NOT `Block::reverse_bits()` (which reverses both byte order
//!   and bit order). Equivalently, `u128::from_be_bytes(b).reverse_bits().to_le_bytes()`.
//! - **`mpz_memory_core::binary::U8` / `Array<U8, 16>`**: Stores `[u8; 16]` via `into_iter_lsb0()`,
//!   i.e., byte `q = 0..16` in order, and within each byte bit `bit_lsb = 0..8` from LSB to MSB.
//!   Thus bit `k = 8*q + r` of the GHASH polynomial sits at index `8*q + (7 - r) == k ^ 7` in
//!   the 128-element `Mac`/`Key` slice from `mpz_zk`.

use anyhow::{Result, bail, ensure};
use blake3::Hasher;
use mpz_core::Block;
use mpz_vm_core::memory::correlated::{Key, Mac};
use rand::RngExt;
use serde::{Deserialize, Serialize};
use subtle::{Choice, ConditionallySelectable, ConstantTimeEq};
use zeroize::{Zeroize, Zeroizing};

/// MASCOT multiplication repetition parameter ($\tau = 3$) providing 128-bit statistical
/// security against selective-failure attacks by a malicious OLE sender.
pub const MASCOT_TAU: usize = 3;

const GF128_QUAD_DOMAIN: &[u8] = b"noldor/gf128-quad-v1";
const MASCOT_EFFECTIVE_SID_DOMAIN: &[u8] = b"noldor/mascot-effective-sid-v1";
const MASCOT_TCR_DOMAIN: &[u8] = b"noldor/mascot-tcr-v1";
const MASCOT_R_DOMAIN: &[u8] = b"noldor/mascot-r-v1";
const MASCOT_CHECK_S_DOMAIN: &[u8] = b"noldor/mascot-ole-check-s/v1";

#[inline]
pub(crate) fn zeroize_block(b: &mut Block) {
    b.as_mut().zeroize();
}

/// Drop guard that runs `T`'s destructor and then overwrites every byte of its inline
/// `MaybeUninit<T>` storage with volatile zero writes.
///
/// Used for secret-bearing inline types whose pinned upstream crates do not enable
/// `ZeroizeOnDrop` (e.g., `blake3::Hasher`, `blake3::OutputReader`, `blake3::Hash`,
/// and `aes_gcm::AesGcm`'s internal `GHash`/`Polyval` subkey).
pub(crate) struct ZeroizeRawGuard<T>(std::mem::MaybeUninit<T>);

impl<T> ZeroizeRawGuard<T> {
    #[inline]
    pub(crate) fn new(val: T) -> Self {
        Self(std::mem::MaybeUninit::new(val))
    }
}

impl<T> std::ops::Deref for ZeroizeRawGuard<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        // SAFETY: `self.0` is always initialized in `Self::new` and only dropped in `Drop::drop`.
        unsafe { self.0.assume_init_ref() }
    }
}

impl<T> std::ops::DerefMut for ZeroizeRawGuard<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: `self.0` is always initialized in `Self::new` and only dropped in `Drop::drop`.
        unsafe { self.0.assume_init_mut() }
    }
}

impl<T> Drop for ZeroizeRawGuard<T> {
    fn drop(&mut self) {
        // SAFETY: Run `T`'s destructor while validly initialized, then scrub every byte of
        // the now-uninitialized `MaybeUninit<T>` storage with volatile zero writes.
        unsafe {
            self.0.assume_init_drop();
            let base = std::ptr::addr_of_mut!(self.0).cast::<u8>();
            let len = std::mem::size_of::<T>();
            let mut offset = 0usize;
            if std::mem::align_of::<T>() >= std::mem::align_of::<usize>() {
                let word_ptr = base.cast::<usize>();
                let words = len / std::mem::size_of::<usize>();
                for w in 0..words {
                    std::ptr::write_volatile(word_ptr.add(w), 0usize);
                }
                offset = words * std::mem::size_of::<usize>();
            }
            while offset < len {
                std::ptr::write_volatile(base.add(offset), 0u8);
                offset += 1;
            }
        }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

#[inline]
fn ct_block_eq(a: Block, b: Block) -> bool {
    bool::from(a.to_bytes().ct_eq(&b.to_bytes()))
}

#[inline]
fn derive_effective_sid(sid: &[u8; 32], ole_nonce: &[u8; 32]) -> [u8; 32] {
    let mut hasher = Hasher::new();
    hasher.update(MASCOT_EFFECTIVE_SID_DOMAIN);
    hasher.update(sid);
    hasher.update(ole_nonce);
    *hasher.finalize().as_bytes()
}

// ============================================================================
// 1. Field & Bit-Order Conversion Helpers
// ============================================================================

/// Converts a 16-byte NIST SP 800-38D GHASH block into the isomorphic `mpz_core::Block`
/// representation used by [`Block::gfmul`].
///
/// Performs per-byte bit reversal so GHASH bit `k` (MSB-first within each byte) aligns
/// with `Block::MONOMIAL[k]` (LSB-first within each byte, little-endian byte order).
#[inline]
pub fn bytes_to_ghash_block(bytes: &[u8; 16]) -> Block {
    Block::new(bytes.map(u8::reverse_bits))
}

/// Converts a `mpz_core::Block` in [`Block::gfmul`] representation back into a 16-byte
/// NIST SP 800-38D GHASH block (exact inverse of [`bytes_to_ghash_block`]).
#[inline]
pub fn ghash_block_to_bytes(b: Block) -> [u8; 16] {
    b.to_bytes().map(u8::reverse_bits)
}

/// Multiplies two 16-byte NIST SP 800-38D GHASH field elements in $\mathbb{F}_{2^{128}}$.
#[inline]
pub fn ghash_mul_bytes(a: &[u8; 16], b: &[u8; 16]) -> [u8; 16] {
    ghash_block_to_bytes(bytes_to_ghash_block(a).gfmul(bytes_to_ghash_block(b)))
}

/// Multiply by X in mpz's little-endian polynomial representation. A carry
/// reduces X^128 to X^7 + X^2 + X + 1 without branching on secret data.
#[inline]
fn mul_x(x: u128) -> u128 {
    (x << 1) ^ (0x87 & (x >> 127).wrapping_neg())
}

/// Evaluate sum_i element(i) * X^i in Horner order. The fixed monomials
/// need neither general field multiplications nor a permuted scratch array.
#[inline]
fn pack_monomials(element: impl Fn(usize) -> Block) -> Block {
    let packed = (0..128).rev().fold(0, |acc, i| {
        mul_x(acc) ^ u128::from_le_bytes(element(i).to_bytes())
    });
    Block::new(packed.to_le_bytes())
}

/// Packs 128 per-bit `mpz_zk` MACs for an `Array<U8, 16>` into a single $\mathbb{F}_{2^{128}}$
/// VOLE MAC in GHASH (`Block::gfmul`) representation.
///
/// Satisfies `macs_to_ghash_vole(macs) == keys_to_ghash_vole(keys) ^ bytes_to_ghash_block(&val).gfmul(delta)`.
///
/// # Panics
///
/// Panics if `macs.len() != 128`.
pub fn macs_to_ghash_vole(macs: &[Mac]) -> Block {
    assert_eq!(
        macs.len(),
        128,
        "macs_to_ghash_vole requires exactly 128 MACs, got {}",
        macs.len()
    );
    // `Array<U8, 16>` stores bytes 0..16 with each byte's bits in Lsb0 order (bit 0..7).
    // GHASH bit `k = 8*q + r` corresponds to byte `q`, bit `(7 - r)` = index `8*q + (7 - r) = k ^ 7`.
    pack_monomials(|k| *macs[k ^ 7].as_block())
}

/// Packs 128 per-bit `mpz_zk` Keys for an `Array<U8, 16>` into a single $\mathbb{F}_{2^{128}}$
/// VOLE Key in GHASH (`Block::gfmul`) representation.
///
/// Satisfies `macs_to_ghash_vole(macs) == keys_to_ghash_vole(keys) ^ bytes_to_ghash_block(&val).gfmul(delta)`.
///
/// # Panics
///
/// Panics if `keys.len() != 128`.
pub fn keys_to_ghash_vole(keys: &[Key]) -> Block {
    assert_eq!(
        keys.len(),
        128,
        "keys_to_ghash_vole requires exactly 128 keys, got {}",
        keys.len()
    );
    pack_monomials(|k| *keys[k ^ 7].as_block())
}

/// Packs 128 RCOT sender keys into a single extension-field VOLE key in $\mathbb{F}_{2^{128}}$.
#[inline]
pub fn pack_rcot_block_sender(keys: &[Block; 128]) -> Block {
    pack_monomials(|i| keys[i])
}

/// Packs 128 RCOT receiver `(choices, msgs)` into `(val, mac)` in $\mathbb{F}_{2^{128}}$
/// satisfying `mac == pack_rcot_block_sender(keys) ^ val.gfmul(delta)`.
#[inline]
pub fn pack_rcot_block_receiver(choices: &[bool; 128], msgs: &[Block; 128]) -> (Block, Block) {
    let mut bytes = [0u8; 16];
    for (i, &choice) in choices.iter().enumerate() {
        bytes[i / 8] |= u8::from(choice) << (i % 8);
    }
    let val = Block::new(bytes);
    let mac = pack_monomials(|i| msgs[i]);
    (val, mac)
}

// ============================================================================
// 2. Authenticated GF(2^128) Element Types
// ============================================================================

/// Prover's share of an IT-MAC authenticated $\mathbb{F}_{2^{128}}$ element (`mac == key ^ val * delta`).
#[derive(Clone, Copy, PartialEq)]
pub struct AuthElemProver {
    pub val: Block,
    pub mac: Block,
}

impl std::fmt::Debug for AuthElemProver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AuthElemProver")
            .field("val", &"<redacted>")
            .field("mac", &"<redacted>")
            .finish()
    }
}

/// Verifier's share of an IT-MAC authenticated $\mathbb{F}_{2^{128}}$ element (`mac == key ^ val * delta`).
#[derive(Clone, Copy, PartialEq)]
pub struct AuthElemVerifier {
    pub key: Block,
}

impl std::fmt::Debug for AuthElemVerifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AuthElemVerifier")
            .field("key", &"<redacted>")
            .finish()
    }
}

/// 32-byte degree-2 QuickSilver proof over $\mathbb{F}_{2^{128}}$ proving an arbitrary batch
/// of multiplicative triples $z_i = x_i \cdot y_i$ with zero Boolean gates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gf128QuadProof {
    pub u: [u8; 16],
    pub w: [u8; 16],
}

// ============================================================================
// 3. Degree-2 QuickSilver over GF(2^128) & Linear T_pub
// ============================================================================

#[inline]
pub(crate) fn derive_quad_chi(transcript_seed: &[u8; 32], idx: usize) -> Block {
    let mut hasher = Hasher::new();
    hasher.update(GF128_QUAD_DOMAIN);
    hasher.update(transcript_seed);
    hasher.update(&(idx as u64).to_le_bytes());
    let digest = hasher.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest.as_bytes()[..16]);
    Block::new(out)
}

/// Proves a batch of $\mathbb{F}_{2^{128}}$ multiplicative triples `(x, y, z)` satisfy `z == x * y`
/// using degree-2 QuickSilver masked by a fresh random authenticated element `mask`.
pub fn gf128_quad_prove(
    triples: &[(AuthElemProver, AuthElemProver, AuthElemProver)],
    mask: AuthElemProver,
    transcript_seed: &[u8; 32],
) -> Gf128QuadProof {
    gf128_quad_prove_iter(
        triples.iter().map(|(x, y, z)| (x, y, z)),
        mask,
        transcript_seed,
    )
}

pub(crate) fn gf128_quad_prove_iter<'a>(
    triples: impl Iterator<Item = (&'a AuthElemProver, &'a AuthElemProver, &'a AuthElemProver)>,
    mask: AuthElemProver,
    transcript_seed: &[u8; 32],
) -> Gf128QuadProof {
    let mut u = mask.mac;
    let mut w = mask.val;

    for (i, (x, y, z)) in triples.enumerate() {
        let chi = derive_quad_chi(transcript_seed, i);
        let a0 = x.mac.gfmul(y.mac);
        let a1 = x.val.gfmul(y.mac) ^ y.val.gfmul(x.mac) ^ z.mac;
        u ^= chi.gfmul(a0);
        w ^= chi.gfmul(a1);
    }

    Gf128QuadProof {
        u: u.to_bytes(),
        w: w.to_bytes(),
    }
}

/// Verifies a degree-2 QuickSilver proof over $\mathbb{F}_{2^{128}}$.
///
/// Checks `U ^ W * delta == K_mask ^ XOR_i chi_i * (K_{x_i} * K_{y_i} ^ K_{z_i} * delta)`.
pub fn gf128_quad_verify(
    triples: &[(AuthElemVerifier, AuthElemVerifier, AuthElemVerifier)],
    mask: AuthElemVerifier,
    delta: Block,
    proof: &Gf128QuadProof,
    transcript_seed: &[u8; 32],
) -> Result<()> {
    gf128_quad_verify_iter(
        triples.iter().map(|(x, y, z)| (x, y, z)),
        mask,
        delta,
        proof,
        transcript_seed,
    )
}

pub(crate) fn gf128_quad_verify_iter<'a>(
    triples: impl Iterator<
        Item = (
            &'a AuthElemVerifier,
            &'a AuthElemVerifier,
            &'a AuthElemVerifier,
        ),
    >,
    mask: AuthElemVerifier,
    delta: Block,
    proof: &Gf128QuadProof,
    transcript_seed: &[u8; 32],
) -> Result<()> {
    ensure!(
        !ct_block_eq(delta, Block::ZERO),
        "gf128_quad_verify: global correlation delta must be non-zero"
    );

    let mut b = mask.key;
    for (i, (x, y, z)) in triples.enumerate() {
        let chi = derive_quad_chi(transcript_seed, i);
        let term = x.key.gfmul(y.key) ^ z.key.gfmul(delta);
        b ^= chi.gfmul(term);
    }

    let lhs = Block::new(proof.u) ^ Block::new(proof.w).gfmul(delta);
    if !ct_block_eq(lhs, b) {
        bail!("gf128_quad_verify: degree-2 QuickSilver check failed");
    }
    Ok(())
}

/// Visit AAD, length and checked public ciphertext terms with their GHASH powers.
fn compute_t_pub<T>(
    h_powers: &[T],
    mut acc: T,
    aad_block: &[u8; 16],
    len_block: &[u8; 16],
    pub_ct_blocks: &[(usize, [u8; 16])],
    num_ct_blocks: usize,
    add_term: impl Fn(&mut T, Block, &T),
) -> Result<T> {
    let required = num_ct_blocks
        .checked_add(2)
        .ok_or_else(|| anyhow::anyhow!("compute_t_pub: num_ct_blocks overflow"))?;
    ensure!(
        h_powers.len() >= required,
        "compute_t_pub: h_powers len {} < required {required}",
        h_powers.len(),
    );

    add_term(
        &mut acc,
        bytes_to_ghash_block(aad_block),
        &h_powers[num_ct_blocks + 1],
    );
    add_term(&mut acc, bytes_to_ghash_block(len_block), &h_powers[0]);
    let mut seen = vec![false; num_ct_blocks];
    for (idx, ct_bytes) in pub_ct_blocks {
        let idx = *idx;
        ensure!(
            idx < num_ct_blocks,
            "compute_t_pub: block index {idx} >= num_ct_blocks ({num_ct_blocks})"
        );
        ensure!(
            !seen[idx],
            "compute_t_pub: duplicate public block index {idx}"
        );
        seen[idx] = true;
        add_term(
            &mut acc,
            bytes_to_ghash_block(ct_bytes),
            &h_powers[num_ct_blocks - idx],
        );
    }
    Ok(acc)
}

/// Computes the prover-side authenticated public-block GHASH contribution `T_pub` (0 gates, 0 bytes):
///
/// `T_pub = AAD * H^{m+2} ^ XOR_{(i, C_i) in pub_ct_blocks} C_i * H^{m+1-i} ^ len_block * H^1 ^ E_K(J_0)`
///
/// where `m = num_ct_blocks` and `h_powers[p - 1] = H^p` (`h_powers.len() >= m + 2`).
pub fn compute_t_pub_prover(
    h_powers: &[AuthElemProver],
    e_k_j0: AuthElemProver,
    aad_block: &[u8; 16],
    len_block: &[u8; 16],
    pub_ct_blocks: &[(usize, [u8; 16])],
    num_ct_blocks: usize,
) -> Result<AuthElemProver> {
    compute_t_pub(
        h_powers,
        e_k_j0,
        aad_block,
        len_block,
        pub_ct_blocks,
        num_ct_blocks,
        |acc, c, h| {
            acc.val ^= c.gfmul(h.val);
            acc.mac ^= c.gfmul(h.mac);
        },
    )
}

/// Computes the verifier-side authenticated public-block GHASH contribution `T_pub` (0 gates, 0 bytes).
///
/// Exact verifier counterpart to [`compute_t_pub_prover`].
pub fn compute_t_pub_verifier(
    h_powers: &[AuthElemVerifier],
    e_k_j0: AuthElemVerifier,
    aad_block: &[u8; 16],
    len_block: &[u8; 16],
    pub_ct_blocks: &[(usize, [u8; 16])],
    num_ct_blocks: usize,
) -> Result<AuthElemVerifier> {
    compute_t_pub(
        h_powers,
        e_k_j0,
        aad_block,
        len_block,
        pub_ct_blocks,
        num_ct_blocks,
        |acc, c, h| acc.key ^= c.gfmul(h.key),
    )
}

// ============================================================================
// 4. Malicious-Sender-Secure (tau = 3) + QS-2-Bound Authenticated OLE-GHASH
// ============================================================================

// MPZ's pinned serio codec uses bincode 1 with fixed-width little-endian
// integers. Each correction block is exactly one u128 on that wire. Keep
// the vector length in blocks and preserve arrays in human-readable formats.
mod wire_blocks {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(blocks: &[[u8; 16]], s: S) -> Result<S::Ok, S::Error> {
        if s.is_human_readable() {
            blocks.serialize(s)
        } else {
            s.collect_seq(blocks.iter().copied().map(u128::from_le_bytes))
        }
    }

    // Use the same layout as the destination so collecting can reuse the
    // allocation. Serde's Vec decoder still bounds preallocation on bad input.
    #[repr(transparent)]
    struct Word([u8; 16]);

    impl<'de> Deserialize<'de> for Word {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            u128::deserialize(d).map(|n| Self(n.to_le_bytes()))
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<[u8; 16]>, D::Error> {
        if d.is_human_readable() {
            return Vec::deserialize(d);
        }
        let words = Vec::<Word>::deserialize(d)?;
        Ok(words.into_iter().map(|word| word.0).collect())
    }
}

/// Round-1 Verifier -> Prover message carrying a fresh Verifier-chosen `ole_nonce`
/// (ensuring `tcr_pads` tweak uniqueness under long-lived `delta_v`) and COPE correlation
/// corrections for both the GHASH power values `P_t` and their QS-2 MACs `M_{P_t}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MascotOleV1Msg {
    pub ole_nonce: [u8; 32],
    #[serde(with = "wire_blocks")]
    pub corr_p: Vec<[u8; 16]>,
    #[serde(with = "wire_blocks")]
    pub corr_m: Vec<[u8; 16]>,
}

/// Pre-`eps` Prover -> Verifier consistency challenge seed for catching selective-failure
/// tampering in `corr_p` / `corr_m` BEFORE Prover ever touches `c_elems` or reveals `eps`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MascotOleCheckChallenge {
    pub s_seed: [u8; 32],
}

/// Pre-`eps` Verifier -> Prover masked linear consistency check response.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MascotOleCheckResp {
    pub u_p_chk: [u8; 16],
    pub u_m_chk: [u8; 16],
}

/// Round-1 Prover -> Verifier message carrying the MASCOT combination seed `r_seed`
/// and QS-1-authenticated masked ciphertext offsets `(eps_t, m_eps_t)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MascotOleP1Msg {
    pub r_seed: [u8; 32],
    #[serde(with = "wire_blocks")]
    pub eps: Vec<[u8; 16]>,
    #[serde(with = "wire_blocks")]
    pub m_eps: Vec<[u8; 16]>,
}

/// Round-2 Verifier -> Prover message carrying the verifier's additive share of the
/// Record 0 GCM tag and its QS-2 MAC share.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MascotOleV2Msg {
    pub t_share_v: [u8; 16],
    pub m_share_v: [u8; 16],
}

/// Verifier state retained across [`mascot_ole_verifier_round1`], [`mascot_ole_verifier_check`],
/// and [`mascot_ole_verifier_round2`].
#[cfg_attr(test, derive(Clone))]
pub struct MascotVerifierState {
    effective_sid: [u8; 32],
    ole_nonce: [u8; 32],
    delta_v: Block,
    k: usize,
    t_pub: AuthElemProver,
    p_elems: Vec<AuthElemProver>,
    k_b_raw: Vec<[Block; MASCOT_TAU]>,
    u_p_raw: Vec<[Block; MASCOT_TAU]>,
    u_m_raw: Vec<[Block; MASCOT_TAU]>,
    check_done: bool,
}

impl std::fmt::Debug for MascotVerifierState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MascotVerifierState")
            .field("k", &self.k)
            .field("check_done", &self.check_done)
            .finish_non_exhaustive()
    }
}

impl Drop for MascotVerifierState {
    fn drop(&mut self) {
        self.effective_sid.zeroize();
        self.ole_nonce.zeroize();
        zeroize_block(&mut self.delta_v);
        zeroize_block(&mut self.t_pub.val);
        zeroize_block(&mut self.t_pub.mac);
        for elem in &mut self.p_elems {
            zeroize_block(&mut elem.val);
            zeroize_block(&mut elem.mac);
        }
        for row in &mut self.k_b_raw {
            for b in row {
                zeroize_block(b);
            }
        }
        for row in &mut self.u_p_raw {
            for b in row {
                zeroize_block(b);
            }
        }
        for row in &mut self.u_m_raw {
            for b in row {
                zeroize_block(b);
            }
        }
    }
}

#[cfg_attr(test, derive(Clone))]
struct MascotProverRawData {
    effective_sid: [u8; 32],
    ole_nonce: [u8; 32],
    k: usize,
    b_raw: Vec<[Block; MASCOT_TAU]>,
    m_b_raw: Vec<[Block; MASCOT_TAU]>,
    v_p_raw: Vec<[Block; MASCOT_TAU]>,
    v_m_raw: Vec<[Block; MASCOT_TAU]>,
}

impl Drop for MascotProverRawData {
    fn drop(&mut self) {
        self.effective_sid.zeroize();
        self.ole_nonce.zeroize();
        for row in &mut self.b_raw {
            for b in row {
                zeroize_block(b);
            }
        }
        for row in &mut self.m_b_raw {
            for b in row {
                zeroize_block(b);
            }
        }
        for row in &mut self.v_p_raw {
            for b in row {
                zeroize_block(b);
            }
        }
        for row in &mut self.v_m_raw {
            for b in row {
                zeroize_block(b);
            }
        }
    }
}

/// Prover state retained between [`mascot_ole_prover_prepare_check`] and
/// [`mascot_ole_prover_verify_check`] BEFORE `c_elems` or `eps` are ever touched.
#[cfg_attr(test, derive(Clone))]
pub struct MascotProverPreCheckState {
    raw: MascotProverRawData,
    s_seed: Zeroizing<[u8; 32]>,
}

impl std::fmt::Debug for MascotProverPreCheckState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MascotProverPreCheckState")
            .field("k", &self.raw.k)
            .finish_non_exhaustive()
    }
}

/// Prover state returned ONLY after [`mascot_ole_prover_verify_check`] succeeds,
/// authorizing [`mascot_ole_prover_round1`] to combine the verified raw COPE channels
/// with `c_elems` and a fresh post-check `r_seed`.
#[cfg_attr(test, derive(Clone))]
pub struct MascotProverCheckedState {
    raw: MascotProverRawData,
}

impl std::fmt::Debug for MascotProverCheckedState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MascotProverCheckedState")
            .field("k", &self.raw.k)
            .finish_non_exhaustive()
    }
}

/// Prover state retained between [`mascot_ole_prover_round1`] and [`mascot_ole_prover_finish`].
#[cfg_attr(test, derive(Clone))]
pub struct MascotProverState {
    c_elems: Vec<AuthElemProver>,
    v_p_comb: Vec<Block>,
    v_m_comb: Vec<Block>,
}

impl std::fmt::Debug for MascotProverState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MascotProverState")
            .field("k", &self.c_elems.len())
            .finish_non_exhaustive()
    }
}

impl Drop for MascotProverState {
    fn drop(&mut self) {
        for elem in &mut self.c_elems {
            zeroize_block(&mut elem.val);
            zeroize_block(&mut elem.mac);
        }
        for b in &mut self.v_p_comb {
            zeroize_block(b);
        }
        for b in &mut self.v_m_comb {
            zeroize_block(b);
        }
    }
}

/// Hash the two domain-separated pads for one OT key. Their inputs differ
/// by one byte. Wipe one fixed transcript instead of initializing and
/// scrubbing a full incremental BLAKE3 tree for each short hash.
#[inline]
fn tcr_pads(sid: &[u8; 32], t: u32, j: u8, i: u8, mut x: Block) -> (Block, Block) {
    const SID: usize = MASCOT_TCR_DOMAIN.len();
    const T: usize = SID + 32;
    const J: usize = T + 4;
    const MAC: usize = J + 2;
    let mut input = Zeroizing::new([0u8; MAC + 1 + 16]);
    input[..SID].copy_from_slice(MASCOT_TCR_DOMAIN);
    input[SID..T].copy_from_slice(sid);
    input[T..J].copy_from_slice(&t.to_le_bytes());
    input[J..MAC].copy_from_slice(&[j, i]);
    input[MAC + 1..].copy_from_slice(x.as_bytes());
    zeroize_block(&mut x);
    let mut pad = |is_mac| {
        input[MAC] = is_mac;
        let digest = ZeroizeRawGuard::new(blake3::hash(&*input));
        Block::new(digest.as_bytes()[..16].try_into().unwrap())
    };
    (pad(0), pad(1))
}

/// Expands `(r_seed, ole_nonce, effective_sid)` into `k * MASCOT_TAU` non-zero
/// $\mathbb{F}_{2^{128}}$ combination weights via BLAKE3 XOF (if any 16-byte chunk happens
/// to be zero, sets its LSB to 1).
fn expand_r_seed(
    r_seed: &[u8; 32],
    ole_nonce: &[u8; 32],
    effective_sid: &[u8; 32],
    k: usize,
) -> Vec<[Block; MASCOT_TAU]> {
    expand_domain_weights(MASCOT_R_DOMAIN, r_seed, ole_nonce, effective_sid, k)
}

/// Expands `(s_seed, ole_nonce, effective_sid)` into `k * MASCOT_TAU` non-zero
/// $\mathbb{F}_{2^{128}}$ pre-`eps` consistency check weights via BLAKE3 XOF under
/// domain `b"noldor/mascot-ole-check-s/v1"`.
fn expand_check_s_seed(
    s_seed: &[u8; 32],
    ole_nonce: &[u8; 32],
    effective_sid: &[u8; 32],
    k: usize,
) -> Vec<[Block; MASCOT_TAU]> {
    expand_domain_weights(MASCOT_CHECK_S_DOMAIN, s_seed, ole_nonce, effective_sid, k)
}

fn expand_domain_weights(
    domain: &[u8],
    seed: &[u8; 32],
    ole_nonce: &[u8; 32],
    effective_sid: &[u8; 32],
    k: usize,
) -> Vec<[Block; MASCOT_TAU]> {
    if k == 0 {
        return Vec::new();
    }
    let mut hasher = Hasher::new();
    hasher.update(domain);
    hasher.update(effective_sid);
    hasher.update(ole_nonce);
    hasher.update(seed);
    let mut xof = hasher.finalize_xof();

    let total_blocks = k * MASCOT_TAU;
    let mut raw = vec![0u8; total_blocks * 16];
    xof.fill(&mut raw);

    let mut out = Vec::with_capacity(k);
    for t in 0..k {
        let mut row = [Block::ZERO; MASCOT_TAU];
        for j in 0..MASCOT_TAU {
            let off = (t * MASCOT_TAU + j) * 16;
            let mut bytes = [0u8; 16];
            bytes.copy_from_slice(&raw[off..off + 16]);
            let mut blk = Block::new(bytes);
            if blk == Block::ZERO {
                blk.set_lsb(true);
            }
            row[j] = blk;
        }
        out.push(row);
    }
    out
}

/// Verifier Round 1 of malicious-sender-secure ($\tau = 3$) authenticated OLE-GHASH.
///
/// Consumes `p_elems.len() * MASCOT_TAU * 128` RCOT sender keys correlated under `delta_v`
/// and produces COPE corrections for both `p_elems[t].val` and `p_elems[t].mac` (authenticated
/// under the Prover's QS-2 `delta_p`).
pub fn mascot_ole_verifier_round1(
    sid: &[u8; 32],
    delta_v: Block,
    rcot_keys: &[Block],
    t_pub: AuthElemProver,
    p_elems: &[AuthElemProver],
) -> Result<(MascotVerifierState, MascotOleV1Msg)> {
    ensure!(
        !ct_block_eq(delta_v, Block::ZERO),
        "mascot_ole_verifier_round1: delta_v must be non-zero"
    );
    let k = p_elems.len();
    ensure!(
        k <= u32::MAX as usize,
        "mascot_ole_verifier_round1: too many secret blocks ({k})"
    );
    let expected_ots = k
        .checked_mul(MASCOT_TAU)
        .and_then(|n| n.checked_mul(128))
        .ok_or_else(|| anyhow::anyhow!("mascot_ole_verifier_round1: OT count overflow"))?;
    ensure!(
        rcot_keys.len() == expected_ots,
        "mascot_ole_verifier_round1: expected {expected_ots} RCOT keys for k={k}, got {}",
        rcot_keys.len()
    );

    let ole_nonce: [u8; 32] = rand::rng().random();
    let effective_sid = derive_effective_sid(sid, &ole_nonce);

    let mut corr_p = Vec::with_capacity(expected_ots);
    let mut corr_m = Vec::with_capacity(expected_ots);
    let mut k_b_raw = Vec::with_capacity(k);
    let mut u_p_raw = Vec::with_capacity(k);
    let mut u_m_raw = Vec::with_capacity(k);

    for (t, p_elem) in p_elems.iter().enumerate() {
        let mut k_b_t = [Block::ZERO; MASCOT_TAU];
        let mut u_p_t = [Block::ZERO; MASCOT_TAU];
        let mut u_m_t = [Block::ZERO; MASCOT_TAU];

        // The products are independent of the repetition. Keep corrections in (t, j, i) order.
        let mut products = ZeroizeRawGuard::new([(0u128, 0u128); 128]);
        products[0] = (
            u128::from_le_bytes(p_elem.val.to_bytes()),
            u128::from_le_bytes(p_elem.mac.to_bytes()),
        );
        for i in 1..128 {
            let (val, mac) = products[i - 1];
            products[i] = (mul_x(val), mul_x(mac));
        }

        for j in 0..MASCOT_TAU {
            let base = (t * MASCOT_TAU + j) * 128;
            let keys_slice: &[Block; 128] = rcot_keys[base..base + 128]
                .try_into()
                .expect("slice length is 128");
            k_b_t[j] = pack_rcot_block_sender(keys_slice);

            let mut u_p = Block::ZERO;
            let mut u_m = Block::ZERO;

            for i in 0..128 {
                let key0 = keys_slice[i];
                let key1 = key0 ^ delta_v;

                let (pad0_p, pad0_m) = tcr_pads(&effective_sid, t as u32, j as u8, i as u8, key0);
                let (pad1_p, pad1_m) = tcr_pads(&effective_sid, t as u32, j as u8, i as u8, key1);

                let cp = pad0_p ^ pad1_p ^ Block::new(products[i].0.to_le_bytes());
                let cm = pad0_m ^ pad1_m ^ Block::new(products[i].1.to_le_bytes());

                corr_p.push(cp.to_bytes());
                corr_m.push(cm.to_bytes());
                u_p ^= pad0_p;
                u_m ^= pad0_m;
            }

            u_p_t[j] = u_p;
            u_m_t[j] = u_m;
        }

        k_b_raw.push(k_b_t);
        u_p_raw.push(u_p_t);
        u_m_raw.push(u_m_t);
    }

    let state = MascotVerifierState {
        effective_sid,
        ole_nonce,
        delta_v,
        k,
        t_pub,
        p_elems: p_elems.to_vec(),
        k_b_raw,
        u_p_raw,
        u_m_raw,
        check_done: false,
    };
    let msg = MascotOleV1Msg {
        ole_nonce,
        corr_p,
        corr_m,
    };
    Ok((state, msg))
}

/// Pre-`eps` consistency check (Verifier side): computes the random linear combination of
/// raw COPE sender pads `(u_p_raw, u_m_raw)` across all `(t, j) in [0, k) x [0, tau)` using
/// weights expanded from `challenge.s_seed`, one-time-padded with a fresh QS-1 authenticated
/// mask `chk_mask` (`(r_chk, m_r_chk)` under Prover's `delta_p`).
///
/// Masking with a fresh single-use `chk_mask` ensures Prover learns zero bits about the secret
/// GHASH powers `P_t = H^{m+1-idx_t}` while catching any Verifier tampering in `corr_p` or
/// `corr_m` BEFORE Prover touches `c_elems` or reveals `eps`.
pub fn mascot_ole_verifier_check(
    state: &mut MascotVerifierState,
    mut chk_mask: AuthElemProver,
    challenge: &MascotOleCheckChallenge,
) -> Result<MascotOleCheckResp> {
    ensure!(
        !state.check_done,
        "mascot_ole_verifier_check: pre-eps consistency check already executed"
    );
    state.check_done = true;

    let s_weights = expand_check_s_seed(
        &challenge.s_seed,
        &state.ole_nonce,
        &state.effective_sid,
        state.k,
    );

    let mut u_p_chk = chk_mask.val;
    let mut u_m_chk = chk_mask.mac;
    zeroize_block(&mut chk_mask.val);
    zeroize_block(&mut chk_mask.mac);

    for t in 0..state.k {
        for j in 0..MASCOT_TAU {
            let s_tj = s_weights[t][j];
            u_p_chk ^= s_tj.gfmul(state.u_p_raw[t][j]);
            u_m_chk ^= s_tj.gfmul(state.u_m_raw[t][j]);
        }
    }

    let resp = MascotOleCheckResp {
        u_p_chk: u_p_chk.to_bytes(),
        u_m_chk: u_m_chk.to_bytes(),
    };
    zeroize_block(&mut u_p_chk);
    zeroize_block(&mut u_m_chk);
    Ok(resp)
}

/// Prover pre-`eps` step 1 of malicious-sender-secure ($\tau = 3$) authenticated OLE-GHASH.
///
/// Evaluates the $\tau = 3$ raw COPE channels `(b_raw, m_b_raw, v_p_raw, v_m_raw)` from `v1`
/// **without** touching `c_elems` or computing `eps`, and emits a fresh consistency challenge
/// [`MascotOleCheckChallenge`] carrying `s_seed`.
pub fn mascot_ole_prover_prepare_check(
    sid: &[u8; 32],
    k: usize,
    rcot_choices: &[bool],
    rcot_msgs: &[Block],
    v1: &MascotOleV1Msg,
    s_seed: [u8; 32],
) -> Result<(MascotProverPreCheckState, MascotOleCheckChallenge)> {
    ensure!(
        k <= u32::MAX as usize,
        "mascot_ole_prover_prepare_check: too many secret blocks ({k})"
    );
    let expected_ots = k
        .checked_mul(MASCOT_TAU)
        .and_then(|n| n.checked_mul(128))
        .ok_or_else(|| anyhow::anyhow!("mascot_ole_prover_prepare_check: OT count overflow"))?;
    ensure!(
        rcot_choices.len() == expected_ots,
        "mascot_ole_prover_prepare_check: expected {expected_ots} RCOT choices, got {}",
        rcot_choices.len()
    );
    ensure!(
        rcot_msgs.len() == expected_ots,
        "mascot_ole_prover_prepare_check: expected {expected_ots} RCOT msgs, got {}",
        rcot_msgs.len()
    );
    ensure!(
        v1.corr_p.len() == expected_ots,
        "mascot_ole_prover_prepare_check: expected {expected_ots} corr_p entries, got {}",
        v1.corr_p.len()
    );
    ensure!(
        v1.corr_m.len() == expected_ots,
        "mascot_ole_prover_prepare_check: expected {expected_ots} corr_m entries, got {}",
        v1.corr_m.len()
    );

    let effective_sid = derive_effective_sid(sid, &v1.ole_nonce);

    let mut b_raw = Vec::with_capacity(k);
    let mut m_b_raw = Vec::with_capacity(k);
    let mut v_p_raw = Vec::with_capacity(k);
    let mut v_m_raw = Vec::with_capacity(k);

    for t in 0..k {
        let mut b_t = [Block::ZERO; MASCOT_TAU];
        let mut m_b_t = [Block::ZERO; MASCOT_TAU];
        let mut vp_t = [Block::ZERO; MASCOT_TAU];
        let mut vm_t = [Block::ZERO; MASCOT_TAU];

        for j in 0..MASCOT_TAU {
            let base = (t * MASCOT_TAU + j) * 128;
            let choices_slice: &[bool; 128] = rcot_choices[base..base + 128]
                .try_into()
                .expect("slice length is 128");
            let msgs_slice: &[Block; 128] = rcot_msgs[base..base + 128]
                .try_into()
                .expect("slice length is 128");
            let corr_p_slice: &[[u8; 16]; 128] = v1.corr_p[base..base + 128]
                .try_into()
                .expect("slice length is 128");
            let corr_m_slice: &[[u8; 16]; 128] = v1.corr_m[base..base + 128]
                .try_into()
                .expect("slice length is 128");

            let (b_tj, m_b_tj) = pack_rcot_block_receiver(choices_slice, msgs_slice);

            let mut v_p = Block::ZERO;
            let mut v_m = Block::ZERO;
            for i in 0..128 {
                let choice_ct = Choice::from(u8::from(choices_slice[i]));
                let msg = msgs_slice[i];

                let (pad_b_p, pad_b_m) = tcr_pads(&effective_sid, t as u32, j as u8, i as u8, msg);

                let corr_p_raw = corr_p_slice[i];
                let corr_m_raw = corr_m_slice[i];
                let mut masked_p = [0u8; 16];
                let mut masked_m = [0u8; 16];
                for byte_idx in 0..16 {
                    masked_p[byte_idx] =
                        u8::conditional_select(&0u8, &corr_p_raw[byte_idx], choice_ct);
                    masked_m[byte_idx] =
                        u8::conditional_select(&0u8, &corr_m_raw[byte_idx], choice_ct);
                }

                v_p ^= pad_b_p ^ Block::new(masked_p);
                v_m ^= pad_b_m ^ Block::new(masked_m);
            }

            b_t[j] = b_tj;
            m_b_t[j] = m_b_tj;
            vp_t[j] = v_p;
            vm_t[j] = v_m;
        }

        b_raw.push(b_t);
        m_b_raw.push(m_b_t);
        v_p_raw.push(vp_t);
        v_m_raw.push(vm_t);
    }

    let pre = MascotProverPreCheckState {
        raw: MascotProverRawData {
            effective_sid,
            ole_nonce: v1.ole_nonce,
            k,
            b_raw,
            m_b_raw,
            v_p_raw,
            v_m_raw,
        },
        s_seed: Zeroizing::new(s_seed),
    };
    let challenge = MascotOleCheckChallenge { s_seed };
    Ok((pre, challenge))
}

/// Prover pre-`eps` step 2 of malicious-sender-secure ($\tau = 3$) authenticated OLE-GHASH.
///
/// Verifies Verifier's [`MascotOleCheckResp`] against Prover's QS-2 MAC keys
/// `(k_chk_mask, k_p_elems, delta_p)` BEFORE Prover ever draws `r_seed`, touches `c_elems`,
/// or reveals `eps`. Aborts immediately on any `corr_p` / `corr_m` selective-failure tampering.
pub fn mascot_ole_prover_verify_check(
    pre: MascotProverPreCheckState,
    mut k_chk_mask: AuthElemVerifier,
    k_p_elems: &[AuthElemVerifier],
    delta_p: Block,
    resp: &MascotOleCheckResp,
) -> Result<MascotProverCheckedState> {
    ensure!(
        !ct_block_eq(delta_p, Block::ZERO),
        "mascot_ole_prover_verify_check: delta_p must be non-zero"
    );
    let MascotProverPreCheckState { raw, s_seed } = pre;
    ensure!(
        k_p_elems.len() == raw.k,
        "mascot_ole_prover_verify_check: k_p_elems len {} != expected {}",
        k_p_elems.len(),
        raw.k
    );

    let s_weights = expand_check_s_seed(&s_seed, &raw.ole_nonce, &raw.effective_sid, raw.k);

    let mut t_chk = Block::new(resp.u_p_chk);
    let mut m_chk = Block::new(resp.u_m_chk);
    let mut k_chk = k_chk_mask.key;
    zeroize_block(&mut k_chk_mask.key);

    for t in 0..raw.k {
        for j in 0..MASCOT_TAU {
            let s_tj = s_weights[t][j];
            t_chk ^= s_tj.gfmul(raw.v_p_raw[t][j]);
            m_chk ^= s_tj.gfmul(raw.v_m_raw[t][j]);
            k_chk ^= s_tj.gfmul(k_p_elems[t].key.gfmul(raw.b_raw[t][j]));
        }
    }

    let mut expected_m_chk = k_chk ^ t_chk.gfmul(delta_p);
    let ok = ct_block_eq(m_chk, expected_m_chk);
    zeroize_block(&mut t_chk);
    zeroize_block(&mut m_chk);
    zeroize_block(&mut k_chk);
    zeroize_block(&mut expected_m_chk);

    if !ok {
        bail!(
            "mascot_ole_prover_verify_check: pre-eps QS-2 MAC consistency check failed (selective-failure attack detected)"
        );
    }

    Ok(MascotProverCheckedState { raw })
}

/// Prover Round 1 of malicious-sender-secure ($\tau = 3$) authenticated OLE-GHASH.
///
/// Consumes a verified [`MascotProverCheckedState`] (guaranteed to have passed the pre-`eps`
/// consistency check), linearly combines the $\tau = 3$ raw COPE channels with fresh post-check
/// weights expanded from `r_seed` (amplifying selective-failure entropy to 128 bits), and sends
/// QS-1-authenticated masked secret ciphertext blocks `(eps, m_eps)`.
pub fn mascot_ole_prover_round1(
    checked: MascotProverCheckedState,
    c_elems: &[AuthElemProver],
    r_seed: [u8; 32],
) -> Result<(MascotProverState, MascotOleP1Msg)> {
    let raw = checked.raw;
    let k = c_elems.len();
    ensure!(
        k == raw.k,
        "mascot_ole_prover_round1: c_elems len {k} != expected {}",
        raw.k
    );

    let r_weights = expand_r_seed(&r_seed, &raw.ole_nonce, &raw.effective_sid, k);

    let mut v_p_comb = Vec::with_capacity(k);
    let mut v_m_comb = Vec::with_capacity(k);
    let mut eps = Vec::with_capacity(k);
    let mut m_eps = Vec::with_capacity(k);

    for (t, c_elem) in c_elems.iter().enumerate() {
        let mut b_t = Block::ZERO;
        let mut m_b_t = Block::ZERO;
        let mut vp_t = Block::ZERO;
        let mut vm_t = Block::ZERO;

        for j in 0..MASCOT_TAU {
            let r_tj = r_weights[t][j];
            b_t ^= r_tj.gfmul(raw.b_raw[t][j]);
            m_b_t ^= r_tj.gfmul(raw.m_b_raw[t][j]);
            vp_t ^= r_tj.gfmul(raw.v_p_raw[t][j]);
            vm_t ^= r_tj.gfmul(raw.v_m_raw[t][j]);
        }

        v_p_comb.push(vp_t);
        v_m_comb.push(vm_t);
        eps.push((c_elem.val ^ b_t).to_bytes());
        m_eps.push((c_elem.mac ^ m_b_t).to_bytes());
        zeroize_block(&mut b_t);
        zeroize_block(&mut m_b_t);
    }

    let state = MascotProverState {
        c_elems: c_elems.to_vec(),
        v_p_comb,
        v_m_comb,
    };
    let msg = MascotOleP1Msg { r_seed, eps, m_eps };
    Ok((state, msg))
}

/// Verifier Round 2 of malicious-sender-secure ($\tau = 3$) authenticated OLE-GHASH.
///
/// Verifies every QS-1 IT-MAC on `eps_t = C_t ^ b_t` against `k_c_elems[t]` and `k_b_t`
/// under `delta_v` (preventing ciphertext smuggling), then computes the verifier's additive
/// tag share `t_share_v` and its QS-2 MAC share `m_share_v`.
pub fn mascot_ole_verifier_round2(
    state: MascotVerifierState,
    k_c_elems: &[AuthElemVerifier],
    msg: &MascotOleP1Msg,
) -> Result<MascotOleV2Msg> {
    ensure!(
        state.check_done,
        "mascot_ole_verifier_round2: pre-eps consistency check must run before round2"
    );
    ensure!(
        k_c_elems.len() == state.k,
        "mascot_ole_verifier_round2: k_c_elems len {} != expected {}",
        k_c_elems.len(),
        state.k
    );
    ensure!(
        msg.eps.len() == state.k,
        "mascot_ole_verifier_round2: eps len {} != expected {}",
        msg.eps.len(),
        state.k
    );
    ensure!(
        msg.m_eps.len() == state.k,
        "mascot_ole_verifier_round2: m_eps len {} != expected {}",
        msg.m_eps.len(),
        state.k
    );

    let r_weights = expand_r_seed(&msg.r_seed, &state.ole_nonce, &state.effective_sid, state.k);

    let mut t_share_v = state.t_pub.val;
    let mut m_share_v = state.t_pub.mac;

    for t in 0..state.k {
        let mut k_b_t = Block::ZERO;
        let mut u_p_comb = Block::ZERO;
        let mut u_m_comb = Block::ZERO;

        for j in 0..MASCOT_TAU {
            let r_tj = r_weights[t][j];
            k_b_t ^= r_tj.gfmul(state.k_b_raw[t][j]);
            u_p_comb ^= r_tj.gfmul(state.u_p_raw[t][j]);
            u_m_comb ^= r_tj.gfmul(state.u_m_raw[t][j]);
        }

        let eps_t = Block::new(msg.eps[t]);
        let m_eps_t = Block::new(msg.m_eps[t]);

        // Critical soundness check: binds `eps_t ^ b_t` to the QS-1 authenticated ciphertext block `C_t`.
        let mut expected_m_eps = (k_c_elems[t].key ^ k_b_t) ^ eps_t.gfmul(state.delta_v);
        let mac_ok = ct_block_eq(m_eps_t, expected_m_eps);
        zeroize_block(&mut expected_m_eps);
        zeroize_block(&mut k_b_t);
        if !mac_ok {
            zeroize_block(&mut u_p_comb);
            zeroize_block(&mut u_m_comb);
            zeroize_block(&mut t_share_v);
            zeroize_block(&mut m_share_v);
            bail!("mascot_ole_verifier_round2: QS-1 MAC check failed on eps[{t}]");
        }

        t_share_v ^= state.p_elems[t].val.gfmul(eps_t) ^ u_p_comb;
        m_share_v ^= state.p_elems[t].mac.gfmul(eps_t) ^ u_m_comb;
        zeroize_block(&mut u_p_comb);
        zeroize_block(&mut u_m_comb);
    }

    let out = MascotOleV2Msg {
        t_share_v: t_share_v.to_bytes(),
        m_share_v: m_share_v.to_bytes(),
    };
    zeroize_block(&mut t_share_v);
    zeroize_block(&mut m_share_v);
    Ok(out)
}

/// Prover finish step of malicious-sender-secure ($\tau = 3$) authenticated OLE-GHASH.
///
/// Reconstructs the Record 0 GCM tag `t0` and its QS-2 MAC `m_t0`, then checks
/// `m_t0 == (K_{T_pub} ^ XOR_t K_{P_t} * C_t) ^ t0 * delta_p` to catch any tampering in
/// `corr_p`, `corr_m`, `t_share_v`, or `m_share_v` before returning the 16-byte GCM tag.
pub fn mascot_ole_prover_finish(
    state: MascotProverState,
    mut k_t_pub: AuthElemVerifier,
    k_p_elems: &[AuthElemVerifier],
    delta_p: Block,
    v2: &MascotOleV2Msg,
) -> Result<[u8; 16]> {
    ensure!(
        !ct_block_eq(delta_p, Block::ZERO),
        "mascot_ole_prover_finish: delta_p must be non-zero"
    );
    ensure!(
        k_p_elems.len() == state.c_elems.len(),
        "mascot_ole_prover_finish: k_p_elems len {} != expected {}",
        k_p_elems.len(),
        state.c_elems.len()
    );

    let mut t0 = Block::new(v2.t_share_v);
    let mut m_t0 = Block::new(v2.m_share_v);
    let mut k_t0 = k_t_pub.key;
    zeroize_block(&mut k_t_pub.key);

    for t in 0..state.c_elems.len() {
        t0 ^= state.v_p_comb[t];
        m_t0 ^= state.v_m_comb[t];
        k_t0 ^= k_p_elems[t].key.gfmul(state.c_elems[t].val);
    }

    // Critical preventive check: catches any selective-failure or tag-tampering attack by Verifier.
    let mut expected_m_t0 = k_t0 ^ t0.gfmul(delta_p);
    let ok = ct_block_eq(m_t0, expected_m_t0);
    let tag_bytes = ghash_block_to_bytes(t0);
    zeroize_block(&mut t0);
    zeroize_block(&mut m_t0);
    zeroize_block(&mut k_t0);
    zeroize_block(&mut expected_m_t0);
    if !ok {
        bail!("mascot_ole_prover_finish: QS-2 preventive MAC check failed on GCM tag");
    }

    Ok(tag_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::{collections::VecDeque, fmt};

    use aes::cipher::{
        BlockEncrypt as _, KeyInit as _, generic_array::GenericArray as AesGenericArray,
    };
    use aes_gcm::{AeadInPlace as _, Aes128Gcm, Key as GcmKey, Nonce as GcmNonce};
    use async_trait::async_trait;
    use mpz_circuits::AES128;
    use mpz_common::{
        Context, Flush,
        context::test_st_context,
        future::{MaybeDone, new_output},
    };
    use mpz_ot::{
        TransferId,
        rcot::{RCOTReceiver, RCOTReceiverOutput, RCOTSender, RCOTSenderOutput},
    };
    use mpz_vm_core::{
        Call,
        memory::{Array, binary::U8, correlated::Delta},
        prelude::*,
    };
    use mpz_zk::{Prover, ProverConfig, Verifier, VerifierConfig};
    use rand::{SeedableRng, rngs::StdRng};

    fn aes128_ecb_block(key: &[u8; 16], input: &[u8; 16]) -> [u8; 16] {
        let cipher = aes::Aes128::new(&AesGenericArray::from(*key));
        let mut block = AesGenericArray::from(*input);
        cipher.encrypt_block(&mut block);
        block.as_slice().try_into().unwrap()
    }

    fn make_auth_pair(rng: &mut StdRng, val: Block, delta: Block) -> (AuthElemProver, AuthElemVerifier) {
        let key = Block::new(rng.random());
        let mac = key ^ val.gfmul(delta);
        (AuthElemProver { val, mac }, AuthElemVerifier { key })
    }

    fn build_tls13_aad_and_len(ct_len: usize) -> ([u8; 5], [u8; 16], [u8; 16]) {
        // TLS 1.3 record header AAD: content_type=0x17, legacy_version=0x0303, length=(ct_len + 16).
        let record_len = (ct_len + 16) as u16;
        let aad = [
            0x17,
            0x03,
            0x03,
            (record_len >> 8) as u8,
            (record_len & 0xff) as u8,
        ];
        let mut aad_block = [0u8; 16];
        aad_block[..5].copy_from_slice(&aad);

        let mut len_block = [0u8; 16];
        len_block[..8].copy_from_slice(&((aad.len() as u64) * 8).to_be_bytes());
        len_block[8..].copy_from_slice(&((ct_len as u64) * 8).to_be_bytes());

        (aad, aad_block, len_block)
    }

    fn ct_to_padded_blocks(ct: &[u8]) -> Vec<[u8; 16]> {
        let num_blocks = ct.len().div_ceil(16);
        let mut blocks = Vec::with_capacity(num_blocks);
        for blk_idx in 0..num_blocks {
            let mut b = [0u8; 16];
            let start = blk_idx * 16;
            let end = ((blk_idx + 1) * 16).min(ct.len());
            b[..end - start].copy_from_slice(&ct[start..end]);
            blocks.push(b);
        }
        blocks
    }

    // ------------------------------------------------------------------------
    // Self-contained deterministic RCOT mock for `mpz_zk` unit tests
    // (avoids requiring the optional `mpz-ot/ideal` feature).
    // ------------------------------------------------------------------------

    #[derive(Debug)]
    struct TestRcotError(&'static str);

    impl fmt::Display for TestRcotError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(self.0)
        }
    }

    impl std::error::Error for TestRcotError {}

    struct TestRcotSender {
        rng: StdRng,
        delta: Block,
        pending: usize,
        keys: VecDeque<Block>,
        transfer_id: TransferId,
    }

    struct TestRcotReceiver {
        rng: StdRng,
        delta: Block,
        pending: usize,
        choices: VecDeque<bool>,
        msgs: VecDeque<Block>,
        transfer_id: TransferId,
    }

    fn test_rcot_pair(seed: u64, delta: Block) -> (TestRcotSender, TestRcotReceiver) {
        (
            TestRcotSender {
                rng: StdRng::seed_from_u64(seed),
                delta,
                pending: 0,
                keys: VecDeque::new(),
                transfer_id: TransferId::default(),
            },
            TestRcotReceiver {
                rng: StdRng::seed_from_u64(seed),
                delta,
                pending: 0,
                choices: VecDeque::new(),
                msgs: VecDeque::new(),
                transfer_id: TransferId::default(),
            },
        )
    }

    impl RCOTSender<Block> for TestRcotSender {
        type Error = TestRcotError;
        type Future = MaybeDone<RCOTSenderOutput<Block>>;

        fn alloc(&mut self, count: usize) -> std::result::Result<(), Self::Error> {
            self.pending += count;
            Ok(())
        }

        fn available(&self) -> usize {
            self.keys.len()
        }

        fn delta(&self) -> Block {
            self.delta
        }

        fn try_send_rcot(
            &mut self,
            count: usize,
        ) -> std::result::Result<RCOTSenderOutput<Block>, Self::Error> {
            if self.keys.len() < count {
                return Err(TestRcotError("insufficient sender RCOT keys"));
            }
            let keys = self.keys.drain(..count).collect();
            Ok(RCOTSenderOutput {
                id: self.transfer_id.next(),
                keys,
            })
        }

        fn queue_send_rcot(
            &mut self,
            count: usize,
        ) -> std::result::Result<Self::Future, Self::Error> {
            let out = self.try_send_rcot(count)?;
            let (tx, rx) = new_output();
            tx.send(out);
            Ok(rx)
        }
    }

    #[async_trait]
    impl Flush for TestRcotSender {
        type Error = TestRcotError;

        fn wants_flush(&self) -> bool {
            self.pending > 0
        }

        async fn flush(&mut self, _ctx: &mut Context) -> std::result::Result<(), Self::Error> {
            let count = std::mem::take(&mut self.pending);
            for _ in 0..count {
                let key = Block::new(self.rng.random());
                let _choice: bool = self.rng.random();
                self.keys.push_back(key);
            }
            Ok(())
        }
    }

    impl RCOTReceiver<bool, Block> for TestRcotReceiver {
        type Error = TestRcotError;
        type Future = MaybeDone<RCOTReceiverOutput<bool, Block>>;

        fn alloc(&mut self, count: usize) -> std::result::Result<(), Self::Error> {
            self.pending += count;
            Ok(())
        }

        fn available(&self) -> usize {
            self.choices.len()
        }

        fn try_recv_rcot(
            &mut self,
            count: usize,
        ) -> std::result::Result<RCOTReceiverOutput<bool, Block>, Self::Error> {
            if self.choices.len() < count || self.msgs.len() < count {
                return Err(TestRcotError("insufficient receiver RCOT outputs"));
            }
            let choices = self.choices.drain(..count).collect();
            let msgs = self.msgs.drain(..count).collect();
            Ok(RCOTReceiverOutput {
                id: self.transfer_id.next(),
                choices,
                msgs,
            })
        }

        fn queue_recv_rcot(
            &mut self,
            count: usize,
        ) -> std::result::Result<Self::Future, Self::Error> {
            let out = self.try_recv_rcot(count)?;
            let (tx, rx) = new_output();
            tx.send(out);
            Ok(rx)
        }
    }

    #[async_trait]
    impl Flush for TestRcotReceiver {
        type Error = TestRcotError;

        fn wants_flush(&self) -> bool {
            self.pending > 0
        }

        async fn flush(&mut self, _ctx: &mut Context) -> std::result::Result<(), Self::Error> {
            let count = std::mem::take(&mut self.pending);
            for _ in 0..count {
                let key = Block::new(self.rng.random());
                let choice: bool = self.rng.random();
                let msg = if choice { key ^ self.delta } else { key };
                self.choices.push_back(choice);
                self.msgs.push_back(msg);
            }
            Ok(())
        }
    }

    // ------------------------------------------------------------------------
    // Test 1: Bit-ordering & GHASH tag equation vs `aes_gcm::Aes128Gcm`
    // ------------------------------------------------------------------------

    #[test]
    fn test_ghash_field_and_tag_equation_vs_aes_gcm() {
        // Verify NIST SP 800-38D multiplicative identity (X^0 = 0x80 || 0^15)
        // and reduction polynomial (X^1 * X^127 = X^128 = 1 + X + X^2 + X^7 = 0xe1 || 0^15).
        let mut one_bytes = [0u8; 16];
        one_bytes[0] = 0x80;
        assert_eq!(bytes_to_ghash_block(&one_bytes), Block::ONE);
        assert_eq!(ghash_block_to_bytes(Block::ONE), one_bytes);

        let mut x1 = [0u8; 16];
        x1[0] = 0x40;
        let mut x127 = [0u8; 16];
        x127[15] = 0x01;
        let mut expected_r = [0u8; 16];
        expected_r[0] = 0xe1;
        assert_eq!(ghash_mul_bytes(&x1, &x127), expected_r);

        let mut rng = StdRng::seed_from_u64(0x5eed_0001);
        let delta = Delta::random(&mut rng).into_inner();

        // Test both 16-byte-aligned and unaligned TLS 1.3 inner plaintext lengths.
        for pt_len in [0usize, 1, 15, 16, 17, 48, 65, 103, 128] {
            let key: [u8; 16] = rng.random();
            let nonce: [u8; 12] = rng.random();
            let mut plaintext = vec![0u8; pt_len];
            for byte in &mut plaintext {
                *byte = rng.random();
            }

            let (aad, aad_block, len_block) = build_tls13_aad_and_len(pt_len);

            let cipher = Aes128Gcm::new(GcmKey::<Aes128Gcm>::from_slice(&key));
            let mut ct = plaintext.clone();
            let expected_tag_ga = cipher
                .encrypt_in_place_detached(GcmNonce::from_slice(&nonce), &aad, &mut ct)
                .unwrap();
            let expected_tag: [u8; 16] = expected_tag_ga.as_slice().try_into().unwrap();

            // Compute H = AES128(K, 0^128) and E_K(J_0) = AES128(K, nonce || 0x00000001).
            let h_bytes = aes128_ecb_block(&key, &[0u8; 16]);
            let mut j0 = [0u8; 16];
            j0[..12].copy_from_slice(&nonce);
            j0[15] = 1;
            let ek_j0_bytes = aes128_ecb_block(&key, &j0);

            let h_blk = bytes_to_ghash_block(&h_bytes);
            let ct_blocks = ct_to_padded_blocks(&ct);
            let m = ct_blocks.len();

            // Build H^1 .. H^{m+2} authenticated under `delta`.
            let mut h_pow_p = Vec::with_capacity(m + 2);
            let mut h_pow_v = Vec::with_capacity(m + 2);
            let mut cur = h_blk;
            for _ in 0..(m + 2) {
                let (ep, ev) = make_auth_pair(&mut rng, cur, delta);
                h_pow_p.push(ep);
                h_pow_v.push(ev);
                cur = cur.gfmul(h_blk);
            }

            let (ek_p, ek_v) = make_auth_pair(&mut rng, bytes_to_ghash_block(&ek_j0_bytes), delta);
            let all_pub: Vec<(usize, [u8; 16])> = ct_blocks.iter().copied().enumerate().collect();

            let t_p = compute_t_pub_prover(&h_pow_p, ek_p, &aad_block, &len_block, &all_pub, m)
                .unwrap();
            let t_v = compute_t_pub_verifier(&h_pow_v, ek_v, &aad_block, &len_block, &all_pub, m)
                .unwrap();

            assert_eq!(
                t_p.mac,
                t_v.key ^ t_p.val.gfmul(delta),
                "linear T_pub MAC invariant failed for pt_len={pt_len}"
            );
            assert_eq!(
                ghash_block_to_bytes(t_p.val),
                expected_tag,
                "GHASH tag mismatch vs Aes128Gcm for pt_len={pt_len}"
            );

            // LOW-1: Duplicate and out-of-range public block indices must be rejected.
            if m > 0 {
                let dup_pub = vec![(0, ct_blocks[0]), (0, ct_blocks[0])];
                assert!(
                    compute_t_pub_prover(&h_pow_p, ek_p, &aad_block, &len_block, &dup_pub, m)
                        .is_err(),
                    "duplicate block index must be rejected by compute_t_pub_prover"
                );
                assert!(
                    compute_t_pub_verifier(&h_pow_v, ek_v, &aad_block, &len_block, &dup_pub, m)
                        .is_err(),
                    "duplicate block index must be rejected by compute_t_pub_verifier"
                );
            }
            let oob_pub = vec![(m, [0u8; 16])];
            assert!(
                compute_t_pub_prover(&h_pow_p, ek_p, &aad_block, &len_block, &oob_pub, m).is_err(),
                "out-of-range block index must be rejected by compute_t_pub_prover"
            );
            assert!(
                compute_t_pub_verifier(&h_pow_v, ek_v, &aad_block, &len_block, &oob_pub, m)
                    .is_err(),
                "out-of-range block index must be rejected by compute_t_pub_verifier"
            );
        }
    }

    // ------------------------------------------------------------------------
    // Test 2: `macs_to_ghash_vole` / `keys_to_ghash_vole` with real `mpz_zk`
    //         on `Array<U8, 16>` (`AES128` output + private single-bit probe)
    // ------------------------------------------------------------------------

    #[tokio::test]
    async fn test_macs_keys_to_ghash_vole_with_mpz_zk_aes128() {
        let mut rng = StdRng::seed_from_u64(0x5eed_0002);
        let delta = Delta::random(&mut rng);
        let (mut ctx_p, mut ctx_v) = test_st_context(64);
        let (ot_send, ot_recv) = test_rcot_pair(0x5eed_0022, delta.into_inner());

        let mut prover = Prover::new(ProverConfig::default(), ot_recv);
        let mut verifier = Verifier::new(VerifierConfig::default(), delta, ot_send);

        let key_clear: [u8; 16] = rng.random();
        let msg_zero: [u8; 16] = [0u8; 16];
        let mut probe_clear = [0u8; 16];
        probe_clear[0] = 0x80; // X^0 = Block::ONE in GHASH
        probe_clear[1] = 0x01; // X^15 = Block::MONOMIAL[15] in GHASH
        probe_clear[15] = 0x01; // X^127 = Block::MONOMIAL[127] in GHASH

        let (p_out, v_out) = futures::join!(
            async {
                let key_ref: Array<U8, 16> = prover.alloc().unwrap();
                let msg_ref: Array<U8, 16> = prover.alloc().unwrap();
                let probe_ref: Array<U8, 16> = prover.alloc().unwrap();

                let h_ref: Array<U8, 16> = prover
                    .call(
                        Call::builder(AES128.clone())
                            .arg(key_ref)
                            .arg(msg_ref)
                            .build()
                            .unwrap(),
                    )
                    .unwrap();

                prover.mark_private(key_ref).unwrap();
                prover.mark_public(msg_ref).unwrap();
                prover.mark_private(probe_ref).unwrap();

                prover.assign(key_ref, key_clear).unwrap();
                prover.assign(msg_ref, msg_zero).unwrap();
                prover.assign(probe_ref, probe_clear).unwrap();

                prover.commit(key_ref).unwrap();
                prover.commit(msg_ref).unwrap();
                prover.commit(probe_ref).unwrap();

                prover.execute_all(&mut ctx_p).await.unwrap();

                let h_clear: [u8; 16] = prover.get(h_ref).unwrap().unwrap();
                let h_mac = macs_to_ghash_vole(prover.get_macs(h_ref).unwrap());
                let probe_mac = macs_to_ghash_vole(prover.get_macs(probe_ref).unwrap());
                (h_clear, h_mac, probe_mac)
            },
            async {
                let key_ref: Array<U8, 16> = verifier.alloc().unwrap();
                let msg_ref: Array<U8, 16> = verifier.alloc().unwrap();
                let probe_ref: Array<U8, 16> = verifier.alloc().unwrap();

                let h_ref: Array<U8, 16> = verifier
                    .call(
                        Call::builder(AES128.clone())
                            .arg(key_ref)
                            .arg(msg_ref)
                            .build()
                            .unwrap(),
                    )
                    .unwrap();

                verifier.mark_blind(key_ref).unwrap();
                verifier.mark_public(msg_ref).unwrap();
                verifier.mark_blind(probe_ref).unwrap();

                verifier.assign(msg_ref, msg_zero).unwrap();

                verifier.commit(key_ref).unwrap();
                verifier.commit(msg_ref).unwrap();
                verifier.commit(probe_ref).unwrap();

                verifier.execute_all(&mut ctx_v).await.unwrap();

                let h_key = keys_to_ghash_vole(verifier.get_keys(h_ref).unwrap());
                let probe_key = keys_to_ghash_vole(verifier.get_keys(probe_ref).unwrap());
                let delta_blk = *verifier.delta().as_block();
                (h_key, probe_key, delta_blk)
            }
        );

        let (h_clear, h_mac, probe_mac) = p_out;
        let (h_key, probe_key, delta_blk) = v_out;

        // Verify AES-128 circuit output matches RustCrypto `aes::Aes128`.
        let expected_h = aes128_ecb_block(&key_clear, &msg_zero);
        assert_eq!(h_clear, expected_h);

        // Verify VOLE relation on AES128 output `H` in GHASH field encoding.
        let h_ghash = bytes_to_ghash_block(&h_clear);
        assert_eq!(h_mac, h_key ^ h_ghash.gfmul(delta_blk));

        // Verify VOLE relation on explicit bit-position probe.
        let probe_ghash = bytes_to_ghash_block(&probe_clear);
        assert_eq!(
            probe_ghash,
            Block::MONOMIAL[0] ^ Block::MONOMIAL[15] ^ Block::MONOMIAL[127]
        );
        assert_eq!(probe_mac, probe_key ^ probe_ghash.gfmul(delta_blk));

        // Sanity check: flipping a single bit in `h_clear` must break the relation.
        let mut bad_h = h_clear;
        bad_h[7] ^= 0x04;
        assert_ne!(
            h_mac,
            h_key ^ bytes_to_ghash_block(&bad_h).gfmul(delta_blk)
        );
    }

    // ------------------------------------------------------------------------
    // Test 3: Degree-2 QuickSilver over GF(2^128) on H^1..H^20 + tamper checks
    // ------------------------------------------------------------------------

    #[test]
    fn test_gf128_quad_prove_verify_and_tamper() {
        let mut rng = StdRng::seed_from_u64(0x5eed_0003);
        let delta = Delta::random(&mut rng).into_inner();
        let transcript_seed: [u8; 32] = rng.random();

        let h_bytes: [u8; 16] = rng.random();
        let h = bytes_to_ghash_block(&h_bytes);

        let mut h_pow_p = Vec::with_capacity(20);
        let mut h_pow_v = Vec::with_capacity(20);
        let mut cur = h;
        for _ in 0..20 {
            let (ep, ev) = make_auth_pair(&mut rng, cur, delta);
            h_pow_p.push(ep);
            h_pow_v.push(ev);
            cur = cur.gfmul(h);
        }

        let mut triples_p = Vec::with_capacity(19);
        let mut triples_v = Vec::with_capacity(19);
        for i in 0..19 {
            // H^1 * H^{i+1} = H^{i+2}
            triples_p.push((h_pow_p[0], h_pow_p[i], h_pow_p[i + 1]));
            triples_v.push((h_pow_v[0], h_pow_v[i], h_pow_v[i + 1]));
        }

        let mask_val = Block::new(rng.random());
        let (mask_p, mask_v) = make_auth_pair(&mut rng, mask_val, delta);

        // Honest proof passes.
        let proof = gf128_quad_prove(&triples_p, mask_p, &transcript_seed);
        gf128_quad_verify(&triples_v, mask_v, delta, &proof, &transcript_seed)
            .expect("honest gf128_quad proof must verify");

        // Tamper 1: 1-bit flip in H^5 (properly re-authenticated with valid MAC for wrong value).
        let mut bad_h5_bytes = h_pow_p[4].val.to_bytes();
        bad_h5_bytes[3] ^= 0x01;
        let (bad_h5_p, bad_h5_v) = make_auth_pair(&mut rng, Block::new(bad_h5_bytes), delta);

        let mut bad_pow_p = h_pow_p.clone();
        let mut bad_pow_v = h_pow_v.clone();
        bad_pow_p[4] = bad_h5_p;
        bad_pow_v[4] = bad_h5_v;

        let bad_triples_p: Vec<_> = (0..19)
            .map(|i| (bad_pow_p[0], bad_pow_p[i], bad_pow_p[i + 1]))
            .collect();
        let bad_triples_v: Vec<_> = (0..19)
            .map(|i| (bad_pow_v[0], bad_pow_v[i], bad_pow_v[i + 1]))
            .collect();

        let bad_proof = gf128_quad_prove(&bad_triples_p, mask_p, &transcript_seed);
        assert!(
            gf128_quad_verify(&bad_triples_v, mask_v, delta, &bad_proof, &transcript_seed).is_err(),
            "1-bit tamper in H^5 must be rejected"
        );

        // Tamper 2: 1-bit flip in proof.u or proof.w.
        let mut flipped_u = proof;
        flipped_u.u[0] ^= 0x80;
        assert!(gf128_quad_verify(&triples_v, mask_v, delta, &flipped_u, &transcript_seed).is_err());

        let mut flipped_w = proof;
        flipped_w.w[15] ^= 0x01;
        assert!(gf128_quad_verify(&triples_v, mask_v, delta, &flipped_w, &transcript_seed).is_err());
    }

    // ------------------------------------------------------------------------
    // Test 4: Full MASCOT Authenticated OLE-GHASH end-to-end vs `aes_gcm`
    //         (k = 8 secret blocks + 3 mandatory tamper tests + k = 0 edge case)
    // ------------------------------------------------------------------------

    #[test]
    fn test_mascot_auth_ole_ghash_end_to_end_and_tampers() {
        let mut rng = StdRng::seed_from_u64(0x5eed_0004);
        let sid: [u8; 32] = rng.random();
        let delta_v = Delta::random(&mut rng).into_inner();
        let delta_p = Delta::random(&mut rng).into_inner();

        let key: [u8; 16] = rng.random();
        let nonce: [u8; 12] = rng.random();

        // Unaligned TLS 1.3 record: 243 bytes -> 16 ciphertext blocks (last block 3 bytes + 13 zero pad).
        let pt_len = 243usize;
        let mut plaintext = vec![0u8; pt_len];
        for byte in &mut plaintext {
            *byte = rng.random();
        }
        let (aad, aad_block, len_block) = build_tls13_aad_and_len(pt_len);

        let cipher = Aes128Gcm::new(GcmKey::<Aes128Gcm>::from_slice(&key));
        let mut ct = plaintext.clone();
        let expected_tag_ga = cipher
            .encrypt_in_place_detached(GcmNonce::from_slice(&nonce), &aad, &mut ct)
            .unwrap();
        let expected_tag: [u8; 16] = expected_tag_ga.as_slice().try_into().unwrap();

        let ct_blocks = ct_to_padded_blocks(&ct);
        let m = ct_blocks.len();
        assert_eq!(m, 16);

        // Pick k = 8 secret ciphertext block indices (including block 0 and final unaligned block 15).
        let secret_indices = [0usize, 2, 3, 5, 8, 11, 13, 15];
        let k = secret_indices.len();
        assert_eq!(k, 8);

        // Compute H and E_K(J_0) and authenticate H^1..H^{m+2} + E_K(J_0) under delta_p (QS-2:
        // Verifier holds AuthElemProver, Prover holds AuthElemVerifier).
        let h_bytes = aes128_ecb_block(&key, &[0u8; 16]);
        let mut j0 = [0u8; 16];
        j0[..12].copy_from_slice(&nonce);
        j0[15] = 1;
        let ek_j0_bytes = aes128_ecb_block(&key, &j0);

        let h_blk = bytes_to_ghash_block(&h_bytes);
        let mut h_pow_v_prover = Vec::with_capacity(m + 2);
        let mut h_pow_p_verifier = Vec::with_capacity(m + 2);
        let mut cur = h_blk;
        for _ in 0..(m + 2) {
            let (vp, pv) = make_auth_pair(&mut rng, cur, delta_p);
            h_pow_v_prover.push(vp);
            h_pow_p_verifier.push(pv);
            cur = cur.gfmul(h_blk);
        }

        // Verify H^2..H^{m+2} via degree-2 QuickSilver under delta_p.
        let quad_seed: [u8; 32] = rng.random();
        let quad_triples_v: Vec<_> = (0..(m + 1))
            .map(|i| (h_pow_v_prover[0], h_pow_v_prover[i], h_pow_v_prover[i + 1]))
            .collect();
        let quad_triples_p: Vec<_> = (0..(m + 1))
            .map(|i| {
                (
                    h_pow_p_verifier[0],
                    h_pow_p_verifier[i],
                    h_pow_p_verifier[i + 1],
                )
            })
            .collect();
        let qmask_val = Block::new(rng.random());
        let (qmask_v, qmask_p) = make_auth_pair(&mut rng, qmask_val, delta_p);
        let qproof = gf128_quad_prove(&quad_triples_v, qmask_v, &quad_seed);
        gf128_quad_verify(&quad_triples_p, qmask_p, delta_p, &qproof, &quad_seed).unwrap();

        let (ek_v_prover, ek_p_verifier) =
            make_auth_pair(&mut rng, bytes_to_ghash_block(&ek_j0_bytes), delta_p);

        // Split ciphertext blocks into public vs secret.
        let pub_ct_blocks: Vec<(usize, [u8; 16])> = ct_blocks
            .iter()
            .copied()
            .enumerate()
            .filter(|(idx, _)| !secret_indices.contains(idx))
            .collect();

        // Compute T_pub linearly under delta_p.
        let t_pub_v = compute_t_pub_prover(
            &h_pow_v_prover,
            ek_v_prover,
            &aad_block,
            &len_block,
            &pub_ct_blocks,
            m,
        )
        .unwrap();
        let k_t_pub_p = compute_t_pub_verifier(
            &h_pow_p_verifier,
            ek_p_verifier,
            &aad_block,
            &len_block,
            &pub_ct_blocks,
            m,
        )
        .unwrap();

        // Extract GHASH powers P_t = H^{m + 1 - idx} = h_powers[m - idx] for the k secret blocks.
        let p_elems_v: Vec<AuthElemProver> = secret_indices
            .iter()
            .map(|&idx| h_pow_v_prover[m - idx])
            .collect();
        let k_p_elems_p: Vec<AuthElemVerifier> = secret_indices
            .iter()
            .map(|&idx| h_pow_p_verifier[m - idx])
            .collect();

        // Authenticate the k secret ciphertext blocks under delta_v (QS-1: Prover holds
        // AuthElemProver, Verifier holds AuthElemVerifier).
        let mut c_elems_p = Vec::with_capacity(k);
        let mut k_c_elems_v = Vec::with_capacity(k);
        for &idx in &secret_indices {
            let c_blk = bytes_to_ghash_block(&ct_blocks[idx]);
            let (cp, kv) = make_auth_pair(&mut rng, c_blk, delta_v);
            c_elems_p.push(cp);
            k_c_elems_v.push(kv);
        }

        // Generate k * MASCOT_TAU * 128 RCOT instances correlated under delta_v.
        let total_ots = k * MASCOT_TAU * 128;
        let mut rcot_keys = Vec::with_capacity(total_ots);
        let mut rcot_choices = Vec::with_capacity(total_ots);
        let mut rcot_msgs = Vec::with_capacity(total_ots);
        for idx in 0..total_ots {
            let k0 = Block::new(rng.random());
            // Force choice[0] = true so Tamper test 2 (flipping corr_p[0]) deterministically
            // exercises the active OT branch in prover_round1.
            let ch = if idx == 0 { true } else { rng.random::<bool>() };
            let msg = if ch { k0 ^ delta_v } else { k0 };
            rcot_keys.push(k0);
            rcot_choices.push(ch);
            rcot_msgs.push(msg);
        }
        let s_seed: [u8; 32] = rng.random();
        let r_seed: [u8; 32] = rng.random();
        let chk_val = Block::new(rng.random());
        let (chk_mask_v, k_chk_mask_p) = make_auth_pair(&mut rng, chk_val, delta_p);

        // --- Honest execution (with pre-eps random linear consistency check) ---
        let (mut v_state, v1_msg) =
            mascot_ole_verifier_round1(&sid, delta_v, &rcot_keys, t_pub_v, &p_elems_v).unwrap();
        let v_state_before_check = v_state.clone();
        let (pre_state, chk_chal) = mascot_ole_prover_prepare_check(
            &sid,
            k,
            &rcot_choices,
            &rcot_msgs,
            &v1_msg,
            s_seed,
        )
        .unwrap();
        let chk_resp = mascot_ole_verifier_check(&mut v_state, chk_mask_v, &chk_chal).unwrap();
        // Calling verifier_check a second time on the same state MUST be rejected (no mask reuse).
        assert!(
            mascot_ole_verifier_check(&mut v_state, chk_mask_v, &chk_chal).is_err(),
            "verifier_check must reject duplicate execution on the same state"
        );
        let checked_state = mascot_ole_prover_verify_check(
            pre_state.clone(),
            k_chk_mask_p,
            &k_p_elems_p,
            delta_p,
            &chk_resp,
        )
        .unwrap();
        let (p_state, p1_msg) =
            mascot_ole_prover_round1(checked_state.clone(), &c_elems_p, r_seed).unwrap();
        // Calling verifier_round2 without running verifier_check MUST be rejected.
        assert!(
            mascot_ole_verifier_round2(v_state_before_check.clone(), &k_c_elems_v, &p1_msg)
                .is_err(),
            "verifier_round2 must reject state that has not executed pre-eps check"
        );
        let v2_msg = mascot_ole_verifier_round2(v_state.clone(), &k_c_elems_v, &p1_msg).unwrap();
        let computed_tag =
            mascot_ole_prover_finish(p_state.clone(), k_t_pub_p, &k_p_elems_p, delta_p, &v2_msg)
                .unwrap();

        assert_eq!(
            computed_tag, expected_tag,
            "honest MASCOT authenticated OLE-GHASH tag must match Aes128Gcm byte-for-byte"
        );

        // L-12: Redacted Debug formatting must never leak secret correlation/state fields.
        let v_dbg = format!("{v_state:?}");
        let p_dbg = format!("{p_state:?}");
        let pre_dbg = format!("{pre_state:?}");
        let chk_dbg = format!("{checked_state:?}");
        for dbg in [&v_dbg, &p_dbg, &pre_dbg, &chk_dbg] {
            assert!(dbg.contains(".."), "Debug output must be non-exhaustive: {dbg}");
            assert!(!dbg.contains("delta_v"));
            assert!(!dbg.contains("c_elems"));
            assert!(!dbg.contains("p_elems"));
            assert!(!dbg.contains("t_pub"));
            assert!(!dbg.contains("u_p_raw"));
            assert!(!dbg.contains("v_p_comb"));
        }

        // --- Tamper test 1: malicious Prover flips 1 bit in eps[3] (CRLF smuggling attempt) ---
        let mut bad_p1 = p1_msg.clone();
        bad_p1.eps[3][0] ^= 0x01;
        assert!(
            mascot_ole_verifier_round2(v_state.clone(), &k_c_elems_v, &bad_p1).is_err(),
            "verifier_round2 must reject 1-bit flip in eps[3]"
        );

        // --- Tamper test 2: malicious Verifier flips 1 bit in corr_p[0] (caught BEFORE eps!) ---
        let mut bad_v1 = v1_msg.clone();
        bad_v1.corr_p[0][0] ^= 0x01;
        let (bad_pre, bad_chal) = mascot_ole_prover_prepare_check(
            &sid,
            k,
            &rcot_choices,
            &rcot_msgs,
            &bad_v1,
            s_seed,
        )
        .unwrap();
        let mut v_state_for_bad = v_state_before_check.clone();
        let bad_resp =
            mascot_ole_verifier_check(&mut v_state_for_bad, chk_mask_v, &bad_chal).unwrap();
        assert!(
            mascot_ole_prover_verify_check(
                bad_pre,
                k_chk_mask_p,
                &k_p_elems_p,
                delta_p,
                &bad_resp,
            )
            .is_err(),
            "prover_verify_check must reject 1-bit flip in corr_p[0] BEFORE eps is ever generated"
        );

        // --- Tamper test 3: malicious Verifier flips 1 bit in t_share_v ---
        let mut bad_v2 = v2_msg.clone();
        bad_v2.t_share_v[7] ^= 0x10;
        assert!(
            mascot_ole_prover_finish(p_state.clone(), k_t_pub_p, &k_p_elems_p, delta_p, &bad_v2)
                .is_err(),
            "prover_finish must reject 1-bit flip in t_share_v"
        );

        // --- Tamper test 4: malicious Verifier flips 1 bit in m_share_v ---
        let mut bad_v2_mac = v2_msg;
        bad_v2_mac.m_share_v[15] ^= 0x01;
        assert!(
            mascot_ole_prover_finish(p_state, k_t_pub_p, &k_p_elems_p, delta_p, &bad_v2_mac)
                .is_err(),
            "prover_finish must reject 1-bit flip in m_share_v"
        );

        // --- Tamper test 5 (HIGH-3): tampered ole_nonce or fresh call uniqueness ---
        let (_, v1_fresh) =
            mascot_ole_verifier_round1(&sid, delta_v, &rcot_keys, t_pub_v, &p_elems_v).unwrap();
        assert_ne!(
            v1_msg.ole_nonce, v1_fresh.ole_nonce,
            "fresh verifier_round1 with identical sid must sample a distinct ole_nonce"
        );
        let mut bad_nonce_v1 = v1_msg.clone();
        bad_nonce_v1.ole_nonce[0] ^= 0x01;
        let (bad_nonce_pre, bad_nonce_chal) = mascot_ole_prover_prepare_check(
            &sid,
            k,
            &rcot_choices,
            &rcot_msgs,
            &bad_nonce_v1,
            s_seed,
        )
        .unwrap();
        let mut v_state_nonce = v_state_before_check;
        let bad_nonce_resp =
            mascot_ole_verifier_check(&mut v_state_nonce, chk_mask_v, &bad_nonce_chal).unwrap();
        assert!(
            mascot_ole_prover_verify_check(
                bad_nonce_pre,
                k_chk_mask_p,
                &k_p_elems_p,
                delta_p,
                &bad_nonce_resp,
            )
            .is_err(),
            "prover_verify_check must reject mismatched ole_nonce (tcr_pads & s_seed weights diverge)"
        );

        // --- Edge case: k = 0 secret blocks ---
        let all_pub: Vec<(usize, [u8; 16])> = ct_blocks.iter().copied().enumerate().collect();
        let t_pub_all_v = compute_t_pub_prover(
            &h_pow_v_prover,
            ek_v_prover,
            &aad_block,
            &len_block,
            &all_pub,
            m,
        )
        .unwrap();
        let k_t_pub_all_p = compute_t_pub_verifier(
            &h_pow_p_verifier,
            ek_p_verifier,
            &aad_block,
            &len_block,
            &all_pub,
            m,
        )
        .unwrap();
        let (mut vs0, v1_0) =
            mascot_ole_verifier_round1(&sid, delta_v, &[], t_pub_all_v, &[]).unwrap();
        let (pre0, chal0) =
            mascot_ole_prover_prepare_check(&sid, 0, &[], &[], &v1_0, s_seed).unwrap();
        let chk_val_0 = Block::new(rng.random());
        let (chk_mask_0_v, k_chk_mask_0_p) = make_auth_pair(&mut rng, chk_val_0, delta_p);
        let resp0 = mascot_ole_verifier_check(&mut vs0, chk_mask_0_v, &chal0).unwrap();
        let checked0 =
            mascot_ole_prover_verify_check(pre0, k_chk_mask_0_p, &[], delta_p, &resp0).unwrap();
        let (ps0, p1_0) = mascot_ole_prover_round1(checked0, &[], r_seed).unwrap();
        let v2_0 = mascot_ole_verifier_round2(vs0, &[], &p1_0).unwrap();
        let tag_0 = mascot_ole_prover_finish(ps0, k_t_pub_all_p, &[], delta_p, &v2_0).unwrap();
        assert_eq!(tag_0, expected_tag);
    }

    // ------------------------------------------------------------------------
    // Test 5 (C-3 Regression): Malicious Verifier selective-failure oracle
    //         (M'_{P_t} = M_{P_t} ^ e across all tau = 3 instances) MUST abort
    //         at pre-eps check for BOTH right guess (G == C_t) and wrong guess
    //         (G != C_t) across 20/20 independent runs BEFORE eps is generated.
    // ------------------------------------------------------------------------

    #[test]
    fn test_mascot_ole_blocks_verifier_selective_failure_oracle_before_eps() {
        let mut rng = StdRng::seed_from_u64(0x5eed_c300);
        let k = 4usize;

        for iter in 0..20usize {
            let sid: [u8; 32] = rng.random();
            let delta_v = Delta::random(&mut rng).into_inner();
            let delta_p = Delta::random(&mut rng).into_inner();

            let t_pub_val = Block::new(rng.random());
            let (t_pub_v, _k_t_pub_p) = make_auth_pair(&mut rng, t_pub_val, delta_p);
            let chk_mask_val = Block::new(rng.random());
            let (chk_mask_v, k_chk_mask_p) = make_auth_pair(&mut rng, chk_mask_val, delta_p);

            let mut p_elems_v = Vec::with_capacity(k);
            let mut k_p_elems_p = Vec::with_capacity(k);
            let mut c_elems_p = Vec::with_capacity(k);
            for _ in 0..k {
                let p_val = Block::new(rng.random());
                let (pv, kp) = make_auth_pair(&mut rng, p_val, delta_p);
                p_elems_v.push(pv);
                k_p_elems_p.push(kp);
                let c_val = Block::new(rng.random());
                let (cp, _kc) = make_auth_pair(&mut rng, c_val, delta_v);
                c_elems_p.push(cp);
            }

            // Malicious Verifier mounts the exact C-3 selective-failure attack:
            // substitute M'_{P_t} = M_{P_t} ^ e across ALL tau = 3 instances in corr_m.
            let target_t = iter % k;
            let mut e_bytes: [u8; 16] = rng.random();
            if e_bytes == [0u8; 16] {
                e_bytes[0] = 1;
            }
            let e = Block::new(e_bytes);

            let mut tampered_p_elems_v = p_elems_v.clone();
            tampered_p_elems_v[target_t].mac ^= e;

            let total_ots = k * MASCOT_TAU * 128;
            let mut rcot_keys = Vec::with_capacity(total_ots);
            let mut rcot_choices = Vec::with_capacity(total_ots);
            let mut rcot_msgs = Vec::with_capacity(total_ots);
            for _ in 0..total_ots {
                let k0 = Block::new(rng.random());
                let ch: bool = rng.random();
                let msg = if ch { k0 ^ delta_v } else { k0 };
                rcot_keys.push(k0);
                rcot_choices.push(ch);
                rcot_msgs.push(msg);
            }

            let (mut bad_v_state, bad_v1_msg) = mascot_ole_verifier_round1(
                &sid,
                delta_v,
                &rcot_keys,
                t_pub_v,
                &tampered_p_elems_v,
            )
            .unwrap();

            let s_seed: [u8; 32] = rng.random();
            let (pre_state, chk_chal) = mascot_ole_prover_prepare_check(
                &sid,
                k,
                &rcot_choices,
                &rcot_msgs,
                &bad_v1_msg,
                s_seed,
            )
            .unwrap();

            // Honest check response computed by malicious Verifier from tampered v1_msg.
            let base_resp =
                mascot_ole_verifier_check(&mut bad_v_state, chk_mask_v, &chk_chal).unwrap();

            // Case A (right guess G == C_t) and Case B (wrong guess G != C_t):
            // test both unmodified base_resp AND maliciously compensating u_m_chk by e * G.
            let right_guess = c_elems_p[target_t].val;
            let wrong_guess = c_elems_p[target_t].val ^ Block::ONE;

            for (label, guess) in [("right_guess", right_guess), ("wrong_guess", wrong_guess)] {
                // 1. Unmodified check response (attack intends to inject e * G into round-2 m_share_v).
                let err_unmod = mascot_ole_prover_verify_check(
                    pre_state.clone(),
                    k_chk_mask_p,
                    &k_p_elems_p,
                    delta_p,
                    &base_resp,
                )
                .unwrap_err();
                assert!(
                    err_unmod
                        .to_string()
                        .contains("pre-eps QS-2 MAC consistency check failed"),
                    "iter {iter} ({label}, unmodified): expected pre-eps abort before eps, got {err_unmod}"
                );

                // 2. Malicious Verifier tries XORing e * G into u_m_chk in the check response itself.
                let mut compensated_resp = base_resp;
                let adj = Block::new(compensated_resp.u_m_chk) ^ e.gfmul(guess);
                compensated_resp.u_m_chk = adj.to_bytes();
                let err_comp = mascot_ole_prover_verify_check(
                    pre_state.clone(),
                    k_chk_mask_p,
                    &k_p_elems_p,
                    delta_p,
                    &compensated_resp,
                )
                .unwrap_err();
                assert!(
                    err_comp
                        .to_string()
                        .contains("pre-eps QS-2 MAC consistency check failed"),
                    "iter {iter} ({label}, compensated): expected pre-eps abort before eps, got {err_comp}"
                );
            }
        }
    }

    #[test]
    fn carryless_products_match_polynomial_basis_and_independent_field() {
        use mpz_fields::gf2_128::Gf2_128;

        // Check both halves before reduction, including every lane boundary.
        for i in 0..128 {
            for j in 0..128 {
                let (lo, hi) = Block::MONOMIAL[i].clmul(Block::MONOMIAL[j]);
                let bit = Block::MONOMIAL[(i + j) % 128];
                let expected = if i + j < 128 {
                    (bit, Block::ZERO)
                } else {
                    (Block::ZERO, bit)
                };
                assert_eq!((lo, hi), expected);
            }
        }

        // MPZ fields uses a separate GF(2^128) implementation from MPZ core.
        let mut rng = StdRng::seed_from_u64(0xf141_c08b);
        for _ in 0..4096 {
            let a = Block::random(&mut rng);
            let b = Block::random(&mut rng);
            let expected = Gf2_128::from(a) * Gf2_128::from(b);
            assert_eq!(a.gfmul(b), Block::from(expected));
        }
    }

    #[test]
    fn ferret_inner_products_match_individual_field_operations() {
        use mpz_fields::{Field, gf2_128::Gf2_128};

        let mut rng = StdRng::seed_from_u64(0xe81b_19aa);
        for n in [0, 1, 3, 127, 128, 129, 1023, 1024, 1025, 4097] {
            let mut sample = || {
                (0..n)
                    .map(|_| Gf2_128::from(Block::random(&mut rng)))
                    .collect::<Vec<_>>()
            };
            let a = sample();
            let b = sample();
            let expected = a
                .iter()
                .zip(&b)
                .fold(Gf2_128::new(0), |acc, (&x, &y)| acc + x * y);
            assert_eq!(Gf2_128::inner_product(&a, &b), expected);
        }
    }

    #[test]
    fn correction_blocks_keep_existing_ole_wire_and_json() -> Result<()> {
        let mut rng = StdRng::seed_from_u64(0x3f9a_7ea1);
        for n in [0, 1, 127, 384, 4096] {
            let mut blocks = || (0..n).map(|_| rng.random::<[u8; 16]>()).collect::<Vec<_>>();
            let (a, b) = (blocks(), blocks());
            let seed = [0x3a; 32];
            let legacy = bincode::serialize(&(seed, &a, &b))?;
            let v: MascotOleV1Msg = bincode::deserialize(&legacy)?;
            let p: MascotOleP1Msg = bincode::deserialize(&legacy)?;
            assert_eq!((&v.ole_nonce, &v.corr_p, &v.corr_m), (&seed, &a, &b));
            assert_eq!((&p.r_seed, &p.eps, &p.m_eps), (&seed, &a, &b));
            assert_eq!(bincode::serialize(&v)?, legacy);
            assert_eq!(bincode::serialize(&p)?, legacy);
            assert!(bincode::deserialize::<MascotOleV1Msg>(&legacy[..legacy.len() - 1]).is_err());
            if n == 1 {
                let json = serde_json::json!({"ole_nonce": seed, "corr_p": a, "corr_m": b});
                assert_eq!(serde_json::to_value(&v)?, json);
                let decoded: MascotOleV1Msg = serde_json::from_value(json)?;
                assert_eq!(bincode::serialize(&decoded)?, legacy);
            }
        }
        Ok(())
    }

    #[test]
    fn fixed_monomials_match_general_field_products() {
        let mut rng = StdRng::seed_from_u64(0x5eed_781d);
        for value in [
            Block::ZERO,
            Block::ONE,
            Block::ONES,
            Block::random(&mut rng),
        ] {
            let mut power = u128::from_le_bytes(value.to_bytes());
            for mono in Block::MONOMIAL {
                assert_eq!(power.to_le_bytes(), value.gfmul(mono).to_bytes());
                power = mul_x(power);
            }
        }

        let blocks = Block::random_array::<128, _>(&mut rng);
        let direct = Block::inn_prdt_red(&blocks, &Block::MONOMIAL);
        assert_eq!(pack_rcot_block_sender(&blocks), direct);
        assert_eq!(pack_rcot_block_receiver(&[false; 128], &blocks).1, direct);

        let reversed: [Block; 128] = std::array::from_fn(|i| blocks[i ^ 7]);
        let expected = Block::inn_prdt_red(&reversed, &Block::MONOMIAL);
        assert_eq!(
            macs_to_ghash_vole(&Mac::from_blocks(blocks.to_vec())),
            expected
        );
        assert_eq!(
            keys_to_ghash_vole(&Key::from_blocks(blocks.to_vec())),
            expected
        );
    }

    #[test]
    fn test_constant_time_pack_rcot_block_roundtrip() {
        let mut rng = StdRng::seed_from_u64(0x5eed_c700);
        let delta = Delta::random(&mut rng).into_inner();

        let cases: [[bool; 128]; 4] = [
            [false; 128],
            [true; 128],
            std::array::from_fn(|i| i % 2 == 1),
            std::array::from_fn(|_| rng.random()),
        ];
        for choices in cases {
            let keys: [Block; 128] = std::array::from_fn(|_| Block::new(rng.random()));
            let msgs: [Block; 128] = std::array::from_fn(|i| {
                if choices[i] {
                    keys[i] ^ delta
                } else {
                    keys[i]
                }
            });
            let packed_key = pack_rcot_block_sender(&keys);
            let (val, mac) = pack_rcot_block_receiver(&choices, &msgs);
            assert_eq!(mac, packed_key ^ val.gfmul(delta));

            let val_bytes = val.to_bytes();
            for (i, &c) in choices.iter().enumerate() {
                assert_eq!(((val_bytes[i / 8] >> (i % 8)) & 1) != 0, c);
            }
        }
    }

    #[test]
    fn test_auth_elem_debug_redacts_secrets() {
        let val = Block::new([0xde; 16]);
        let mac = Block::new([0xad; 16]);
        let key = Block::new([0xbe; 16]);

        let prover = AuthElemProver { val, mac };
        let verifier = AuthElemVerifier { key };

        let dbg_p = format!("{prover:?}");
        assert!(dbg_p.contains("AuthElemProver"));
        assert!(dbg_p.contains("<redacted>"));
        assert!(!dbg_p.contains(&format!("{val:?}")));
        assert!(!dbg_p.contains(&format!("{mac:?}")));
        assert!(!dbg_p.contains("222")); // 0xde decimal
        assert!(!dbg_p.contains("173")); // 0xad decimal
        assert!(!dbg_p.contains("dead"));

        let dbg_v = format!("{verifier:?}");
        assert!(dbg_v.contains("AuthElemVerifier"));
        assert!(dbg_v.contains("<redacted>"));
        assert!(!dbg_v.contains(&format!("{key:?}")));
        assert!(!dbg_v.contains("190")); // 0xbe decimal
        assert!(!dbg_v.contains("bebe"));
    }

    #[test]
    fn test_zeroize_raw_guard_scrubs_inline_bytes() {
        let mut slot = std::mem::MaybeUninit::new(ZeroizeRawGuard::new([0xA5u8; 64]));
        assert_eq!(&**unsafe { slot.assume_init_ref() }, &[0xA5u8; 64]);
        unsafe {
            std::ptr::drop_in_place(slot.as_mut_ptr());
            let raw = std::slice::from_raw_parts(
                slot.as_ptr().cast::<u8>(),
                std::mem::size_of::<ZeroizeRawGuard<[u8; 64]>>(),
            );
            assert!(
                raw.iter().all(|&b| b == 0),
                "ZeroizeRawGuard::drop must scrub all inline bytes"
            );
        }
    }

    #[test]
    fn paired_pads_match_incremental_blake3_transcripts() {
        let mut rng = StdRng::seed_from_u64(0x5eed_00b3);
        for t in [0, 0x0123_4567, u32::MAX] {
            let sid = rng.random();
            for j in 0..MASCOT_TAU as u8 {
                for i in [0, 19, 127] {
                    let key = Block::random(&mut rng);
                    let (value, mac) = tcr_pads(&sid, t, j, i, key);
                    for (selector, pad) in [(0, value), (1, mac)] {
                        let mut reference = Hasher::new();
                        reference.update(b"noldor/mascot-tcr-v1");
                        reference.update(&sid);
                        reference.update(&t.to_le_bytes());
                        reference.update(&[j, i, selector]);
                        reference.update(key.as_bytes());
                        assert_eq!(pad.as_bytes(), &reference.finalize().as_bytes()[..16]);
                    }
                }
            }
        }
    }
}
