//! NSA CNSA 2.0 Boolean circuits for QuickSilver (`mpz-zk`) verification of
//! `TLS_AES_256_GCM_SHA384` (`AES-256-GCM` + `SHA-384` HKDF) alongside `X25519MLKEM768` (`0x11EC`).
//!
//! All circuits follow `mpz_memory_core::binary` wire conventions:
//! - Byte arrays `Array<U8, N>` are laid out in index order `bytes[0..N]`.
//! - Within each `U8`, bits are stored in **LSB0** order: wire `i * 8 + bit` holds
//!   `(bytes[i] >> bit) & 1` for `bit in 0..8`.
//!
//! Circuit gate budgets (1 AND gate = 1 bit of prover->verifier communication in QuickSilver):
//! - [`sha384_compress_circuit`]: **57,947 AND gates** (~7.24 KB per 128-byte SHA-384 compression)
//! - [`aes256_ks_circuit`]: **1,664 AND gates** (52 Boyar-Peralta S-boxes × 32 ANDs = 208 bytes)
//! - [`aes256_post_ks_circuit`]: **7,168 AND gates** (224 Boyar-Peralta S-boxes × 32 ANDs = 896 bytes)

use std::sync::{Arc, OnceLock};

use hmac::{Hmac, Mac};
use mpz_circuits::{Circuit, CircuitBuilder, Feed, Node};
use sha2::{Digest, Sha384};

type Byte = [Node<Feed>; 8];
type Word64 = [Node<Feed>; 64];

/// FIPS 180-4 Section 5.3.4 SHA-384 initial hash values `H^(0)_0 .. H^(0)_7` as big-endian bytes.
#[rustfmt::skip]
pub const SHA384_IV_BYTES: [u8; 64] = [
    0xcb, 0xbb, 0x9d, 0x5d, 0xc1, 0x05, 0x9e, 0xd8, // H0 = 0xcbbb9d5dc1059ed8
    0x62, 0x9a, 0x29, 0x2a, 0x36, 0x7c, 0xd5, 0x07, // H1 = 0x629a292a367cd507
    0x91, 0x59, 0x01, 0x5a, 0x30, 0x70, 0xdd, 0x17, // H2 = 0x9159015a3070dd17
    0x15, 0x2f, 0xec, 0xd8, 0xf7, 0x0e, 0x59, 0x39, // H3 = 0x152fecd8f70e5939
    0x67, 0x33, 0x26, 0x67, 0xff, 0xc0, 0x0b, 0x31, // H4 = 0x67332667ffc00b31
    0x8e, 0xb4, 0x4a, 0x87, 0x68, 0x58, 0x15, 0x11, // H5 = 0x8eb44a8768581511
    0xdb, 0x0c, 0x2e, 0x0d, 0x64, 0xf9, 0x8f, 0xa7, // H6 = 0xdb0c2e0d64f98fa7
    0x47, 0xb5, 0x48, 0x1d, 0xbe, 0xfa, 0x4f, 0xa4, // H7 = 0x47b5481dbefa4fa4
];

/// FIPS 180-4 Section 4.2.3 SHA-512 / SHA-384 80 round constants `K_0 .. K_79`.
#[rustfmt::skip]
const SHA512_K: [u64; 80] = [
    0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc,
    0x3956c25bf348b538, 0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118,
    0xd807aa98a3030242, 0x12835b0145706fbe, 0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235, 0xc19bf174cf692694,
    0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
    0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5,
    0x983e5152ee66dfab, 0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2, 0xd5a79147930aa725, 0x06ca6351e003826f, 0x142929670a0e6e70,
    0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed, 0x53380d139d95b3df,
    0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
    0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30,
    0xd192e819d6ef5218, 0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8, 0x1e376c085141ab53, 0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373, 0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
    0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b,
    0xca273eceea26619c, 0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178,
    0x06f067aa72176fba, 0x0a637dc5a2c898a6, 0x113f9804bef90dae, 0x1b710b35131c471b,
    0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc, 0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817,
];

/// AES-256 key expansion round constants `Rcon[1..=7]` (FIPS 197 §5.2).
const AES256_RCON: [u8; 8] = [0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40];

/// AES `ShiftRows` permutation in column-major state indexing `state[col * 4 + row]`.
const AES_SHIFT_ROWS: [usize; 16] = [0, 5, 10, 15, 4, 9, 14, 3, 8, 13, 2, 7, 12, 1, 6, 11];

static SHA384_COMPRESS_CIRCUIT: OnceLock<Arc<Circuit>> = OnceLock::new();
static AES256_KS_CIRCUIT: OnceLock<Arc<Circuit>> = OnceLock::new();
static AES256_POST_KS_CIRCUIT: OnceLock<Arc<Circuit>> = OnceLock::new();

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Returns the lazily-built, cached FIPS 180-4 SHA-384 / SHA-512 single-block compression circuit.
///
/// Circuit signature (`mpz_memory_core::binary` `Array<U8, N>`, LSB0 per byte):
/// - Input 0: `state: Array<U8, 64>` — 8 big-endian 64-bit state words `H0..H7` (512 bits).
/// - Input 1: `block: Array<U8, 128>` — 16 big-endian 64-bit message words `W0..W15` (1024 bits).
/// - Output 0: `next_state: Array<U8, 64>` — updated 8 big-endian 64-bit state words (512 bits).
///
/// For final SHA-384 digest extraction after compressing the padded final block, callers simply
/// truncate `next_state` to its first 48 bytes (`next_state[0..48]`).
pub fn sha384_compress_circuit() -> Arc<Circuit> {
    SHA384_COMPRESS_CIRCUIT
        .get_or_init(|| Arc::new(build_sha384_compress_circuit()))
        .clone()
}

/// Native Rust FIPS 180-4 SHA-384 / SHA-512 compression function matching
/// [`sha384_compress_circuit`] bit-for-bit on big-endian `[u8; 64]` states and `[u8; 128]` blocks.
pub fn sha384_compress_native(state: [u8; 64], block: &[u8; 128]) -> [u8; 64] {
    let mut h: [u64; 8] = std::array::from_fn(|i| {
        u64::from_be_bytes(state[i * 8..(i + 1) * 8].try_into().unwrap())
    });

    let mut w = [0u64; 80];
    for i in 0..16 {
        w[i] = u64::from_be_bytes(block[i * 8..(i + 1) * 8].try_into().unwrap());
    }
    for t in 16..80 {
        let s0 = w[t - 15].rotate_right(1) ^ w[t - 15].rotate_right(8) ^ (w[t - 15] >> 7);
        let s1 = w[t - 2].rotate_right(19) ^ w[t - 2].rotate_right(61) ^ (w[t - 2] >> 6);
        w[t] = s1
            .wrapping_add(w[t - 7])
            .wrapping_add(s0)
            .wrapping_add(w[t - 16]);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
    for t in 0..80 {
        let big_s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = hh
            .wrapping_add(big_s1)
            .wrapping_add(ch)
            .wrapping_add(SHA512_K[t])
            .wrapping_add(w[t]);
        let big_s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = big_s0.wrapping_add(maj);

        hh = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }

    let working = [a, b, c, d, e, f, g, hh];
    for i in 0..8 {
        h[i] = h[i].wrapping_add(working[i]);
    }

    let mut out = [0u8; 64];
    for i in 0..8 {
        out[i * 8..(i + 1) * 8].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

/// Computes RFC 8446 §7.1 `derived_early_384 = HKDF-SHA384-Expand-Label(HKDF-SHA384-Extract(0^48, 0^48), "derived", SHA384(""), 48)`.
pub fn derived_early_secret_384() -> [u8; 48] {
    type HmacSha384 = Hmac<Sha384>;

    // early_secret = HKDF-Extract(salt = 0^48, IKM = 0^48) = HMAC-SHA384(0^48, 0^48)
    let mut extract_mac =
        HmacSha384::new_from_slice(&[0u8; 48]).expect("HMAC-SHA384 accepts any key length");
    extract_mac.update(&[0u8; 48]);
    let early_secret = extract_mac.finalize().into_bytes();

    // empty_hash = SHA-384("")
    let empty_hash = Sha384::digest(b"");

    // HkdfLabel { uint16 length = 48; opaque label = "tls13 derived"; opaque context = SHA384(""); } || 0x01
    let label = b"tls13 derived";
    let mut info = Vec::with_capacity(2 + 1 + label.len() + 1 + empty_hash.len() + 1);
    info.extend_from_slice(&(48u16).to_be_bytes());
    info.push(label.len() as u8);
    info.extend_from_slice(label);
    info.push(empty_hash.len() as u8);
    info.extend_from_slice(&empty_hash);
    info.push(0x01);

    let mut expand_mac =
        HmacSha384::new_from_slice(&early_secret).expect("HMAC-SHA384 accepts any key length");
    expand_mac.update(&info);
    let derived = expand_mac.finalize().into_bytes();

    let mut out = [0u8; 48];
    out.copy_from_slice(&derived);
    out
}

/// Precomputes the inner (`ipad = 0x36`) and outer (`opad = 0x5c`) SHA-384 compression states
/// keyed by `derived_early_384`, padded to the 128-byte SHA-384 block size.
///
/// With these precomputed 64-byte states, computing `handshake_secret = HMAC-SHA384(derived_early_384, Z)`
/// for a 64-byte `X25519MLKEM768` shared secret `Z` requires only 2 calls to [`sha384_compress_circuit`].
pub fn precompute_derived_early_sha384_hmac_states() -> ([u8; 64], [u8; 64]) {
    let key = derived_early_secret_384();
    let mut ipad_block = [0x36u8; 128];
    let mut opad_block = [0x5cu8; 128];
    for i in 0..48 {
        ipad_block[i] ^= key[i];
        opad_block[i] ^= key[i];
    }
    let inner_state = sha384_compress_native(SHA384_IV_BYTES, &ipad_block);
    let outer_state = sha384_compress_native(SHA384_IV_BYTES, &opad_block);
    (inner_state, outer_state)
}

/// Returns the lazily-built, cached FIPS 197 AES-256 key expansion circuit (14 rounds -> 15 round keys).
///
/// Circuit signature (`mpz_memory_core::binary` `Array<U8, N>`, LSB0 per byte):
/// - Input 0: `key: Array<U8, 32>` — 32-byte AES-256 key (256 bits).
/// - Output 0: `round_keys: Array<U8, 240>` — 15 × 16-byte round keys (1920 bits).
///
/// Uses the Boyar-Peralta 32-AND tower-field S-box (52 S-boxes -> 1,664 AND gates total).
pub fn aes256_ks_circuit() -> Arc<Circuit> {
    AES256_KS_CIRCUIT
        .get_or_init(|| Arc::new(build_aes256_ks_circuit()))
        .clone()
}

/// Returns the lazily-built, cached FIPS 197 AES-256 single-block encryption circuit given
/// pre-expanded round keys from [`aes256_ks_circuit`].
///
/// Circuit signature (`mpz_memory_core::binary` `Array<U8, N>`, LSB0 per byte):
/// - Input 0: `round_keys: Array<U8, 240>` — 15 × 16-byte round keys (1920 bits).
/// - Input 1: `plaintext: Array<U8, 16>` — 16-byte block (128 bits).
/// - Output 0: `ciphertext: Array<U8, 16>` — 16-byte encrypted block (128 bits).
///
/// Uses the Boyar-Peralta 32-AND tower-field S-box across all 14 rounds (224 S-boxes ->
/// 7,168 AND gates total = 896 bytes per block in QuickSilver).
pub fn aes256_post_ks_circuit() -> Arc<Circuit> {
    AES256_POST_KS_CIRCUIT
        .get_or_init(|| Arc::new(build_aes256_post_ks_circuit()))
        .clone()
}

// ---------------------------------------------------------------------------
// Internal circuit builders & wire primitives
// ---------------------------------------------------------------------------

/// Emits an output byte through `Gate::Id` so every output wire has a dedicated feed ID that
/// cannot alias an input wire or an intermediate wire read by subsequent gates in `CircuitBuilder::build`.
fn emit_output_byte(builder: &mut CircuitBuilder, byte: &Byte) {
    for &bit in byte {
        let out = builder.add_id_gate(bit);
        debug_assert!(out.id() >= 2, "circuit output wire must not be a constant");
        builder.add_output(out);
    }
}

fn read_input_byte(builder: &mut CircuitBuilder) -> Byte {
    std::array::from_fn(|_| builder.add_input())
}

// --- SHA-384 / SHA-512 bit-level helpers (Word64 in LSB0 order: bit 0 = LSB, bit 63 = MSB) ---

/// Converts 8 big-endian bytes (each LSB0) into a 64-bit LSB0 word.
fn be_bytes_to_word64(be_bytes: &[Byte]) -> Word64 {
    debug_assert_eq!(be_bytes.len(), 8);
    std::array::from_fn(|k| be_bytes[7 - (k / 8)][k % 8])
}

/// Converts a 64-bit LSB0 word into 8 big-endian bytes (each LSB0).
fn word64_to_be_bytes(word: &Word64) -> [Byte; 8] {
    std::array::from_fn(|byte_idx| {
        let shift = (7 - byte_idx) * 8;
        std::array::from_fn(|bit_idx| word[shift + bit_idx])
    })
}

fn const_word64(builder: &CircuitBuilder, value: u64) -> Word64 {
    let zero = builder.get_const_zero();
    let one = builder.get_const_one();
    std::array::from_fn(|i| if ((value >> i) & 1) != 0 { one } else { zero })
}

/// Right-rotates a 64-bit LSB0 word by `n` bits (`ROTR^n`).
fn rotr64(word: &Word64, n: usize) -> Word64 {
    std::array::from_fn(|i| word[(i + n) % 64])
}

/// Logical right-shifts a 64-bit LSB0 word by `n` bits (`SHR^n`).
fn shr64(builder: &CircuitBuilder, word: &Word64, n: usize) -> Word64 {
    let zero = builder.get_const_zero();
    std::array::from_fn(|i| if i + n < 64 { word[i + n] } else { zero })
}

fn xor3_word64(builder: &mut CircuitBuilder, a: &Word64, b: &Word64, c: &Word64) -> Word64 {
    std::array::from_fn(|i| {
        let ab = builder.add_xor_gate(a[i], b[i]);
        builder.add_xor_gate(ab, c[i])
    })
}

/// 64-bit wrapping ripple-carry adder (63 AND gates for two variable inputs; automatically folds
/// trailing zero bits and the lowest set bit when one operand is a compile-time constant).
fn add64(builder: &mut CircuitBuilder, a: &Word64, b: &Word64) -> Word64 {
    let mut sum = [builder.get_const_zero(); 64];

    // Bit 0: half adder.
    sum[0] = builder.add_xor_gate(a[0], b[0]);
    let mut carry = builder.add_and_gate(a[0], b[0]);

    // Bits 1..63: 1-AND full adders: C_OUT = C_IN ^ ((A ^ C_IN) & (B ^ C_IN)).
    for i in 1..63 {
        let ab = builder.add_xor_gate(a[i], b[i]);
        sum[i] = builder.add_xor_gate(ab, carry);
        let ac = builder.add_xor_gate(a[i], carry);
        let bc = builder.add_xor_gate(b[i], carry);
        let and = builder.add_and_gate(ac, bc);
        carry = builder.add_xor_gate(and, carry);
    }

    // Bit 63: sum bit only (no carry-out).
    let ab = builder.add_xor_gate(a[63], b[63]);
    sum[63] = builder.add_xor_gate(ab, carry);

    sum
}

/// FIPS 180-4 `Ch(x, y, z) = (x & y) ^ (!x & z) = z ^ (x & (y ^ z))` — 64 AND gates.
fn ch64(builder: &mut CircuitBuilder, x: &Word64, y: &Word64, z: &Word64) -> Word64 {
    std::array::from_fn(|i| {
        let yz = builder.add_xor_gate(y[i], z[i]);
        let x_yz = builder.add_and_gate(x[i], yz);
        builder.add_xor_gate(z[i], x_yz)
    })
}

/// FIPS 180-4 `Maj(x, y, z) = (x & y) ^ (x & z) ^ (y & z) = x ^ ((x ^ y) & (x ^ z))` — 64 AND gates.
fn maj64(builder: &mut CircuitBuilder, x: &Word64, y: &Word64, z: &Word64) -> Word64 {
    std::array::from_fn(|i| {
        let xy = builder.add_xor_gate(x[i], y[i]);
        let xz = builder.add_xor_gate(x[i], z[i]);
        let and = builder.add_and_gate(xy, xz);
        builder.add_xor_gate(x[i], and)
    })
}

fn build_sha384_compress_circuit() -> Circuit {
    let mut builder = CircuitBuilder::new();

    // Input 0: state (64 bytes = 8 big-endian u64 words)
    let state_bytes: [Byte; 64] = std::array::from_fn(|_| read_input_byte(&mut builder));
    // Input 1: block (128 bytes = 16 big-endian u64 words)
    let block_bytes: [Byte; 128] = std::array::from_fn(|_| read_input_byte(&mut builder));

    let init_h: [Word64; 8] = std::array::from_fn(|i| be_bytes_to_word64(&state_bytes[i * 8..(i + 1) * 8]));

    // Message schedule W[0..80]
    let mut w: Vec<Word64> = Vec::with_capacity(80);
    for i in 0..16 {
        w.push(be_bytes_to_word64(&block_bytes[i * 8..(i + 1) * 8]));
    }
    for t in 16..80 {
        let w15_shr7 = shr64(&builder, &w[t - 15], 7);
        let s0 = xor3_word64(
            &mut builder,
            &rotr64(&w[t - 15], 1),
            &rotr64(&w[t - 15], 8),
            &w15_shr7,
        );
        let w2_shr6 = shr64(&builder, &w[t - 2], 6);
        let s1 = xor3_word64(
            &mut builder,
            &rotr64(&w[t - 2], 19),
            &rotr64(&w[t - 2], 61),
            &w2_shr6,
        );
        let sum_a = add64(&mut builder, &s1, &w[t - 7]);
        let sum_b = add64(&mut builder, &s0, &w[t - 16]);
        let wt = add64(&mut builder, &sum_a, &sum_b);
        w.push(wt);
    }

    // 80 compression rounds
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = init_h;
    for t in 0..80 {
        let big_s1 = xor3_word64(
            &mut builder,
            &rotr64(&e, 14),
            &rotr64(&e, 18),
            &rotr64(&e, 41),
        );
        let ch_val = ch64(&mut builder, &e, &f, &g);
        let k_const = const_word64(&builder, SHA512_K[t]);
        let wk = add64(&mut builder, &w[t], &k_const);
        let h_s1 = add64(&mut builder, &h, &big_s1);
        let ch_wk = add64(&mut builder, &ch_val, &wk);
        let t1 = add64(&mut builder, &h_s1, &ch_wk);

        let big_s0 = xor3_word64(
            &mut builder,
            &rotr64(&a, 28),
            &rotr64(&a, 34),
            &rotr64(&a, 39),
        );
        let maj_val = maj64(&mut builder, &a, &b, &c);
        let t2 = add64(&mut builder, &big_s0, &maj_val);

        h = g;
        g = f;
        f = e;
        e = add64(&mut builder, &d, &t1);
        d = c;
        c = b;
        b = a;
        a = add64(&mut builder, &t1, &t2);
    }

    // Feed-forward: next_H[i] = init_H[i] + working[i]
    let working = [a, b, c, d, e, f, g, h];
    for i in 0..8 {
        let next_word = add64(&mut builder, &init_h[i], &working[i]);
        let be_bytes = word64_to_be_bytes(&next_word);
        for byte in &be_bytes {
            emit_output_byte(&mut builder, byte);
        }
    }

    builder.build().expect("valid SHA-384 compression circuit")
}

// --- AES-256 bit-level helpers & Boyar-Peralta 32-AND tower-field S-box ---

fn xor_byte(builder: &mut CircuitBuilder, a: &Byte, b: &Byte) -> Byte {
    std::array::from_fn(|i| builder.add_xor_gate(a[i], b[i]))
}

fn xor_byte_const(builder: &mut CircuitBuilder, a: &Byte, c: u8) -> Byte {
    std::array::from_fn(|i| {
        if ((c >> i) & 1) != 0 {
            builder.add_inv_gate(a[i])
        } else {
            a[i]
        }
    })
}

/// Boyar-Peralta (SEA 2010 / IACR ePrint 2009/191) minimal-AND AES S-box:
/// **EXACTLY 32 AND gates** (plus 83 XOR and 4 INV gates).
///
/// Input `byte` and returned output byte are both in `mpz_memory_core` LSB0 bit order
/// (`byte[0]` = LSB, `byte[7]` = MSB).
fn aes_sbox(builder: &mut CircuitBuilder, byte: &Byte) -> Byte {
    // Boyar-Peralta uses MSB-first bit numbering x0 (MSB) .. x7 (LSB).
    let x0 = byte[7];
    let x1 = byte[6];
    let x2 = byte[5];
    let x3 = byte[4];
    let x4 = byte[3];
    let x5 = byte[2];
    let x6 = byte[1];
    let x7 = byte[0];

    // Top linear transformation (23 XORs)
    let y14 = builder.add_xor_gate(x3, x5);
    let y13 = builder.add_xor_gate(x0, x6);
    let y9 = builder.add_xor_gate(x0, x3);
    let y8 = builder.add_xor_gate(x0, x5);
    let t0 = builder.add_xor_gate(x1, x2);
    let y1 = builder.add_xor_gate(t0, x7);
    let y4 = builder.add_xor_gate(y1, x3);
    let y12 = builder.add_xor_gate(y13, y14);
    let y2 = builder.add_xor_gate(y1, x0);
    let y5 = builder.add_xor_gate(y1, x6);
    let y3 = builder.add_xor_gate(y5, y8);
    let t1 = builder.add_xor_gate(x4, y12);
    let y15 = builder.add_xor_gate(t1, x5);
    let y20 = builder.add_xor_gate(t1, x1);
    let y6 = builder.add_xor_gate(y15, x7);
    let y10 = builder.add_xor_gate(y15, t0);
    let y11 = builder.add_xor_gate(y20, y9);
    let y7 = builder.add_xor_gate(x7, y11);
    let y17 = builder.add_xor_gate(y10, y11);
    let y19 = builder.add_xor_gate(y10, y8);
    let y16 = builder.add_xor_gate(t0, y11);
    let y21 = builder.add_xor_gate(y13, y16);
    let y18 = builder.add_xor_gate(x0, y16);

    // Middle non-linear layer: GF(2^8) inversion in tower field (EXACTLY 32 AND gates)
    let t2 = builder.add_and_gate(y12, y15); // AND 1
    let t3 = builder.add_and_gate(y3, y6); // AND 2
    let t4 = builder.add_xor_gate(t3, t2);
    let t5 = builder.add_and_gate(y4, x7); // AND 3
    let t6 = builder.add_xor_gate(t5, t2);
    let t7 = builder.add_and_gate(y13, y16); // AND 4
    let t8 = builder.add_and_gate(y5, y1); // AND 5
    let t9 = builder.add_xor_gate(t8, t7);
    let t10 = builder.add_and_gate(y2, y7); // AND 6
    let t11 = builder.add_xor_gate(t10, t7);
    let t12 = builder.add_and_gate(y9, y11); // AND 7
    let t13 = builder.add_and_gate(y14, y17); // AND 8
    let t14 = builder.add_xor_gate(t13, t12);
    let t15 = builder.add_and_gate(y8, y10); // AND 9
    let t16 = builder.add_xor_gate(t15, t12);
    let t17 = builder.add_xor_gate(t4, t14);
    let t18 = builder.add_xor_gate(t6, t16);
    let t19 = builder.add_xor_gate(t9, t14);
    let t20 = builder.add_xor_gate(t11, t16);
    let t21 = builder.add_xor_gate(t17, y20);
    let t22 = builder.add_xor_gate(t18, y19);
    let t23 = builder.add_xor_gate(t19, y21);
    let t24 = builder.add_xor_gate(t20, y18);
    let t25 = builder.add_xor_gate(t21, t22);
    let t26 = builder.add_and_gate(t21, t23); // AND 10
    let t27 = builder.add_xor_gate(t24, t26);
    let t28 = builder.add_and_gate(t25, t27); // AND 11
    let t29 = builder.add_xor_gate(t28, t22);
    let t30 = builder.add_xor_gate(t23, t24);
    let t31 = builder.add_xor_gate(t22, t26);
    let t32 = builder.add_and_gate(t31, t30); // AND 12
    let t33 = builder.add_xor_gate(t32, t24);
    let t34 = builder.add_xor_gate(t23, t33);
    let t35 = builder.add_xor_gate(t27, t33);
    let t36 = builder.add_and_gate(t24, t35); // AND 13
    let t37 = builder.add_xor_gate(t36, t34);
    let t38 = builder.add_xor_gate(t27, t36);
    let t39 = builder.add_and_gate(t29, t38); // AND 14
    let t40 = builder.add_xor_gate(t25, t39);
    let t41 = builder.add_xor_gate(t40, t37);
    let t42 = builder.add_xor_gate(t29, t33);
    let t43 = builder.add_xor_gate(t29, t40);
    let t44 = builder.add_xor_gate(t33, t37);
    let t45 = builder.add_xor_gate(t42, t41);

    let z0 = builder.add_and_gate(t44, y15); // AND 15
    let z1 = builder.add_and_gate(t37, y6); // AND 16
    let z2 = builder.add_and_gate(t33, x7); // AND 17
    let z3 = builder.add_and_gate(t43, y16); // AND 18
    let z4 = builder.add_and_gate(t40, y1); // AND 19
    let z5 = builder.add_and_gate(t29, y7); // AND 20
    let z6 = builder.add_and_gate(t42, y11); // AND 21
    let z7 = builder.add_and_gate(t45, y17); // AND 22
    let z8 = builder.add_and_gate(t41, y10); // AND 23
    let z9 = builder.add_and_gate(t44, y12); // AND 24
    let z10 = builder.add_and_gate(t37, y3); // AND 25
    let z11 = builder.add_and_gate(t33, y4); // AND 26
    let z12 = builder.add_and_gate(t43, y13); // AND 27
    let z13 = builder.add_and_gate(t40, y5); // AND 28
    let z14 = builder.add_and_gate(t29, y2); // AND 29
    let z15 = builder.add_and_gate(t42, y9); // AND 30
    let z16 = builder.add_and_gate(t45, y14); // AND 31
    let z17 = builder.add_and_gate(t41, y8); // AND 32

    // Bottom linear transformation + affine constant 0x63 (30 XORs, 4 INVs)
    let t46 = builder.add_xor_gate(z15, z16);
    let t47 = builder.add_xor_gate(z10, z11);
    let t48 = builder.add_xor_gate(z5, z13);
    let t49 = builder.add_xor_gate(z9, z10);
    let t50 = builder.add_xor_gate(z2, z12);
    let t51 = builder.add_xor_gate(z2, z5);
    let t52 = builder.add_xor_gate(z7, z8);
    let t53 = builder.add_xor_gate(z0, z3);
    let t54 = builder.add_xor_gate(z6, z7);
    let t55 = builder.add_xor_gate(z16, z17);
    let t56 = builder.add_xor_gate(z12, t48);
    let t57 = builder.add_xor_gate(t50, t53);
    let t58 = builder.add_xor_gate(z4, t46);
    let t59 = builder.add_xor_gate(z3, t54);
    let t60 = builder.add_xor_gate(t46, t57);
    let t61 = builder.add_xor_gate(z14, t57);
    let t62 = builder.add_xor_gate(t52, t58);
    let t63 = builder.add_xor_gate(t49, t58);
    let t64 = builder.add_xor_gate(z4, t59);
    let t65 = builder.add_xor_gate(t61, t62);
    let t66 = builder.add_xor_gate(z1, t63);

    let s0 = builder.add_xor_gate(t59, t63);
    let s6_x = builder.add_xor_gate(t56, t62);
    let s6 = builder.add_inv_gate(s6_x);
    let s7_x = builder.add_xor_gate(t48, t60);
    let s7 = builder.add_inv_gate(s7_x);
    let t67 = builder.add_xor_gate(t64, t65);
    let s3 = builder.add_xor_gate(t53, t66);
    let s4 = builder.add_xor_gate(t51, t66);
    let s5 = builder.add_xor_gate(t47, t65);
    let s1_x = builder.add_xor_gate(t64, s3);
    let s1 = builder.add_inv_gate(s1_x);
    let s2_x = builder.add_xor_gate(t55, t67);
    let s2 = builder.add_inv_gate(s2_x);

    // Return in LSB0 order: s7 (LSB) .. s0 (MSB).
    [s7, s6, s5, s4, s3, s2, s1, s0]
}

/// Multiplication by `x` (`0x02`) in `GF(2^8) / (x^8 + x^4 + x^3 + x + 1)` — 3 XOR gates, 0 ANDs.
fn xtime(builder: &mut CircuitBuilder, a: &Byte) -> Byte {
    [
        a[7],
        builder.add_xor_gate(a[0], a[7]),
        a[1],
        builder.add_xor_gate(a[2], a[7]),
        builder.add_xor_gate(a[3], a[7]),
        a[4],
        a[5],
        a[6],
    ]
}

fn build_aes256_ks_circuit() -> Circuit {
    let mut builder = CircuitBuilder::new();

    // Input 0: 32-byte AES-256 key (Nk = 8 words of 4 bytes).
    let key: [Byte; 32] = std::array::from_fn(|_| read_input_byte(&mut builder));

    // Expanded key words w[0..60] (15 round keys × 4 words = 240 bytes).
    let mut w: Vec<[Byte; 4]> = Vec::with_capacity(60);
    for i in 0..8 {
        w.push([key[4 * i], key[4 * i + 1], key[4 * i + 2], key[4 * i + 3]]);
    }

    for i in 8..60 {
        let mut temp = w[i - 1];
        if i % 8 == 0 {
            // RotWord + SubWord + Rcon[i / 8]
            temp = [
                aes_sbox(&mut builder, &temp[1]),
                aes_sbox(&mut builder, &temp[2]),
                aes_sbox(&mut builder, &temp[3]),
                aes_sbox(&mut builder, &temp[0]),
            ];
            temp[0] = xor_byte_const(&mut builder, &temp[0], AES256_RCON[i / 8]);
        } else if i % 8 == 4 {
            // AES-256 extra SubWord (no RotWord, no Rcon)
            temp = [
                aes_sbox(&mut builder, &temp[0]),
                aes_sbox(&mut builder, &temp[1]),
                aes_sbox(&mut builder, &temp[2]),
                aes_sbox(&mut builder, &temp[3]),
            ];
        }

        let prev = w[i - 8];
        let next_word = std::array::from_fn(|j| xor_byte(&mut builder, &prev[j], &temp[j]));
        w.push(next_word);
    }

    for word in &w {
        for byte in word {
            emit_output_byte(&mut builder, byte);
        }
    }

    builder.build().expect("valid AES-256 key schedule circuit")
}

fn build_aes256_post_ks_circuit() -> Circuit {
    let mut builder = CircuitBuilder::new();

    // Input 0: 15 round keys × 16 bytes = 240 bytes.
    let round_keys: [[Byte; 16]; 15] =
        std::array::from_fn(|_| std::array::from_fn(|_| read_input_byte(&mut builder)));
    // Input 1: 16-byte plaintext block.
    let mut state: [Byte; 16] = std::array::from_fn(|_| read_input_byte(&mut builder));

    // Initial AddRoundKey (round 0).
    for i in 0..16 {
        state[i] = xor_byte(&mut builder, &state[i], &round_keys[0][i]);
    }

    // Rounds 1..=14 (rounds 1..=13 include MixColumns; round 14 omits MixColumns).
    for round in 1..=14 {
        // SubBytes (16 × 32 = 512 AND gates per round)
        for byte in &mut state {
            *byte = aes_sbox(&mut builder, byte);
        }

        // ShiftRows (free wire permutation)
        let shifted: [Byte; 16] = std::array::from_fn(|i| state[AES_SHIFT_ROWS[i]]);
        state = shifted;

        // MixColumns (rounds 1..=13, 0 AND gates)
        if round < 14 {
            let mut mixed = state;
            for col in 0..4 {
                let s0 = state[4 * col];
                let s1 = state[4 * col + 1];
                let s2 = state[4 * col + 2];
                let s3 = state[4 * col + 3];

                let s01 = xor_byte(&mut builder, &s0, &s1);
                let s12 = xor_byte(&mut builder, &s1, &s2);
                let s23 = xor_byte(&mut builder, &s2, &s3);
                let s30 = xor_byte(&mut builder, &s3, &s0);
                let t = xor_byte(&mut builder, &s01, &s23);

                let x01 = xtime(&mut builder, &s01);
                let x12 = xtime(&mut builder, &s12);
                let x23 = xtime(&mut builder, &s23);
                let x30 = xtime(&mut builder, &s30);

                let s0t = xor_byte(&mut builder, &s0, &t);
                let s1t = xor_byte(&mut builder, &s1, &t);
                let s2t = xor_byte(&mut builder, &s2, &t);
                let s3t = xor_byte(&mut builder, &s3, &t);

                mixed[4 * col] = xor_byte(&mut builder, &s0t, &x01);
                mixed[4 * col + 1] = xor_byte(&mut builder, &s1t, &x12);
                mixed[4 * col + 2] = xor_byte(&mut builder, &s2t, &x23);
                mixed[4 * col + 3] = xor_byte(&mut builder, &s3t, &x30);
            }
            state = mixed;
        }

        // AddRoundKey
        for i in 0..16 {
            state[i] = xor_byte(&mut builder, &state[i], &round_keys[round][i]);
        }
    }

    for byte in &state {
        emit_output_byte(&mut builder, byte);
    }

    builder
        .build()
        .expect("valid AES-256 post-key-schedule circuit")
}

// ---------------------------------------------------------------------------
// Exhaustive plain-bit verification tests via `Circuit::evaluate`
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use aes::Aes256;
    use aes::cipher::{BlockEncrypt, KeyInit, generic_array::GenericArray};
    use mpz_circuits::evaluate;
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    /// NIST FIPS 197 Figure 7 AES S-box reference table.
    #[rustfmt::skip]
    const FIPS197_SBOX: [u8; 256] = [
        0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
        0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
        0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
        0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
        0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
        0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
        0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
        0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
        0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
        0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
        0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
        0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
        0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
        0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
        0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
        0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
    ];

    fn bytes_to_lsb0_bits(bytes: &[u8]) -> Vec<bool> {
        let mut bits = Vec::with_capacity(bytes.len() * 8);
        for &b in bytes {
            for bit in 0..8 {
                bits.push(((b >> bit) & 1) != 0);
            }
        }
        bits
    }

    fn lsb0_bits_to_bytes(bits: &[bool]) -> Vec<u8> {
        assert_eq!(bits.len() % 8, 0);
        bits.chunks_exact(8)
            .map(|chunk| {
                let mut byte = 0u8;
                for (bit, &val) in chunk.iter().enumerate() {
                    if val {
                        byte |= 1u8 << bit;
                    }
                }
                byte
            })
            .collect()
    }

    fn eval_sha384_compress(circ: &Circuit, state: [u8; 64], block: &[u8; 128]) -> [u8; 64] {
        let mut input_bits = bytes_to_lsb0_bits(&state);
        input_bits.extend(bytes_to_lsb0_bits(block));
        let out_bits = circ.evaluate(input_bits).unwrap();
        let out_bytes = lsb0_bits_to_bytes(&out_bits);
        out_bytes.try_into().unwrap()
    }

    fn pad_sha384_blocks(msg: &[u8]) -> Vec<[u8; 128]> {
        let bit_len = (msg.len() as u128) * 8;
        let mut padded = msg.to_vec();
        padded.push(0x80);
        while (padded.len() + 16) % 128 != 0 {
            padded.push(0x00);
        }
        padded.extend_from_slice(&bit_len.to_be_bytes());
        padded
            .chunks_exact(128)
            .map(|chunk| chunk.try_into().unwrap())
            .collect()
    }

    #[test]
    fn boyar_peralta_sbox_exhaustive_256() {
        let mut builder = CircuitBuilder::new();
        let input_byte = read_input_byte(&mut builder);
        let output_byte = aes_sbox(&mut builder, &input_byte);
        emit_output_byte(&mut builder, &output_byte);
        let sbox_circ = builder.build().unwrap();

        assert_eq!(
            sbox_circ.and_count(),
            32,
            "Boyar-Peralta S-box must use exactly 32 AND gates"
        );
        assert_eq!(sbox_circ.inputs().len(), 8);
        assert_eq!(sbox_circ.outputs().len(), 8);

        for x in 0u8..=255 {
            let out_bits = sbox_circ.evaluate(bytes_to_lsb0_bits(&[x])).unwrap();
            let got = lsb0_bits_to_bytes(&out_bits)[0];
            assert_eq!(
                got, FIPS197_SBOX[x as usize],
                "S-box mismatch at input 0x{x:02x}: got 0x{got:02x}, expected 0x{:02x}",
                FIPS197_SBOX[x as usize]
            );
        }
    }

    #[test]
    fn sha384_compress_matches_sha2_and_native() {
        let circ = sha384_compress_circuit();
        assert_eq!(circ.inputs().len(), (64 + 128) * 8);
        assert_eq!(circ.outputs().len(), 64 * 8);
        assert_eq!(circ.and_count(), 57_947);

        let multi_block_128: Vec<u8> = (0u8..128).collect();
        let cases: &[(&str, &[u8])] = &[
            ("empty", b""),
            ("abc", b"abc"),
            ("128B-multiblock", &multi_block_128),
        ];

        for &(label, msg) in cases {
            let blocks = pad_sha384_blocks(msg);
            if label == "128B-multiblock" {
                assert_eq!(blocks.len(), 2, "128-byte input must span 2 SHA-384 blocks");
            }

            let mut circ_state = SHA384_IV_BYTES;
            let mut native_state = SHA384_IV_BYTES;
            for block in &blocks {
                let via_macro: [u8; 64] = evaluate!(&circ, circ_state, *block).unwrap();
                circ_state = eval_sha384_compress(&circ, circ_state, block);
                assert_eq!(
                    circ_state, via_macro,
                    "evaluate! macro and Circuit::evaluate disagree on {label}"
                );
                native_state = sha384_compress_native(native_state, block);
                assert_eq!(
                    circ_state, native_state,
                    "circuit and native SHA-384 compress disagree on {label}"
                );
            }

            let expected = Sha384::digest(msg);
            assert_eq!(
                &circ_state[..48],
                expected.as_slice(),
                "SHA-384 digest mismatch on {label}"
            );
        }
    }

    #[test]
    fn precomputed_derived_early_sha384_hmac_matches_64b_shared_secret() {
        type HmacSha384 = Hmac<Sha384>;

        let circ = sha384_compress_circuit();
        let (inner_state, outer_state) = precompute_derived_early_sha384_hmac_states();
        let derived_early = derived_early_secret_384();

        // Simulate a 64-byte X25519MLKEM768 shared secret Z = Z_MLKEM(32) || Z_X25519(32).
        let mut rng = StdRng::seed_from_u64(0x11EC_C45A);
        let mut z = [0u8; 64];
        rng.fill(&mut z[..]);

        // Inner block: Z (64B) || 0x80 || 0^47 || bitlen((128 + 64) * 8) as u128 BE (16B)
        let mut inner_block = [0u8; 128];
        inner_block[..64].copy_from_slice(&z);
        inner_block[64] = 0x80;
        inner_block[112..128].copy_from_slice(&(((128u128 + 64) * 8).to_be_bytes()));

        let inner_full_native = sha384_compress_native(inner_state, &inner_block);
        let inner_full_circ = eval_sha384_compress(&circ, inner_state, &inner_block);
        assert_eq!(inner_full_circ, inner_full_native);

        // Outer block: inner_digest (48B) || 0x80 || 0^63 || bitlen((128 + 48) * 8) as u128 BE (16B)
        let mut outer_block = [0u8; 128];
        outer_block[..48].copy_from_slice(&inner_full_circ[..48]);
        outer_block[48] = 0x80;
        outer_block[112..128].copy_from_slice(&(((128u128 + 48) * 8).to_be_bytes()));

        let outer_full_native = sha384_compress_native(outer_state, &outer_block);
        let outer_full_circ = eval_sha384_compress(&circ, outer_state, &outer_block);
        assert_eq!(outer_full_circ, outer_full_native);

        // Compare against native HMAC-SHA384(derived_early_384, Z)
        let mut mac = <HmacSha384 as hmac::Mac>::new_from_slice(&derived_early)
            .expect("HMAC-SHA384 accepts any key length");
        mac.update(&z);
        let expected_hs = mac.finalize().into_bytes();

        assert_eq!(&outer_full_circ[..48], expected_hs.as_slice());
    }

    #[test]
    fn aes256_ks_and_post_ks_match_fips197_c3_and_random() {
        let ks_circ = aes256_ks_circuit();
        let post_circ = aes256_post_ks_circuit();

        assert_eq!(ks_circ.inputs().len(), 32 * 8);
        assert_eq!(ks_circ.outputs().len(), 240 * 8);
        assert_eq!(ks_circ.and_count(), 1_664);

        assert_eq!(post_circ.inputs().len(), (240 + 16) * 8);
        assert_eq!(post_circ.outputs().len(), 16 * 8);
        assert_eq!(post_circ.and_count(), 7_168);

        let eval_aes256 = |key: &[u8; 32], pt: &[u8; 16]| -> [u8; 16] {
            let rk_bits = ks_circ.evaluate(bytes_to_lsb0_bits(key)).unwrap();
            let rks: [u8; 240] = lsb0_bits_to_bytes(&rk_bits).try_into().unwrap();
            let rks_macro: [u8; 240] = evaluate!(&ks_circ, *key).unwrap();
            assert_eq!(rks, rks_macro);

            let mut post_in = bytes_to_lsb0_bits(&rks);
            post_in.extend(bytes_to_lsb0_bits(pt));
            let ct_bits = post_circ.evaluate(post_in).unwrap();
            let ct: [u8; 16] = lsb0_bits_to_bytes(&ct_bits).try_into().unwrap();
            let ct_macro: [u8; 16] = evaluate!(&post_circ, rks, *pt).unwrap();
            assert_eq!(ct, ct_macro);
            ct
        };

        // NIST FIPS 197 Appendix C.3 (AES-256) official test vector
        let fips_key: [u8; 32] = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b,
            0x1c, 0x1d, 0x1e, 0x1f,
        ];
        let fips_pt: [u8; 16] = [
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff,
        ];
        let fips_expected_ct: [u8; 16] = [
            0x8e, 0xa2, 0xb7, 0xca, 0x51, 0x67, 0x45, 0xbf, 0xea, 0xfc, 0x49, 0x90, 0x4b, 0x49,
            0x60, 0x89,
        ];

        let got_fips_ct = eval_aes256(&fips_key, &fips_pt);
        assert_eq!(
            got_fips_ct, fips_expected_ct,
            "AES-256 circuit mismatch on NIST FIPS 197 Appendix C.3"
        );

        // Random keys and plaintext blocks verified against `aes::Aes256`
        let mut rng = StdRng::seed_from_u64(0xAE52_5600);
        for case_idx in 0..16 {
            let mut key = [0u8; 32];
            let mut pt = [0u8; 16];
            rng.fill(&mut key[..]);
            rng.fill(&mut pt[..]);

            let got_ct = eval_aes256(&key, &pt);

            let cipher = Aes256::new(&GenericArray::from(key));
            let mut expected_block = GenericArray::from(pt);
            cipher.encrypt_block(&mut expected_block);
            let expected_ct: [u8; 16] = expected_block.into();

            assert_eq!(
                got_ct, expected_ct,
                "AES-256 circuit mismatch on random case {case_idx}"
            );
        }
    }

    #[test]
    fn print_cnsa2_circuit_and_gate_counts() {
        let sha384 = sha384_compress_circuit();
        let aes_ks = aes256_ks_circuit();
        let aes_post = aes256_post_ks_circuit();

        println!(
            "CNSA 2.0 QuickSilver circuit gate counts:\n\
             - sha384_compress_circuit: inputs={}, outputs={}, ANDs={} (~{} bytes), XORs={}\n\
             - aes256_ks_circuit:       inputs={}, outputs={}, ANDs={} (~{} bytes), XORs={}\n\
             - aes256_post_ks_circuit:  inputs={}, outputs={}, ANDs={} (~{} bytes), XORs={}",
            sha384.inputs().len(),
            sha384.outputs().len(),
            sha384.and_count(),
            sha384.and_count().div_ceil(8),
            sha384.xor_count(),
            aes_ks.inputs().len(),
            aes_ks.outputs().len(),
            aes_ks.and_count(),
            aes_ks.and_count().div_ceil(8),
            aes_ks.xor_count(),
            aes_post.inputs().len(),
            aes_post.outputs().len(),
            aes_post.and_count(),
            aes_post.and_count().div_ceil(8),
            aes_post.xor_count(),
        );

        assert_eq!(sha384.and_count(), 57_947);
        assert_eq!(aes_ks.and_count(), 1_664);
        assert_eq!(aes_post.and_count(), 7_168);
    }
}
