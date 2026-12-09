//! Native RFC 8446 TLS 1.3 wire framing, X25519 ECDHE, HKDF-SHA256 key schedule,
//! AES-128-GCM / CTR / GHASH primitives, and Mozilla WebPKI handshake verification
//! for `noldor` (Approach A: Wire-Identical Verifier-Owned ECDHE).

use aes_gcm::{Aes128Gcm, Aes256Gcm, KeyInit, aead::AeadInPlace};
use anyhow::{Context, Result, anyhow, bail};
use hmac::{Hmac, Mac};
use ring::agreement::{self, EphemeralPrivateKey, UnparsedPublicKey, X25519};
use ring::rand::SystemRandom;
use subtle::ConstantTimeEq as _;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256, Sha384, compress256};
use std::collections::HashSet;
use std::fmt;
use std::time::{SystemTime, UNIX_EPOCH};
use tls_core::{
    anchors::RootCertStore as TlsCoreRootStore,
    key::Certificate as TlsCoreCert,
    msgs::{enums::SignatureScheme, handshake::DigitallySignedStruct},
    verify::{ServerCertVerifier as TlsCoreVerifierTrait, WebPkiVerifier},
};
use tlsn_core::{
    connection::{DnsName, ServerName},
    webpki::{CertificateDer, ServerCertVerifier},
};
use tokio::io::{AsyncRead, AsyncReadExt};
use zeroize::{ZeroizeOnDrop, Zeroizing};

type HmacSha256 = Hmac<Sha256>;
type HmacSha384 = Hmac<Sha384>;

// ---------------------------------------------------------------------------
// TLS 1.3 constants (RFC 8446)
// ---------------------------------------------------------------------------

pub const CONTENT_CHANGE_CIPHER_SPEC: u8 = 20;
pub const CONTENT_ALERT: u8 = 21;
pub const CONTENT_HANDSHAKE: u8 = 22;
pub const CONTENT_APPLICATION_DATA: u8 = 23;

pub const HS_CLIENT_HELLO: u8 = 1;
pub const HS_SERVER_HELLO: u8 = 2;
pub const HS_NEW_SESSION_TICKET: u8 = 4;
pub const HS_ENCRYPTED_EXTENSIONS: u8 = 8;
pub const HS_CERTIFICATE: u8 = 11;
pub const HS_CERTIFICATE_VERIFY: u8 = 15;
pub const HS_FINISHED: u8 = 20;
pub const HS_KEY_UPDATE: u8 = 24;

const HS_CERTIFICATE_REQUEST: u8 = 13;

pub const CIPHER_TLS_AES_128_GCM_SHA256: u16 = 0x1301;
pub const CIPHER_TLS_AES_256_GCM_SHA384: u16 = 0x1302;

pub const GROUP_X25519_MLKEM768: u16 = 0x11EC;
pub const GROUP_X25519: u16 = 0x001D;
pub const GROUP_SECP256R1: u16 = 0x0017;

pub const MAX_TLS_PLAINTEXT: usize = 16384;
/// Maximum RFC 8446 §5.2 `TLSCiphertext.encrypted_record` length (`2^14 + 256 = 16640`).
pub const MAX_TLS_CIPHERTEXT: usize = MAX_TLS_PLAINTEXT + 256;
/// Conservative RFC 8446 §5.5 / NIST SP 800-38D per-key AES-GCM record sequence limit (`2^24`).
pub const MAX_TLS13_RECORDS_PER_KEY: u64 = 1u64 << 24;

/// Signature schemes offered in `ClientHello` (`signature_algorithms`, `0x000d`).
const OFFERED_SIGNATURE_ALGORITHMS: &[u16] = &[
    0x0403, // ecdsa_secp256r1_sha256
    0x0804, // rsa_pss_rsae_sha256
    0x0401, // rsa_pkcs1_sha256
    0x0503, // ecdsa_secp384r1_sha384
    0x0805, // rsa_pss_rsae_sha384
    0x0501, // rsa_pkcs1_sha384
    0x0806, // rsa_pss_rsae_sha512
    0x0601, // rsa_pkcs1_sha512
];

/// SHA-256("").
pub const EMPTY_SHA256: [u8; 32] = [
    0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f, 0xb9, 0x24,
    0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b, 0x78, 0x52, 0xb8, 0x55,
];

/// SHA-384("").
pub const EMPTY_SHA384: [u8; 48] = [
    0x38, 0xb0, 0x60, 0xa7, 0x51, 0xac, 0x96, 0x38, 0x4c, 0xd9, 0x32, 0x7e, 0xb1, 0xb1, 0xe3, 0x6a,
    0x21, 0xfd, 0xb7, 0x11, 0x14, 0xbe, 0x07, 0x43, 0x4c, 0x0c, 0xc7, 0xbf, 0x63, 0xf6, 0xe1, 0xda,
    0x27, 0x4e, 0xde, 0xbf, 0xe7, 0x6f, 0x65, 0xfb, 0xd5, 0x1a, 0xd2, 0xf1, 0x48, 0x98, 0xb9, 0x5b,
];

/// Standard FIPS 180-4 SHA-256 initial hash values.
pub const SHA256_IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// HelloRetryRequest sentinel `server_random` (RFC 8446 §4.1.3).
const HRR_RANDOM: [u8; 32] = [
    0xCF, 0x21, 0xAD, 0x74, 0xE5, 0x9A, 0x61, 0x11, 0xBE, 0x1D, 0x8C, 0x02, 0x1E, 0x65, 0xB8, 0x91,
    0xC2, 0xA2, 0x11, 0x16, 0x7A, 0xBB, 0x8C, 0x5E, 0x07, 0x9E, 0x09, 0xE2, 0xC8, 0xA8, 0x33, 0x9C,
];

// ---------------------------------------------------------------------------
// Native X25519 ECDHE (ring)
// ---------------------------------------------------------------------------

/// Ephemeral X25519 private key backed by `ring::agreement::X25519`.
pub struct EphemeralX25519 {
    priv_key: EphemeralPrivateKey,
}

impl EphemeralX25519 {
    /// Generates a fresh ephemeral X25519 keypair using `ring::rand::SystemRandom`,
    /// returning `(ephemeral_private_key, raw_32_byte_public_key)`.
    pub fn generate() -> Result<(Self, [u8; 32])> {
        let rng = SystemRandom::new();
        let priv_key = EphemeralPrivateKey::generate(&X25519, &rng)
            .map_err(|_| anyhow!("X25519 ephemeral key generation failed"))?;
        let pub_key = priv_key
            .compute_public_key()
            .map_err(|_| anyhow!("X25519 public key computation failed"))?;
        let pub_bytes: [u8; 32] = pub_key
            .as_ref()
            .try_into()
            .map_err(|_| anyhow!("unexpected X25519 public key length"))?;
        Ok((Self { priv_key }, pub_bytes))
    }

    /// Consumes this ephemeral private key and performs X25519 ECDH with `peer_pub`,
    /// rejecting invalid lengths and low-order points (per RFC 7748 / `ring`).
    pub fn agree(self, peer_pub: &[u8]) -> Result<[u8; 32]> {
        if peer_pub.len() != 32 {
            bail!(
                "X25519 peer public key must be 32 bytes, got {}",
                peer_pub.len()
            );
        }
        let peer = UnparsedPublicKey::new(&X25519, peer_pub);
        agreement::agree_ephemeral(self.priv_key, &peer, |shared| {
            let secret: [u8; 32] = shared
                .try_into()
                .map_err(|_| anyhow!("unexpected X25519 shared secret length"))?;
            Ok::<[u8; 32], anyhow::Error>(secret)
        })
        .map_err(|_| anyhow!("X25519 key agreement failed (invalid or low-order peer public key)"))?
    }
}

// ---------------------------------------------------------------------------
// Wire record & handshake structs
// ---------------------------------------------------------------------------

/// Raw TLS record on the wire (5-byte header + payload).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawRecord {
    pub typ: u8,
    pub version: [u8; 2],
    pub payload: Vec<u8>,
}

impl RawRecord {
    /// Serializes the 5-byte TLS record header.
    pub fn header(&self) -> [u8; 5] {
        let len = u16::try_from(self.payload.len())
            .expect("TLS record payload length exceeds u16::MAX")
            .to_be_bytes();
        [self.typ, self.version[0], self.version[1], len[0], len[1]]
    }

    /// Serializes the full wire record (`5-byte header || payload`).
    pub fn to_wire(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(5 + self.payload.len());
        out.extend_from_slice(&self.header());
        out.extend_from_slice(&self.payload);
        out
    }

    /// Reads one raw TLS record from an async byte stream.
    pub async fn read_record<R: AsyncRead + Unpin>(r: &mut R) -> Result<RawRecord> {
        let mut hdr = [0u8; 5];
        r.read_exact(&mut hdr).await?;
        let len = u16::from_be_bytes([hdr[3], hdr[4]]) as usize;
        if len > MAX_TLS_CIPHERTEXT {
            bail!("TLS record too large: {len} bytes (maximum {MAX_TLS_CIPHERTEXT})");
        }
        let mut payload = vec![0u8; len];
        r.read_exact(&mut payload).await?;
        Ok(RawRecord {
            typ: hdr[0],
            version: [hdr[1], hdr[2]],
            payload,
        })
    }
}

/// Validates TLS 1.3 `TLSCiphertext` outer record bounds (RFC 8446 §5.2):
/// - `typ == CONTENT_APPLICATION_DATA` (`0x17`)
/// - `version == [0x03, 0x03]`
/// - `17 <= payload.len() <= MAX_TLS_PLAINTEXT + 256` (`16640`)
pub fn validate_app_record_bounds(rec: &RawRecord) -> Result<()> {
    if rec.typ != CONTENT_APPLICATION_DATA {
        bail!(
            "expected TLS 1.3 ApplicationData record (23), got {}",
            rec.typ
        );
    }
    if rec.version != [0x03, 0x03] {
        bail!(
            "invalid TLS 1.3 record legacy_record_version: {:02x?}, expected [03, 03]",
            rec.version
        );
    }
    if rec.payload.len() < 17 {
        bail!(
            "encrypted TLS 1.3 record too short: {} bytes (minimum 17)",
            rec.payload.len()
        );
    }
    if rec.payload.len() > MAX_TLS_CIPHERTEXT {
        bail!(
            "encrypted TLS 1.3 record too large: {} bytes (maximum {MAX_TLS_CIPHERTEXT})",
            rec.payload.len()
        );
    }
    Ok(())
}

/// Convenience module-level alias for [`RawRecord::read_record`].
pub async fn read_record<R: AsyncRead + Unpin>(r: &mut R) -> Result<RawRecord> {
    RawRecord::read_record(r).await
}

/// Parsed fields from a TLS 1.3 `ServerHello` handshake message.
#[derive(Debug, Clone)]
pub struct ServerHelloParsed {
    pub server_random: [u8; 32],
    pub legacy_session_id_echo: Vec<u8>,
    pub cipher_suite: u16,
    pub key_share_group: u16,
    pub server_key_share: Vec<u8>,
    pub raw_handshake: Vec<u8>,
}

/// Verified server encrypted handshake flight (`EE`, `Certificate`, `CertificateVerify`, `Finished`).
#[derive(Debug, Clone)]
pub struct VerifiedServerHandshake {
    pub transcript_ch_sf: Vec<u8>,
    pub h_ch_sf: [u8; 32],
    pub server_certs_der: Vec<Vec<u8>>,
    pub alpn: Option<String>,
}

/// Verified server encrypted handshake flight for `TLS_AES_256_GCM_SHA384`.
#[derive(Debug, Clone)]
pub struct VerifiedServerHandshake384 {
    pub transcript_ch_sf: Vec<u8>,
    pub h_ch_sf: [u8; 48],
    pub server_certs_der: Vec<Vec<u8>>,
    pub alpn: Option<String>,
}

/// Full set of native TLS 1.3 handshake and initial application secrets & AEAD keys/IVs.
#[derive(Clone, ZeroizeOnDrop)]
pub struct NativeAppSecrets {
    pub handshake_secret: [u8; 32],
    pub c_hs_traffic: [u8; 32],
    pub s_hs_traffic: [u8; 32],
    pub master_secret: [u8; 32],
    pub client_app_0: [u8; 32],
    pub server_app_0: [u8; 32],
    pub client_key_0: [u8; 16],
    pub client_iv_0: [u8; 12],
    pub server_key_0: [u8; 16],
    pub server_iv_0: [u8; 12],
}

impl fmt::Debug for NativeAppSecrets {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeAppSecrets")
            .field("handshake_secret", &"[REDACTED]")
            .field("c_hs_traffic", &"[REDACTED]")
            .field("s_hs_traffic", &"[REDACTED]")
            .field("master_secret", &"[REDACTED]")
            .field("client_app_0", &"[REDACTED]")
            .field("server_app_0", &"[REDACTED]")
            .field("client_key_0", &"[REDACTED]")
            .field("client_iv_0", &"[REDACTED]")
            .field("server_key_0", &"[REDACTED]")
            .field("server_iv_0", &"[REDACTED]")
            .finish()
    }
}

/// Full set of native TLS 1.3 handshake and initial application secrets & AEAD keys/IVs
/// for `TLS_AES_256_GCM_SHA384` (NSA CNSA 2.0).
#[derive(Clone, ZeroizeOnDrop)]
pub struct NativeAppSecrets384 {
    pub handshake_secret: [u8; 48],
    pub c_hs_traffic: [u8; 48],
    pub s_hs_traffic: [u8; 48],
    pub master_secret: [u8; 48],
    pub client_app_0: [u8; 48],
    pub server_app_0: [u8; 48],
    pub client_key_0: [u8; 32],
    pub client_iv_0: [u8; 12],
    pub server_key_0: [u8; 32],
    pub server_iv_0: [u8; 12],
}

impl fmt::Debug for NativeAppSecrets384 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeAppSecrets384")
            .field("handshake_secret", &"[REDACTED]")
            .field("c_hs_traffic", &"[REDACTED]")
            .field("s_hs_traffic", &"[REDACTED]")
            .field("master_secret", &"[REDACTED]")
            .field("client_app_0", &"[REDACTED]")
            .field("server_app_0", &"[REDACTED]")
            .field("client_key_0", &"[REDACTED]")
            .field("client_iv_0", &"[REDACTED]")
            .field("server_key_0", &"[REDACTED]")
            .field("server_iv_0", &"[REDACTED]")
            .finish()
    }
}

// ---------------------------------------------------------------------------
// SHA-256, HMAC-SHA256, and TLS 1.3 HKDF key schedule
// ---------------------------------------------------------------------------

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize().into()
}

pub fn hmac_sha256_native(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut mac = <HmacSha256 as Mac>::new_from_slice(key).expect("HMAC accepts any key length");
    mac.update(msg);
    mac.finalize().into_bytes().into()
}

/// RFC 5869 §2.2 `HKDF-Extract(salt, IKM) = HMAC-SHA256(salt, IKM)`.
pub fn hkdf_extract(salt: &[u8], ikm: &[u8]) -> [u8; 32] {
    if salt.is_empty() {
        hmac_sha256_native(&[0u8; 32], ikm)
    } else {
        hmac_sha256_native(salt, ikm)
    }
}

/// Builds RFC 8446 §7.1 `HkdfLabel || 0x01` (for a single <=32-byte HKDF-Expand-Label block).
pub fn hkdf_label_msg(length: u16, label: &[u8], context: &[u8]) -> Vec<u8> {
    let full_label_len = 6 + label.len(); // "tls13 " + label
    assert!(full_label_len <= 255, "TLS 1.3 HKDF label too long");
    assert!(context.len() <= 255, "TLS 1.3 HKDF context too long");
    let mut out = Vec::with_capacity(2 + 1 + full_label_len + 1 + context.len() + 1);
    out.extend_from_slice(&length.to_be_bytes());
    out.push(full_label_len as u8);
    out.extend_from_slice(b"tls13 ");
    out.extend_from_slice(label);
    out.push(context.len() as u8);
    out.extend_from_slice(context);
    out.push(0x01); // HKDF-Expand block counter 1
    out
}

/// Internal zeroizing variant of [`hkdf_expand_label`] returning `Zeroizing<Vec<u8>>`
/// so intermediate TLS 1.3 key/IV/Finished buffers are wiped on drop.
pub fn hkdf_expand_label_zeroizing(
    secret: &[u8; 32],
    label: &[u8],
    context: &[u8],
    len: usize,
) -> Zeroizing<Vec<u8>> {
    if len == 0 {
        return Zeroizing::new(Vec::new());
    }
    let length_u16 = u16::try_from(len).expect("HKDF-Expand-Label length exceeds u16::MAX");
    if len <= 32 {
        let info = hkdf_label_msg(length_u16, label, context);
        let full = Zeroizing::new(hmac_sha256_native(secret, &info));
        return Zeroizing::new(full[..len].to_vec());
    }
    // General multi-block HKDF-Expand (RFC 5869 §2.3) for len > 32.
    let n_blocks = len.div_ceil(32);
    assert!(n_blocks <= 255, "HKDF-Expand length exceeds 255 * HashLen");
    let info_with_one = hkdf_label_msg(length_u16, label, context);
    let hkdf_label = &info_with_one[..info_with_one.len() - 1];
    let mut okm = Zeroizing::new(Vec::with_capacity(n_blocks * 32));
    let mut prev = Zeroizing::new([0u8; 32]);
    for counter in 1..=(n_blocks as u8) {
        let mut mac =
            <HmacSha256 as Mac>::new_from_slice(secret).expect("HMAC accepts any key length");
        if counter > 1 {
            mac.update(&*prev);
        }
        mac.update(hkdf_label);
        mac.update(&[counter]);
        *prev = mac.finalize().into_bytes().into();
        okm.extend_from_slice(&*prev);
    }
    okm.truncate(len);
    okm
}

/// RFC 8446 §7.1 `HKDF-Expand-Label(Secret, Label, Context, Length)`.
pub fn hkdf_expand_label(secret: &[u8; 32], label: &[u8], context: &[u8], len: usize) -> Vec<u8> {
    let okm = hkdf_expand_label_zeroizing(secret, label, context, len);
    okm.to_vec()
}

/// Single-block raw SHA-256 compression function `Compress(state, block)`.
pub fn sha256_compress_one_block(mut state: [u32; 8], block: &[u8; 64]) -> [u32; 8] {
    use sha2::digest::generic_array::{GenericArray, typenum::U64};

    let ga: &GenericArray<u8, U64> = GenericArray::from_slice(block);
    compress256(&mut state, std::slice::from_ref(ga));
    state
}

/// Computes RFC 8446 §7.1 `derived_early = Derive-Secret(HKDF-Extract(0, 0), "derived", "")`.
pub fn derived_early_secret() -> [u8; 32] {
    let early = Zeroizing::new(hkdf_extract(&[0u8; 32], &[0u8; 32]));
    hkdf_expand_label_zeroizing(&early, b"derived", &EMPTY_SHA256, 32)
        .as_slice()
        .try_into()
        .unwrap()
}

/// Precomputes the inner (`ipad = 0x36`) and outer (`opad = 0x5c`) SHA-256 compression states
/// keyed by `derived_early_secret()`, so QS-1 computes `handshake_secret = HMAC(derived_early, Z)`
/// in only 2 SHA-256 compressions.
pub fn precompute_derived_early_hmac_states() -> ([u32; 8], [u32; 8]) {
    let key = derived_early_secret();
    let mut ipad_block = [0x36u8; 64];
    let mut opad_block = [0x5cu8; 64];
    for i in 0..32 {
        ipad_block[i] ^= key[i];
        opad_block[i] ^= key[i];
    }
    let inner_state = sha256_compress_one_block(SHA256_IV, &ipad_block);
    let outer_state = sha256_compress_one_block(SHA256_IV, &opad_block);
    (inner_state, outer_state)
}

/// Derives AES-128-GCM `(key, iv)` from a 32-byte TLS 1.3 traffic secret.
pub fn derive_key_iv(secret: &[u8; 32]) -> ([u8; 16], [u8; 12]) {
    let key: [u8; 16] = hkdf_expand_label_zeroizing(secret, b"key", b"", 16)
        .as_slice()
        .try_into()
        .unwrap();
    let iv: [u8; 12] = hkdf_expand_label_zeroizing(secret, b"iv", b"", 12)
        .as_slice()
        .try_into()
        .unwrap();
    (key, iv)
}

/// Advances an application traffic secret per RFC 8446 §7.2 (`"traffic upd"`, for `KeyUpdate`).
pub fn derive_next_app_secret(secret: &[u8; 32]) -> [u8; 32] {
    hkdf_expand_label_zeroizing(secret, b"traffic upd", b"", 32)
        .as_slice()
        .try_into()
        .unwrap()
}

/// Derives `(handshake_secret, c_hs_traffic, s_hs_traffic)` from arbitrary-length shared secret `z`
/// (e.g., 32-byte X25519 or 64-byte `X25519MLKEM768`) and `H(CH || SH)` using SHA-256.
pub fn derive_handshake_secrets_z(
    z: &[u8],
    h_ch_sh: &[u8; 32],
) -> ([u8; 32], [u8; 32], [u8; 32]) {
    let derived_early = Zeroizing::new(derived_early_secret());
    let handshake_secret = hkdf_extract(&*derived_early, z);
    let c_hs_traffic: [u8; 32] =
        hkdf_expand_label_zeroizing(&handshake_secret, b"c hs traffic", h_ch_sh, 32)
            .as_slice()
            .try_into()
            .unwrap();
    let s_hs_traffic: [u8; 32] =
        hkdf_expand_label_zeroizing(&handshake_secret, b"s hs traffic", h_ch_sh, 32)
            .as_slice()
            .try_into()
            .unwrap();
    (handshake_secret, c_hs_traffic, s_hs_traffic)
}

/// Derives `(handshake_secret, c_hs_traffic, s_hs_traffic)` from 32-byte shared secret `z` and `H(CH || SH)`.
pub fn derive_handshake_secrets(
    z: &[u8; 32],
    h_ch_sh: &[u8; 32],
) -> ([u8; 32], [u8; 32], [u8; 32]) {
    derive_handshake_secrets_z(z.as_slice(), h_ch_sh)
}

/// Derives the complete TLS 1.3 SHA-256 / AES-128-GCM key schedule from arbitrary-length `z`,
/// `H(CH..SH)`, and `H(CH..SF)`.
pub fn derive_all_native_secrets_z(
    z: &[u8],
    h_ch_sh: &[u8; 32],
    h_ch_sf: &[u8; 32],
) -> NativeAppSecrets {
    let (handshake_secret, c_hs_traffic, s_hs_traffic) = derive_handshake_secrets_z(z, h_ch_sh);
    let derived_hs = Zeroizing::new(
        <[u8; 32]>::try_from(
            hkdf_expand_label_zeroizing(&handshake_secret, b"derived", &EMPTY_SHA256, 32)
                .as_slice(),
        )
        .unwrap(),
    );
    let master_secret = hkdf_extract(&*derived_hs, &[0u8; 32]);
    let client_app_0: [u8; 32] =
        hkdf_expand_label_zeroizing(&master_secret, b"c ap traffic", h_ch_sf, 32)
            .as_slice()
            .try_into()
            .unwrap();
    let server_app_0: [u8; 32] =
        hkdf_expand_label_zeroizing(&master_secret, b"s ap traffic", h_ch_sf, 32)
            .as_slice()
            .try_into()
            .unwrap();
    let (client_key_0, client_iv_0) = derive_key_iv(&client_app_0);
    let (server_key_0, server_iv_0) = derive_key_iv(&server_app_0);
    NativeAppSecrets {
        handshake_secret,
        c_hs_traffic,
        s_hs_traffic,
        master_secret,
        client_app_0,
        server_app_0,
        client_key_0,
        client_iv_0,
        server_key_0,
        server_iv_0,
    }
}

/// Derives the complete TLS 1.3 handshake + application key schedule from 32-byte `z`, `H(CH..SH)`, and `H(CH..SF)`.
pub fn derive_all_native_secrets(
    z: &[u8; 32],
    h_ch_sh: &[u8; 32],
    h_ch_sf: &[u8; 32],
) -> NativeAppSecrets {
    derive_all_native_secrets_z(z.as_slice(), h_ch_sh, h_ch_sf)
}

// ---------------------------------------------------------------------------
// SHA-384, HMAC-SHA384, and TLS 1.3 TLS_AES_256_GCM_SHA384 key schedule
// ---------------------------------------------------------------------------

pub fn sha384_bytes(data: &[u8]) -> [u8; 48] {
    let mut h = Sha384::new();
    h.update(data);
    let digest = h.finalize();
    let mut out = [0u8; 48];
    out.copy_from_slice(&digest);
    out
}

pub fn hmac_sha384_native(key: &[u8], msg: &[u8]) -> [u8; 48] {
    let mut mac = <HmacSha384 as Mac>::new_from_slice(key).expect("HMAC accepts any key length");
    mac.update(msg);
    let bytes = mac.finalize().into_bytes();
    let mut out = [0u8; 48];
    out.copy_from_slice(&bytes);
    out
}

/// RFC 5869 §2.2 `HKDF-Extract(salt, IKM) = HMAC-SHA384(salt, IKM)`.
pub fn hkdf_extract_384(salt: &[u8], ikm: &[u8]) -> [u8; 48] {
    if salt.is_empty() {
        hmac_sha384_native(&[0u8; 48], ikm)
    } else {
        hmac_sha384_native(salt, ikm)
    }
}

/// Internal zeroizing variant of [`hkdf_expand_label_384`] returning `Zeroizing<Vec<u8>>`
/// so intermediate TLS 1.3 SHA-384 key/IV/Finished buffers are wiped on drop.
pub fn hkdf_expand_label_384_zeroizing(
    secret: &[u8; 48],
    label: &[u8],
    context: &[u8],
    len: usize,
) -> Zeroizing<Vec<u8>> {
    if len == 0 {
        return Zeroizing::new(Vec::new());
    }
    let length_u16 = u16::try_from(len).expect("HKDF-Expand-Label length exceeds u16::MAX");
    if len <= 48 {
        let info = hkdf_label_msg(length_u16, label, context);
        let full = Zeroizing::new(hmac_sha384_native(secret, &info));
        return Zeroizing::new(full[..len].to_vec());
    }
    // General multi-block HKDF-Expand (RFC 5869 §2.3) for len > 48.
    let n_blocks = len.div_ceil(48);
    assert!(n_blocks <= 255, "HKDF-Expand length exceeds 255 * HashLen");
    let info_with_one = hkdf_label_msg(length_u16, label, context);
    let hkdf_label = &info_with_one[..info_with_one.len() - 1];
    let mut okm = Zeroizing::new(Vec::with_capacity(n_blocks * 48));
    let mut prev = Zeroizing::new([0u8; 48]);
    for counter in 1..=(n_blocks as u8) {
        let mut mac =
            <HmacSha384 as Mac>::new_from_slice(secret).expect("HMAC accepts any key length");
        if counter > 1 {
            mac.update(&*prev);
        }
        mac.update(hkdf_label);
        mac.update(&[counter]);
        let block = mac.finalize().into_bytes();
        prev.copy_from_slice(&block);
        okm.extend_from_slice(&*prev);
    }
    okm.truncate(len);
    okm
}

/// RFC 8446 §7.1 `HKDF-Expand-Label(Secret, Label, Context, Length)` using HMAC-SHA384.
pub fn hkdf_expand_label_384(
    secret: &[u8; 48],
    label: &[u8],
    context: &[u8],
    len: usize,
) -> Vec<u8> {
    let okm = hkdf_expand_label_384_zeroizing(secret, label, context, len);
    okm.to_vec()
}

/// Computes RFC 8446 §7.1 `derived_early = Derive-Secret(HKDF-Extract(0, 0), "derived", "")` for SHA-384.
pub fn derived_early_secret_384() -> [u8; 48] {
    let early = Zeroizing::new(hkdf_extract_384(&[0u8; 48], &[0u8; 48]));
    hkdf_expand_label_384_zeroizing(&early, b"derived", &EMPTY_SHA384, 48)
        .as_slice()
        .try_into()
        .unwrap()
}

/// Derives AES-256-GCM `(key, iv)` from a 48-byte TLS 1.3 SHA-384 traffic secret.
pub fn derive_key_iv_256(secret: &[u8; 48]) -> ([u8; 32], [u8; 12]) {
    let key: [u8; 32] = hkdf_expand_label_384_zeroizing(secret, b"key", b"", 32)
        .as_slice()
        .try_into()
        .unwrap();
    let iv: [u8; 12] = hkdf_expand_label_384_zeroizing(secret, b"iv", b"", 12)
        .as_slice()
        .try_into()
        .unwrap();
    (key, iv)
}

/// Advances a SHA-384 application traffic secret per RFC 8446 §7.2 (`"traffic upd"`).
pub fn derive_next_app_secret_384(secret: &[u8; 48]) -> [u8; 48] {
    hkdf_expand_label_384_zeroizing(secret, b"traffic upd", b"", 48)
        .as_slice()
        .try_into()
        .unwrap()
}

/// Derives `(handshake_secret, c_hs_traffic, s_hs_traffic)` for `TLS_AES_256_GCM_SHA384`
/// from `z` (supports both 64-byte `X25519MLKEM768` and 32-byte `X25519`) and `H_384(CH || SH)`.
pub fn derive_handshake_secrets_384(
    z: &[u8],
    h_ch_sh: &[u8; 48],
) -> ([u8; 48], [u8; 48], [u8; 48]) {
    let derived_early = Zeroizing::new(derived_early_secret_384());
    let handshake_secret = hkdf_extract_384(&*derived_early, z);
    let c_hs_traffic: [u8; 48] =
        hkdf_expand_label_384_zeroizing(&handshake_secret, b"c hs traffic", h_ch_sh, 48)
            .as_slice()
            .try_into()
            .unwrap();
    let s_hs_traffic: [u8; 48] =
        hkdf_expand_label_384_zeroizing(&handshake_secret, b"s hs traffic", h_ch_sh, 48)
            .as_slice()
            .try_into()
            .unwrap();
    (handshake_secret, c_hs_traffic, s_hs_traffic)
}

/// Derives the complete `TLS_AES_256_GCM_SHA384` handshake + application key schedule from
/// `z` (64-byte `X25519MLKEM768` or 32-byte `X25519`), `H_384(CH..SH)`, and `H_384(CH..SF)`.
pub fn derive_all_native_secrets_384(
    z: &[u8],
    h_ch_sh: &[u8; 48],
    h_ch_sf: &[u8; 48],
) -> NativeAppSecrets384 {
    let (handshake_secret, c_hs_traffic, s_hs_traffic) = derive_handshake_secrets_384(z, h_ch_sh);
    let derived_hs = Zeroizing::new(
        <[u8; 48]>::try_from(
            hkdf_expand_label_384_zeroizing(&handshake_secret, b"derived", &EMPTY_SHA384, 48)
                .as_slice(),
        )
        .unwrap(),
    );
    let master_secret = hkdf_extract_384(&*derived_hs, &[0u8; 48]);
    let client_app_0: [u8; 48] =
        hkdf_expand_label_384_zeroizing(&master_secret, b"c ap traffic", h_ch_sf, 48)
            .as_slice()
            .try_into()
            .unwrap();
    let server_app_0: [u8; 48] =
        hkdf_expand_label_384_zeroizing(&master_secret, b"s ap traffic", h_ch_sf, 48)
            .as_slice()
            .try_into()
            .unwrap();
    let (client_key_0, client_iv_0) = derive_key_iv_256(&client_app_0);
    let (server_key_0, server_iv_0) = derive_key_iv_256(&server_app_0);
    NativeAppSecrets384 {
        handshake_secret,
        c_hs_traffic,
        s_hs_traffic,
        master_secret,
        client_app_0,
        server_app_0,
        client_key_0,
        client_iv_0,
        server_key_0,
        server_iv_0,
    }
}

// ---------------------------------------------------------------------------
// Wire-identical TLS 1.3 ClientHello
// ---------------------------------------------------------------------------

fn push_ext(dst: &mut Vec<u8>, typ: u16, data: &[u8]) {
    dst.extend_from_slice(&typ.to_be_bytes());
    let len = u16::try_from(data.len()).expect("TLS extension length exceeds u16::MAX");
    dst.extend_from_slice(&len.to_be_bytes());
    dst.extend_from_slice(data);
}

/// Builds a wire-identical TLS 1.3 `ClientHello` offering X25519 key share and standard
/// browser/CLI extensions + cipher suite preference (`0x1301` first, then `0x1302`).
///
/// Returns `(handshake_message, full_tls_record_wire)`:
/// - `handshake_message`: `HS_CLIENT_HELLO (0x01) || u24_len || ClientHello` (input to transcript hash)
/// - `full_tls_record_wire`: `[0x16, 0x03, 0x01, len_hi, len_lo] || handshake_message` (ready for TCP)
pub fn build_client_hello_x25519(
    host: &str,
    client_random: &[u8; 32],
    session_id: &[u8; 32],
    x25519_pub: &[u8; 32],
    alpn: &[&[u8]],
) -> (Vec<u8>, Vec<u8>) {
    let mut body = Vec::with_capacity(256);
    body.extend_from_slice(&[0x03, 0x03]); // legacy_version = TLS 1.2
    body.extend_from_slice(client_random);
    body.push(32); // legacy_session_id length
    body.extend_from_slice(session_id);

    // Cipher suites: only offer implemented AES-GCM TLS 1.3 suites.
    let ciphers: &[u16] = &[
        CIPHER_TLS_AES_128_GCM_SHA256,
        CIPHER_TLS_AES_256_GCM_SHA384,
    ];
    body.extend_from_slice(&((ciphers.len() * 2) as u16).to_be_bytes());
    for &c in ciphers {
        body.extend_from_slice(&c.to_be_bytes());
    }

    // legacy_compression_methods: [null (0)]
    body.extend_from_slice(&[0x01, 0x00]);

    // Extensions
    let mut exts = Vec::with_capacity(256);

    // 1. server_name (0x0000) — omitted for literal IP addresses per RFC 6066 §3
    if !host.is_empty() && host.parse::<std::net::IpAddr>().is_err() {
        let hb = host.as_bytes();
        assert!(
            hb.len() <= 255,
            "SNI hostname exceeds RFC 6066 DNS limit (255 bytes): got {} bytes",
            hb.len()
        );
        let mut sni = Vec::with_capacity(hb.len() + 5);
        sni.extend_from_slice(&((hb.len() + 3) as u16).to_be_bytes());
        sni.push(0x00); // host_name
        sni.extend_from_slice(&(hb.len() as u16).to_be_bytes());
        sni.extend_from_slice(hb);
        push_ext(&mut exts, 0x0000, &sni);
    }

    // 2. extended_master_secret (0x0017)
    push_ext(&mut exts, 0x0017, &[]);

    // 3. ec_point_formats (0x000b): [uncompressed (0)]
    push_ext(&mut exts, 0x000b, &[0x01, 0x00]);

    // 4. supported_groups (0x000a): [x25519, secp256r1]
    {
        let groups: &[u16] = &[GROUP_X25519, GROUP_SECP256R1];
        let mut sg = Vec::with_capacity(2 + groups.len() * 2);
        sg.extend_from_slice(&((groups.len() * 2) as u16).to_be_bytes());
        for &g in groups {
            sg.extend_from_slice(&g.to_be_bytes());
        }
        push_ext(&mut exts, 0x000a, &sg);
    }

    // 5. signature_algorithms (0x000d)
    {
        let algs = OFFERED_SIGNATURE_ALGORITHMS;
        let mut sa = Vec::with_capacity(2 + algs.len() * 2);
        sa.extend_from_slice(&((algs.len() * 2) as u16).to_be_bytes());
        for &a in algs {
            sa.extend_from_slice(&a.to_be_bytes());
        }
        push_ext(&mut exts, 0x000d, &sa);
    }

    // 6. application_layer_protocol_negotiation (0x0010), when non-empty
    if !alpn.is_empty() {
        let mut proto_list = Vec::new();
        for &proto in alpn {
            assert!(
                !proto.is_empty() && proto.len() <= 255,
                "ALPN protocol name must be 1..=255 bytes"
            );
            proto_list.push(proto.len() as u8);
            proto_list.extend_from_slice(proto);
        }
        let mut alpn_ext = Vec::with_capacity(2 + proto_list.len());
        let list_len =
            u16::try_from(proto_list.len()).expect("ALPN protocol list exceeds u16::MAX");
        alpn_ext.extend_from_slice(&list_len.to_be_bytes());
        alpn_ext.extend_from_slice(&proto_list);
        push_ext(&mut exts, 0x0010, &alpn_ext);
    }

    // 7. psk_key_exchange_modes (0x002d): [psk_dhe_ke (1)]
    push_ext(&mut exts, 0x002d, &[0x01, 0x01]);

    // 8. supported_versions (0x002b): [TLS 1.3 (0x0304)]
    push_ext(&mut exts, 0x002b, &[0x02, 0x03, 0x04]);

    // 9. key_share (0x0033): [X25519(x25519_pub)]
    {
        let mut ks = Vec::with_capacity(2 + 4 + 32);
        ks.extend_from_slice(&((4 + 32) as u16).to_be_bytes());
        ks.extend_from_slice(&GROUP_X25519.to_be_bytes());
        ks.extend_from_slice(&(32u16).to_be_bytes());
        ks.extend_from_slice(x25519_pub);
        push_ext(&mut exts, 0x0033, &ks);
    }

    let exts_len = u16::try_from(exts.len()).expect("ClientHello extensions exceed u16::MAX");
    body.extend_from_slice(&exts_len.to_be_bytes());
    body.extend_from_slice(&exts);

    // Handshake framing: type(1) || len(3) || body
    let blen = body.len();
    let mut hs = Vec::with_capacity(4 + blen);
    hs.push(HS_CLIENT_HELLO);
    hs.push(((blen >> 16) & 0xff) as u8);
    hs.push(((blen >> 8) & 0xff) as u8);
    hs.push((blen & 0xff) as u8);
    hs.extend_from_slice(&body);
    assert!(
        hs.len() <= MAX_TLS_PLAINTEXT,
        "ClientHello handshake message ({} bytes) exceeds MAX_TLS_PLAINTEXT ({MAX_TLS_PLAINTEXT})",
        hs.len()
    );

    // RFC 8446 §5.1 recommends legacy_record_version = 0x0301 for the initial ClientHello record.
    let wire = RawRecord {
        typ: CONTENT_HANDSHAKE,
        version: [0x03, 0x01],
        payload: hs.clone(),
    }
    .to_wire();

    (hs, wire)
}

/// Builds a wire-identical Chrome 131+ / NSA CNSA 2.0 TLS 1.3 `ClientHello` offering
/// hybrid post-quantum `X25519MLKEM768` (`0x11EC`, 1216 bytes) + fallback `X25519` (`0x001D`, 32 bytes)
/// key shares in a single flight (zero HRR on both PQ and legacy servers).
///
/// - When `prefer_aes256_sha384` is `true`, offers `[0x1302, 0x1301]` (NSA CNSA 2.0).
/// - When `prefer_aes256_sha384` is `false`, offers `[0x1301, 0x1302]`.
///
/// Returns `(handshake_message, full_tls_record_wire)`.
pub fn build_client_hello_pq_cnsa2(
    host: &str,
    client_random: &[u8; 32],
    session_id: &[u8; 32],
    x25519_mlkem768_share: &[u8],
    x25519_pub: &[u8; 32],
    alpn: &[&[u8]],
    prefer_aes256_sha384: bool,
) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(
        x25519_mlkem768_share.len(),
        1216,
        "X25519MLKEM768 client key_share must be 1216 bytes (1184 ML-KEM-768 ek + 32 X25519 pub)"
    );

    let mut body = Vec::with_capacity(1536);
    body.extend_from_slice(&[0x03, 0x03]); // legacy_version = TLS 1.2
    body.extend_from_slice(client_random);
    body.push(32); // legacy_session_id length
    body.extend_from_slice(session_id);

    // Cipher suites: only offer implemented AES-GCM TLS 1.3 suites.
    let ciphers: &[u16] = if prefer_aes256_sha384 {
        &[
            CIPHER_TLS_AES_256_GCM_SHA384,
            CIPHER_TLS_AES_128_GCM_SHA256,
        ]
    } else {
        &[
            CIPHER_TLS_AES_128_GCM_SHA256,
            CIPHER_TLS_AES_256_GCM_SHA384,
        ]
    };
    body.extend_from_slice(&((ciphers.len() * 2) as u16).to_be_bytes());
    for &c in ciphers {
        body.extend_from_slice(&c.to_be_bytes());
    }

    // legacy_compression_methods: [null (0)]
    body.extend_from_slice(&[0x01, 0x00]);

    // Extensions
    let mut exts = Vec::with_capacity(1408);

    // 1. server_name (0x0000) — omitted for literal IP addresses per RFC 6066 §3
    if !host.is_empty() && host.parse::<std::net::IpAddr>().is_err() {
        let hb = host.as_bytes();
        assert!(
            hb.len() <= 255,
            "SNI hostname exceeds RFC 6066 DNS limit (255 bytes): got {} bytes",
            hb.len()
        );
        let mut sni = Vec::with_capacity(hb.len() + 5);
        sni.extend_from_slice(&((hb.len() + 3) as u16).to_be_bytes());
        sni.push(0x00); // host_name
        sni.extend_from_slice(&(hb.len() as u16).to_be_bytes());
        sni.extend_from_slice(hb);
        push_ext(&mut exts, 0x0000, &sni);
    }

    // 2. extended_master_secret (0x0017)
    push_ext(&mut exts, 0x0017, &[]);

    // 3. ec_point_formats (0x000b): [uncompressed (0)]
    push_ext(&mut exts, 0x000b, &[0x01, 0x00]);

    // 4. supported_groups (0x000a): [X25519MLKEM768, x25519, secp256r1]
    {
        let groups: &[u16] = &[GROUP_X25519_MLKEM768, GROUP_X25519, GROUP_SECP256R1];
        let mut sg = Vec::with_capacity(2 + groups.len() * 2);
        sg.extend_from_slice(&((groups.len() * 2) as u16).to_be_bytes());
        for &g in groups {
            sg.extend_from_slice(&g.to_be_bytes());
        }
        push_ext(&mut exts, 0x000a, &sg);
    }

    // 5. signature_algorithms (0x000d)
    {
        let algs = OFFERED_SIGNATURE_ALGORITHMS;
        let mut sa = Vec::with_capacity(2 + algs.len() * 2);
        sa.extend_from_slice(&((algs.len() * 2) as u16).to_be_bytes());
        for &a in algs {
            sa.extend_from_slice(&a.to_be_bytes());
        }
        push_ext(&mut exts, 0x000d, &sa);
    }

    // 6. application_layer_protocol_negotiation (0x0010), when non-empty
    if !alpn.is_empty() {
        let mut proto_list = Vec::new();
        for &proto in alpn {
            assert!(
                !proto.is_empty() && proto.len() <= 255,
                "ALPN protocol name must be 1..=255 bytes"
            );
            proto_list.push(proto.len() as u8);
            proto_list.extend_from_slice(proto);
        }
        let mut alpn_ext = Vec::with_capacity(2 + proto_list.len());
        let list_len =
            u16::try_from(proto_list.len()).expect("ALPN protocol list exceeds u16::MAX");
        alpn_ext.extend_from_slice(&list_len.to_be_bytes());
        alpn_ext.extend_from_slice(&proto_list);
        push_ext(&mut exts, 0x0010, &alpn_ext);
    }

    // 7. psk_key_exchange_modes (0x002d): [psk_dhe_ke (1)]
    push_ext(&mut exts, 0x002d, &[0x01, 0x01]);

    // 8. supported_versions (0x002b): [TLS 1.3 (0x0304)]
    push_ext(&mut exts, 0x002b, &[0x02, 0x03, 0x04]);

    // 9. key_share (0x0033): [X25519MLKEM768 (1216 B), X25519 (32 B)]
    {
        let shares_len = (4 + x25519_mlkem768_share.len()) + (4 + 32);
        let mut ks = Vec::with_capacity(2 + shares_len);
        ks.extend_from_slice(&(shares_len as u16).to_be_bytes());
        // Entry 1: X25519MLKEM768 (0x11EC)
        ks.extend_from_slice(&GROUP_X25519_MLKEM768.to_be_bytes());
        ks.extend_from_slice(&(x25519_mlkem768_share.len() as u16).to_be_bytes());
        ks.extend_from_slice(x25519_mlkem768_share);
        // Entry 2: X25519 (0x001D)
        ks.extend_from_slice(&GROUP_X25519.to_be_bytes());
        ks.extend_from_slice(&(32u16).to_be_bytes());
        ks.extend_from_slice(x25519_pub);
        push_ext(&mut exts, 0x0033, &ks);
    }

    let exts_len = u16::try_from(exts.len()).expect("ClientHello extensions exceed u16::MAX");
    body.extend_from_slice(&exts_len.to_be_bytes());
    body.extend_from_slice(&exts);

    // Handshake framing: type(1) || len(3) || body
    let blen = body.len();
    let mut hs = Vec::with_capacity(4 + blen);
    hs.push(HS_CLIENT_HELLO);
    hs.push(((blen >> 16) & 0xff) as u8);
    hs.push(((blen >> 8) & 0xff) as u8);
    hs.push((blen & 0xff) as u8);
    hs.extend_from_slice(&body);
    assert!(
        hs.len() <= MAX_TLS_PLAINTEXT,
        "ClientHello handshake message ({} bytes) exceeds MAX_TLS_PLAINTEXT ({MAX_TLS_PLAINTEXT})",
        hs.len()
    );

    // RFC 8446 §5.1 recommends legacy_record_version = 0x0301 for the initial ClientHello record.
    let wire = RawRecord {
        typ: CONTENT_HANDSHAKE,
        version: [0x03, 0x01],
        payload: hs.clone(),
    }
    .to_wire();

    (hs, wire)
}

// ---------------------------------------------------------------------------
// ServerHello & encrypted server handshake parsing + Mozilla WebPKI verification
// ---------------------------------------------------------------------------

/// Parses a TLS 1.3 `ServerHello` handshake message (starting at `0x02 || u24_len || ...`).
///
/// Enforces `legacy_version == [0x03, 0x03]`, rejects `HelloRetryRequest`, rejects duplicate or
/// disallowed extensions (only `0x002b` `supported_versions` and `0x0033` `key_share`), validates
/// `cipher_suite` is an implemented AES-GCM TLS 1.3 suite (`0x1301` or `0x1302`), verifies
/// `supported_versions == 0x0304`, and extracts `legacy_session_id_echo` and the `key_share`.
pub fn parse_server_hello(hs_bytes: &[u8]) -> Result<ServerHelloParsed> {
    if hs_bytes.len() < 4 || hs_bytes[0] != HS_SERVER_HELLO {
        bail!("not a ServerHello handshake message");
    }
    let hs_len =
        ((hs_bytes[1] as usize) << 16) | ((hs_bytes[2] as usize) << 8) | (hs_bytes[3] as usize);
    if hs_bytes.len() != 4 + hs_len {
        bail!(
            "ServerHello length mismatch: {} bytes vs header {}",
            hs_bytes.len(),
            4 + hs_len
        );
    }
    let b = &hs_bytes[4..];
    if b.len() < 38 {
        bail!("ServerHello body too short: {} bytes", b.len());
    }
    if b[0..2] != [0x03, 0x03] {
        bail!(
            "ServerHello invalid legacy_version: {:02x?}, expected [03, 03]",
            &b[0..2]
        );
    }
    let mut pos = 2; // legacy_version (0x0303)
    let server_random: [u8; 32] = b[pos..pos + 32].try_into().unwrap();
    if server_random == HRR_RANDOM {
        bail!("server sent HelloRetryRequest (unsupported)");
    }
    pos += 32;

    let sid_len = b[pos] as usize;
    if sid_len > 32 {
        bail!("ServerHello legacy_session_id_echo too long: {sid_len}");
    }
    pos += 1;
    if b.len() < pos + sid_len + 5 {
        bail!("ServerHello truncated before cipher_suite / extensions");
    }
    let legacy_session_id_echo = b[pos..pos + sid_len].to_vec();
    pos += sid_len;

    let cipher_suite = u16::from_be_bytes([b[pos], b[pos + 1]]);
    if !matches!(
        cipher_suite,
        CIPHER_TLS_AES_128_GCM_SHA256 | CIPHER_TLS_AES_256_GCM_SHA384
    ) {
        bail!("ServerHello selected unsupported cipher_suite: 0x{cipher_suite:04x}");
    }
    let compression = b[pos + 2];
    if compression != 0 {
        bail!("ServerHello non-zero legacy_compression_method: {compression}");
    }
    pos += 3;

    let ext_len = u16::from_be_bytes([b[pos], b[pos + 1]]) as usize;
    pos += 2;
    if pos + ext_len != b.len() {
        bail!(
            "ServerHello extensions length mismatch: {} + {} != {}",
            pos,
            ext_len,
            b.len()
        );
    }

    let end = pos + ext_len;
    let mut seen_exts = HashSet::<u16>::new();
    let mut got_tls13 = false;
    let mut key_share: Option<(u16, Vec<u8>)> = None;

    while pos < end {
        if pos + 4 > end {
            bail!("ServerHello extension header truncated");
        }
        let etyp = u16::from_be_bytes([b[pos], b[pos + 1]]);
        let elen = u16::from_be_bytes([b[pos + 2], b[pos + 3]]) as usize;
        pos += 4;
        if pos + elen > end {
            bail!("ServerHello extension 0x{etyp:04x} truncated");
        }
        if !seen_exts.insert(etyp) {
            bail!("ServerHello contained duplicate extension 0x{etyp:04x}");
        }
        let edata = &b[pos..pos + elen];
        pos += elen;

        match etyp {
            0x002b => {
                if edata != [0x03, 0x04] {
                    bail!("server negotiated unsupported TLS version: {edata:02x?}");
                }
                got_tls13 = true;
            }
            0x0033 => {
                if edata.len() < 4 {
                    bail!("ServerHello key_share extension too short");
                }
                let grp = u16::from_be_bytes([edata[0], edata[1]]);
                let klen = u16::from_be_bytes([edata[2], edata[3]]) as usize;
                if edata.len() != 4 + klen {
                    bail!(
                        "ServerHello key_share length mismatch: {} vs {}",
                        edata.len(),
                        4 + klen
                    );
                }
                let key_bytes = &edata[4..];
                match grp {
                    GROUP_X25519_MLKEM768 => {
                        if klen != 1120 {
                            bail!(
                                "ServerHello X25519MLKEM768 key_share expected 1120 bytes (1088 ML-KEM-768 ct + 32 X25519 pub), got {klen}"
                            );
                        }
                    }
                    GROUP_X25519 => {
                        if klen != 32 {
                            bail!("ServerHello X25519 key_share expected 32 bytes, got {klen}");
                        }
                    }
                    GROUP_SECP256R1 => {
                        if klen != 65 || key_bytes[0] != 0x04 {
                            bail!(
                                "ServerHello secp256r1 key_share must be 65-byte uncompressed point, got len={klen}"
                            );
                        }
                    }
                    other => {
                        bail!("ServerHello selected unsupported key_share group: 0x{other:04x}");
                    }
                }
                key_share = Some((grp, key_bytes.to_vec()));
            }
            other => {
                bail!("ServerHello contained disallowed extension 0x{other:04x}");
            }
        }
    }

    if !got_tls13 {
        bail!("ServerHello missing supported_versions = TLS 1.3 (0x0304)");
    }
    let (key_share_group, server_key_share) =
        key_share.ok_or_else(|| anyhow!("ServerHello missing key_share extension"))?;

    Ok(ServerHelloParsed {
        server_random,
        legacy_session_id_echo,
        cipher_suite,
        key_share_group,
        server_key_share,
        raw_handshake: hs_bytes.to_vec(),
    })
}

/// Parses a TLS 1.3 `ServerHello` and additionally validates that `legacy_session_id_echo`,
/// `cipher_suite`, and `key_share_group` match what the client offered.
pub fn parse_server_hello_checked(
    hs_bytes: &[u8],
    expected_session_id: &[u8; 32],
    allowed_ciphers: &[u16],
    allowed_groups: &[u16],
) -> Result<ServerHelloParsed> {
    let parsed = parse_server_hello(hs_bytes)?;
    if parsed.legacy_session_id_echo.as_slice() != expected_session_id {
        bail!(
            "ServerHello legacy_session_id_echo mismatch (got {} bytes)",
            parsed.legacy_session_id_echo.len()
        );
    }
    if !allowed_ciphers.contains(&parsed.cipher_suite) {
        bail!(
            "ServerHello selected unoffered cipher_suite: 0x{:04x}",
            parsed.cipher_suite
        );
    }
    if !allowed_groups.contains(&parsed.key_share_group) {
        bail!(
            "ServerHello selected unoffered key_share group: 0x{:04x}",
            parsed.key_share_group
        );
    }
    Ok(parsed)
}

/// Extracts the `signature_algorithms` (`0x000d`) and optional `application_layer_protocol_negotiation`
/// (`0x0010`) lists offered in a TLS 1.3 `ClientHello`, failing closed on malformed `ClientHello`
/// messages or duplicate extensions per RFC 8446 §4.2 / RFC 7301 §3.1.
fn extract_client_hello_offers(ch_hs: &[u8]) -> Result<(Vec<u16>, Vec<Vec<u8>>)> {
    if ch_hs.len() < 4 || ch_hs[0] != HS_CLIENT_HELLO {
        bail!("not a ClientHello handshake message");
    }
    let hs_len =
        ((ch_hs[1] as usize) << 16) | ((ch_hs[2] as usize) << 8) | (ch_hs[3] as usize);
    if ch_hs.len() != 4 + hs_len {
        bail!(
            "ClientHello length mismatch: {} bytes vs header {}",
            ch_hs.len(),
            4 + hs_len
        );
    }
    let b = &ch_hs[4..];
    if b.len() < 35 {
        bail!("ClientHello too short");
    }
    let mut pos = 34; // legacy_version(2) + client_random(32)
    let sid_len = b[pos] as usize;
    if sid_len > 32 {
        bail!("ClientHello legacy_session_id too long: {sid_len}");
    }
    pos += 1 + sid_len;
    if pos + 2 > b.len() {
        bail!("ClientHello truncated before cipher_suites");
    }
    let cs_len = u16::from_be_bytes([b[pos], b[pos + 1]]) as usize;
    if cs_len == 0 || cs_len % 2 != 0 {
        bail!("ClientHello cipher_suites length invalid: {cs_len}");
    }
    pos += 2 + cs_len;
    if pos + 1 > b.len() {
        bail!("ClientHello truncated before compression_methods");
    }
    let comp_len = b[pos] as usize;
    if comp_len == 0 {
        bail!("ClientHello compression_methods empty");
    }
    pos += 1 + comp_len;
    if pos + 2 > b.len() {
        bail!("ClientHello truncated before extensions");
    }
    let ext_len = u16::from_be_bytes([b[pos], b[pos + 1]]) as usize;
    pos += 2;
    let end = pos + ext_len;
    if end != b.len() {
        bail!("ClientHello extensions length mismatch");
    }
    let mut seen_exts = HashSet::<u16>::new();
    let mut offered_algs: Option<Vec<u16>> = None;
    let mut offered_alpn: Vec<Vec<u8>> = Vec::new();
    while pos < end {
        if pos + 4 > end {
            bail!("ClientHello extension header truncated");
        }
        let etyp = u16::from_be_bytes([b[pos], b[pos + 1]]);
        let elen = u16::from_be_bytes([b[pos + 2], b[pos + 3]]) as usize;
        pos += 4;
        if pos + elen > end {
            bail!("ClientHello extension 0x{etyp:04x} truncated");
        }
        if !seen_exts.insert(etyp) {
            bail!("ClientHello contained duplicate extension 0x{etyp:04x}");
        }
        let edata = &b[pos..pos + elen];
        pos += elen;
        if etyp == 0x000d {
            if edata.len() < 2 {
                bail!("ClientHello signature_algorithms extension too short");
            }
            let list_len = u16::from_be_bytes([edata[0], edata[1]]) as usize;
            if 2 + list_len != edata.len() || list_len == 0 || list_len % 2 != 0 {
                bail!("ClientHello signature_algorithms extension malformed");
            }
            let mut algs = Vec::with_capacity(list_len / 2);
            for pair in edata[2..].chunks_exact(2) {
                algs.push(u16::from_be_bytes([pair[0], pair[1]]));
            }
            offered_algs = Some(algs);
        } else if etyp == 0x0010 {
            if edata.len() < 2 {
                bail!("ClientHello ALPN extension too short");
            }
            let list_len = u16::from_be_bytes([edata[0], edata[1]]) as usize;
            if 2 + list_len != edata.len() || list_len == 0 {
                bail!("ClientHello ALPN extension malformed");
            }
            let mut apos = 2usize;
            while apos < edata.len() {
                let plen = edata[apos] as usize;
                apos += 1;
                if plen == 0 || apos + plen > edata.len() {
                    bail!("ClientHello ALPN protocol entry malformed");
                }
                offered_alpn.push(edata[apos..apos + plen].to_vec());
                apos += plen;
            }
        }
    }
    let algs = offered_algs
        .ok_or_else(|| anyhow!("ClientHello missing required signature_algorithms (0x000d) extension"))?;
    Ok((algs, offered_alpn))
}

/// Extracts the `signature_algorithms` (`0x000d`) list offered in a TLS 1.3 `ClientHello`,
/// failing closed on malformed `ClientHello` messages or duplicate extensions per RFC 8446 §4.2.
#[cfg_attr(not(test), allow(dead_code))]
fn extract_offered_signature_algorithms(ch_hs: &[u8]) -> Result<Vec<u16>> {
    extract_client_hello_offers(ch_hs).map(|(algs, _)| algs)
}

/// Parses one or more TLS 1.3 handshake messages from a concatenated handshake byte buffer.
pub fn parse_handshake_messages(buf: &[u8]) -> Result<Vec<(u8, Vec<u8>)>> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < buf.len() {
        if pos + 4 > buf.len() {
            bail!("truncated handshake message header");
        }
        let typ = buf[pos];
        let len = ((buf[pos + 1] as usize) << 16)
            | ((buf[pos + 2] as usize) << 8)
            | (buf[pos + 3] as usize);
        if pos + 4 + len > buf.len() {
            bail!("truncated handshake message body (typ={typ}, need {len} bytes)");
        }
        out.push((typ, buf[pos..pos + 4 + len].to_vec()));
        pos += 4 + len;
    }
    Ok(out)
}

/// Returns `true` if a decrypted handshake byte buffer contains a complete `Finished` (`0x14`) message.
pub fn has_complete_finished(buf: &[u8]) -> bool {
    let mut pos = 0;
    while pos + 4 <= buf.len() {
        let typ = buf[pos];
        let len = ((buf[pos + 1] as usize) << 16)
            | ((buf[pos + 2] as usize) << 8)
            | (buf[pos + 3] as usize);
        if pos + 4 + len > buf.len() {
            return false;
        }
        if typ == HS_FINISHED {
            return true;
        }
        pos += 4 + len;
    }
    false
}

/// Parses `EncryptedExtensions` (`0x08`) and returns the selected ALPN protocol string if present.
fn parse_encrypted_extensions_alpn(msg: &[u8]) -> Result<Option<String>> {
    if msg.len() < 6 || msg[0] != HS_ENCRYPTED_EXTENSIONS {
        bail!("not a valid EncryptedExtensions message");
    }
    let hs_len = ((msg[1] as usize) << 16) | ((msg[2] as usize) << 8) | (msg[3] as usize);
    if msg.len() != 4 + hs_len {
        bail!("EncryptedExtensions length mismatch");
    }
    let b = &msg[4..];
    let ext_len = u16::from_be_bytes([b[0], b[1]]) as usize;
    if 2 + ext_len != b.len() {
        bail!("EncryptedExtensions extension list length mismatch");
    }
    let mut pos = 2;
    let end = b.len();
    let mut alpn: Option<String> = None;
    let mut seen_exts = HashSet::<u16>::new();

    while pos < end {
        if pos + 4 > end {
            bail!("EncryptedExtensions extension header truncated");
        }
        let etyp = u16::from_be_bytes([b[pos], b[pos + 1]]);
        let elen = u16::from_be_bytes([b[pos + 2], b[pos + 3]]) as usize;
        pos += 4;
        if pos + elen > end {
            bail!("EncryptedExtensions extension 0x{etyp:04x} truncated");
        }
        if !seen_exts.insert(etyp) {
            bail!("EncryptedExtensions contained duplicate extension 0x{etyp:04x}");
        }
        let edata = &b[pos..pos + elen];
        pos += elen;

        if etyp == 0x0010 {
            // RFC 7301 §3.1: ProtocolNameList containing exactly 1 selected protocol.
            if edata.len() < 3 {
                bail!("EncryptedExtensions ALPN extension too short");
            }
            let list_len = u16::from_be_bytes([edata[0], edata[1]]) as usize;
            if 2 + list_len != edata.len() || list_len < 2 {
                bail!("EncryptedExtensions ALPN list length mismatch");
            }
            let proto_len = edata[2] as usize;
            if proto_len == 0 || 1 + proto_len != list_len {
                bail!("EncryptedExtensions ALPN must select exactly one non-empty protocol");
            }
            let proto_str = String::from_utf8(edata[3..3 + proto_len].to_vec())
                .context("EncryptedExtensions ALPN is not valid UTF-8")?;
            alpn = Some(proto_str);
        }
    }

    Ok(alpn)
}

/// Parses a TLS 1.3 `Certificate` message (`0x0b`) into DER certificates `[leaf, intermediate...]`.
fn parse_tls13_certificates(msg: &[u8]) -> Result<Vec<Vec<u8>>> {
    if msg.len() < 8 || msg[0] != HS_CERTIFICATE {
        bail!("not a TLS 1.3 Certificate message");
    }
    let hs_len = ((msg[1] as usize) << 16) | ((msg[2] as usize) << 8) | (msg[3] as usize);
    if msg.len() != 4 + hs_len {
        bail!("Certificate message length mismatch");
    }
    let b = &msg[4..];
    let ctx_len = b[0] as usize;
    if ctx_len != 0 {
        bail!(
            "server Certificate message must have empty certificate_request_context (RFC 8446 §4.4.2), got {ctx_len} bytes"
        );
    }
    let mut pos = 1;
    if pos + 3 > b.len() {
        bail!("Certificate list truncated");
    }
    let list_len = ((b[pos] as usize) << 16) | ((b[pos + 1] as usize) << 8) | (b[pos + 2] as usize);
    pos += 3;
    let end = pos + list_len;
    if end != b.len() {
        bail!("Certificate list length mismatch: end={end} vs body={}", b.len());
    }
    let mut certs = Vec::new();
    while pos < end {
        if pos + 3 > end {
            bail!("Certificate entry length truncated");
        }
        let clen = ((b[pos] as usize) << 16) | ((b[pos + 1] as usize) << 8) | (b[pos + 2] as usize);
        pos += 3;
        if clen == 0 || pos + clen + 2 > end {
            bail!("Certificate entry truncated or empty (len={clen})");
        }
        certs.push(b[pos..pos + clen].to_vec());
        pos += clen;
        let ext_len = u16::from_be_bytes([b[pos], b[pos + 1]]) as usize;
        pos += 2;
        if pos + ext_len > end {
            bail!("Certificate entry extensions overflow list");
        }
        pos += ext_len;
    }
    if certs.is_empty() {
        bail!("server sent empty certificate chain");
    }
    Ok(certs)
}

/// Parses a TLS 1.3 `CertificateVerify` message (`0x0f`) -> `(scheme_u16, signature_bytes)`.
fn parse_certificate_verify(msg: &[u8]) -> Result<(u16, Vec<u8>)> {
    if msg.len() < 8 || msg[0] != HS_CERTIFICATE_VERIFY {
        bail!("not a CertificateVerify message");
    }
    let hs_len = ((msg[1] as usize) << 16) | ((msg[2] as usize) << 8) | (msg[3] as usize);
    if msg.len() != 4 + hs_len {
        bail!("CertificateVerify message length mismatch");
    }
    let b = &msg[4..];
    let scheme = u16::from_be_bytes([b[0], b[1]]);
    let slen = u16::from_be_bytes([b[2], b[3]]) as usize;
    if slen == 0 || b.len() != 4 + slen {
        bail!("CertificateVerify signature length mismatch");
    }
    Ok((scheme, b[4..].to_vec()))
}

/// Decrypts the server's encrypted handshake records using `s_hs_traffic`, parses
/// `EncryptedExtensions`, `Certificate`, `CertificateVerify`, and `Finished`, extracts ALPN,
/// and verifies:
/// 1. X.509 certificate chain against Mozilla roots for `host` at the current system time.
/// 2. `CertificateVerify` TLS 1.3 signature over `SHA-256(CH..Cert)`.
/// 3. Server `Finished` HMAC-SHA256 `verify_data` over `SHA-256(CH..CV)`.
pub fn decrypt_and_verify_server_handshake(
    host: &str,
    ch_hs: &[u8],
    sh_hs: &[u8],
    enc_records: &[RawRecord],
    s_hs_traffic: &[u8; 32],
) -> Result<VerifiedServerHandshake> {
    let (offered_sig_algs, offered_alpn) = extract_client_hello_offers(ch_hs)?;
    let (s_hs_key, s_hs_iv) = {
        let (k, iv) = derive_key_iv(s_hs_traffic);
        (Zeroizing::new(k), Zeroizing::new(iv))
    };
    let mut hs_bytes = Vec::new();
    let mut seq: u64 = 0;
    let mut ccs_count: usize = 0;
    let mut saw_finished_record = false;

    for rec in enc_records {
        // RFC 8446 §5: middlebox compatibility ChangeCipherSpec MUST have payload [0x01],
        // appear at most once, and NEVER appear after server Finished.
        if rec.typ == CONTENT_CHANGE_CIPHER_SPEC {
            if saw_finished_record {
                bail!("unexpected ChangeCipherSpec record after server Finished");
            }
            if rec.payload != [0x01] {
                bail!(
                    "invalid TLS 1.3 ChangeCipherSpec payload: expected [0x01], got {:02x?}",
                    rec.payload
                );
            }
            ccs_count += 1;
            if ccs_count > 1 {
                bail!("multiple ChangeCipherSpec records in server handshake flight");
            }
            continue;
        }
        if saw_finished_record {
            bail!("unexpected record after server Finished under handshake keys");
        }
        let (inner_type, pt) = decrypt_tls13_record(&s_hs_key, &s_hs_iv, seq, rec)
            .with_context(|| format!("decrypt server handshake record seq={seq}"))?;
        seq = seq
            .checked_add(1)
            .ok_or_else(|| anyhow!("TLS 1.3 handshake sequence number overflow"))?;
        match inner_type {
            CONTENT_HANDSHAKE => {
                hs_bytes.extend_from_slice(&pt);
                if has_complete_finished(&hs_bytes) {
                    saw_finished_record = true;
                }
            }
            CONTENT_ALERT => bail!("server sent TLS alert during handshake: {pt:?}"),
            other => bail!("unexpected inner content type {other} in server handshake flight"),
        }
    }

    let msgs = parse_handshake_messages(&hs_bytes)?;
    let mut transcript = Vec::with_capacity(ch_hs.len() + sh_hs.len() + hs_bytes.len());
    transcript.extend_from_slice(ch_hs);
    transcript.extend_from_slice(sh_hs);

    let now_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| anyhow!("system clock before UNIX_EPOCH: {e}"))?
        .as_secs();

    let mut saw_ee = false;
    let mut alpn: Option<String> = None;
    let mut server_certs_der: Option<Vec<Vec<u8>>> = None;
    let mut verified_cv = false;
    let mut verified_sf = false;

    for (typ, raw_msg) in msgs {
        if verified_sf {
            bail!("unexpected handshake message (typ={typ}) after server Finished under handshake keys");
        }
        match typ {
            HS_ENCRYPTED_EXTENSIONS => {
                if saw_ee {
                    bail!("duplicate EncryptedExtensions in server handshake");
                }
                let selected_alpn = parse_encrypted_extensions_alpn(&raw_msg)?;
                if let Some(ref selected) = selected_alpn
                    && !offered_alpn.iter().any(|p| p.as_slice() == selected.as_bytes())
                {
                    bail!(
                        "server selected unoffered ALPN protocol {:?} in EncryptedExtensions",
                        selected
                    );
                }
                alpn = selected_alpn;
                saw_ee = true;
                transcript.extend_from_slice(&raw_msg);
            }
            HS_CERTIFICATE_REQUEST => {
                bail!(
                    "server requested TLS 1.3 client certificate authentication (HS_CERTIFICATE_REQUEST unsupported)"
                );
            }
            HS_CERTIFICATE => {
                if !saw_ee {
                    bail!("Certificate arrived before EncryptedExtensions");
                }
                if server_certs_der.is_some() {
                    bail!("duplicate Certificate in server handshake");
                }
                let chain = parse_tls13_certificates(&raw_msg)?;
                let end_entity = CertificateDer(chain[0].clone());
                let inters: Vec<CertificateDer> =
                    chain[1..].iter().cloned().map(CertificateDer).collect();
                let verifier = ServerCertVerifier::mozilla();
                let dns = DnsName::try_from(host)
                    .map_err(|e| anyhow!("invalid DNS name {host}: {e}"))?;
                verifier
                    .verify_server_cert(&end_entity, &inters, &ServerName::Dns(dns), now_unix)
                    .map_err(|e| anyhow!("X.509 cert verification failed for {host}: {e}"))?;
                server_certs_der = Some(chain);
                transcript.extend_from_slice(&raw_msg);
            }
            HS_CERTIFICATE_VERIFY => {
                let chain = server_certs_der
                    .as_ref()
                    .ok_or_else(|| anyhow!("CertificateVerify arrived before Certificate"))?;
                if verified_cv {
                    bail!("duplicate CertificateVerify in server handshake");
                }
                let (scheme_u16, sig) = parse_certificate_verify(&raw_msg)?;
                if !offered_sig_algs.contains(&scheme_u16) {
                    bail!(
                        "CertificateVerify used unoffered signature scheme 0x{scheme_u16:04x}"
                    );
                }
                let th_cert = sha256_bytes(&transcript);

                // RFC 8446 §4.4.3: 64 * 0x20 || "TLS 1.3, server CertificateVerify\0" || Transcript-Hash
                let mut signed_msg = Vec::with_capacity(64 + 34 + 32);
                signed_msg.extend_from_slice(&[0x20u8; 64]);
                signed_msg.extend_from_slice(b"TLS 1.3, server CertificateVerify\0");
                signed_msg.extend_from_slice(&th_cert);

                let dss = DigitallySignedStruct::new(SignatureScheme::from(scheme_u16), sig);
                let sig_verifier = WebPkiVerifier::new(TlsCoreRootStore::empty(), None);
                sig_verifier
                    .verify_tls13_signature(&signed_msg, &TlsCoreCert(chain[0].clone()), &dss)
                    .map_err(|e| anyhow!("CertificateVerify TLS 1.3 signature check failed: {e}"))?;
                verified_cv = true;
                transcript.extend_from_slice(&raw_msg);
            }
            HS_FINISHED => {
                if !verified_cv {
                    bail!("server Finished arrived before CertificateVerify");
                }
                if raw_msg.len() != 36 {
                    bail!("server Finished unexpected length {}", raw_msg.len());
                }
                let th_cv = sha256_bytes(&transcript);
                let sf_key = Zeroizing::new(
                    <[u8; 32]>::try_from(
                        hkdf_expand_label_zeroizing(s_hs_traffic, b"finished", b"", 32).as_slice(),
                    )
                    .unwrap(),
                );
                let expected = hmac_sha256_native(&*sf_key, &th_cv);
                if !bool::from(raw_msg[4..].ct_eq(&expected)) {
                    bail!("server Finished verify_data mismatch");
                }
                verified_sf = true;
                transcript.extend_from_slice(&raw_msg);
            }
            other => {
                bail!("unexpected handshake message type {other} in server handshake flight");
            }
        }
    }

    if !verified_sf {
        bail!("server handshake flight missing Finished");
    }
    let server_certs_der =
        server_certs_der.ok_or_else(|| anyhow!("server handshake flight missing Certificate"))?;
    let h_ch_sf = sha256_bytes(&transcript);

    Ok(VerifiedServerHandshake {
        transcript_ch_sf: transcript,
        h_ch_sf,
        server_certs_der,
        alpn,
    })
}

/// Builds the encrypted TLS 1.3 client `Finished` record (`seq = 0` under `c_hs_traffic`).
pub fn build_client_finished_record(c_hs_traffic: &[u8; 32], h_ch_sf: &[u8; 32]) -> RawRecord {
    let (c_hs_key, c_hs_iv) = {
        let (k, iv) = derive_key_iv(c_hs_traffic);
        (Zeroizing::new(k), Zeroizing::new(iv))
    };
    let cf_key = Zeroizing::new(
        <[u8; 32]>::try_from(
            hkdf_expand_label_zeroizing(c_hs_traffic, b"finished", b"", 32).as_slice(),
        )
        .unwrap(),
    );
    let verify_data = hmac_sha256_native(&*cf_key, h_ch_sf);
    let mut msg = Vec::with_capacity(36);
    msg.push(HS_FINISHED);
    msg.extend_from_slice(&[0x00, 0x00, 32]);
    msg.extend_from_slice(&verify_data);
    encrypt_tls13_record(&c_hs_key, &c_hs_iv, 0, CONTENT_HANDSHAKE, &msg)
        .expect("encrypting 36-byte client Finished record is infallible")
}

/// Decrypts the server's encrypted handshake records using `TLS_AES_256_GCM_SHA384`
/// (`s_hs_traffic: &[u8; 48]`), parses `EncryptedExtensions`, `Certificate`, `CertificateVerify`,
/// and `Finished`, extracts ALPN, and verifies:
/// 1. X.509 certificate chain against Mozilla roots for `host` at the current system time.
/// 2. `CertificateVerify` TLS 1.3 signature over `SHA-384(CH..Cert)`.
/// 3. Server `Finished` HMAC-SHA384 `verify_data` over `SHA-384(CH..CV)`.
pub fn decrypt_and_verify_server_handshake_384(
    host: &str,
    ch_hs: &[u8],
    sh_hs: &[u8],
    enc_records: &[RawRecord],
    s_hs_traffic: &[u8; 48],
) -> Result<VerifiedServerHandshake384> {
    let (offered_sig_algs, offered_alpn) = extract_client_hello_offers(ch_hs)?;
    let (s_hs_key, s_hs_iv) = {
        let (k, iv) = derive_key_iv_256(s_hs_traffic);
        (Zeroizing::new(k), Zeroizing::new(iv))
    };
    let mut hs_bytes = Vec::new();
    let mut seq: u64 = 0;
    let mut ccs_count: usize = 0;
    let mut saw_finished_record = false;

    for rec in enc_records {
        // RFC 8446 §5: middlebox compatibility ChangeCipherSpec MUST have payload [0x01],
        // appear at most once, and NEVER appear after server Finished.
        if rec.typ == CONTENT_CHANGE_CIPHER_SPEC {
            if saw_finished_record {
                bail!("unexpected ChangeCipherSpec record after server Finished");
            }
            if rec.payload != [0x01] {
                bail!(
                    "invalid TLS 1.3 ChangeCipherSpec payload: expected [0x01], got {:02x?}",
                    rec.payload
                );
            }
            ccs_count += 1;
            if ccs_count > 1 {
                bail!("multiple ChangeCipherSpec records in server handshake flight");
            }
            continue;
        }
        if saw_finished_record {
            bail!("unexpected record after server Finished under handshake keys");
        }
        let (inner_type, pt) = decrypt_tls13_record_256(&s_hs_key, &s_hs_iv, seq, rec)
            .with_context(|| format!("decrypt server handshake (AES-256-GCM) record seq={seq}"))?;
        seq = seq
            .checked_add(1)
            .ok_or_else(|| anyhow!("TLS 1.3 handshake sequence number overflow"))?;
        match inner_type {
            CONTENT_HANDSHAKE => {
                hs_bytes.extend_from_slice(&pt);
                if has_complete_finished(&hs_bytes) {
                    saw_finished_record = true;
                }
            }
            CONTENT_ALERT => bail!("server sent TLS alert during handshake: {pt:?}"),
            other => bail!("unexpected inner content type {other} in server handshake flight"),
        }
    }

    let msgs = parse_handshake_messages(&hs_bytes)?;
    let mut transcript = Vec::with_capacity(ch_hs.len() + sh_hs.len() + hs_bytes.len());
    transcript.extend_from_slice(ch_hs);
    transcript.extend_from_slice(sh_hs);

    let now_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| anyhow!("system clock before UNIX_EPOCH: {e}"))?
        .as_secs();

    let mut saw_ee = false;
    let mut alpn: Option<String> = None;
    let mut server_certs_der: Option<Vec<Vec<u8>>> = None;
    let mut verified_cv = false;
    let mut verified_sf = false;

    for (typ, raw_msg) in msgs {
        if verified_sf {
            bail!("unexpected handshake message (typ={typ}) after server Finished under handshake keys");
        }
        match typ {
            HS_ENCRYPTED_EXTENSIONS => {
                if saw_ee {
                    bail!("duplicate EncryptedExtensions in server handshake");
                }
                let selected_alpn = parse_encrypted_extensions_alpn(&raw_msg)?;
                if let Some(ref selected) = selected_alpn
                    && !offered_alpn.iter().any(|p| p.as_slice() == selected.as_bytes())
                {
                    bail!(
                        "server selected unoffered ALPN protocol {:?} in EncryptedExtensions",
                        selected
                    );
                }
                alpn = selected_alpn;
                saw_ee = true;
                transcript.extend_from_slice(&raw_msg);
            }
            HS_CERTIFICATE_REQUEST => {
                bail!(
                    "server requested TLS 1.3 client certificate authentication (HS_CERTIFICATE_REQUEST unsupported)"
                );
            }
            HS_CERTIFICATE => {
                if !saw_ee {
                    bail!("Certificate arrived before EncryptedExtensions");
                }
                if server_certs_der.is_some() {
                    bail!("duplicate Certificate in server handshake");
                }
                let chain = parse_tls13_certificates(&raw_msg)?;
                let end_entity = CertificateDer(chain[0].clone());
                let inters: Vec<CertificateDer> =
                    chain[1..].iter().cloned().map(CertificateDer).collect();
                let verifier = ServerCertVerifier::mozilla();
                let dns = DnsName::try_from(host)
                    .map_err(|e| anyhow!("invalid DNS name {host}: {e}"))?;
                verifier
                    .verify_server_cert(&end_entity, &inters, &ServerName::Dns(dns), now_unix)
                    .map_err(|e| anyhow!("X.509 cert verification failed for {host}: {e}"))?;
                server_certs_der = Some(chain);
                transcript.extend_from_slice(&raw_msg);
            }
            HS_CERTIFICATE_VERIFY => {
                let chain = server_certs_der
                    .as_ref()
                    .ok_or_else(|| anyhow!("CertificateVerify arrived before Certificate"))?;
                if verified_cv {
                    bail!("duplicate CertificateVerify in server handshake");
                }
                let (scheme_u16, sig) = parse_certificate_verify(&raw_msg)?;
                if !offered_sig_algs.contains(&scheme_u16) {
                    bail!(
                        "CertificateVerify used unoffered signature scheme 0x{scheme_u16:04x}"
                    );
                }
                let th_cert = sha384_bytes(&transcript);

                // RFC 8446 §4.4.3: 64 * 0x20 || "TLS 1.3, server CertificateVerify\0" || SHA-384(CH..Cert)
                let mut signed_msg = Vec::with_capacity(64 + 34 + 48);
                signed_msg.extend_from_slice(&[0x20u8; 64]);
                signed_msg.extend_from_slice(b"TLS 1.3, server CertificateVerify\0");
                signed_msg.extend_from_slice(&th_cert);

                let dss = DigitallySignedStruct::new(SignatureScheme::from(scheme_u16), sig);
                let sig_verifier = WebPkiVerifier::new(TlsCoreRootStore::empty(), None);
                sig_verifier
                    .verify_tls13_signature(&signed_msg, &TlsCoreCert(chain[0].clone()), &dss)
                    .map_err(|e| anyhow!("CertificateVerify TLS 1.3 signature check failed: {e}"))?;
                verified_cv = true;
                transcript.extend_from_slice(&raw_msg);
            }
            HS_FINISHED => {
                if !verified_cv {
                    bail!("server Finished arrived before CertificateVerify");
                }
                if raw_msg.len() != 52 {
                    bail!("server Finished (SHA-384) unexpected length {}", raw_msg.len());
                }
                let th_cv = sha384_bytes(&transcript);
                let sf_key = Zeroizing::new(
                    <[u8; 48]>::try_from(
                        hkdf_expand_label_384_zeroizing(s_hs_traffic, b"finished", b"", 48)
                            .as_slice(),
                    )
                    .unwrap(),
                );
                let expected = hmac_sha384_native(&*sf_key, &th_cv);
                if !bool::from(raw_msg[4..].ct_eq(&expected)) {
                    bail!("server Finished (SHA-384) verify_data mismatch");
                }
                verified_sf = true;
                transcript.extend_from_slice(&raw_msg);
            }
            other => {
                bail!("unexpected handshake message type {other} in server handshake flight");
            }
        }
    }

    if !verified_sf {
        bail!("server handshake flight missing Finished");
    }
    let server_certs_der =
        server_certs_der.ok_or_else(|| anyhow!("server handshake flight missing Certificate"))?;
    let h_ch_sf = sha384_bytes(&transcript);

    Ok(VerifiedServerHandshake384 {
        transcript_ch_sf: transcript,
        h_ch_sf,
        server_certs_der,
        alpn,
    })
}

/// Builds the encrypted AES-256-GCM TLS 1.3 client `Finished` record (`seq = 0`) for `TLS_AES_256_GCM_SHA384`.
pub fn build_client_finished_record_384(
    c_hs_traffic: &[u8; 48],
    h_ch_sf: &[u8; 48],
) -> RawRecord {
    let (c_hs_key, c_hs_iv) = {
        let (k, iv) = derive_key_iv_256(c_hs_traffic);
        (Zeroizing::new(k), Zeroizing::new(iv))
    };
    let cf_key = Zeroizing::new(
        <[u8; 48]>::try_from(
            hkdf_expand_label_384_zeroizing(c_hs_traffic, b"finished", b"", 48).as_slice(),
        )
        .unwrap(),
    );
    let verify_data = hmac_sha384_native(&*cf_key, h_ch_sf);
    let mut msg = Vec::with_capacity(52);
    msg.push(HS_FINISHED);
    msg.extend_from_slice(&[0x00, 0x00, 48]);
    msg.extend_from_slice(&verify_data);
    encrypt_tls13_record_256(&c_hs_key, &c_hs_iv, 0, CONTENT_HANDSHAKE, &msg)
        .expect("encrypting 52-byte SHA-384 client Finished record is infallible")
}

// ---------------------------------------------------------------------------
// AES-128-GCM / CTR / GHASH record primitives
// ---------------------------------------------------------------------------

/// Computes the 12-byte TLS 1.3 per-record nonce: `iv XOR (0^4 || seq_be)` (RFC 8446 §5.3).
pub fn gcm_nonce(iv: &[u8; 12], seq: u64) -> [u8; 12] {
    let mut nonce = *iv;
    let seq_be = seq.to_be_bytes();
    for i in 0..8 {
        nonce[4 + i] ^= seq_be[i];
    }
    nonce
}

/// Computes GCM initial counter block `J0 = nonce || 0x00000001` (NIST SP 800-38D §7.1).
pub fn gcm_j0(nonce: &[u8; 12]) -> [u8; 16] {
    let mut j0 = [0u8; 16];
    j0[..12].copy_from_slice(nonce);
    j0[15] = 1;
    j0
}

/// Computes the GCM CTR block for 0-based plaintext/ciphertext block index `block_idx`:
/// `nonce || (block_idx + 2).to_be_bytes()`.
pub fn gcm_ctr_block(nonce: &[u8; 12], block_idx: u32) -> [u8; 16] {
    let ctr = block_idx
        .checked_add(2)
        .expect("AES-GCM 32-bit CTR counter overflow");
    let mut blk = [0u8; 16];
    blk[..12].copy_from_slice(nonce);
    blk[12..16].copy_from_slice(&ctr.to_be_bytes());
    blk
}

/// Builds the 5-byte TLS 1.3 record AAD `[0x17, 0x03, 0x03, len_hi, len_lo]`
/// where `len = ciphertext_and_tag_len` (RFC 8446 §5.2).
pub fn tls13_record_aad(ciphertext_and_tag_len: usize) -> [u8; 5] {
    let len = u16::try_from(ciphertext_and_tag_len)
        .expect("TLS 1.3 record length exceeds u16::MAX");
    let [hi, lo] = len.to_be_bytes();
    [CONTENT_APPLICATION_DATA, 0x03, 0x03, hi, lo]
}

/// Builds the 16-byte zero-padded GHASH AAD block (`tls13_record_aad(...) || 0^11`).
pub fn tls13_record_aad_block(ciphertext_and_tag_len: usize) -> [u8; 16] {
    let aad = tls13_record_aad(ciphertext_and_tag_len);
    let mut blk = [0u8; 16];
    blk[..5].copy_from_slice(&aad);
    blk
}

/// Builds the 16-byte GHASH length block `[bitlen(AAD)]_64 || [bitlen(C)]_64`
/// where `AAD` is always 5 bytes (40 bits) and `C` has length `ciphertext_len` bytes (excluding the 16-byte tag).
pub fn tls13_gcm_len_block(ciphertext_len: usize) -> [u8; 16] {
    let mut blk = [0u8; 16];
    let aad_bits: u64 = 5 * 8;
    let ct_bits: u64 = (ciphertext_len as u64)
        .checked_mul(8)
        .expect("ciphertext bit length overflow");
    blk[..8].copy_from_slice(&aad_bits.to_be_bytes());
    blk[8..16].copy_from_slice(&ct_bits.to_be_bytes());
    blk
}

/// Single-block AES-128 encryption `AES-128-ECB(key, input)`.
pub fn aes128_ecb_block(key: &[u8; 16], input: &[u8; 16]) -> [u8; 16] {
    use aes::Aes128;
    use aes::cipher::{BlockEncrypt, KeyInit, generic_array::GenericArray};

    let cipher = Aes128::new(&GenericArray::from(*key));
    let mut block = GenericArray::from(*input);
    cipher.encrypt_block(&mut block);
    block.into()
}

/// Single-block AES-256 encryption `AES-256-ECB(key, input)`.
pub fn aes256_ecb_block(key: &[u8; 32], input: &[u8; 16]) -> [u8; 16] {
    use aes::Aes256;
    use aes::cipher::{BlockEncrypt, KeyInit, generic_array::GenericArray};

    let cipher = Aes256::new(&GenericArray::from(*key));
    let mut block = GenericArray::from(*input);
    cipher.encrypt_block(&mut block);
    block.into()
}

/// Encrypts one TLS 1.3 `ApplicationData` record using AES-128-GCM.
pub fn encrypt_tls13_record(
    key: &[u8; 16],
    iv: &[u8; 12],
    seq: u64,
    inner_type: u8,
    plaintext: &[u8],
) -> Result<RawRecord> {
    if seq >= MAX_TLS13_RECORDS_PER_KEY {
        bail!(
            "TLS 1.3 per-key record sequence limit reached (seq={seq} >= {MAX_TLS13_RECORDS_PER_KEY})"
        );
    }
    if plaintext.len() > MAX_TLS_PLAINTEXT {
        bail!(
            "TLS 1.3 plaintext chunk ({} bytes) exceeds maximum {MAX_TLS_PLAINTEXT} bytes",
            plaintext.len()
        );
    }
    let total_len = plaintext.len() + 1 + 16;
    let aad = tls13_record_aad(total_len);
    let nonce = gcm_nonce(iv, seq);
    let mut buf = Vec::with_capacity(total_len);
    buf.extend_from_slice(plaintext);
    buf.push(inner_type);
    let cipher = Aes128Gcm::new(key.into());
    let tag = cipher
        .encrypt_in_place_detached((&nonce).into(), &aad, &mut buf)
        .map_err(|_| anyhow!("AES-128-GCM encrypt failed"))?;
    buf.extend_from_slice(tag.as_slice());
    Ok(RawRecord {
        typ: CONTENT_APPLICATION_DATA,
        version: [0x03, 0x03],
        payload: buf,
    })
}

/// Decrypts one TLS 1.3 `ApplicationData` record using AES-128-GCM,
/// stripping RFC 8446 §5.4 zero padding and returning `(inner_content_type, plaintext)`.
pub fn decrypt_tls13_record(
    key: &[u8; 16],
    iv: &[u8; 12],
    seq: u64,
    rec: &RawRecord,
) -> Result<(u8, Vec<u8>)> {
    if seq >= MAX_TLS13_RECORDS_PER_KEY {
        bail!(
            "TLS 1.3 per-key record sequence limit reached (seq={seq} >= {MAX_TLS13_RECORDS_PER_KEY})"
        );
    }
    if rec.typ != CONTENT_APPLICATION_DATA {
        bail!("expected ApplicationData (23), got {}", rec.typ);
    }
    if rec.payload.len() < 17 {
        bail!("encrypted TLS 1.3 record too short: {} bytes", rec.payload.len());
    }
    if rec.payload.len() > MAX_TLS_CIPHERTEXT {
        bail!(
            "encrypted TLS 1.3 record too large: {} bytes (maximum {MAX_TLS_CIPHERTEXT})",
            rec.payload.len()
        );
    }
    let aad = rec.header();
    let nonce = gcm_nonce(iv, seq);
    let ct_len = rec.payload.len() - 16;
    let mut pt = rec.payload[..ct_len].to_vec();
    let tag = &rec.payload[ct_len..];
    let cipher = Aes128Gcm::new(key.into());
    cipher
        .decrypt_in_place_detached((&nonce).into(), &aad, &mut pt, tag.into())
        .map_err(|_| anyhow!("TLS 1.3 AES-128-GCM tag verification failed at seq={seq}"))?;
    // Strip trailing zero padding per RFC 8446 §5.4 to locate the inner ContentType byte.
    while pt.last() == Some(&0) {
        pt.pop();
    }
    let inner_type = pt
        .pop()
        .ok_or_else(|| anyhow!("TLS 1.3 record contained only zero padding (no inner content type)"))?;
    if pt.len() > MAX_TLS_PLAINTEXT {
        bail!(
            "decrypted TLS 1.3 plaintext ({} bytes) exceeds maximum {MAX_TLS_PLAINTEXT} bytes",
            pt.len()
        );
    }
    if pt.is_empty() && matches!(inner_type, CONTENT_HANDSHAKE | CONTENT_ALERT) {
        bail!(
            "empty TLS 1.3 inner record is forbidden for content type {inner_type} (RFC 8446 §5.1)"
        );
    }
    Ok((inner_type, pt))
}

/// Builds an encrypted TLS 1.3 `close_notify` alert record (`level=1 warning, desc=0 close_notify`).
pub fn build_close_notify_record(key: &[u8; 16], iv: &[u8; 12], seq: u64) -> Result<RawRecord> {
    encrypt_tls13_record(key, iv, seq, CONTENT_ALERT, &[0x01, 0x00])
}

/// Encrypts one TLS 1.3 `ApplicationData` record using AES-256-GCM.
pub fn encrypt_tls13_record_256(
    key: &[u8; 32],
    iv: &[u8; 12],
    seq: u64,
    inner_type: u8,
    plaintext: &[u8],
) -> Result<RawRecord> {
    if seq >= MAX_TLS13_RECORDS_PER_KEY {
        bail!(
            "TLS 1.3 per-key record sequence limit reached (seq={seq} >= {MAX_TLS13_RECORDS_PER_KEY})"
        );
    }
    if plaintext.len() > MAX_TLS_PLAINTEXT {
        bail!(
            "TLS 1.3 plaintext chunk ({} bytes) exceeds maximum {MAX_TLS_PLAINTEXT} bytes",
            plaintext.len()
        );
    }
    let total_len = plaintext.len() + 1 + 16;
    let aad = tls13_record_aad(total_len);
    let nonce = gcm_nonce(iv, seq);
    let mut buf = Vec::with_capacity(total_len);
    buf.extend_from_slice(plaintext);
    buf.push(inner_type);
    let cipher = Aes256Gcm::new(key.into());
    let tag = cipher
        .encrypt_in_place_detached((&nonce).into(), &aad, &mut buf)
        .map_err(|_| anyhow!("AES-256-GCM encrypt failed"))?;
    buf.extend_from_slice(tag.as_slice());
    Ok(RawRecord {
        typ: CONTENT_APPLICATION_DATA,
        version: [0x03, 0x03],
        payload: buf,
    })
}

/// Decrypts one TLS 1.3 `ApplicationData` record using AES-256-GCM,
/// stripping RFC 8446 §5.4 zero padding and returning `(inner_content_type, plaintext)`.
pub fn decrypt_tls13_record_256(
    key: &[u8; 32],
    iv: &[u8; 12],
    seq: u64,
    rec: &RawRecord,
) -> Result<(u8, Vec<u8>)> {
    if seq >= MAX_TLS13_RECORDS_PER_KEY {
        bail!(
            "TLS 1.3 per-key record sequence limit reached (seq={seq} >= {MAX_TLS13_RECORDS_PER_KEY})"
        );
    }
    if rec.typ != CONTENT_APPLICATION_DATA {
        bail!("expected ApplicationData (23), got {}", rec.typ);
    }
    if rec.payload.len() < 17 {
        bail!("encrypted TLS 1.3 record too short: {} bytes", rec.payload.len());
    }
    if rec.payload.len() > MAX_TLS_CIPHERTEXT {
        bail!(
            "encrypted TLS 1.3 record too large: {} bytes (maximum {MAX_TLS_CIPHERTEXT})",
            rec.payload.len()
        );
    }
    let aad = rec.header();
    let nonce = gcm_nonce(iv, seq);
    let ct_len = rec.payload.len() - 16;
    let mut pt = rec.payload[..ct_len].to_vec();
    let tag = &rec.payload[ct_len..];
    let cipher = Aes256Gcm::new(key.into());
    cipher
        .decrypt_in_place_detached((&nonce).into(), &aad, &mut pt, tag.into())
        .map_err(|_| anyhow!("TLS 1.3 AES-256-GCM tag verification failed at seq={seq}"))?;
    // Strip trailing zero padding per RFC 8446 §5.4 to locate the inner ContentType byte.
    while pt.last() == Some(&0) {
        pt.pop();
    }
    let inner_type = pt
        .pop()
        .ok_or_else(|| anyhow!("TLS 1.3 record contained only zero padding (no inner content type)"))?;
    if pt.len() > MAX_TLS_PLAINTEXT {
        bail!(
            "decrypted TLS 1.3 plaintext ({} bytes) exceeds maximum {MAX_TLS_PLAINTEXT} bytes",
            pt.len()
        );
    }
    if pt.is_empty() && matches!(inner_type, CONTENT_HANDSHAKE | CONTENT_ALERT) {
        bail!(
            "empty TLS 1.3 inner record is forbidden for content type {inner_type} (RFC 8446 §5.1)"
        );
    }
    Ok((inner_type, pt))
}

/// Builds an encrypted AES-256-GCM TLS 1.3 `close_notify` alert record (`level=1 warning, desc=0 close_notify`).
pub fn build_close_notify_record_256(
    key: &[u8; 32],
    iv: &[u8; 12],
    seq: u64,
) -> Result<RawRecord> {
    encrypt_tls13_record_256(key, iv, seq, CONTENT_ALERT, &[0x01, 0x00])
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper: finishes a 2-block SHA-256 hash given the precomputed state after block 0 (64 bytes)
    /// and a 32-byte second block message (total hashed length = 96 bytes = 768 bits).
    fn finish_sha256_96b(state_after_64: [u32; 8], msg_32: &[u8; 32]) -> [u8; 32] {
        let mut block = [0u8; 64];
        block[..32].copy_from_slice(msg_32);
        block[32] = 0x80;
        block[56..64].copy_from_slice(&(96u64 * 8).to_be_bytes());
        let words = sha256_compress_one_block(state_after_64, &block);
        let mut out = [0u8; 32];
        for (i, w) in words.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }

    /// Reference GF(2^128) multiplication per NIST SP 800-38D §6.3 (polynomial x^128 + x^7 + x^2 + x + 1).
    fn ghash_mul(x: [u8; 16], y: [u8; 16]) -> [u8; 16] {
        let mut z = 0u128;
        let mut v = u128::from_be_bytes(y);
        let x_val = u128::from_be_bytes(x);
        const R: u128 = 0xe100_0000_0000_0000_0000_0000_0000_0000;
        for i in 0..128 {
            if (x_val >> (127 - i)) & 1 == 1 {
                z ^= v;
            }
            let lsb = v & 1;
            v >>= 1;
            if lsb == 1 {
                v ^= R;
            }
        }
        z.to_be_bytes()
    }

    fn xor16(a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
        let mut out = [0u8; 16];
        for i in 0..16 {
            out[i] = a[i] ^ b[i];
        }
        out
    }

    #[test]
    fn x25519_agree_symmetry_and_validation() {
        let (a_priv, a_pub) = EphemeralX25519::generate().unwrap();
        let (b_priv, b_pub) = EphemeralX25519::generate().unwrap();
        assert_ne!(a_pub, b_pub);

        let shared_ab = a_priv.agree(&b_pub).unwrap();
        let shared_ba = b_priv.agree(&a_pub).unwrap();
        assert_eq!(shared_ab, shared_ba);
        assert_ne!(shared_ab, [0u8; 32]);

        // Reject wrong-length peer key.
        let (c_priv, _) = EphemeralX25519::generate().unwrap();
        assert!(c_priv.agree(&[0x42u8; 31]).is_err());

        // Reject low-order all-zero peer key (RFC 7748 contributory check).
        let (d_priv, _) = EphemeralX25519::generate().unwrap();
        assert!(d_priv.agree(&[0u8; 32]).is_err());
    }

    #[test]
    fn precompute_derived_early_hmac_states_matches_hkdf_extract() {
        // RFC 8448 §3 known-answer check for early_secret & derived_early_secret.
        let early = hkdf_extract(&[0u8; 32], &[0u8; 32]);
        assert_eq!(
            hex::encode(early),
            "33ad0a1c607ec03b09e6cd9893680ce210adf300aa1f2660e1b22e10f170f92a"
        );
        let derived_early = derived_early_secret();
        assert_eq!(
            hex::encode(derived_early),
            "6f2615a108c702c5678f54fc9dbab69716c076189c48250cebeac3576c3611ba"
        );

        let (inner_state, outer_state) = precompute_derived_early_hmac_states();

        for seed in [0x00u8, 0x11, 0x7f, 0xff] {
            let mut z = [0u8; 32];
            for (i, b) in z.iter_mut().enumerate() {
                *b = seed.wrapping_add((i as u8).wrapping_mul(13));
            }

            // Two-compression QS-1 path:
            let inner_digest = finish_sha256_96b(inner_state, &z);
            let hs_two_compress = finish_sha256_96b(outer_state, &inner_digest);

            // Standard HKDF-Extract path:
            let hs_extract = hkdf_extract(&derived_early, &z);
            assert_eq!(hs_two_compress, hs_extract);

            let (hs_from_schedule, _, _) = derive_handshake_secrets(&z, &[0xabu8; 32]);
            assert_eq!(hs_two_compress, hs_from_schedule);
        }
    }

    #[test]
    fn encrypt_decrypt_roundtrip_and_tamper_rejection() {
        let secret = [0x42u8; 32];
        let (key, iv) = derive_key_iv(&secret);

        let big_pt = vec![0x5au8; 1024];
        for (seq, pt) in [
            (0u64, &b""[..]),
            (1, &b"hello tls13"[..]),
            (7, &b"0123456789abcdef0123456789abcdef"[..]),
            (42, big_pt.as_slice()),
        ] {
            let rec =
                encrypt_tls13_record(&key, &iv, seq, CONTENT_APPLICATION_DATA, pt).unwrap();
            let (ty, decrypted) = decrypt_tls13_record(&key, &iv, seq, &rec).unwrap();
            assert_eq!(ty, CONTENT_APPLICATION_DATA);
            assert_eq!(decrypted, pt);

            // Wrong sequence number must fail GCM tag verification.
            assert!(decrypt_tls13_record(&key, &iv, seq + 1, &rec).is_err());

            // Tampering with ciphertext byte must fail.
            let mut bad_ct = rec.clone();
            bad_ct.payload[0] ^= 0x01;
            assert!(decrypt_tls13_record(&key, &iv, seq, &bad_ct).is_err());

            // Tampering with auth tag byte must fail.
            let mut bad_tag = rec.clone();
            let last = bad_tag.payload.len() - 1;
            bad_tag.payload[last] ^= 0x80;
            assert!(decrypt_tls13_record(&key, &iv, seq, &bad_tag).is_err());

            // Tampering with record header version (part of AAD) must fail.
            let mut bad_hdr = rec.clone();
            bad_hdr.version = [0x03, 0x01];
            assert!(decrypt_tls13_record(&key, &iv, seq, &bad_hdr).is_err());
        }

        // close_notify record check.
        let cn = build_close_notify_record(&key, &iv, 9).unwrap();
        let (cn_ty, cn_pt) = decrypt_tls13_record(&key, &iv, 9, &cn).unwrap();
        assert_eq!(cn_ty, CONTENT_ALERT);
        assert_eq!(cn_pt, vec![0x01, 0x00]);
    }

    #[test]
    fn manual_aes128_ctr_and_ghash_match_encrypt_tls13_record() {
        let key: [u8; 16] = [
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff,
        ];
        let iv: [u8; 12] = [
            0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0x90, 0xa0, 0xb0, 0xc0,
        ];
        let h = aes128_ecb_block(&key, &[0u8; 16]);

        // Test both partial-last-block (40 bytes + 1 = 41 bytes) and exact-block-aligned (31 + 1 = 32 bytes).
        for (seq, plaintext) in [
            (0u64, b"GET /v1/responses HTTP/1.1\r\nHost: api.x\r\n".as_slice()),
            (5u64, b"exactly-thirty-one-bytes-here!!".as_slice()),
        ] {
            let rec =
                encrypt_tls13_record(&key, &iv, seq, CONTENT_APPLICATION_DATA, plaintext).unwrap();
            let ct_len = plaintext.len() + 1;
            assert_eq!(rec.payload.len(), ct_len + 16);
            let wire_ct = &rec.payload[..ct_len];
            let wire_tag = &rec.payload[ct_len..];

            let nonce = gcm_nonce(&iv, seq);

            // 1. Verify manual AES-128-CTR ciphertext matches `encrypt_tls13_record` byte-for-byte.
            let mut inner_pt = plaintext.to_vec();
            inner_pt.push(CONTENT_APPLICATION_DATA);
            let mut manual_ct = Vec::with_capacity(ct_len);
            let num_blocks = ct_len.div_ceil(16);
            for blk_idx in 0..num_blocks {
                let ctr = gcm_ctr_block(&nonce, blk_idx as u32);
                let keystream = aes128_ecb_block(&key, &ctr);
                let start = blk_idx * 16;
                let end = (start + 16).min(ct_len);
                for j in 0..(end - start) {
                    manual_ct.push(inner_pt[start + j] ^ keystream[j]);
                }
            }
            assert_eq!(manual_ct, wire_ct);

            // 2. Verify manual GHASH + E_K(J0) matches the 16-byte GCM authentication tag.
            let aad_blk = tls13_record_aad_block(rec.payload.len());
            let mut y = ghash_mul(aad_blk, h);
            for blk_idx in 0..num_blocks {
                let mut c_blk = [0u8; 16];
                let start = blk_idx * 16;
                let end = (start + 16).min(ct_len);
                c_blk[..end - start].copy_from_slice(&manual_ct[start..end]);
                y = ghash_mul(xor16(y, c_blk), h);
            }
            let len_blk = tls13_gcm_len_block(ct_len);
            y = ghash_mul(xor16(y, len_blk), h);
            let ej0 = aes128_ecb_block(&key, &gcm_j0(&nonce));
            let manual_tag = xor16(y, ej0);
            assert_eq!(manual_tag.as_slice(), wire_tag);
        }
    }

    #[test]
    fn client_hello_wire_and_server_hello_parse() {
        let (_, client_pub) = EphemeralX25519::generate().unwrap();
        let (ch_hs, ch_wire) = build_client_hello_x25519(
            "api.openai.com",
            &[0x11u8; 32],
            &[0x22u8; 32],
            &client_pub,
            &[b"http/1.1"],
        );
        assert_eq!(ch_hs[0], HS_CLIENT_HELLO);
        assert_eq!(ch_wire[0], CONTENT_HANDSHAKE);
        assert_eq!(&ch_wire[1..3], &[0x03, 0x01]);
        assert_eq!(
            u16::from_be_bytes([ch_wire[3], ch_wire[4]]) as usize,
            ch_hs.len()
        );
        assert_eq!(&ch_wire[5..], ch_hs.as_slice());

        // Construct a synthetic TLS 1.3 ServerHello with X25519 key_share and verify parsing.
        let mut sh_body = Vec::new();
        sh_body.extend_from_slice(&[0x03, 0x03]);
        sh_body.extend_from_slice(&[0x33u8; 32]); // server_random
        sh_body.push(32);
        sh_body.extend_from_slice(&[0x22u8; 32]); // session_id_echo
        sh_body.extend_from_slice(&CIPHER_TLS_AES_128_GCM_SHA256.to_be_bytes());
        sh_body.push(0x00); // compression
        let mut exts = Vec::new();
        push_ext(&mut exts, 0x002b, &[0x03, 0x04]); // supported_versions = TLS 1.3
        let mut ks = Vec::new();
        ks.extend_from_slice(&GROUP_X25519.to_be_bytes());
        ks.extend_from_slice(&32u16.to_be_bytes());
        ks.extend_from_slice(&[0x77u8; 32]);
        push_ext(&mut exts, 0x0033, &ks);
        sh_body.extend_from_slice(&(exts.len() as u16).to_be_bytes());
        sh_body.extend_from_slice(&exts);

        let mut sh_hs = vec![
            HS_SERVER_HELLO,
            ((sh_body.len() >> 16) & 0xff) as u8,
            ((sh_body.len() >> 8) & 0xff) as u8,
            (sh_body.len() & 0xff) as u8,
        ];
        sh_hs.extend_from_slice(&sh_body);

        let parsed = parse_server_hello(&sh_hs).unwrap();
        assert_eq!(parsed.server_random, [0x33u8; 32]);
        assert_eq!(parsed.cipher_suite, CIPHER_TLS_AES_128_GCM_SHA256);
        assert_eq!(parsed.key_share_group, GROUP_X25519);
        assert_eq!(parsed.server_key_share, vec![0x77u8; 32]);
        assert_eq!(parsed.raw_handshake, sh_hs);

        // HelloRetryRequest must be rejected.
        let mut hrr_hs = sh_hs.clone();
        hrr_hs[6..38].copy_from_slice(&HRR_RANDOM);
        assert!(parse_server_hello(&hrr_hs).is_err());

        // Also verify secp256r1 ServerHello key_share parsing.
        let mut p256_pub = vec![0x04u8];
        p256_pub.extend_from_slice(&[0x55u8; 64]);
        let mut p256_exts = Vec::new();
        push_ext(&mut p256_exts, 0x002b, &[0x03, 0x04]);
        let mut p256_ks = Vec::new();
        p256_ks.extend_from_slice(&GROUP_SECP256R1.to_be_bytes());
        p256_ks.extend_from_slice(&(p256_pub.len() as u16).to_be_bytes());
        p256_ks.extend_from_slice(&p256_pub);
        push_ext(&mut p256_exts, 0x0033, &p256_ks);
        let mut p256_body = Vec::new();
        p256_body.extend_from_slice(&[0x03, 0x03]);
        p256_body.extend_from_slice(&[0x44u8; 32]);
        p256_body.push(0); // empty legacy_session_id_echo
        p256_body.extend_from_slice(&CIPHER_TLS_AES_128_GCM_SHA256.to_be_bytes());
        p256_body.push(0x00);
        p256_body.extend_from_slice(&(p256_exts.len() as u16).to_be_bytes());
        p256_body.extend_from_slice(&p256_exts);
        let mut p256_hs = vec![
            HS_SERVER_HELLO,
            ((p256_body.len() >> 16) & 0xff) as u8,
            ((p256_body.len() >> 8) & 0xff) as u8,
            (p256_body.len() & 0xff) as u8,
        ];
        p256_hs.extend_from_slice(&p256_body);
        let parsed_p256 = parse_server_hello(&p256_hs).unwrap();
        assert_eq!(parsed_p256.key_share_group, GROUP_SECP256R1);
        assert_eq!(parsed_p256.server_key_share, p256_pub);

        // ClientHello with empty ALPN omits the ALPN extension and remains well-framed.
        let (ch_no_alpn, ch_no_alpn_wire) = build_client_hello_x25519(
            "api.openai.com",
            &[0x11u8; 32],
            &[0x22u8; 32],
            &client_pub,
            &[],
        );
        assert!(ch_no_alpn.len() < ch_hs.len());
        assert_eq!(&ch_no_alpn_wire[5..], ch_no_alpn.as_slice());
    }

    #[tokio::test]
    async fn raw_record_wire_roundtrip() {
        let rec = RawRecord {
            typ: CONTENT_APPLICATION_DATA,
            version: [0x03, 0x03],
            payload: vec![1, 2, 3, 4, 5],
        };
        let wire = rec.to_wire();
        let mut slice: &[u8] = &wire;
        let decoded = RawRecord::read_record(&mut slice).await.unwrap();
        assert_eq!(decoded.typ, rec.typ);
        assert_eq!(decoded.version, rec.version);
        assert_eq!(decoded.payload, rec.payload);
    }

    #[test]
    fn client_hello_pq_cnsa2_and_server_hello_x25519_mlkem768() {
        let mlkem_x25519_share = vec![0xabu8; 1216];
        let x25519_pub = [0xcdu8; 32];

        // 1. prefer_aes256_sha384 = true (NSA CNSA 2.0: 0x1302 first)
        let (ch_hs_256, ch_wire_256) = build_client_hello_pq_cnsa2(
            "api.anthropic.com",
            &[0x11u8; 32],
            &[0x22u8; 32],
            &mlkem_x25519_share,
            &x25519_pub,
            &[b"http/1.1"],
            true,
        );
        assert_eq!(ch_hs_256[0], HS_CLIENT_HELLO);
        assert_eq!(ch_wire_256[0], CONTENT_HANDSHAKE);
        assert_eq!(&ch_wire_256[1..3], &[0x03, 0x01]);
        assert_eq!(
            u16::from_be_bytes([ch_wire_256[3], ch_wire_256[4]]) as usize,
            ch_hs_256.len()
        );
        assert_eq!(&ch_wire_256[5..], ch_hs_256.as_slice());

        // Inspect cipher suites and extensions in ClientHello body.
        let b = &ch_hs_256[4..];
        let sid_len = b[34] as usize;
        let cs_off = 35 + sid_len;
        assert_eq!(u16::from_be_bytes([b[cs_off], b[cs_off + 1]]), 4);
        assert_eq!(
            u16::from_be_bytes([b[cs_off + 2], b[cs_off + 3]]),
            CIPHER_TLS_AES_256_GCM_SHA384
        );
        assert_eq!(
            u16::from_be_bytes([b[cs_off + 4], b[cs_off + 5]]),
            CIPHER_TLS_AES_128_GCM_SHA256
        );

        // Parse extensions and check supported_groups + dual key_share entries.
        let comp_off = cs_off + 2 + 4;
        let exts_off = comp_off + 2;
        let exts_len = u16::from_be_bytes([b[exts_off], b[exts_off + 1]]) as usize;
        let mut pos = exts_off + 2;
        let end = pos + exts_len;
        assert_eq!(end, b.len());

        let mut saw_groups = false;
        let mut saw_key_share = false;
        while pos < end {
            let etyp = u16::from_be_bytes([b[pos], b[pos + 1]]);
            let elen = u16::from_be_bytes([b[pos + 2], b[pos + 3]]) as usize;
            let edata = &b[pos + 4..pos + 4 + elen];
            pos += 4 + elen;

            if etyp == 0x000a {
                saw_groups = true;
                assert_eq!(
                    edata,
                    &[
                        0x00, 0x06, // 3 groups
                        0x11, 0xec, // X25519MLKEM768
                        0x00, 0x1d, // X25519
                        0x00, 0x17, // secp256r1
                    ]
                );
            } else if etyp == 0x0033 {
                saw_key_share = true;
                let shares_len = u16::from_be_bytes([edata[0], edata[1]]) as usize;
                assert_eq!(shares_len, (4 + 1216) + (4 + 32));
                assert_eq!(2 + shares_len, edata.len());
                // Entry 1: X25519MLKEM768 (1216 B)
                assert_eq!(u16::from_be_bytes([edata[2], edata[3]]), GROUP_X25519_MLKEM768);
                assert_eq!(u16::from_be_bytes([edata[4], edata[5]]), 1216);
                assert_eq!(&edata[6..6 + 1216], mlkem_x25519_share.as_slice());
                // Entry 2: X25519 (32 B)
                let e2 = 6 + 1216;
                assert_eq!(u16::from_be_bytes([edata[e2], edata[e2 + 1]]), GROUP_X25519);
                assert_eq!(u16::from_be_bytes([edata[e2 + 2], edata[e2 + 3]]), 32);
                assert_eq!(&edata[e2 + 4..e2 + 36], x25519_pub.as_slice());
            }
        }
        assert!(saw_groups && saw_key_share);

        // 2. prefer_aes256_sha384 = false -> 0x1301 offered first
        let (ch_hs_128, _) = build_client_hello_pq_cnsa2(
            "api.openai.com",
            &[0x11u8; 32],
            &[0x22u8; 32],
            &mlkem_x25519_share,
            &x25519_pub,
            &[b"http/1.1"],
            false,
        );
        let b128 = &ch_hs_128[4..];
        let cs_off_128 = 35 + (b128[34] as usize);
        assert_eq!(
            u16::from_be_bytes([b128[cs_off_128 + 2], b128[cs_off_128 + 3]]),
            CIPHER_TLS_AES_128_GCM_SHA256
        );
        assert_eq!(
            u16::from_be_bytes([b128[cs_off_128 + 4], b128[cs_off_128 + 5]]),
            CIPHER_TLS_AES_256_GCM_SHA384
        );

        // 3. parse_server_hello with GROUP_X25519_MLKEM768 (1120 B) + CIPHER_TLS_AES_256_GCM_SHA384
        let server_pq_share = vec![0x99u8; 1120];
        let mut sh_exts = Vec::new();
        push_ext(&mut sh_exts, 0x002b, &[0x03, 0x04]);
        let mut sh_ks = Vec::with_capacity(4 + server_pq_share.len());
        sh_ks.extend_from_slice(&GROUP_X25519_MLKEM768.to_be_bytes());
        sh_ks.extend_from_slice(&(server_pq_share.len() as u16).to_be_bytes());
        sh_ks.extend_from_slice(&server_pq_share);
        push_ext(&mut sh_exts, 0x0033, &sh_ks);

        let mut sh_body = Vec::new();
        sh_body.extend_from_slice(&[0x03, 0x03]);
        sh_body.extend_from_slice(&[0x66u8; 32]);
        sh_body.push(32);
        sh_body.extend_from_slice(&[0x22u8; 32]);
        sh_body.extend_from_slice(&CIPHER_TLS_AES_256_GCM_SHA384.to_be_bytes());
        sh_body.push(0x00);
        sh_body.extend_from_slice(&(sh_exts.len() as u16).to_be_bytes());
        sh_body.extend_from_slice(&sh_exts);

        let mut sh_hs = vec![
            HS_SERVER_HELLO,
            ((sh_body.len() >> 16) & 0xff) as u8,
            ((sh_body.len() >> 8) & 0xff) as u8,
            (sh_body.len() & 0xff) as u8,
        ];
        sh_hs.extend_from_slice(&sh_body);

        let parsed = parse_server_hello(&sh_hs).unwrap();
        assert_eq!(parsed.cipher_suite, CIPHER_TLS_AES_256_GCM_SHA384);
        assert_eq!(parsed.key_share_group, GROUP_X25519_MLKEM768);
        assert_eq!(parsed.server_key_share, server_pq_share);

        // Wrong X25519MLKEM768 server share length (1119 B) must be rejected.
        let mut bad_exts = Vec::new();
        push_ext(&mut bad_exts, 0x002b, &[0x03, 0x04]);
        let mut bad_ks = Vec::new();
        bad_ks.extend_from_slice(&GROUP_X25519_MLKEM768.to_be_bytes());
        bad_ks.extend_from_slice(&1119u16.to_be_bytes());
        bad_ks.extend_from_slice(&vec![0x99u8; 1119]);
        push_ext(&mut bad_exts, 0x0033, &bad_ks);
        let mut bad_body = Vec::new();
        bad_body.extend_from_slice(&[0x03, 0x03]);
        bad_body.extend_from_slice(&[0x66u8; 32]);
        bad_body.push(0);
        bad_body.extend_from_slice(&CIPHER_TLS_AES_256_GCM_SHA384.to_be_bytes());
        bad_body.push(0x00);
        bad_body.extend_from_slice(&(bad_exts.len() as u16).to_be_bytes());
        bad_body.extend_from_slice(&bad_exts);
        let mut bad_hs = vec![
            HS_SERVER_HELLO,
            ((bad_body.len() >> 16) & 0xff) as u8,
            ((bad_body.len() >> 8) & 0xff) as u8,
            (bad_body.len() & 0xff) as u8,
        ];
        bad_hs.extend_from_slice(&bad_body);
        assert!(parse_server_hello(&bad_hs).is_err());
    }

    #[test]
    fn encrypt_decrypt_256_and_manual_aes256_ctr_ghash() {
        let key: [u8; 32] = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b,
            0x1c, 0x1d, 0x1e, 0x1f,
        ];
        let iv: [u8; 12] = [
            0xa0, 0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xab,
        ];
        let h = aes256_ecb_block(&key, &[0u8; 16]);

        let big_pt = vec![0x3cu8; 513];
        for (seq, plaintext) in [
            (0u64, &b""[..]),
            (1, b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\n".as_slice()),
            (5, b"exact-31-byte-plaintext-block!!".as_slice()),
            (17, big_pt.as_slice()),
        ] {
            let rec =
                encrypt_tls13_record_256(&key, &iv, seq, CONTENT_APPLICATION_DATA, plaintext)
                    .unwrap();
            let (ty, pt) = decrypt_tls13_record_256(&key, &iv, seq, &rec).unwrap();
            assert_eq!(ty, CONTENT_APPLICATION_DATA);
            assert_eq!(pt, plaintext);

            // Tamper checks
            assert!(decrypt_tls13_record_256(&key, &iv, seq + 1, &rec).is_err());
            let mut bad_ct = rec.clone();
            bad_ct.payload[0] ^= 0x01;
            assert!(decrypt_tls13_record_256(&key, &iv, seq, &bad_ct).is_err());
            let mut bad_tag = rec.clone();
            let last = bad_tag.payload.len() - 1;
            bad_tag.payload[last] ^= 0x80;
            assert!(decrypt_tls13_record_256(&key, &iv, seq, &bad_tag).is_err());

            // Verify manual AES-256-CTR + manual GF(2^128) GHASH matches wire ciphertext & tag.
            let ct_len = plaintext.len() + 1;
            let wire_ct = &rec.payload[..ct_len];
            let wire_tag = &rec.payload[ct_len..];
            let nonce = gcm_nonce(&iv, seq);

            let mut inner_pt = plaintext.to_vec();
            inner_pt.push(CONTENT_APPLICATION_DATA);
            let mut manual_ct = Vec::with_capacity(ct_len);
            let num_blocks = ct_len.div_ceil(16);
            for blk_idx in 0..num_blocks {
                let ctr = gcm_ctr_block(&nonce, blk_idx as u32);
                let ks = aes256_ecb_block(&key, &ctr);
                let start = blk_idx * 16;
                let end = (start + 16).min(ct_len);
                for j in 0..(end - start) {
                    manual_ct.push(inner_pt[start + j] ^ ks[j]);
                }
            }
            assert_eq!(manual_ct, wire_ct);

            let aad_blk = tls13_record_aad_block(rec.payload.len());
            let mut y = ghash_mul(aad_blk, h);
            for blk_idx in 0..num_blocks {
                let mut c_blk = [0u8; 16];
                let start = blk_idx * 16;
                let end = (start + 16).min(ct_len);
                c_blk[..end - start].copy_from_slice(&manual_ct[start..end]);
                y = ghash_mul(xor16(y, c_blk), h);
            }
            let len_blk = tls13_gcm_len_block(ct_len);
            y = ghash_mul(xor16(y, len_blk), h);
            let ej0 = aes256_ecb_block(&key, &gcm_j0(&nonce));
            let manual_tag = xor16(y, ej0);
            assert_eq!(manual_tag.as_slice(), wire_tag);
        }

        // close_notify (AES-256-GCM)
        let cn = build_close_notify_record_256(&key, &iv, 3).unwrap();
        let (cn_ty, cn_pt) = decrypt_tls13_record_256(&key, &iv, 3, &cn).unwrap();
        assert_eq!(cn_ty, CONTENT_ALERT);
        assert_eq!(cn_pt, vec![0x01, 0x00]);
    }

    #[test]
    fn derive_all_native_secrets_384_and_64b_z_vectors() {
        assert_eq!(sha384_bytes(b""), EMPTY_SHA384);

        let early = hkdf_extract_384(&[0u8; 48], &[0u8; 48]);
        assert_eq!(
            hex::encode(early),
            "7ee8206f5570023e6dc7519eb1073bc4e791ad37b5c382aa10ba18e2357e716971f9362f2c2fe2a76bfd78dfec4ea9b5"
        );
        assert_eq!(
            hex::encode(derived_early_secret_384()),
            "1591dac5cbbf0330a4a84de9c753330e92d01f0a88214b4464972fd668049e93e52f2b16fad922fdc0584478428f282b"
        );

        let mut z64 = [0u8; 64];
        for (i, b) in z64.iter_mut().enumerate() {
            *b = i as u8;
        }
        let h_ch_sh = [0xaau8; 48];
        let h_ch_sf = [0xbbu8; 48];

        let s = derive_all_native_secrets_384(&z64, &h_ch_sh, &h_ch_sf);
        assert_eq!(
            hex::encode(s.handshake_secret),
            "010f1e315b0e08a7d514c255555e25b9eb3ba6e69cee4428b438bd3072703b3c14fcfe1dcf6b345e5c9bd81e3f2d9dcb"
        );
        assert_eq!(
            hex::encode(s.c_hs_traffic),
            "a91017007c956cbf4dabb5ef5adae4f89a8ebe97dd5b9923a1e3cd8d58faa7c073eef8c01b248af71af0e1f878c9bf2c"
        );
        assert_eq!(
            hex::encode(s.s_hs_traffic),
            "c23a8e25b0fb37eca242bc1d056e0638dfb74e125462e523d9a1c4e7e404f35a631f3bf80188646f609c3df490ae7f37"
        );
        assert_eq!(
            hex::encode(s.master_secret),
            "d4b44ea863328183bf8c3bd6600a16c732aa72b4efb98cf56729f10739426aaae11583c608d1c372e31a3a5c669ccd9b"
        );
        assert_eq!(
            hex::encode(s.client_app_0),
            "62629a9ca239e9827e9d3b2b063e68c350e8b35d8b77364d8b49b18d96e1699ed5211bdeefe0bb8abe835e83adc85d9d"
        );
        assert_eq!(
            hex::encode(s.server_app_0),
            "68c7b55f5ed5c5a3650ec1d3962ae9613220331a16c3cd23ba1f15bcf071433facc4c80651fefbcb80588da7741524e8"
        );
        assert_eq!(
            hex::encode(s.client_key_0),
            "5f9d808a2e9788408abfd79093b336732e6d1a6c0680fb6c1668fb1d2eaf8d53"
        );
        assert_eq!(hex::encode(s.client_iv_0), "4655bf1108c406b1f3ce7fd9");
        assert_eq!(
            hex::encode(s.server_key_0),
            "441c679fda313adfd7f90e7ee239d3d9902ad9ef2c78ff713fd3e6057f2cd62d"
        );
        assert_eq!(hex::encode(s.server_iv_0), "272e539c70c4dbba2f14fd67");
        assert_eq!(
            hex::encode(derive_next_app_secret_384(&s.client_app_0)),
            "5593fe8ba55c7a14444b82334deebb65e0844b1ffdcb6a5995249489a2bd4902aa82676816b4304f32aa475483a7b496"
        );

        // Verify SHA-384 client Finished record round-trips under c_hs_traffic.
        let cf_rec = build_client_finished_record_384(&s.c_hs_traffic, &h_ch_sf);
        let (c_hs_key, c_hs_iv) = derive_key_iv_256(&s.c_hs_traffic);
        let (cf_ty, cf_pt) = decrypt_tls13_record_256(&c_hs_key, &c_hs_iv, 0, &cf_rec).unwrap();
        assert_eq!(cf_ty, CONTENT_HANDSHAKE);
        assert_eq!(cf_pt.len(), 52);
        assert_eq!(&cf_pt[..4], &[HS_FINISHED, 0x00, 0x00, 48]);

        // Also verify SHA-256 generalized *_z accepts 64-byte X25519MLKEM768 Z.
        let s256_z = derive_all_native_secrets_z(&z64, &[0x11u8; 32], &[0x22u8; 32]);
        assert_eq!(
            s256_z.handshake_secret,
            hkdf_extract(&derived_early_secret(), &z64)
        );
    }

    fn build_synthetic_server_hello(
        legacy_version: [u8; 2],
        session_id: &[u8],
        cipher_suite: u16,
        exts: &[u8],
    ) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&legacy_version);
        body.extend_from_slice(&[0x33u8; 32]); // server_random
        body.push(session_id.len() as u8);
        body.extend_from_slice(session_id);
        body.extend_from_slice(&cipher_suite.to_be_bytes());
        body.push(0x00); // compression
        body.extend_from_slice(&(exts.len() as u16).to_be_bytes());
        body.extend_from_slice(exts);

        let mut hs = vec![
            HS_SERVER_HELLO,
            ((body.len() >> 16) & 0xff) as u8,
            ((body.len() >> 8) & 0xff) as u8,
            (body.len() & 0xff) as u8,
        ];
        hs.extend_from_slice(&body);
        hs
    }

    #[test]
    fn parse_server_hello_strict_validation_and_checked_helper() {
        let sid = [0x22u8; 32];
        let mut ks = Vec::new();
        ks.extend_from_slice(&GROUP_X25519.to_be_bytes());
        ks.extend_from_slice(&32u16.to_be_bytes());
        ks.extend_from_slice(&[0x77u8; 32]);

        // Valid ServerHello succeeds and populates legacy_session_id_echo.
        let mut valid_exts = Vec::new();
        push_ext(&mut valid_exts, 0x002b, &[0x03, 0x04]);
        push_ext(&mut valid_exts, 0x0033, &ks);
        let valid_sh =
            build_synthetic_server_hello([0x03, 0x03], &sid, CIPHER_TLS_AES_128_GCM_SHA256, &valid_exts);
        let parsed = parse_server_hello_checked(
            &valid_sh,
            &sid,
            &[CIPHER_TLS_AES_128_GCM_SHA256],
            &[GROUP_X25519],
        )
        .unwrap();
        assert_eq!(parsed.legacy_session_id_echo, sid.to_vec());

        // Mismatched session_id, cipher, or group rejected by parse_server_hello_checked.
        assert!(
            parse_server_hello_checked(
                &valid_sh,
                &[0x99u8; 32],
                &[CIPHER_TLS_AES_128_GCM_SHA256],
                &[GROUP_X25519]
            )
            .is_err()
        );
        assert!(
            parse_server_hello_checked(
                &valid_sh,
                &sid,
                &[CIPHER_TLS_AES_256_GCM_SHA384],
                &[GROUP_X25519]
            )
            .is_err()
        );
        assert!(
            parse_server_hello_checked(
                &valid_sh,
                &sid,
                &[CIPHER_TLS_AES_128_GCM_SHA256],
                &[GROUP_X25519_MLKEM768]
            )
            .is_err()
        );

        // Duplicate supported_versions (0x002b) MUST be rejected.
        let mut dup_sv_exts = valid_exts.clone();
        push_ext(&mut dup_sv_exts, 0x002b, &[0x03, 0x04]);
        let dup_sv_sh =
            build_synthetic_server_hello([0x03, 0x03], &sid, CIPHER_TLS_AES_128_GCM_SHA256, &dup_sv_exts);
        assert!(parse_server_hello(&dup_sv_sh).is_err());

        // Duplicate key_share (0x0033) MUST be rejected.
        let mut dup_ks_exts = valid_exts.clone();
        push_ext(&mut dup_ks_exts, 0x0033, &ks);
        let dup_ks_sh =
            build_synthetic_server_hello([0x03, 0x03], &sid, CIPHER_TLS_AES_128_GCM_SHA256, &dup_ks_exts);
        assert!(parse_server_hello(&dup_ks_sh).is_err());

        // Any extension other than 0x002b / 0x0033 MUST be rejected.
        let mut extra_exts = valid_exts.clone();
        push_ext(&mut extra_exts, 0x0000, &[]);
        let extra_sh =
            build_synthetic_server_hello([0x03, 0x03], &sid, CIPHER_TLS_AES_128_GCM_SHA256, &extra_exts);
        assert!(parse_server_hello(&extra_sh).is_err());

        // Invalid legacy_version (!= [0x03, 0x03]) MUST be rejected.
        let bad_ver_sh =
            build_synthetic_server_hello([0x03, 0x01], &sid, CIPHER_TLS_AES_128_GCM_SHA256, &valid_exts);
        assert!(parse_server_hello(&bad_ver_sh).is_err());

        // Unimplemented cipher_suite (0x1303 ChaCha20-Poly1305) MUST be rejected.
        let bad_cs_sh = build_synthetic_server_hello([0x03, 0x03], &sid, 0x1303, &valid_exts);
        assert!(parse_server_hello(&bad_cs_sh).is_err());
    }

    #[test]
    fn strict_ccs_validation_in_server_handshake_flights() {
        let s_hs_256 = [0x11u8; 32];
        let (k256, iv256) = derive_key_iv(&s_hs_256);
        let s_hs_384 = [0x22u8; 48];
        let (k384, iv384) = derive_key_iv_256(&s_hs_384);
        let (ch_hs, _) = build_client_hello_x25519(
            "example.com",
            &[0x01u8; 32],
            &[0x02u8; 32],
            &[0x03u8; 32],
            &[b"http/1.1"],
        );

        let ccs_valid = RawRecord {
            typ: CONTENT_CHANGE_CIPHER_SPEC,
            version: [0x03, 0x03],
            payload: vec![0x01],
        };
        let ccs_bad_payload = RawRecord {
            typ: CONTENT_CHANGE_CIPHER_SPEC,
            version: [0x03, 0x03],
            payload: vec![0x02],
        };
        let ccs_empty = RawRecord {
            typ: CONTENT_CHANGE_CIPHER_SPEC,
            version: [0x03, 0x03],
            payload: vec![],
        };

        // 1. CCS with payload != [0x01] MUST be rejected (SHA-256 and SHA-384).
        let err = decrypt_and_verify_server_handshake(
            "example.com",
            &ch_hs,
            b"",
            &[ccs_bad_payload.clone()],
            &s_hs_256,
        )
        .unwrap_err();
        assert!(err.to_string().contains("ChangeCipherSpec"));

        let err_empty = decrypt_and_verify_server_handshake(
            "example.com",
            &ch_hs,
            b"",
            &[ccs_empty.clone()],
            &s_hs_256,
        )
        .unwrap_err();
        assert!(err_empty.to_string().contains("ChangeCipherSpec"));

        let err_384 = decrypt_and_verify_server_handshake_384(
            "example.com",
            &ch_hs,
            b"",
            &[ccs_bad_payload],
            &s_hs_384,
        )
        .unwrap_err();
        assert!(err_384.to_string().contains("ChangeCipherSpec"));

        // 2. More than 1 CCS record MUST be rejected (SHA-256 and SHA-384).
        let err_dup = decrypt_and_verify_server_handshake(
            "example.com",
            &ch_hs,
            b"",
            &[ccs_valid.clone(), ccs_valid.clone()],
            &s_hs_256,
        )
        .unwrap_err();
        assert!(err_dup.to_string().contains("multiple ChangeCipherSpec"));

        let err_dup_384 = decrypt_and_verify_server_handshake_384(
            "example.com",
            &ch_hs,
            b"",
            &[ccs_valid.clone(), ccs_valid.clone()],
            &s_hs_384,
        )
        .unwrap_err();
        assert!(err_dup_384.to_string().contains("multiple ChangeCipherSpec"));

        // 3. CCS arriving after ServerFinished MUST be rejected (SHA-256 and SHA-384).
        let mut fake_fin_256 = vec![HS_FINISHED, 0x00, 0x00, 32];
        fake_fin_256.extend_from_slice(&[0xaau8; 32]);
        let enc_fin_256 =
            encrypt_tls13_record(&k256, &iv256, 0, CONTENT_HANDSHAKE, &fake_fin_256).unwrap();
        let err_after = decrypt_and_verify_server_handshake(
            "example.com",
            &ch_hs,
            b"",
            &[enc_fin_256, ccs_valid.clone()],
            &s_hs_256,
        )
        .unwrap_err();
        assert!(err_after.to_string().contains("after server Finished"));

        let mut fake_fin_384 = vec![HS_FINISHED, 0x00, 0x00, 48];
        fake_fin_384.extend_from_slice(&[0xbbu8; 48]);
        let enc_fin_384 =
            encrypt_tls13_record_256(&k384, &iv384, 0, CONTENT_HANDSHAKE, &fake_fin_384).unwrap();
        let err_after_384 = decrypt_and_verify_server_handshake_384(
            "example.com",
            &ch_hs,
            b"",
            &[enc_fin_384, ccs_valid],
            &s_hs_384,
        )
        .unwrap_err();
        assert!(err_after_384.to_string().contains("after server Finished"));
    }

    #[test]
    fn record_seq_max_bounds_empty_handshake_and_secret_debug_redaction() {
        let key16 = [0x11u8; 16];
        let key32 = [0x22u8; 32];
        let iv = [0x33u8; 12];

        // seq == u64::MAX MUST be rejected by all encrypt/decrypt primitives.
        assert!(encrypt_tls13_record(&key16, &iv, u64::MAX, CONTENT_APPLICATION_DATA, b"hi").is_err());
        assert!(encrypt_tls13_record_256(&key32, &iv, u64::MAX, CONTENT_APPLICATION_DATA, b"hi").is_err());

        let ok16 = encrypt_tls13_record(&key16, &iv, 0, CONTENT_APPLICATION_DATA, b"hi").unwrap();
        let ok32 = encrypt_tls13_record_256(&key32, &iv, 0, CONTENT_APPLICATION_DATA, b"hi").unwrap();
        assert!(decrypt_tls13_record(&key16, &iv, u64::MAX, &ok16).is_err());
        assert!(decrypt_tls13_record_256(&key32, &iv, u64::MAX, &ok32).is_err());

        // Empty Handshake / Alert inner records MUST be rejected on decrypt.
        let empty_hs = encrypt_tls13_record(&key16, &iv, 1, CONTENT_HANDSHAKE, b"").unwrap();
        let empty_alert = encrypt_tls13_record_256(&key32, &iv, 1, CONTENT_ALERT, b"").unwrap();
        assert!(decrypt_tls13_record(&key16, &iv, 1, &empty_hs).is_err());
        assert!(decrypt_tls13_record_256(&key32, &iv, 1, &empty_alert).is_err());

        // Oversized TLSCiphertext (> MAX_TLS_PLAINTEXT + 256 = 16640) MUST be rejected.
        let oversized = RawRecord {
            typ: CONTENT_APPLICATION_DATA,
            version: [0x03, 0x03],
            payload: vec![0u8; MAX_TLS_PLAINTEXT + 256 + 1],
        };
        assert!(decrypt_tls13_record(&key16, &iv, 0, &oversized).is_err());
        assert!(decrypt_tls13_record_256(&key32, &iv, 0, &oversized).is_err());
        assert!(validate_app_record_bounds(&oversized).is_err());
        assert!(validate_app_record_bounds(&ok16).is_ok());

        // NativeAppSecrets and NativeAppSecrets384 Debug output MUST redact all key material.
        let s256 = derive_all_native_secrets(&[0x5au8; 32], &[0x11u8; 32], &[0x22u8; 32]);
        let dbg256 = format!("{s256:?}");
        assert!(dbg256.contains("[REDACTED]"));
        assert!(!dbg256.contains(&format!("{:?}", s256.client_key_0)));
        assert!(!dbg256.contains(&format!("{:?}", s256.master_secret)));

        let s384 = derive_all_native_secrets_384(&[0x5au8; 64], &[0x11u8; 48], &[0x22u8; 48]);
        let dbg384 = format!("{s384:?}");
        assert!(dbg384.contains("[REDACTED]"));
        assert!(!dbg384.contains(&format!("{:?}", s384.client_key_0)));
        assert!(!dbg384.contains(&format!("{:?}", s384.master_secret)));

        // Non-empty certificate_request_context and duplicate EncryptedExtensions MUST be rejected.
        let bad_cert_msg = vec![HS_CERTIFICATE, 0x00, 0x00, 0x05, 0x01, 0xaa, 0x00, 0x00, 0x00];
        assert!(parse_tls13_certificates(&bad_cert_msg).is_err());

        let mut dup_ee_exts = Vec::new();
        push_ext(&mut dup_ee_exts, 0x0000, &[]);
        push_ext(&mut dup_ee_exts, 0x0000, &[]);
        let mut bad_ee = vec![
            HS_ENCRYPTED_EXTENSIONS,
            0x00,
            0x00,
            (2 + dup_ee_exts.len()) as u8,
        ];
        bad_ee.extend_from_slice(&(dup_ee_exts.len() as u16).to_be_bytes());
        bad_ee.extend_from_slice(&dup_ee_exts);
        assert!(parse_encrypted_extensions_alpn(&bad_ee).is_err());
    }

    #[test]
    fn record_seq_limit_and_strict_client_hello_signature_algorithms() {
        let key16 = [0x11u8; 16];
        let key32 = [0x22u8; 32];
        let iv = [0x33u8; 12];

        // 1. MAX_TLS13_RECORDS_PER_KEY - 1 MUST succeed, while MAX_TLS13_RECORDS_PER_KEY MUST fail.
        let last_seq = MAX_TLS13_RECORDS_PER_KEY - 1;
        let rec16 = encrypt_tls13_record(&key16, &iv, last_seq, CONTENT_APPLICATION_DATA, b"ok")
            .unwrap();
        let (ty16, pt16) = decrypt_tls13_record(&key16, &iv, last_seq, &rec16).unwrap();
        assert_eq!((ty16, pt16.as_slice()), (CONTENT_APPLICATION_DATA, &b"ok"[..]));

        let rec32 =
            encrypt_tls13_record_256(&key32, &iv, last_seq, CONTENT_APPLICATION_DATA, b"ok")
                .unwrap();
        let (ty32, pt32) = decrypt_tls13_record_256(&key32, &iv, last_seq, &rec32).unwrap();
        assert_eq!((ty32, pt32.as_slice()), (CONTENT_APPLICATION_DATA, &b"ok"[..]));

        assert!(
            encrypt_tls13_record(
                &key16,
                &iv,
                MAX_TLS13_RECORDS_PER_KEY,
                CONTENT_APPLICATION_DATA,
                b"hi",
            )
            .is_err()
        );
        assert!(
            decrypt_tls13_record(&key16, &iv, MAX_TLS13_RECORDS_PER_KEY, &rec16).is_err()
        );
        assert!(
            encrypt_tls13_record_256(
                &key32,
                &iv,
                MAX_TLS13_RECORDS_PER_KEY,
                CONTENT_APPLICATION_DATA,
                b"hi",
            )
            .is_err()
        );
        assert!(
            decrypt_tls13_record_256(&key32, &iv, MAX_TLS13_RECORDS_PER_KEY, &rec32).is_err()
        );

        // 2. extract_offered_signature_algorithms MUST fail closed on malformed ClientHello inputs.
        assert!(extract_offered_signature_algorithms(b"").is_err());
        assert!(extract_offered_signature_algorithms(&[HS_SERVER_HELLO, 0, 0, 0]).is_err());
        let (valid_ch, _) = build_client_hello_x25519(
            "api.openai.com",
            &[0x11u8; 32],
            &[0x22u8; 32],
            &[0x33u8; 32],
            &[b"http/1.1"],
        );
        assert_eq!(
            extract_offered_signature_algorithms(&valid_ch).unwrap(),
            OFFERED_SIGNATURE_ALGORITHMS
        );

        // Trailing garbage byte (4 + hs_len != ch_hs.len()) MUST be rejected.
        let mut extra_byte_ch = valid_ch.clone();
        extra_byte_ch.push(0x00);
        assert!(extract_offered_signature_algorithms(&extra_byte_ch).is_err());

        // Truncated ClientHello MUST be rejected.
        assert!(extract_offered_signature_algorithms(&valid_ch[..valid_ch.len() - 1]).is_err());

        // decrypt_and_verify_server_handshake* MUST reject malformed ch_hs immediately.
        assert!(
            decrypt_and_verify_server_handshake("example.com", b"", b"", &[], &[0x11u8; 32])
                .is_err()
        );
        assert!(
            decrypt_and_verify_server_handshake_384("example.com", b"", b"", &[], &[0x22u8; 48])
                .is_err()
        );

        // 3. Duplicate extensions in ClientHello (including AFTER 0x000d!) MUST be rejected.
        let build_ch_with_exts = |exts: &[u8]| -> Vec<u8> {
            let mut body = Vec::new();
            body.extend_from_slice(&[0x03, 0x03]);
            body.extend_from_slice(&[0x11u8; 32]);
            body.push(32);
            body.extend_from_slice(&[0x22u8; 32]);
            body.extend_from_slice(&2u16.to_be_bytes());
            body.extend_from_slice(&CIPHER_TLS_AES_128_GCM_SHA256.to_be_bytes());
            body.extend_from_slice(&[0x01, 0x00]);
            body.extend_from_slice(&(exts.len() as u16).to_be_bytes());
            body.extend_from_slice(exts);
            let mut hs = vec![
                HS_CLIENT_HELLO,
                ((body.len() >> 16) & 0xff) as u8,
                ((body.len() >> 8) & 0xff) as u8,
                (body.len() & 0xff) as u8,
            ];
            hs.extend_from_slice(&body);
            hs
        };

        // Duplicate extension 0x002b appearing AFTER 0x000d (must NOT return early on 0x000d!).
        let mut exts_dup_after = Vec::new();
        push_ext(&mut exts_dup_after, 0x000d, &[0x00, 0x02, 0x04, 0x03]);
        push_ext(&mut exts_dup_after, 0x002b, &[0x02, 0x03, 0x04]);
        push_ext(&mut exts_dup_after, 0x002b, &[0x02, 0x03, 0x04]);
        let ch_dup_after = build_ch_with_exts(&exts_dup_after);
        let err_dup_after = extract_offered_signature_algorithms(&ch_dup_after).unwrap_err();
        assert!(err_dup_after.to_string().contains("duplicate extension"));

        // Duplicate 0x000d signature_algorithms extension itself MUST be rejected.
        let mut exts_dup_sa = Vec::new();
        push_ext(&mut exts_dup_sa, 0x000d, &[0x00, 0x02, 0x04, 0x03]);
        push_ext(&mut exts_dup_sa, 0x000d, &[0x00, 0x02, 0x08, 0x04]);
        let ch_dup_sa = build_ch_with_exts(&exts_dup_sa);
        let err_dup_sa = extract_offered_signature_algorithms(&ch_dup_sa).unwrap_err();
        assert!(err_dup_sa.to_string().contains("duplicate extension"));
    }

    #[test]
    fn client_hello_sni_255_bound_and_cert_request_fail_closed() {
        let host_255 = "a".repeat(255);
        let pq_share = [0x42u8; 1216];
        let (hs1, _) =
            build_client_hello_x25519(&host_255, &[1u8; 32], &[2u8; 32], &[3u8; 32], &[b"http/1.1"]);
        assert!(hs1.len() <= MAX_TLS_PLAINTEXT);
        let (hs2, _) = build_client_hello_pq_cnsa2(
            &host_255,
            &[1u8; 32],
            &[2u8; 32],
            &pq_share,
            &[3u8; 32],
            &[b"http/1.1"],
            true,
        );
        assert!(hs2.len() <= MAX_TLS_PLAINTEXT);

        // L-10: HS_CERTIFICATE_REQUEST MUST fail closed in both SHA-256 and SHA-384 verifiers.
        let s_hs_256 = [0x11u8; 32];
        let (k256, iv256) = derive_key_iv(&s_hs_256);
        let s_hs_384 = [0x22u8; 48];
        let (k384, iv384) = derive_key_iv_256(&s_hs_384);

        let mut flight = vec![
            HS_ENCRYPTED_EXTENSIONS, 0x00, 0x00, 0x02, 0x00, 0x00, // empty EE
            HS_CERTIFICATE_REQUEST, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, // minimal CertReq
        ];
        flight.extend_from_slice(&[HS_FINISHED, 0x00, 0x00, 32]);
        flight.extend_from_slice(&[0u8; 32]);

        let rec256 =
            encrypt_tls13_record(&k256, &iv256, 0, CONTENT_HANDSHAKE, &flight).unwrap();
        let err256 = decrypt_and_verify_server_handshake(
            "example.com",
            &hs1,
            b"",
            &[rec256],
            &s_hs_256,
        )
        .unwrap_err();
        assert!(
            err256
                .to_string()
                .contains("HS_CERTIFICATE_REQUEST unsupported"),
            "unexpected error for SHA-256 HS_CERTIFICATE_REQUEST: {err256}"
        );

        let mut flight384 = vec![
            HS_ENCRYPTED_EXTENSIONS, 0x00, 0x00, 0x02, 0x00, 0x00, // empty EE
            HS_CERTIFICATE_REQUEST, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, // minimal CertReq
        ];
        flight384.extend_from_slice(&[HS_FINISHED, 0x00, 0x00, 48]);
        flight384.extend_from_slice(&[0u8; 48]);

        let rec384 =
            encrypt_tls13_record_256(&k384, &iv384, 0, CONTENT_HANDSHAKE, &flight384).unwrap();
        let err384 = decrypt_and_verify_server_handshake_384(
            "example.com",
            &hs2,
            b"",
            &[rec384],
            &s_hs_384,
        )
        .unwrap_err();
        assert!(
            err384
                .to_string()
                .contains("HS_CERTIFICATE_REQUEST unsupported"),
            "unexpected error for SHA-384 HS_CERTIFICATE_REQUEST: {err384}"
        );
    }

    #[test]
    #[should_panic(expected = "RFC 6066 DNS limit")]
    fn client_hello_x25519_rejects_sni_over_255_bytes() {
        let host_256 = "a".repeat(256);
        let _ = build_client_hello_x25519(&host_256, &[1u8; 32], &[2u8; 32], &[3u8; 32], &[]);
    }

    #[test]
    #[should_panic(expected = "RFC 6066 DNS limit")]
    fn client_hello_pq_cnsa2_rejects_sni_over_255_bytes() {
        let host_256 = "a".repeat(256);
        let _ = build_client_hello_pq_cnsa2(
            &host_256,
            &[1u8; 32],
            &[2u8; 32],
            &[0x42u8; 1216],
            &[3u8; 32],
            &[],
            true,
        );
    }

    #[test]
    #[should_panic(expected = "MAX_TLS_PLAINTEXT")]
    fn client_hello_rejects_record_over_max_tls_plaintext() {
        let proto = [b'x'; 255];
        let alpn: Vec<&[u8]> = vec![&proto; 70]; // 70 * 256 = 17920 > MAX_TLS_PLAINTEXT (16384)
        let _ = build_client_hello_x25519("example.com", &[1u8; 32], &[2u8; 32], &[3u8; 32], &alpn);
    }
}
