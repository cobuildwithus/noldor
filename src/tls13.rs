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
use std::sync::{Arc, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tls_core::{
    anchors::RootCertStore as TlsCoreRootStore,
    key::Certificate as TlsCoreCert,
    msgs::{enums::SignatureScheme, handshake::DigitallySignedStruct},
    verify::{ServerCertVerifier as TlsCoreVerifierTrait, WebPkiVerifier},
};
use tlsn_core::webpki::RootCertStore as TlsnRootCertStore;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio_rustls::rustls::{
    RootCertStore as RustlsRootCertStore,
    client::{
        WebPkiServerVerifier, danger::ServerCertVerifier as RustlsServerCertVerifier,
    },
    crypto::ring as rustls_ring,
    pki_types::{
        CertificateDer as RustlsCertificateDer, DnsName as RustlsDnsName,
        ServerName as RustlsServerName, UnixTime,
    },
};
use zeroize::{ZeroizeOnDrop, Zeroizing};

use crate::vole_ghash::ZeroizeRawGuard;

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
    /// Fallibly serializes the 5-byte TLS record header, returning an error if
    /// `self.payload.len() > u16::MAX`.
    pub fn try_header(&self) -> Result<[u8; 5]> {
        let len = u16::try_from(self.payload.len()).map_err(|_| {
            anyhow!(
                "TLS record payload length ({} bytes) exceeds u16::MAX ({})",
                self.payload.len(),
                u16::MAX
            )
        })?;
        let [hi, lo] = len.to_be_bytes();
        Ok([self.typ, self.version[0], self.version[1], hi, lo])
    }

    /// Serializes the 5-byte TLS record header.
    ///
    /// Prefer [`Self::try_header`] for untrusted or deserialized records; panics if
    /// `self.payload.len() > u16::MAX`.
    pub fn header(&self) -> [u8; 5] {
        self.try_header()
            .expect("TLS record payload length exceeds u16::MAX")
    }

    /// Fallibly serializes the full wire record (`5-byte header || payload`), validating
    /// `self.payload.len() <= u16::MAX` BEFORE reserving output space.
    pub fn try_to_wire(&self) -> Result<Vec<u8>> {
        let hdr = self.try_header()?;
        let mut out = Vec::with_capacity(5 + self.payload.len());
        out.extend_from_slice(&hdr);
        out.extend_from_slice(&self.payload);
        Ok(out)
    }

    /// Serializes the full wire record (`5-byte header || payload`), validating
    /// `self.payload.len() <= u16::MAX` BEFORE reserving output space.
    ///
    /// Prefer [`Self::try_to_wire`] for untrusted or deserialized records; panics if
    /// `self.payload.len() > u16::MAX`.
    pub fn to_wire(&self) -> Vec<u8> {
        self.try_to_wire()
            .expect("TLS record payload length exceeds u16::MAX")
    }

    /// Reads one raw TLS record from an async byte stream.
    pub async fn read_record<R: AsyncRead + Unpin>(r: &mut R) -> Result<RawRecord> {
        let mut hdr = [0u8; 5];
        r.read_exact(&mut hdr).await?;
        let typ = hdr[0];
        let len = u16::from_be_bytes([hdr[3], hdr[4]]) as usize;
        let max_len = if typ == CONTENT_APPLICATION_DATA {
            MAX_TLS_CIPHERTEXT
        } else {
            MAX_TLS_PLAINTEXT
        };
        if len > max_len {
            bail!("TLS record (type={typ}) too large: {len} bytes (maximum {max_len})");
        }
        let mut payload = vec![0u8; len];
        r.read_exact(&mut payload).await?;
        Ok(RawRecord {
            typ,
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
    /// Lossy-UTF-8 view of the verified ALPN identifier (exact for valid UTF-8 ALPNs; `Some(...)`
    /// containing U+FFFD for offered non-UTF-8 RFC 7301 identifiers so callers checking for
    /// `"http/1.1"` remain fail-closed). See [`Self::alpn_bytes`] for exact raw RFC 7301 bytes.
    pub alpn: Option<String>,
    /// Exact verified RFC 7301 §3.1 ALPN protocol identifier bytes selected by the server.
    pub alpn_bytes: Option<Vec<u8>>,
}

/// Verified server encrypted handshake flight for `TLS_AES_256_GCM_SHA384`.
#[derive(Debug, Clone)]
pub struct VerifiedServerHandshake384 {
    pub transcript_ch_sf: Vec<u8>,
    pub h_ch_sf: [u8; 48],
    pub server_certs_der: Vec<Vec<u8>>,
    /// Lossy-UTF-8 view of the verified ALPN identifier (exact for valid UTF-8 ALPNs; `Some(...)`
    /// containing U+FFFD for offered non-UTF-8 RFC 7301 identifiers so callers checking for
    /// `"http/1.1"` remain fail-closed). See [`Self::alpn_bytes`] for exact raw RFC 7301 bytes.
    pub alpn: Option<String>,
    /// Exact verified RFC 7301 §3.1 ALPN protocol identifier bytes selected by the server.
    pub alpn_bytes: Option<Vec<u8>>,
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

fn try_push_ext(dst: &mut Vec<u8>, typ: u16, data: &[u8]) -> Result<()> {
    let len = u16::try_from(data.len()).map_err(|_| {
        anyhow!(
            "TLS extension 0x{typ:04x} length ({} bytes) exceeds u16::MAX ({})",
            data.len(),
            u16::MAX
        )
    })?;
    dst.extend_from_slice(&typ.to_be_bytes());
    dst.extend_from_slice(&len.to_be_bytes());
    dst.extend_from_slice(data);
    Ok(())
}

#[cfg_attr(not(test), allow(dead_code))]
fn push_ext(dst: &mut Vec<u8>, typ: u16, data: &[u8]) {
    try_push_ext(dst, typ, data).expect("TLS extension length exceeds u16::MAX");
}

/// Validates optional SNI hostname for `ClientHello` before any allocation:
/// - Returns `Ok(None)` for empty strings or literal IPv4/IPv6 addresses per RFC 6066 §3.
/// - Rejects hostnames exceeding the RFC 1035 / RFC 6066 253-byte ASCII DNS limit, trailing dots
///   (RFC 6066 §3), non-ASCII bytes, control/whitespace characters, disallowed ASCII punctuation,
///   empty or >63-byte labels, leading/trailing hyphens, and numeric/hex final labels.
pub fn precheck_client_hello_sni(host: &str) -> Result<Option<&[u8]>> {
    if host.is_empty() || host.parse::<std::net::IpAddr>().is_ok() {
        return Ok(None);
    }
    let hb = host.as_bytes();
    if hb.len() > 253 {
        bail!(
            "SNI hostname exceeds RFC 6066 DNS limit (253 bytes): got {} bytes",
            hb.len()
        );
    }
    if hb.ends_with(b".") {
        bail!("invalid SNI hostname: trailing dot is forbidden by RFC 6066 §3");
    }
    for label in hb.split(|&b| b == b'.') {
        if label.is_empty() || label.len() > 63 {
            bail!(
                "invalid SNI hostname: DNS label length {} out of bounds (must be 1..=63)",
                label.len()
            );
        }
        if label.starts_with(b"-") || label.ends_with(b"-") {
            bail!("invalid SNI hostname: DNS label must not start or end with '-'");
        }
        if !label
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'-')
        {
            bail!(
                "invalid SNI hostname: contains disallowed non-ASCII or non-DNS character (RFC 6066 §3)"
            );
        }
    }
    RustlsDnsName::try_from(host)
        .map_err(|_| anyhow!("invalid SNI hostname: not a valid RFC 6066 ASCII DNS hostname"))?;
    Ok(Some(hb))
}

/// Validates an optional SNI hostname for `ClientHello` without allocating, returning `Ok(())`
/// for valid RFC 6066 ASCII DNS hostnames as well as empty strings and literal IP addresses
/// (where SNI is omitted per RFC 6066 §3).
pub fn validate_client_hello_sni(host: &str) -> Result<()> {
    precheck_client_hello_sni(host).map(|_| ())
}

/// Validates every ALPN protocol name (`1..=255` bytes) and pre-calculates the encoded
/// `ProtocolNameList` byte length before allocation, ensuring both `list_len` and the
/// wrapping extension payload (`2 + list_len`) fit within `u16::MAX`.
fn precheck_client_hello_alpn(alpn: &[&[u8]]) -> Result<usize> {
    let mut list_len = 0usize;
    let max_list_len = (u16::MAX as usize) - 2;
    for &proto in alpn {
        if proto.is_empty() || proto.len() > 255 {
            bail!(
                "ALPN protocol name must be 1..=255 bytes, got {} bytes",
                proto.len()
            );
        }
        list_len = list_len
            .checked_add(1 + proto.len())
            .ok_or_else(|| anyhow!("ALPN protocol list length overflow"))?;
        if list_len > max_list_len {
            bail!(
                "ALPN protocol list length ({list_len} bytes) exceeds maximum encodable extension payload ({max_list_len} bytes)"
            );
        }
    }
    Ok(list_len)
}

/// Frames a TLS 1.3 initial `ClientHello` handshake message into one or more
/// `CONTENT_HANDSHAKE` records, fragmenting cleanly at `MAX_TLS_PLAINTEXT` (16384 B)
/// boundaries per RFC 8446 §5.1 instead of panicking on large valid ALPN lists.
fn try_frame_client_hello_records(hs: &[u8]) -> Result<Vec<u8>> {
    let num_records = hs.len().div_ceil(MAX_TLS_PLAINTEXT).max(1);
    let mut wire = Vec::with_capacity(hs.len() + num_records * 5);
    for (idx, chunk) in hs.chunks(MAX_TLS_PLAINTEXT).enumerate() {
        // RFC 8446 §5.1 recommends legacy_record_version = 0x0301 for the initial ClientHello
        // record and requires 0x0303 for subsequent records.
        let version = if idx == 0 { [0x03, 0x01] } else { [0x03, 0x03] };
        let rec = RawRecord {
            typ: CONTENT_HANDSHAKE,
            version,
            payload: chunk.to_vec(),
        };
        wire.extend_from_slice(&rec.try_to_wire()?);
    }
    Ok(wire)
}

/// Fallible constructor for a wire-identical TLS 1.3 `ClientHello` offering X25519 key share
/// and standard browser/CLI extensions + cipher suite preference (`0x1301` first, then `0x1302`).
///
/// Validates SNI length, ALPN entries, aggregate ALPN extension length, and aggregate
/// `ClientHello.extensions` length (`<= u16::MAX`) BEFORE allocating buffers.
/// Only advertises `GROUP_X25519` in `supported_groups` (matching the sent `key_share`)
/// so servers never issue an unsupported `HelloRetryRequest` for P-256.
pub fn try_build_client_hello_x25519(
    host: &str,
    client_random: &[u8; 32],
    session_id: &[u8; 32],
    x25519_pub: &[u8; 32],
    alpn: &[&[u8]],
) -> Result<(Vec<u8>, Vec<u8>)> {
    let sni_bytes = precheck_client_hello_sni(host)?;
    let alpn_list_len = precheck_client_hello_alpn(alpn)?;

    let groups: &[u16] = &[GROUP_X25519];
    let algs = OFFERED_SIGNATURE_ALGORITHMS;
    let total_exts_len = sni_bytes.map_or(0usize, |hb| 4 + 5 + hb.len())
        + 4 // extended_master_secret (0x0017)
        + (4 + 2) // ec_point_formats (0x000b)
        + (4 + 2 + groups.len() * 2) // supported_groups (0x000a)
        + (4 + 2 + algs.len() * 2) // signature_algorithms (0x000d)
        + if alpn.is_empty() { 0 } else { 4 + 2 + alpn_list_len } // ALPN (0x0010)
        + (4 + 2) // psk_key_exchange_modes (0x002d)
        + (4 + 3) // supported_versions (0x002b)
        + (4 + 2 + 4 + 32); // key_share (0x0033)
    let exts_len_u16 = u16::try_from(total_exts_len).map_err(|_| {
        anyhow!(
            "ClientHello extensions length ({total_exts_len} bytes) exceeds u16::MAX ({})",
            u16::MAX
        )
    })?;

    let ciphers: &[u16] = &[
        CIPHER_TLS_AES_128_GCM_SHA256,
        CIPHER_TLS_AES_256_GCM_SHA384,
    ];
    let mut body = Vec::with_capacity(2 + 32 + 1 + 32 + 2 + ciphers.len() * 2 + 2 + 2 + total_exts_len);
    body.extend_from_slice(&[0x03, 0x03]); // legacy_version = TLS 1.2
    body.extend_from_slice(client_random);
    body.push(32); // legacy_session_id length
    body.extend_from_slice(session_id);

    // Cipher suites: only offer implemented AES-GCM TLS 1.3 suites.
    body.extend_from_slice(&((ciphers.len() * 2) as u16).to_be_bytes());
    for &c in ciphers {
        body.extend_from_slice(&c.to_be_bytes());
    }

    // legacy_compression_methods: [null (0)]
    body.extend_from_slice(&[0x01, 0x00]);

    // Extensions
    let mut exts = Vec::with_capacity(total_exts_len);

    // 1. server_name (0x0000) — omitted for literal IP addresses per RFC 6066 §3
    if let Some(hb) = sni_bytes {
        let mut sni = Vec::with_capacity(hb.len() + 5);
        sni.extend_from_slice(&((hb.len() + 3) as u16).to_be_bytes());
        sni.push(0x00); // host_name
        sni.extend_from_slice(&(hb.len() as u16).to_be_bytes());
        sni.extend_from_slice(hb);
        try_push_ext(&mut exts, 0x0000, &sni)?;
    }

    // 2. extended_master_secret (0x0017)
    try_push_ext(&mut exts, 0x0017, &[])?;

    // 3. ec_point_formats (0x000b): [uncompressed (0)]
    try_push_ext(&mut exts, 0x000b, &[0x01, 0x00])?;

    // 4. supported_groups (0x000a): [x25519] (only advertise groups with an offered key_share)
    {
        let mut sg = Vec::with_capacity(2 + groups.len() * 2);
        sg.extend_from_slice(&((groups.len() * 2) as u16).to_be_bytes());
        for &g in groups {
            sg.extend_from_slice(&g.to_be_bytes());
        }
        try_push_ext(&mut exts, 0x000a, &sg)?;
    }

    // 5. signature_algorithms (0x000d)
    {
        let mut sa = Vec::with_capacity(2 + algs.len() * 2);
        sa.extend_from_slice(&((algs.len() * 2) as u16).to_be_bytes());
        for &a in algs {
            sa.extend_from_slice(&a.to_be_bytes());
        }
        try_push_ext(&mut exts, 0x000d, &sa)?;
    }

    // 6. application_layer_protocol_negotiation (0x0010), when non-empty
    if !alpn.is_empty() {
        let mut alpn_ext = Vec::with_capacity(2 + alpn_list_len);
        alpn_ext.extend_from_slice(&(alpn_list_len as u16).to_be_bytes());
        for &proto in alpn {
            alpn_ext.push(proto.len() as u8);
            alpn_ext.extend_from_slice(proto);
        }
        try_push_ext(&mut exts, 0x0010, &alpn_ext)?;
    }

    // 7. psk_key_exchange_modes (0x002d): [psk_dhe_ke (1)]
    try_push_ext(&mut exts, 0x002d, &[0x01, 0x01])?;

    // 8. supported_versions (0x002b): [TLS 1.3 (0x0304)]
    try_push_ext(&mut exts, 0x002b, &[0x02, 0x03, 0x04])?;

    // 9. key_share (0x0033): [X25519(x25519_pub)]
    {
        let mut ks = Vec::with_capacity(2 + 4 + 32);
        ks.extend_from_slice(&((4 + 32) as u16).to_be_bytes());
        ks.extend_from_slice(&GROUP_X25519.to_be_bytes());
        ks.extend_from_slice(&(32u16).to_be_bytes());
        ks.extend_from_slice(x25519_pub);
        try_push_ext(&mut exts, 0x0033, &ks)?;
    }

    debug_assert_eq!(exts.len(), total_exts_len);
    body.extend_from_slice(&exts_len_u16.to_be_bytes());
    body.extend_from_slice(&exts);

    // Handshake framing: type(1) || len(3) || body
    let blen = body.len();
    if blen > 0x00ff_ffff {
        bail!("ClientHello handshake body length ({blen} bytes) exceeds 24-bit TLS limit");
    }
    let mut hs = Vec::with_capacity(4 + blen);
    hs.push(HS_CLIENT_HELLO);
    hs.push(((blen >> 16) & 0xff) as u8);
    hs.push(((blen >> 8) & 0xff) as u8);
    hs.push((blen & 0xff) as u8);
    hs.extend_from_slice(&body);

    let wire = try_frame_client_hello_records(&hs)?;

    Ok((hs, wire))
}

/// Builds a wire-identical TLS 1.3 `ClientHello` offering X25519 key share and standard
/// browser/CLI extensions + cipher suite preference (`0x1301` first, then `0x1302`).
///
/// Prefer [`try_build_client_hello_x25519`] when handling untrusted SNI or ALPN inputs.
///
/// Returns `(handshake_message, full_tls_record_wire)`:
/// - `handshake_message`: `HS_CLIENT_HELLO (0x01) || u24_len || ClientHello` (input to transcript hash)
/// - `full_tls_record_wire`: one or more `CONTENT_HANDSHAKE` records (fragmented at
///   `MAX_TLS_PLAINTEXT` if needed, ready for TCP)
pub fn build_client_hello_x25519(
    host: &str,
    client_random: &[u8; 32],
    session_id: &[u8; 32],
    x25519_pub: &[u8; 32],
    alpn: &[&[u8]],
) -> (Vec<u8>, Vec<u8>) {
    try_build_client_hello_x25519(host, client_random, session_id, x25519_pub, alpn)
        .unwrap_or_else(|e| panic!("{e}"))
}

/// Fallible constructor for a wire-identical Chrome 131+ / NSA CNSA 2.0 TLS 1.3 `ClientHello`
/// offering hybrid post-quantum `X25519MLKEM768` (`0x11EC`, 1216 bytes) + fallback `X25519`
/// (`0x001D`, 32 bytes) key shares in a single flight (zero HRR on both PQ and legacy servers).
///
/// Validates share length, SNI length, ALPN entries, aggregate ALPN extension length, and
/// aggregate `ClientHello.extensions` length (`<= u16::MAX`) BEFORE allocating buffers.
/// Only advertises `[GROUP_X25519_MLKEM768, GROUP_X25519]` in `supported_groups` (matching
/// the sent key shares) so servers never issue an unsupported `HelloRetryRequest` for P-256.
pub fn try_build_client_hello_pq_cnsa2(
    host: &str,
    client_random: &[u8; 32],
    session_id: &[u8; 32],
    x25519_mlkem768_share: &[u8],
    x25519_pub: &[u8; 32],
    alpn: &[&[u8]],
    prefer_aes256_sha384: bool,
) -> Result<(Vec<u8>, Vec<u8>)> {
    if x25519_mlkem768_share.len() != 1216 {
        bail!(
            "X25519MLKEM768 client key_share must be 1216 bytes (1184 ML-KEM-768 ek + 32 X25519 pub), got {} bytes",
            x25519_mlkem768_share.len()
        );
    }
    let sni_bytes = precheck_client_hello_sni(host)?;
    let alpn_list_len = precheck_client_hello_alpn(alpn)?;

    let groups: &[u16] = &[GROUP_X25519_MLKEM768, GROUP_X25519];
    let algs = OFFERED_SIGNATURE_ALGORITHMS;
    let shares_len = (4 + x25519_mlkem768_share.len()) + (4 + 32);
    let total_exts_len = sni_bytes.map_or(0usize, |hb| 4 + 5 + hb.len())
        + 4 // extended_master_secret (0x0017)
        + (4 + 2) // ec_point_formats (0x000b)
        + (4 + 2 + groups.len() * 2) // supported_groups (0x000a)
        + (4 + 2 + algs.len() * 2) // signature_algorithms (0x000d)
        + if alpn.is_empty() { 0 } else { 4 + 2 + alpn_list_len } // ALPN (0x0010)
        + (4 + 2) // psk_key_exchange_modes (0x002d)
        + (4 + 3) // supported_versions (0x002b)
        + (4 + 2 + shares_len); // key_share (0x0033)
    let exts_len_u16 = u16::try_from(total_exts_len).map_err(|_| {
        anyhow!(
            "ClientHello extensions length ({total_exts_len} bytes) exceeds u16::MAX ({})",
            u16::MAX
        )
    })?;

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

    let mut body = Vec::with_capacity(2 + 32 + 1 + 32 + 2 + ciphers.len() * 2 + 2 + 2 + total_exts_len);
    body.extend_from_slice(&[0x03, 0x03]); // legacy_version = TLS 1.2
    body.extend_from_slice(client_random);
    body.push(32); // legacy_session_id length
    body.extend_from_slice(session_id);

    body.extend_from_slice(&((ciphers.len() * 2) as u16).to_be_bytes());
    for &c in ciphers {
        body.extend_from_slice(&c.to_be_bytes());
    }

    // legacy_compression_methods: [null (0)]
    body.extend_from_slice(&[0x01, 0x00]);

    // Extensions
    let mut exts = Vec::with_capacity(total_exts_len);

    // 1. server_name (0x0000) — omitted for literal IP addresses per RFC 6066 §3
    if let Some(hb) = sni_bytes {
        let mut sni = Vec::with_capacity(hb.len() + 5);
        sni.extend_from_slice(&((hb.len() + 3) as u16).to_be_bytes());
        sni.push(0x00); // host_name
        sni.extend_from_slice(&(hb.len() as u16).to_be_bytes());
        sni.extend_from_slice(hb);
        try_push_ext(&mut exts, 0x0000, &sni)?;
    }

    // 2. extended_master_secret (0x0017)
    try_push_ext(&mut exts, 0x0017, &[])?;

    // 3. ec_point_formats (0x000b): [uncompressed (0)]
    try_push_ext(&mut exts, 0x000b, &[0x01, 0x00])?;

    // 4. supported_groups (0x000a): [X25519MLKEM768, x25519] (only advertise groups with an offered key_share)
    {
        let mut sg = Vec::with_capacity(2 + groups.len() * 2);
        sg.extend_from_slice(&((groups.len() * 2) as u16).to_be_bytes());
        for &g in groups {
            sg.extend_from_slice(&g.to_be_bytes());
        }
        try_push_ext(&mut exts, 0x000a, &sg)?;
    }

    // 5. signature_algorithms (0x000d)
    {
        let mut sa = Vec::with_capacity(2 + algs.len() * 2);
        sa.extend_from_slice(&((algs.len() * 2) as u16).to_be_bytes());
        for &a in algs {
            sa.extend_from_slice(&a.to_be_bytes());
        }
        try_push_ext(&mut exts, 0x000d, &sa)?;
    }

    // 6. application_layer_protocol_negotiation (0x0010), when non-empty
    if !alpn.is_empty() {
        let mut alpn_ext = Vec::with_capacity(2 + alpn_list_len);
        alpn_ext.extend_from_slice(&(alpn_list_len as u16).to_be_bytes());
        for &proto in alpn {
            alpn_ext.push(proto.len() as u8);
            alpn_ext.extend_from_slice(proto);
        }
        try_push_ext(&mut exts, 0x0010, &alpn_ext)?;
    }

    // 7. psk_key_exchange_modes (0x002d): [psk_dhe_ke (1)]
    try_push_ext(&mut exts, 0x002d, &[0x01, 0x01])?;

    // 8. supported_versions (0x002b): [TLS 1.3 (0x0304)]
    try_push_ext(&mut exts, 0x002b, &[0x02, 0x03, 0x04])?;

    // 9. key_share (0x0033): [X25519MLKEM768 (1216 B), X25519 (32 B)]
    {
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
        try_push_ext(&mut exts, 0x0033, &ks)?;
    }

    debug_assert_eq!(exts.len(), total_exts_len);
    body.extend_from_slice(&exts_len_u16.to_be_bytes());
    body.extend_from_slice(&exts);

    // Handshake framing: type(1) || len(3) || body
    let blen = body.len();
    if blen > 0x00ff_ffff {
        bail!("ClientHello handshake body length ({blen} bytes) exceeds 24-bit TLS limit");
    }
    let mut hs = Vec::with_capacity(4 + blen);
    hs.push(HS_CLIENT_HELLO);
    hs.push(((blen >> 16) & 0xff) as u8);
    hs.push(((blen >> 8) & 0xff) as u8);
    hs.push((blen & 0xff) as u8);
    hs.extend_from_slice(&body);

    let wire = try_frame_client_hello_records(&hs)?;

    Ok((hs, wire))
}

/// Builds a wire-identical Chrome 131+ / NSA CNSA 2.0 TLS 1.3 `ClientHello` offering
/// hybrid post-quantum `X25519MLKEM768` (`0x11EC`, 1216 bytes) + fallback `X25519` (`0x001D`, 32 bytes)
/// key shares in a single flight (zero HRR on both PQ and legacy servers).
///
/// Prefer [`try_build_client_hello_pq_cnsa2`] when handling untrusted SNI or ALPN inputs.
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
    try_build_client_hello_pq_cnsa2(
        host,
        client_random,
        session_id,
        x25519_mlkem768_share,
        x25519_pub,
        alpn,
        prefer_aes256_sha384,
    )
    .unwrap_or_else(|e| panic!("{e}"))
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
                if edata.len() != 2 {
                    bail!(
                        "ServerHello supported_versions (0x002b) invalid length: expected 2 bytes, got {}",
                        edata.len()
                    );
                }
                if edata != [0x03, 0x04] {
                    bail!(
                        "server negotiated unsupported TLS version: 0x{:02x}{:02x}",
                        edata[0],
                        edata[1]
                    );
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

/// Maximum total records accepted in a single TLS 1.3 server encrypted handshake flight
/// (including any RFC 8446 §5 middlebox-compatibility `ChangeCipherSpec` records).
const MAX_SERVER_HANDSHAKE_RECORDS: usize = 32;

/// Parsed ClientHello offers required for strict RFC 8446 §4.2 server flight verification.
struct ClientHelloOffers {
    signature_algorithms: Vec<u16>,
    alpn: Vec<Vec<u8>>,
    extensions: HashSet<u16>,
}

/// Extracts the offered `signature_algorithms` (`0x000d`), optional
/// `application_layer_protocol_negotiation` (`0x0010`) list, and full offered extension set
/// from a TLS 1.3 `ClientHello`, failing closed on malformed `ClientHello` messages or
/// duplicate extensions per RFC 8446 §4.2 / RFC 7301 §3.1.
fn extract_client_hello_offers(ch_hs: &[u8]) -> Result<ClientHelloOffers> {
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
    pos += 1;
    if pos + comp_len > b.len() {
        bail!("ClientHello truncated in legacy_compression_methods");
    }
    if comp_len != 1 || b[pos] != 0x00 {
        bail!(
            "ClientHello legacy_compression_methods must be [0x00] for TLS 1.3 (RFC 8446 §4.1.2)"
        );
    }
    pos += comp_len;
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
    let mut offered_tls13 = false;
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
        } else if etyp == 0x002b {
            if edata.is_empty() {
                bail!("ClientHello supported_versions (0x002b) extension empty");
            }
            let vlen = edata[0] as usize;
            if vlen < 2 || vlen % 2 != 0 || 1 + vlen != edata.len() {
                bail!("ClientHello supported_versions (0x002b) extension malformed");
            }
            if !edata[1..].chunks_exact(2).any(|v| v == [0x03, 0x04]) {
                bail!(
                    "ClientHello supported_versions (0x002b) does not offer TLS 1.3 (0x0304)"
                );
            }
            offered_tls13 = true;
        }
    }
    if !offered_tls13 {
        bail!(
            "ClientHello missing required supported_versions (0x002b) extension offering TLS 1.3 (0x0304)"
        );
    }
    let algs = offered_algs
        .ok_or_else(|| anyhow!("ClientHello missing required signature_algorithms (0x000d) extension"))?;
    Ok(ClientHelloOffers {
        signature_algorithms: algs,
        alpn: offered_alpn,
        extensions: seen_exts,
    })
}

/// Extracts the `signature_algorithms` (`0x000d`) list offered in a TLS 1.3 `ClientHello`,
/// failing closed on malformed `ClientHello` messages or duplicate extensions per RFC 8446 §4.2.
#[cfg_attr(not(test), allow(dead_code))]
fn extract_offered_signature_algorithms(ch_hs: &[u8]) -> Result<Vec<u16>> {
    extract_client_hello_offers(ch_hs).map(|offers| offers.signature_algorithms)
}

/// Zero-allocation streaming iterator over TLS 1.3 handshake messages `(msg_type, raw_msg_slice)`
/// borrowed directly from a concatenated handshake byte buffer.
///
/// Validates each 4-byte header and body length lazily on [`Iterator::next`] so callers can
/// reject unexpected or out-of-order handshake messages before scanning or allocating later messages.
pub struct HandshakeMessageIter<'a> {
    buf: &'a [u8],
    pos: usize,
    failed: bool,
}

impl<'a> Iterator for HandshakeMessageIter<'a> {
    type Item = Result<(u8, &'a [u8])>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed || self.pos >= self.buf.len() {
            return None;
        }
        if self.pos + 4 > self.buf.len() {
            self.failed = true;
            return Some(Err(anyhow!("truncated handshake message header")));
        }
        let typ = self.buf[self.pos];
        let len = ((self.buf[self.pos + 1] as usize) << 16)
            | ((self.buf[self.pos + 2] as usize) << 8)
            | (self.buf[self.pos + 3] as usize);
        let end = match self.pos.checked_add(4).and_then(|n| n.checked_add(len)) {
            Some(e) if e <= self.buf.len() => e,
            _ => {
                self.failed = true;
                return Some(Err(anyhow!(
                    "truncated handshake message body (typ={typ}, need {len} bytes)"
                )));
            }
        };
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Some(Ok((typ, slice)))
    }
}

/// Lazily iterates over borrowed `(msg_type, raw_msg_slice)` TLS 1.3 handshake messages
/// without allocating owned per-message buffers.
pub fn iter_handshake_messages(buf: &[u8]) -> HandshakeMessageIter<'_> {
    HandshakeMessageIter {
        buf,
        pos: 0,
        failed: false,
    }
}

/// Parses one or more TLS 1.3 handshake messages as borrowed slices from `buf`.
pub fn parse_handshake_messages_borrowed(buf: &[u8]) -> Result<Vec<(u8, &[u8])>> {
    iter_handshake_messages(buf).collect()
}

/// Parses one or more TLS 1.3 handshake messages from a concatenated handshake byte buffer.
pub fn parse_handshake_messages(buf: &[u8]) -> Result<Vec<(u8, Vec<u8>)>> {
    iter_handshake_messages(buf)
        .map(|res| res.map(|(typ, slice)| (typ, slice.to_vec())))
        .collect()
}

/// Incrementally advances `scanned_offset` across complete TLS 1.3 handshake messages in `buf`,
/// stopping at the first incomplete message (or at a complete `Finished` (`0x14`) message) so
/// callers appending decrypted records never re-scan already-completed handshake headers.
///
/// Returns `true` once a complete `Finished` (`0x14`) message is observed.
pub fn advance_complete_finished(buf: &[u8], scanned_offset: &mut usize) -> bool {
    let mut pos = *scanned_offset;
    while let Some(header_end) = pos.checked_add(4) {
        if header_end > buf.len() {
            break;
        }
        let typ = buf[pos];
        let len = ((buf[pos + 1] as usize) << 16)
            | ((buf[pos + 2] as usize) << 8)
            | (buf[pos + 3] as usize);
        let Some(msg_end) = header_end.checked_add(len) else {
            break;
        };
        if msg_end > buf.len() {
            break;
        }
        pos = msg_end;
        *scanned_offset = pos;
        if typ == HS_FINISHED {
            return true;
        }
    }
    *scanned_offset = pos;
    false
}

/// Returns `true` if a decrypted handshake byte buffer contains a complete `Finished` (`0x14`) message.
pub fn has_complete_finished(buf: &[u8]) -> bool {
    let mut scanned_offset = 0;
    advance_complete_finished(buf, &mut scanned_offset)
}

/// Parses `EncryptedExtensions` (`0x08`), strictly enforcing RFC 8446 §4.2 extension framing,
/// uniqueness, message placement, and ClientHello offer correspondence, and returns the selected
/// ALPN protocol raw bytes if present.
fn parse_encrypted_extensions_alpn(
    msg: &[u8],
    offered_exts: &HashSet<u16>,
) -> Result<Option<Vec<u8>>> {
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
    let mut alpn: Option<Vec<u8>> = None;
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
        if !offered_exts.contains(&etyp) {
            bail!(
                "EncryptedExtensions contained unsolicited extension 0x{etyp:04x} not offered in ClientHello (RFC 8446 §4.2)"
            );
        }
        let edata = &b[pos..pos + elen];
        pos += elen;

        match etyp {
            0x0000 => {
                // RFC 6066 §3: server_name response in EncryptedExtensions MUST be empty.
                if !edata.is_empty() {
                    bail!(
                        "EncryptedExtensions server_name (0x0000) must be empty, got {} bytes",
                        edata.len()
                    );
                }
            }
            0x000a => {
                // RFC 8446 §4.2.7: NamedGroupList { NamedGroup named_group_list<2..2^16-2>; }.
                if edata.len() < 4 {
                    bail!("EncryptedExtensions supported_groups (0x000a) too short");
                }
                let list_len = u16::from_be_bytes([edata[0], edata[1]]) as usize;
                if 2 + list_len != edata.len() || list_len == 0 || list_len % 2 != 0 {
                    bail!("EncryptedExtensions supported_groups (0x000a) malformed");
                }
            }
            0x0010 => {
                // RFC 7301 §3.1: ProtocolNameList containing exactly 1 selected protocol (opaque bytes).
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
                alpn = Some(edata[3..3 + proto_len].to_vec());
            }
            other => {
                bail!(
                    "EncryptedExtensions contained extension 0x{other:04x} not permitted in EncryptedExtensions (RFC 8446 §4.2)"
                );
            }
        }
    }

    Ok(alpn)
}

/// Validates that any server-selected ALPN protocol (as opaque RFC 7301 §3.1 bytes) was
/// offered in `ClientHello`, preserving the verified protocol identifier as raw bytes.
fn select_verified_alpn(
    offered_alpn: &[Vec<u8>],
    selected_alpn: Option<Vec<u8>>,
) -> Result<Option<Vec<u8>>> {
    let Some(selected) = selected_alpn else {
        return Ok(None);
    };
    if !offered_alpn.iter().any(|p| p == &selected) {
        bail!(
            "server selected unoffered ALPN protocol (0x{}) in EncryptedExtensions",
            hex::encode(&selected)
        );
    }
    Ok(Some(selected))
}

/// Strictly bounds-checked DER TLV reader (X.690 canonical definite shortest-length encoding).
fn read_der_tlv(input: &[u8]) -> Result<(u8, &[u8], &[u8])> {
    if input.len() < 2 {
        bail!("DER TLV truncated before tag/length");
    }
    let tag = input[0];
    if (tag & 0x1f) == 0x1f {
        bail!("DER high-tag-number form (0x{tag:02x}) is unsupported in X.509 certificate header");
    }
    let len0 = input[1];
    let (val_start, len) = if len0 < 0x80 {
        (2usize, len0 as usize)
    } else if len0 == 0x80 || len0 == 0xff {
        bail!("DER invalid length byte 0x{len0:02x}");
    } else {
        let num_bytes = (len0 & 0x7f) as usize;
        if num_bytes > 4 {
            bail!("DER length field too large ({num_bytes} bytes)");
        }
        if 2 + num_bytes > input.len() {
            bail!("DER multi-byte length truncated");
        }
        if input[2] == 0x00 {
            bail!("DER non-canonical length with leading zero byte");
        }
        let mut decoded = 0usize;
        for &b in &input[2..2 + num_bytes] {
            decoded = (decoded << 8) | (b as usize);
        }
        if decoded < 0x80 {
            bail!("DER non-canonical long-form length for value {decoded} < 128");
        }
        (2 + num_bytes, decoded)
    };
    let val_end = val_start
        .checked_add(len)
        .ok_or_else(|| anyhow!("DER length overflow"))?;
    if val_end > input.len() {
        bail!(
            "DER value truncated: need {len} bytes at offset {val_start}, have {}",
            input.len()
        );
    }
    Ok((tag, &input[val_start..val_end], &input[val_end..]))
}

fn read_der_tag<'a>(input: &'a [u8], expected_tag: u8, label: &str) -> Result<(&'a [u8], &'a [u8])> {
    let (tag, val, rest) =
        read_der_tlv(input).with_context(|| format!("X.509 DER parse failed for {label}"))?;
    if tag != expected_tag {
        bail!("X.509 DER unexpected tag for {label}: expected 0x{expected_tag:02x}, got 0x{tag:02x}");
    }
    Ok((val, rest))
}

/// Verifies RFC 8446 §4.4.2.2 leaf X.509 `KeyUsage` (`OID 2.5.29.15`) enforcement for TLS 1.3:
/// - `rustls-webpki` 0.103.17 does not enforce the end-entity `KeyUsage` extension.
/// - If `KeyUsage` (`OID 2.5.29.15`, DER bytes `[0x55, 0x1d, 0x0f]`) is present on the leaf
///   certificate, its DER BIT STRING MUST be well-formed and MUST set the `digitalSignature`
///   bit (bit 0 = MSB `0x80` of the first content byte).
/// - Duplicate `KeyUsage` extensions or malformed DER are rejected fail-closed.
/// - Absence of `KeyUsage` is permitted per RFC 8446 §4.4.2.2.
pub fn verify_leaf_cert_key_usage_for_tls13(leaf_der: &[u8]) -> Result<()> {
    const OID_KEY_USAGE: &[u8] = &[0x55, 0x1d, 0x0f]; // 2.5.29.15 (id-ce-keyUsage)

    let (cert_seq, cert_trailing) = read_der_tag(leaf_der, 0x30, "Certificate")?;
    if !cert_trailing.is_empty() {
        bail!("X.509 leaf Certificate has trailing bytes after outer SEQUENCE");
    }

    let (tbs, after_tbs) = read_der_tag(cert_seq, 0x30, "TBSCertificate")?;
    let (_, after_sig_alg) = read_der_tag(after_tbs, 0x30, "Certificate.signatureAlgorithm")?;
    let (_, cert_rem) = read_der_tag(after_sig_alg, 0x03, "Certificate.signatureValue")?;
    if !cert_rem.is_empty() {
        bail!("X.509 leaf Certificate has unexpected trailing fields");
    }

    let mut rest = tbs;
    let mut is_v3 = false;
    if rest.first() == Some(&0xa0) {
        let (ver_wrap, next) = read_der_tag(rest, 0xa0, "TBSCertificate.version")?;
        let (ver_int, ver_rem) = read_der_tag(ver_wrap, 0x02, "TBSCertificate.version.INTEGER")?;
        if !ver_rem.is_empty() || ver_int.is_empty() {
            bail!("X.509 leaf TBSCertificate version is malformed");
        }
        is_v3 = ver_int == [0x02];
        rest = next;
    }

    let (_, next) = read_der_tag(rest, 0x02, "TBSCertificate.serialNumber")?;
    let (_, next) = read_der_tag(next, 0x30, "TBSCertificate.signature")?;
    let (_, next) = read_der_tag(next, 0x30, "TBSCertificate.issuer")?;
    let (_, next) = read_der_tag(next, 0x30, "TBSCertificate.validity")?;
    let (_, next) = read_der_tag(next, 0x30, "TBSCertificate.subject")?;
    let (_, mut next) = read_der_tag(next, 0x30, "TBSCertificate.subjectPublicKeyInfo")?;

    // Optional issuerUniqueID [1] IMPLICIT BIT STRING (0x81)
    if next.first() == Some(&0x81) {
        let (_, after) = read_der_tag(next, 0x81, "TBSCertificate.issuerUniqueID")?;
        next = after;
    }
    // Optional subjectUniqueID [2] IMPLICIT BIT STRING (0x82)
    if next.first() == Some(&0x82) {
        let (_, after) = read_der_tag(next, 0x82, "TBSCertificate.subjectUniqueID")?;
        next = after;
    }

    // Optional extensions [3] EXPLICIT SEQUENCE OF Extension (0xa3)
    if next.is_empty() {
        // KeyUsage extension absent -> permitted per RFC 8446 §4.4.2.2.
        return Ok(());
    }

    if !is_v3 {
        bail!("X.509 leaf certificate has extensions [3] but version is not v3");
    }
    let (exts_wrap, tbs_trailing) = read_der_tag(next, 0xa3, "TBSCertificate.extensions")?;
    if !tbs_trailing.is_empty() {
        bail!("X.509 leaf TBSCertificate has unexpected trailing fields after extensions");
    }

    let (mut ext_list, exts_rem) = read_der_tag(exts_wrap, 0x30, "Extensions")?;
    if !exts_rem.is_empty() || ext_list.is_empty() {
        bail!("X.509 leaf Extensions SEQUENCE is malformed or empty");
    }

    let mut saw_key_usage = false;
    while !ext_list.is_empty() {
        let (ext_body, next_exts) = read_der_tag(ext_list, 0x30, "Extension")?;
        ext_list = next_exts;

        let (oid, mut ext_rest) = read_der_tag(ext_body, 0x06, "Extension.extnID")?;
        if ext_rest.first() == Some(&0x01) {
            let (bool_val, after_bool) = read_der_tag(ext_rest, 0x01, "Extension.critical")?;
            // RFC 5280 Appendix B / ITU-T X.690 §11.5: critical BOOLEAN DEFAULT FALSE MUST be
            // omitted when FALSE and encoded strictly as 0xff when TRUE.
            if bool_val.len() != 1 || bool_val[0] != 0xff {
                bail!(
                    "X.509 leaf Extension.critical BOOLEAN must be DER TRUE (0xff) when present (RFC 5280 Appendix B)"
                );
            }
            ext_rest = after_bool;
        }
        let (extn_value, ext_rem) = read_der_tag(ext_rest, 0x04, "Extension.extnValue")?;
        if !ext_rem.is_empty() {
            bail!("X.509 leaf Extension has trailing bytes after extnValue");
        }

        if oid == OID_KEY_USAGE {
            if saw_key_usage {
                bail!("leaf X.509 certificate contains duplicate KeyUsage extension (OID 2.5.29.15)");
            }
            saw_key_usage = true;

            let (bit_str, bs_rem) = read_der_tag(extn_value, 0x03, "KeyUsage BIT STRING")?;
            if !bs_rem.is_empty() {
                bail!("leaf X.509 KeyUsage extension has trailing bytes after BIT STRING");
            }
            if bit_str.len() < 2 {
                bail!("leaf X.509 KeyUsage BIT STRING is empty");
            }
            let unused_bits = bit_str[0];
            if unused_bits > 7 {
                bail!(
                    "leaf X.509 KeyUsage BIT STRING has invalid unused bit count {unused_bits} (> 7)"
                );
            }
            let last_byte = *bit_str.last().unwrap();
            if unused_bits > 0 && (last_byte & ((1u8 << unused_bits) - 1)) != 0 {
                bail!("leaf X.509 KeyUsage BIT STRING has non-zero unused trailing bits");
            }
            // RFC 5280 Appendix B / ITU-T X.690 §11.2.2: NamedBitList DER encoding MUST strip
            // all trailing 0 bits, so the final content octet is non-zero and its trailing zero
            // count equals the encoded unused-bit count.
            if last_byte == 0 || (last_byte.trailing_zeros() as u8) != unused_bits {
                bail!(
                    "leaf X.509 KeyUsage BIT STRING has non-canonical DER trailing zero bits (RFC 5280 Appendix B)"
                );
            }
            // RFC 5280 §4.2.1.3 / RFC 8446 §4.4.2.2: digitalSignature is bit 0 (MSB 0x80).
            if (bit_str[1] & 0x80) == 0 {
                bail!(
                    "leaf X.509 certificate KeyUsage extension lacks required digitalSignature bit (RFC 8446 §4.4.2.2)"
                );
            }
        }
    }

    Ok(())
}

/// Parses `host` into a `rustls` `ServerName`, using `ServerName::IpAddress` for valid IPv4/IPv6
/// literals and `ServerName::DnsName` for DNS hostnames.
fn parse_server_name(host: &str) -> Result<RustlsServerName<'static>> {
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        return Ok(RustlsServerName::IpAddress(ip.into()));
    }
    let dns = RustlsDnsName::try_from(host.to_string())
        .map_err(|e| anyhow!("invalid DNS name or IP address {host}: {e}"))?;
    Ok(RustlsServerName::DnsName(dns))
}

#[allow(deprecated)]
fn x509_ring_provider() -> Arc<tokio_rustls::rustls::crypto::CryptoProvider> {
    Arc::new(rustls_ring::default_provider())
}

fn mozilla_cert_verifier() -> Result<&'static Arc<WebPkiServerVerifier>> {
    static VERIFIER: OnceLock<std::result::Result<Arc<WebPkiServerVerifier>, String>> =
        OnceLock::new();
    let res = VERIFIER.get_or_init(|| {
        let mut roots = RustlsRootCertStore::empty();
        let mozilla = TlsnRootCertStore::mozilla();
        let (added, _ignored) = roots.add_parsable_certificates(
            mozilla
                .roots
                .into_iter()
                .map(|c| RustlsCertificateDer::from(c.0)),
        );
        if added == 0 {
            return Err("failed to load Mozilla root certificates".to_string());
        }
        WebPkiServerVerifier::builder_with_provider(Arc::new(roots), x509_ring_provider())
            .build()
            .map_err(|e| format!("failed to build WebPkiServerVerifier: {e}"))
    });
    res.as_ref().map_err(|e| anyhow!("{e}"))
}

fn verify_server_cert_with_verifier(
    verifier: &dyn RustlsServerCertVerifier,
    host: &str,
    chain: &[Vec<u8>],
    now_unix: u64,
) -> Result<()> {
    if chain.is_empty() {
        bail!("server sent empty certificate chain");
    }
    let end_entity = RustlsCertificateDer::from(chain[0].as_slice());
    let inters: Vec<RustlsCertificateDer<'_>> = chain[1..]
        .iter()
        .map(|c| RustlsCertificateDer::from(c.as_slice()))
        .collect();
    let server_name = parse_server_name(host)?;
    let now = UnixTime::since_unix_epoch(Duration::from_secs(now_unix));
    verifier
        .verify_server_cert(&end_entity, &inters, &server_name, &[], now)
        .map_err(|e| anyhow!("X.509 cert verification failed for {host}: {e}"))?;
    Ok(())
}

/// Parses a TLS 1.3 `Certificate` message (`0x0b`) into DER certificates `[leaf, intermediate...]`,
/// validating each `CertificateEntry`'s extension vector against RFC 8446 §4.2 framing,
/// uniqueness, message placement (`CT`), and ClientHello offer correspondence.
fn parse_tls13_certificates(msg: &[u8], offered_exts: &HashSet<u16>) -> Result<Vec<Vec<u8>>> {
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
        let ext_end = pos + ext_len;
        let mut seen_entry_exts = HashSet::<u16>::new();
        while pos < ext_end {
            if pos + 4 > ext_end {
                bail!("Certificate entry extension header truncated");
            }
            let etyp = u16::from_be_bytes([b[pos], b[pos + 1]]);
            let elen = u16::from_be_bytes([b[pos + 2], b[pos + 3]]) as usize;
            pos += 4;
            if pos + elen > ext_end {
                bail!("Certificate entry extension 0x{etyp:04x} truncated");
            }
            if !seen_entry_exts.insert(etyp) {
                bail!("Certificate entry contained duplicate extension 0x{etyp:04x}");
            }
            if !offered_exts.contains(&etyp) {
                bail!(
                    "Certificate entry contained unsolicited extension 0x{etyp:04x} not offered in ClientHello (RFC 8446 §4.2)"
                );
            }
            let edata = &b[pos..pos + elen];
            pos += elen;

            match etyp {
                0x0005 => {
                    // Fail closed on stapled OCSP responses until full signature, certificate
                    // identity, freshness, and revocation status verification is implemented
                    // (RFC 6066 §8 / RFC 8446 §4.4.2.1).
                    bail!(
                        "Certificate entry stapled OCSP status_request (0x0005) is unsupported until OCSP validation is implemented (RFC 6066 §8)"
                    );
                }
                0x0012 => {
                    // RFC 6962 §3.3.1: SignedCertificateTimestampList { SerializedSCT sct_list<1..2^16-1>; }.
                    if edata.len() < 2 {
                        bail!("Certificate entry signed_certificate_timestamp (0x0012) too short");
                    }
                    let sct_list_len = u16::from_be_bytes([edata[0], edata[1]]) as usize;
                    if sct_list_len == 0 || 2 + sct_list_len != edata.len() {
                        bail!(
                            "Certificate entry signed_certificate_timestamp (0x0012) list length mismatch"
                        );
                    }
                    let mut spos = 2usize;
                    while spos < edata.len() {
                        if spos + 2 > edata.len() {
                            bail!("Certificate entry SCT item length truncated");
                        }
                        let sct_len = u16::from_be_bytes([edata[spos], edata[spos + 1]]) as usize;
                        spos += 2;
                        if sct_len == 0 || spos + sct_len > edata.len() {
                            bail!("Certificate entry SCT item malformed");
                        }
                        spos += sct_len;
                    }
                }
                other => {
                    bail!(
                        "Certificate entry contained extension 0x{other:04x} not permitted in Certificate (RFC 8446 §4.2)"
                    );
                }
            }
        }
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
    let ch_offers = extract_client_hello_offers(ch_hs)?;
    if enc_records.len() > MAX_SERVER_HANDSHAKE_RECORDS {
        bail!(
            "server handshake flight exceeded maximum record count ({} > {MAX_SERVER_HANDSHAKE_RECORDS})",
            enc_records.len()
        );
    }
    let (s_hs_key, s_hs_iv) = {
        let (k, iv) = derive_key_iv(s_hs_traffic);
        (Zeroizing::new(k), Zeroizing::new(iv))
    };
    let mut hs_bytes = Vec::new();
    let mut scanned_offset: usize = 0;
    let mut seq: u64 = 0;
    let mut saw_finished_record = false;

    for rec in enc_records {
        // RFC 8446 §5: middlebox compatibility ChangeCipherSpec MUST have payload [0x01]
        // and NEVER appear after server Finished; multiple legal CCS records before Finished
        // are ignored within the handshake flight record cap.
        if rec.typ == CONTENT_CHANGE_CIPHER_SPEC {
            if saw_finished_record {
                bail!("unexpected ChangeCipherSpec record after server Finished");
            }
            if rec.payload != [0x01] {
                bail!(
                    "invalid TLS 1.3 ChangeCipherSpec payload: expected 1-byte [0x01], got {} bytes",
                    rec.payload.len()
                );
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
                if advance_complete_finished(&hs_bytes, &mut scanned_offset) {
                    saw_finished_record = true;
                }
            }
            CONTENT_ALERT => bail!("server sent TLS alert during handshake: {pt:?}"),
            other => bail!("unexpected inner content type {other} in server handshake flight"),
        }
    }

    let now_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| anyhow!("system clock before UNIX_EPOCH: {e}"))?
        .as_secs();

    let mut transcript = Vec::new();
    let mut saw_ee = false;
    let mut alpn_bytes: Option<Vec<u8>> = None;
    let mut server_certs_der: Option<Vec<Vec<u8>>> = None;
    let mut verified_cv = false;
    let mut verified_sf = false;

    for msg_res in iter_handshake_messages(&hs_bytes) {
        let (typ, raw_msg) = msg_res?;
        if verified_sf {
            bail!("unexpected handshake message (typ={typ}) after server Finished under handshake keys");
        }
        match typ {
            HS_ENCRYPTED_EXTENSIONS => {
                if saw_ee {
                    bail!("duplicate EncryptedExtensions in server handshake");
                }
                let selected_alpn_bytes =
                    parse_encrypted_extensions_alpn(raw_msg, &ch_offers.extensions)?;
                alpn_bytes = select_verified_alpn(&ch_offers.alpn, selected_alpn_bytes)?;
                saw_ee = true;
                transcript.reserve(ch_hs.len() + sh_hs.len() + hs_bytes.len());
                transcript.extend_from_slice(ch_hs);
                transcript.extend_from_slice(sh_hs);
                transcript.extend_from_slice(raw_msg);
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
                let chain = parse_tls13_certificates(raw_msg, &ch_offers.extensions)?;
                let verifier = mozilla_cert_verifier()?;
                verify_server_cert_with_verifier(verifier.as_ref(), host, &chain, now_unix)?;
                verify_leaf_cert_key_usage_for_tls13(&chain[0])?;
                server_certs_der = Some(chain);
                transcript.extend_from_slice(raw_msg);
            }
            HS_CERTIFICATE_VERIFY => {
                let chain = server_certs_der
                    .as_ref()
                    .ok_or_else(|| anyhow!("CertificateVerify arrived before Certificate"))?;
                if verified_cv {
                    bail!("duplicate CertificateVerify in server handshake");
                }
                let (scheme_u16, sig) = parse_certificate_verify(raw_msg)?;
                if !ch_offers.signature_algorithms.contains(&scheme_u16) {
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
                transcript.extend_from_slice(raw_msg);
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
                transcript.extend_from_slice(raw_msg);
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
    let alpn = alpn_bytes
        .as_deref()
        .map(|b| String::from_utf8_lossy(b).into_owned());

    Ok(VerifiedServerHandshake {
        transcript_ch_sf: transcript,
        h_ch_sf,
        server_certs_der,
        alpn,
        alpn_bytes,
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
    let ch_offers = extract_client_hello_offers(ch_hs)?;
    if enc_records.len() > MAX_SERVER_HANDSHAKE_RECORDS {
        bail!(
            "server handshake flight exceeded maximum record count ({} > {MAX_SERVER_HANDSHAKE_RECORDS})",
            enc_records.len()
        );
    }
    let (s_hs_key, s_hs_iv) = {
        let (k, iv) = derive_key_iv_256(s_hs_traffic);
        (Zeroizing::new(k), Zeroizing::new(iv))
    };
    let mut hs_bytes = Vec::new();
    let mut scanned_offset: usize = 0;
    let mut seq: u64 = 0;
    let mut saw_finished_record = false;

    for rec in enc_records {
        // RFC 8446 §5: middlebox compatibility ChangeCipherSpec MUST have payload [0x01]
        // and NEVER appear after server Finished; multiple legal CCS records before Finished
        // are ignored within the handshake flight record cap.
        if rec.typ == CONTENT_CHANGE_CIPHER_SPEC {
            if saw_finished_record {
                bail!("unexpected ChangeCipherSpec record after server Finished");
            }
            if rec.payload != [0x01] {
                bail!(
                    "invalid TLS 1.3 ChangeCipherSpec payload: expected 1-byte [0x01], got {} bytes",
                    rec.payload.len()
                );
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
                if advance_complete_finished(&hs_bytes, &mut scanned_offset) {
                    saw_finished_record = true;
                }
            }
            CONTENT_ALERT => bail!("server sent TLS alert during handshake: {pt:?}"),
            other => bail!("unexpected inner content type {other} in server handshake flight"),
        }
    }

    let now_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| anyhow!("system clock before UNIX_EPOCH: {e}"))?
        .as_secs();

    let mut transcript = Vec::new();
    let mut saw_ee = false;
    let mut alpn_bytes: Option<Vec<u8>> = None;
    let mut server_certs_der: Option<Vec<Vec<u8>>> = None;
    let mut verified_cv = false;
    let mut verified_sf = false;

    for msg_res in iter_handshake_messages(&hs_bytes) {
        let (typ, raw_msg) = msg_res?;
        if verified_sf {
            bail!("unexpected handshake message (typ={typ}) after server Finished under handshake keys");
        }
        match typ {
            HS_ENCRYPTED_EXTENSIONS => {
                if saw_ee {
                    bail!("duplicate EncryptedExtensions in server handshake");
                }
                let selected_alpn_bytes =
                    parse_encrypted_extensions_alpn(raw_msg, &ch_offers.extensions)?;
                alpn_bytes = select_verified_alpn(&ch_offers.alpn, selected_alpn_bytes)?;
                saw_ee = true;
                transcript.reserve(ch_hs.len() + sh_hs.len() + hs_bytes.len());
                transcript.extend_from_slice(ch_hs);
                transcript.extend_from_slice(sh_hs);
                transcript.extend_from_slice(raw_msg);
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
                let chain = parse_tls13_certificates(raw_msg, &ch_offers.extensions)?;
                let verifier = mozilla_cert_verifier()?;
                verify_server_cert_with_verifier(verifier.as_ref(), host, &chain, now_unix)?;
                verify_leaf_cert_key_usage_for_tls13(&chain[0])?;
                server_certs_der = Some(chain);
                transcript.extend_from_slice(raw_msg);
            }
            HS_CERTIFICATE_VERIFY => {
                let chain = server_certs_der
                    .as_ref()
                    .ok_or_else(|| anyhow!("CertificateVerify arrived before Certificate"))?;
                if verified_cv {
                    bail!("duplicate CertificateVerify in server handshake");
                }
                let (scheme_u16, sig) = parse_certificate_verify(raw_msg)?;
                if !ch_offers.signature_algorithms.contains(&scheme_u16) {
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
                transcript.extend_from_slice(raw_msg);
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
                transcript.extend_from_slice(raw_msg);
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
    let alpn = alpn_bytes
        .as_deref()
        .map(|b| String::from_utf8_lossy(b).into_owned());

    Ok(VerifiedServerHandshake384 {
        transcript_ch_sf: transcript,
        h_ch_sf,
        server_certs_der,
        alpn,
        alpn_bytes,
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

/// Validates RFC 8446 §5.1 / §5.4 inner TLS 1.3 record content-type & payload-length invariants:
/// - Plaintext length MUST NOT exceed `MAX_TLS_PLAINTEXT` (`16384`).
/// - Inner content type MUST be `CONTENT_ALERT` (`21`), `CONTENT_HANDSHAKE` (`22`), or
///   `CONTENT_APPLICATION_DATA` (`23`) (encrypted CCS `20` and unknown types are rejected).
/// - `CONTENT_ALERT` (`21`) MUST carry an exact 2-byte `Alert` (`level || description`).
/// - `CONTENT_HANDSHAKE` (`22`) MUST NOT be empty.
fn validate_tls13_inner_plaintext(inner_type: u8, plaintext_len: usize) -> Result<()> {
    if plaintext_len > MAX_TLS_PLAINTEXT {
        bail!(
            "TLS 1.3 plaintext ({plaintext_len} bytes) exceeds maximum {MAX_TLS_PLAINTEXT} bytes"
        );
    }
    match inner_type {
        CONTENT_ALERT => {
            if plaintext_len != 2 {
                bail!(
                    "TLS 1.3 Alert inner record must be exactly 2 bytes, got {plaintext_len} bytes (RFC 8446 §5.1)"
                );
            }
        }
        CONTENT_HANDSHAKE => {
            if plaintext_len == 0 {
                bail!(
                    "empty TLS 1.3 inner record is forbidden for content type {inner_type} (RFC 8446 §5.1)"
                );
            }
        }
        CONTENT_APPLICATION_DATA => {}
        other => {
            bail!("invalid TLS 1.3 inner record content type 0x{other:02x} (RFC 8446 §5)");
        }
    }
    Ok(())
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
    validate_tls13_inner_plaintext(inner_type, plaintext.len())?;
    let total_len = plaintext.len() + 1 + 16;
    let aad = tls13_record_aad(total_len);
    let nonce = gcm_nonce(iv, seq);
    let mut buf = Vec::with_capacity(total_len);
    buf.extend_from_slice(plaintext);
    buf.push(inner_type);
    let cipher = ZeroizeRawGuard::new(Aes128Gcm::new(key.into()));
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
    validate_app_record_bounds(rec)?;
    let aad = rec.try_header()?;
    let nonce = gcm_nonce(iv, seq);
    let ct_len = rec.payload.len() - 16;
    let mut pt = Zeroizing::new(rec.payload[..ct_len].to_vec());
    let tag = &rec.payload[ct_len..];
    let cipher = ZeroizeRawGuard::new(Aes128Gcm::new(key.into()));
    cipher
        .decrypt_in_place_detached((&nonce).into(), &aad, pt.as_mut_slice(), tag.into())
        .map_err(|_| anyhow!("TLS 1.3 AES-128-GCM tag verification failed at seq={seq}"))?;
    if pt.len() > MAX_TLS_PLAINTEXT + 1 {
        bail!(
            "decrypted TLS 1.3 inner plaintext ({} bytes) exceeds maximum {} bytes (RFC 8446 §5.4)",
            pt.len(),
            MAX_TLS_PLAINTEXT + 1
        );
    }
    // Strip trailing zero padding per RFC 8446 §5.4 to locate the inner ContentType byte.
    while pt.last() == Some(&0) {
        pt.pop();
    }
    let inner_type = match pt.last_mut() {
        Some(last) => {
            let ty = *last;
            *last = 0;
            pt.pop();
            ty
        }
        None => {
            bail!("TLS 1.3 record contained only zero padding (no inner content type)");
        }
    };
    validate_tls13_inner_plaintext(inner_type, pt.len())?;
    Ok((inner_type, std::mem::take(&mut *pt)))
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
    validate_tls13_inner_plaintext(inner_type, plaintext.len())?;
    let total_len = plaintext.len() + 1 + 16;
    let aad = tls13_record_aad(total_len);
    let nonce = gcm_nonce(iv, seq);
    let mut buf = Vec::with_capacity(total_len);
    buf.extend_from_slice(plaintext);
    buf.push(inner_type);
    let cipher = ZeroizeRawGuard::new(Aes256Gcm::new(key.into()));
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
    validate_app_record_bounds(rec)?;
    let aad = rec.try_header()?;
    let nonce = gcm_nonce(iv, seq);
    let ct_len = rec.payload.len() - 16;
    let mut pt = Zeroizing::new(rec.payload[..ct_len].to_vec());
    let tag = &rec.payload[ct_len..];
    let cipher = ZeroizeRawGuard::new(Aes256Gcm::new(key.into()));
    cipher
        .decrypt_in_place_detached((&nonce).into(), &aad, pt.as_mut_slice(), tag.into())
        .map_err(|_| anyhow!("TLS 1.3 AES-256-GCM tag verification failed at seq={seq}"))?;
    if pt.len() > MAX_TLS_PLAINTEXT + 1 {
        bail!(
            "decrypted TLS 1.3 inner plaintext ({} bytes) exceeds maximum {} bytes (RFC 8446 §5.4)",
            pt.len(),
            MAX_TLS_PLAINTEXT + 1
        );
    }
    // Strip trailing zero padding per RFC 8446 §5.4 to locate the inner ContentType byte.
    while pt.last() == Some(&0) {
        pt.pop();
    }
    let inner_type = match pt.last_mut() {
        Some(last) => {
            let ty = *last;
            *last = 0;
            pt.pop();
            ty
        }
        None => {
            bail!("TLS 1.3 record contained only zero padding (no inner content type)");
        }
    };
    validate_tls13_inner_plaintext(inner_type, pt.len())?;
    Ok((inner_type, std::mem::take(&mut *pt)))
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
                        0x00, 0x04, // 2 groups (only groups with offered key shares; no P-256)
                        0x11, 0xec, // X25519MLKEM768
                        0x00, 0x1d, // X25519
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

        // 2. Multiple legal compatibility CCS records ([0x01]) before Finished MUST be accepted
        //    and ignored without incrementing the AEAD record sequence number (RFC 8446 §5).
        let mut ee_then_certreq_256 = vec![
            HS_ENCRYPTED_EXTENSIONS, 0x00, 0x00, 0x02, 0x00, 0x00,
            HS_CERTIFICATE_REQUEST, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00,
        ];
        ee_then_certreq_256.extend_from_slice(&[HS_FINISHED, 0x00, 0x00, 32]);
        ee_then_certreq_256.extend_from_slice(&[0u8; 32]);
        let enc_ee_cr_256 =
            encrypt_tls13_record(&k256, &iv256, 0, CONTENT_HANDSHAKE, &ee_then_certreq_256)
                .unwrap();
        let err_multi_ccs_256 = decrypt_and_verify_server_handshake(
            "example.com",
            &ch_hs,
            b"",
            &[ccs_valid.clone(), ccs_valid.clone(), enc_ee_cr_256],
            &s_hs_256,
        )
        .unwrap_err();
        assert!(
            err_multi_ccs_256
                .to_string()
                .contains("HS_CERTIFICATE_REQUEST unsupported"),
            "multiple legal CCS records before Finished must be skipped cleanly (SHA-256), got: {err_multi_ccs_256}"
        );

        let mut ee_then_certreq_384 = vec![
            HS_ENCRYPTED_EXTENSIONS, 0x00, 0x00, 0x02, 0x00, 0x00,
            HS_CERTIFICATE_REQUEST, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00,
        ];
        ee_then_certreq_384.extend_from_slice(&[HS_FINISHED, 0x00, 0x00, 48]);
        ee_then_certreq_384.extend_from_slice(&[0u8; 48]);
        let enc_ee_cr_384 =
            encrypt_tls13_record_256(&k384, &iv384, 0, CONTENT_HANDSHAKE, &ee_then_certreq_384)
                .unwrap();
        let err_multi_ccs_384 = decrypt_and_verify_server_handshake_384(
            "example.com",
            &ch_hs,
            b"",
            &[ccs_valid.clone(), ccs_valid.clone(), enc_ee_cr_384],
            &s_hs_384,
        )
        .unwrap_err();
        assert!(
            err_multi_ccs_384
                .to_string()
                .contains("HS_CERTIFICATE_REQUEST unsupported"),
            "multiple legal CCS records before Finished must be skipped cleanly (SHA-384), got: {err_multi_ccs_384}"
        );

        // Exceeding the handshake flight total record cap MUST still be rejected.
        let too_many_ccs = vec![ccs_valid.clone(); MAX_SERVER_HANDSHAKE_RECORDS + 1];
        assert!(
            decrypt_and_verify_server_handshake("example.com", &ch_hs, b"", &too_many_ccs, &s_hs_256)
                .unwrap_err()
                .to_string()
                .contains("maximum record count")
        );
        assert!(
            decrypt_and_verify_server_handshake_384(
                "example.com",
                &ch_hs,
                b"",
                &too_many_ccs,
                &s_hs_384
            )
            .unwrap_err()
            .to_string()
            .contains("maximum record count")
        );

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

        // Empty Handshake / malformed Alert inner records MUST be rejected on BOTH encrypt and decrypt.
        assert!(encrypt_tls13_record(&key16, &iv, 1, CONTENT_HANDSHAKE, b"").is_err());
        assert!(encrypt_tls13_record_256(&key32, &iv, 1, CONTENT_HANDSHAKE, b"").is_err());
        assert!(encrypt_tls13_record(&key16, &iv, 1, CONTENT_ALERT, b"").is_err());
        assert!(encrypt_tls13_record_256(&key32, &iv, 1, CONTENT_ALERT, b"").is_err());

        let raw_enc_128 = |seq: u64, inner: &[u8]| -> RawRecord {
            let aad = tls13_record_aad(inner.len() + 16);
            let nonce = gcm_nonce(&iv, seq);
            let mut buf = inner.to_vec();
            let tag = Aes128Gcm::new((&key16).into())
                .encrypt_in_place_detached((&nonce).into(), &aad, &mut buf)
                .unwrap();
            buf.extend_from_slice(tag.as_slice());
            RawRecord {
                typ: CONTENT_APPLICATION_DATA,
                version: [0x03, 0x03],
                payload: buf,
            }
        };
        let raw_enc_256 = |seq: u64, inner: &[u8]| -> RawRecord {
            let aad = tls13_record_aad(inner.len() + 16);
            let nonce = gcm_nonce(&iv, seq);
            let mut buf = inner.to_vec();
            let tag = Aes256Gcm::new((&key32).into())
                .encrypt_in_place_detached((&nonce).into(), &aad, &mut buf)
                .unwrap();
            buf.extend_from_slice(tag.as_slice());
            RawRecord {
                typ: CONTENT_APPLICATION_DATA,
                version: [0x03, 0x03],
                payload: buf,
            }
        };
        let empty_hs = raw_enc_128(1, &[CONTENT_HANDSHAKE]);
        let empty_alert = raw_enc_256(1, &[CONTENT_ALERT]);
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
        assert!(parse_tls13_certificates(&bad_cert_msg, &HashSet::new()).is_err());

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
        assert!(parse_encrypted_extensions_alpn(&bad_ee, &HashSet::from([0x0000])).is_err());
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
        let host_253 = format!(
            "{}.{}.{}.{}",
            "a".repeat(63),
            "b".repeat(63),
            "c".repeat(63),
            "d".repeat(61)
        );
        assert_eq!(host_253.len(), 253);
        let pq_share = [0x42u8; 1216];
        let (hs1, _) =
            build_client_hello_x25519(&host_253, &[1u8; 32], &[2u8; 32], &[3u8; 32], &[b"http/1.1"]);
        assert!(hs1.len() <= MAX_TLS_PLAINTEXT);
        let (hs2, _) = build_client_hello_pq_cnsa2(
            &host_253,
            &[1u8; 32],
            &[2u8; 32],
            &pq_share,
            &[3u8; 32],
            &[b"http/1.1"],
            true,
        );
        assert!(hs2.len() <= MAX_TLS_PLAINTEXT);
        let host_255 = "a".repeat(255);
        assert!(
            try_build_client_hello_x25519(&host_255, &[1u8; 32], &[2u8; 32], &[3u8; 32], &[])
                .is_err()
        );
        assert!(
            try_build_client_hello_pq_cnsa2(
                &host_255,
                &[1u8; 32],
                &[2u8; 32],
                &pq_share,
                &[3u8; 32],
                &[],
                true,
            )
            .is_err()
        );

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

    #[tokio::test]
    async fn client_hello_fragments_oversized_alpn_across_handshake_records() {
        let proto = [b'x'; 255];
        let alpn: Vec<&[u8]> = vec![&proto; 70]; // 70 * 256 = 17920 > MAX_TLS_PLAINTEXT (16384)
        let cases = [
            build_client_hello_x25519("example.com", &[1u8; 32], &[2u8; 32], &[3u8; 32], &alpn),
            build_client_hello_pq_cnsa2(
                "example.com",
                &[1u8; 32],
                &[2u8; 32],
                &[0x42u8; 1216],
                &[3u8; 32],
                &alpn,
                true,
            ),
        ];

        for (ch_hs, ch_wire) in cases {
            assert!(ch_hs.len() > MAX_TLS_PLAINTEXT);
            let mut cursor: &[u8] = &ch_wire;
            let mut reassembled = Vec::new();
            let mut rec_count = 0usize;
            while !cursor.is_empty() {
                let rec = RawRecord::read_record(&mut cursor).await.unwrap();
                assert_eq!(rec.typ, CONTENT_HANDSHAKE);
                assert_eq!(
                    rec.version,
                    if rec_count == 0 { [0x03, 0x01] } else { [0x03, 0x03] }
                );
                assert!(rec.payload.len() <= MAX_TLS_PLAINTEXT);
                reassembled.extend_from_slice(&rec.payload);
                rec_count += 1;
            }
            assert!(rec_count >= 2, "expected fragmented ClientHello records");
            assert_eq!(reassembled, ch_hs);
            let offers = extract_client_hello_offers(&ch_hs).unwrap();
            assert_eq!(offers.alpn.len(), 70);
        }
    }

    fn der_tlv(tag: u8, val: &[u8]) -> Vec<u8> {
        let mut out = vec![tag];
        let len = val.len();
        if len < 0x80 {
            out.push(len as u8);
        } else if len <= 0xff {
            out.push(0x81);
            out.push(len as u8);
        } else if len <= 0xffff {
            out.push(0x82);
            out.push((len >> 8) as u8);
            out.push((len & 0xff) as u8);
        } else {
            out.push(0x83);
            out.push((len >> 16) as u8);
            out.push(((len >> 8) & 0xff) as u8);
            out.push((len & 0xff) as u8);
        }
        out.extend_from_slice(val);
        out
    }

    fn build_synthetic_x509_v3_cert(extensions: &[Vec<u8>]) -> Vec<u8> {
        let mut tbs = Vec::new();
        tbs.extend_from_slice(&der_tlv(0xa0, &der_tlv(0x02, &[0x02]))); // v3
        tbs.extend_from_slice(&der_tlv(0x02, &[0x01])); // serialNumber
        tbs.extend_from_slice(&der_tlv(0x30, &[])); // signature
        tbs.extend_from_slice(&der_tlv(0x30, &[])); // issuer
        tbs.extend_from_slice(&der_tlv(0x30, &[])); // validity
        tbs.extend_from_slice(&der_tlv(0x30, &[])); // subject
        tbs.extend_from_slice(&der_tlv(0x30, &[])); // subjectPublicKeyInfo
        if !extensions.is_empty() {
            let mut ext_seq_body = Vec::new();
            for ext in extensions {
                ext_seq_body.extend_from_slice(ext);
            }
            let exts_seq = der_tlv(0x30, &ext_seq_body);
            tbs.extend_from_slice(&der_tlv(0xa3, &exts_seq));
        }
        let mut cert_body = Vec::new();
        cert_body.extend_from_slice(&der_tlv(0x30, &tbs));
        cert_body.extend_from_slice(&der_tlv(0x30, &[])); // signatureAlgorithm
        cert_body.extend_from_slice(&der_tlv(0x03, &[0x00])); // signatureValue
        der_tlv(0x30, &cert_body)
    }

    fn build_key_usage_ext(extn_value_inner: &[u8]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&der_tlv(0x06, &[0x55, 0x1d, 0x0f])); // OID 2.5.29.15
        body.extend_from_slice(&der_tlv(0x01, &[0xff])); // critical = TRUE
        body.extend_from_slice(&der_tlv(0x04, extn_value_inner));
        der_tlv(0x30, &body)
    }

    #[test]
    fn leaf_cert_key_usage_enforcement_for_tls13() {
        use rcgen::{
            BasicConstraints, CertificateParams, CertifiedIssuer, DistinguishedName, DnType,
            ExtendedKeyUsagePurpose, IsCa, KeyPair, KeyUsagePurpose, PKCS_ECDSA_P256_SHA256,
            SanType, date_time_ymd, string::Ia5String,
        };

        let ca_key = KeyPair::generate_for(&PKCS_ECDSA_P256_SHA256).unwrap();
        let mut ca_params = CertificateParams::default();
        ca_params.distinguished_name = DistinguishedName::new();
        ca_params.distinguished_name.push(DnType::CommonName, "Test CA");
        ca_params.is_ca = IsCa::Ca(BasicConstraints::Constrained(0));
        ca_params.key_usages = vec![KeyUsagePurpose::KeyCertSign];
        ca_params.not_before = date_time_ymd(2025, 1, 1);
        ca_params.not_after = date_time_ymd(2035, 1, 1);
        let ca = CertifiedIssuer::self_signed(ca_params, ca_key).unwrap();

        let make_leaf = |key_usages: Vec<KeyUsagePurpose>| -> Vec<u8> {
            let leaf_key = KeyPair::generate_for(&PKCS_ECDSA_P256_SHA256).unwrap();
            let mut p = CertificateParams::default();
            p.distinguished_name = DistinguishedName::new();
            p.distinguished_name.push(DnType::CommonName, "example.com");
            p.subject_alt_names = vec![SanType::DnsName(
                Ia5String::try_from("example.com".to_string()).unwrap(),
            )];
            p.is_ca = IsCa::ExplicitNoCa;
            p.key_usages = key_usages;
            p.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
            p.not_before = date_time_ymd(2025, 1, 1);
            p.not_after = date_time_ymd(2035, 1, 1);
            p.signed_by(&leaf_key, &ca).unwrap().der().as_ref().to_vec()
        };

        // 1. Leaf with KeyUsage = digitalSignature -> ACCEPTED.
        let leaf_ds = make_leaf(vec![KeyUsagePurpose::DigitalSignature]);
        verify_leaf_cert_key_usage_for_tls13(&leaf_ds).unwrap();

        // 2. Leaf with KeyUsage = keyEncipherment only (NO digitalSignature) -> REJECTED.
        let leaf_ke_only = make_leaf(vec![KeyUsagePurpose::KeyEncipherment]);
        let err = verify_leaf_cert_key_usage_for_tls13(&leaf_ke_only).unwrap_err();
        assert!(
            err.to_string().contains("digitalSignature"),
            "unexpected error: {err}"
        );

        // Confirm rustls-webpki 0.103.17 itself accepts leaf_ke_only against the CA,
        // proving verify_leaf_cert_key_usage_for_tls13 closes this exact gap.
        let mut roots = RustlsRootCertStore::empty();
        roots
            .add(RustlsCertificateDer::from(ca.der().as_ref().to_vec()))
            .unwrap();
        let test_verifier = WebPkiServerVerifier::builder_with_provider(
            Arc::new(roots),
            x509_ring_provider(),
        )
        .build()
        .unwrap();
        let now_2026 = 1_780_000_000u64; // within 2025..2035
        verify_server_cert_with_verifier(
            test_verifier.as_ref(),
            "example.com",
            &[leaf_ke_only],
            now_2026,
        )
        .unwrap();

        // 3. Leaf with absent KeyUsage extension -> ACCEPTED per RFC 8446 §4.4.2.2.
        let leaf_no_ku = make_leaf(vec![]);
        verify_leaf_cert_key_usage_for_tls13(&leaf_no_ku).unwrap();
        // Also test synthetic cert with no extensions at all.
        let synth_no_exts = build_synthetic_x509_v3_cert(&[]);
        verify_leaf_cert_key_usage_for_tls13(&synth_no_exts).unwrap();

        // 4. Duplicate KeyUsage extensions -> REJECTED.
        let ku_ds_ext = build_key_usage_ext(&der_tlv(0x03, &[0x07, 0x80]));
        let synth_valid = build_synthetic_x509_v3_cert(&[ku_ds_ext.clone()]);
        verify_leaf_cert_key_usage_for_tls13(&synth_valid).unwrap();
        let synth_dup = build_synthetic_x509_v3_cert(&[ku_ds_ext.clone(), ku_ds_ext]);
        assert!(
            verify_leaf_cert_key_usage_for_tls13(&synth_dup)
                .unwrap_err()
                .to_string()
                .contains("duplicate KeyUsage")
        );

        // 5. Malformed KeyUsage BIT STRINGs (empty, unused_bits > 7, non-zero unused bits) -> REJECTED.
        let empty_bs = build_synthetic_x509_v3_cert(&[build_key_usage_ext(&der_tlv(0x03, &[0x00]))]);
        assert!(verify_leaf_cert_key_usage_for_tls13(&empty_bs).is_err());

        let bad_unused_gt7 =
            build_synthetic_x509_v3_cert(&[build_key_usage_ext(&der_tlv(0x03, &[0x08, 0x80]))]);
        assert!(verify_leaf_cert_key_usage_for_tls13(&bad_unused_gt7).is_err());

        let bad_unused_nonzero =
            build_synthetic_x509_v3_cert(&[build_key_usage_ext(&der_tlv(0x03, &[0x07, 0x81]))]);
        assert!(verify_leaf_cert_key_usage_for_tls13(&bad_unused_nonzero).is_err());
    }

    #[test]
    fn decrypt_enforces_inner_plaintext_limit_before_stripping_padding() {
        let key16 = [0x11u8; 16];
        let key32 = [0x22u8; 32];
        let iv = [0x33u8; 12];

        let encrypt_raw_128 = |seq: u64, inner: &[u8]| -> RawRecord {
            let total_len = inner.len() + 16;
            let aad = tls13_record_aad(total_len);
            let nonce = gcm_nonce(&iv, seq);
            let mut buf = inner.to_vec();
            let cipher = Aes128Gcm::new((&key16).into());
            let tag = cipher
                .encrypt_in_place_detached((&nonce).into(), &aad, &mut buf)
                .unwrap();
            buf.extend_from_slice(tag.as_slice());
            RawRecord {
                typ: CONTENT_APPLICATION_DATA,
                version: [0x03, 0x03],
                payload: buf,
            }
        };

        let encrypt_raw_256 = |seq: u64, inner: &[u8]| -> RawRecord {
            let total_len = inner.len() + 16;
            let aad = tls13_record_aad(total_len);
            let nonce = gcm_nonce(&iv, seq);
            let mut buf = inner.to_vec();
            let cipher = Aes256Gcm::new((&key32).into());
            let tag = cipher
                .encrypt_in_place_detached((&nonce).into(), &aad, &mut buf)
                .unwrap();
            buf.extend_from_slice(tag.as_slice());
            RawRecord {
                typ: CONTENT_APPLICATION_DATA,
                version: [0x03, 0x03],
                payload: buf,
            }
        };

        // 1. Exact maximum inner plaintext (`16384` content + `1` type = `16385`) -> ACCEPTED.
        let mut max_unpadded = vec![0x41u8; MAX_TLS_PLAINTEXT];
        max_unpadded.push(CONTENT_APPLICATION_DATA);
        assert_eq!(max_unpadded.len(), MAX_TLS_PLAINTEXT + 1);
        let (_, pt16) =
            decrypt_tls13_record(&key16, &iv, 0, &encrypt_raw_128(0, &max_unpadded)).unwrap();
        assert_eq!(pt16.len(), MAX_TLS_PLAINTEXT);
        let (_, pt32) =
            decrypt_tls13_record_256(&key32, &iv, 0, &encrypt_raw_256(0, &max_unpadded)).unwrap();
        assert_eq!(pt32.len(), MAX_TLS_PLAINTEXT);

        // 2. Padded inner plaintext at exact limit (`16380` + `1` type + `4` zeros = `16385`) -> ACCEPTED.
        let mut max_padded = vec![0x42u8; MAX_TLS_PLAINTEXT - 4];
        max_padded.push(CONTENT_APPLICATION_DATA);
        max_padded.extend_from_slice(&[0u8; 4]);
        assert_eq!(max_padded.len(), MAX_TLS_PLAINTEXT + 1);
        let (_, pt16p) =
            decrypt_tls13_record(&key16, &iv, 1, &encrypt_raw_128(1, &max_padded)).unwrap();
        assert_eq!(pt16p.len(), MAX_TLS_PLAINTEXT - 4);
        let (_, pt32p) =
            decrypt_tls13_record_256(&key32, &iv, 1, &encrypt_raw_256(1, &max_padded)).unwrap();
        assert_eq!(pt32p.len(), MAX_TLS_PLAINTEXT - 4);

        // 3. Over-limit inner plaintext due to zero padding (`16384` + `1` type + `1` zero = `16386`,
        //    outer payload `16402 <= MAX_TLS_CIPHERTEXT`) -> MUST BE REJECTED before stripping padding!
        let mut over_padded = vec![0x43u8; MAX_TLS_PLAINTEXT];
        over_padded.push(CONTENT_APPLICATION_DATA);
        over_padded.push(0x00);
        assert_eq!(over_padded.len(), MAX_TLS_PLAINTEXT + 2);
        let rec16_over = encrypt_raw_128(2, &over_padded);
        let rec32_over = encrypt_raw_256(2, &over_padded);
        assert!(rec16_over.payload.len() <= MAX_TLS_CIPHERTEXT);

        let err16 = decrypt_tls13_record(&key16, &iv, 2, &rec16_over).unwrap_err();
        assert!(err16.to_string().contains("inner plaintext"));
        let err32 = decrypt_tls13_record_256(&key32, &iv, 2, &rec32_over).unwrap_err();
        assert!(err32.to_string().contains("inner plaintext"));
    }

    #[tokio::test]
    async fn raw_record_reader_enforces_plaintext_vs_ciphertext_limits() {
        let make_wire = |typ: u8, len: usize| -> Vec<u8> {
            let mut w = Vec::with_capacity(5 + len);
            w.push(typ);
            w.extend_from_slice(&[0x03, 0x03]);
            w.extend_from_slice(&(len as u16).to_be_bytes());
            w.resize(5 + len, 0xaa);
            w
        };

        // Plaintext Handshake record at exact MAX_TLS_PLAINTEXT (16384) -> OK.
        let hs_ok = make_wire(CONTENT_HANDSHAKE, MAX_TLS_PLAINTEXT);
        let mut s: &[u8] = &hs_ok;
        assert_eq!(
            RawRecord::read_record(&mut s).await.unwrap().payload.len(),
            MAX_TLS_PLAINTEXT
        );

        // Plaintext Handshake / Alert record at MAX_TLS_PLAINTEXT + 1 (16385) -> REJECTED.
        let hs_over = make_wire(CONTENT_HANDSHAKE, MAX_TLS_PLAINTEXT + 1);
        let mut s: &[u8] = &hs_over;
        assert!(RawRecord::read_record(&mut s).await.is_err());

        let alert_over = make_wire(CONTENT_ALERT, MAX_TLS_PLAINTEXT + 1);
        let mut s: &[u8] = &alert_over;
        assert!(RawRecord::read_record(&mut s).await.is_err());

        // Ciphertext ApplicationData record at exact MAX_TLS_CIPHERTEXT (16640) -> OK.
        let app_ok = make_wire(CONTENT_APPLICATION_DATA, MAX_TLS_CIPHERTEXT);
        let mut s: &[u8] = &app_ok;
        assert_eq!(
            RawRecord::read_record(&mut s).await.unwrap().payload.len(),
            MAX_TLS_CIPHERTEXT
        );

        // Ciphertext ApplicationData record at MAX_TLS_CIPHERTEXT + 1 (16641) -> REJECTED.
        let app_over = make_wire(CONTENT_APPLICATION_DATA, MAX_TLS_CIPHERTEXT + 1);
        let mut s: &[u8] = &app_over;
        assert!(RawRecord::read_record(&mut s).await.is_err());
    }

    #[test]
    fn server_name_supports_ip_literals_and_alpn_raw_bytes_checked_before_utf8() {
        use rcgen::{
            BasicConstraints, CertificateParams, CertifiedIssuer, DistinguishedName, DnType,
            ExtendedKeyUsagePurpose, IsCa, KeyPair, KeyUsagePurpose, PKCS_ECDSA_P256_SHA256,
            SanType, date_time_ymd,
        };
        use std::net::IpAddr;

        // 1. parse_server_name maps IPv4/IPv6 literals to ServerName::IpAddress and DNS to DnsName.
        assert!(matches!(
            parse_server_name("127.0.0.1").unwrap(),
            RustlsServerName::IpAddress(_)
        ));
        assert!(matches!(
            parse_server_name("2001:db8::1").unwrap(),
            RustlsServerName::IpAddress(_)
        ));
        assert!(matches!(
            parse_server_name("api.openai.com").unwrap(),
            RustlsServerName::DnsName(_)
        ));
        assert!(mozilla_cert_verifier().is_ok());

        // Verify real IP-SAN leaf certificate against test CA for both IPv4 and IPv6 literals.
        let ca_key = KeyPair::generate_for(&PKCS_ECDSA_P256_SHA256).unwrap();
        let mut ca_params = CertificateParams::default();
        ca_params.distinguished_name = DistinguishedName::new();
        ca_params.distinguished_name.push(DnType::CommonName, "IP Test CA");
        ca_params.is_ca = IsCa::Ca(BasicConstraints::Constrained(0));
        ca_params.key_usages = vec![KeyUsagePurpose::KeyCertSign];
        ca_params.not_before = date_time_ymd(2025, 1, 1);
        ca_params.not_after = date_time_ymd(2035, 1, 1);
        let ca = CertifiedIssuer::self_signed(ca_params, ca_key).unwrap();

        let leaf_key = KeyPair::generate_for(&PKCS_ECDSA_P256_SHA256).unwrap();
        let mut lp = CertificateParams::default();
        lp.distinguished_name = DistinguishedName::new();
        lp.distinguished_name.push(DnType::CommonName, "127.0.0.1");
        lp.subject_alt_names = vec![
            SanType::IpAddress("127.0.0.1".parse::<IpAddr>().unwrap()),
            SanType::IpAddress("2001:db8::1".parse::<IpAddr>().unwrap()),
        ];
        lp.is_ca = IsCa::ExplicitNoCa;
        lp.key_usages = vec![KeyUsagePurpose::DigitalSignature];
        lp.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
        lp.not_before = date_time_ymd(2025, 1, 1);
        lp.not_after = date_time_ymd(2035, 1, 1);
        let leaf_der = lp.signed_by(&leaf_key, &ca).unwrap().der().as_ref().to_vec();

        let mut roots = RustlsRootCertStore::empty();
        roots
            .add(RustlsCertificateDer::from(ca.der().as_ref().to_vec()))
            .unwrap();
        let verifier = WebPkiServerVerifier::builder_with_provider(
            Arc::new(roots),
            x509_ring_provider(),
        )
        .build()
        .unwrap();
        let now_2026 = 1_780_000_000u64;
        verify_server_cert_with_verifier(verifier.as_ref(), "127.0.0.1", &[leaf_der.clone()], now_2026)
            .unwrap();
        verify_server_cert_with_verifier(verifier.as_ref(), "2001:db8::1", &[leaf_der.clone()], now_2026)
            .unwrap();
        verify_leaf_cert_key_usage_for_tls13(&leaf_der).unwrap();
        assert!(
            verify_server_cert_with_verifier(verifier.as_ref(), "10.0.0.1", &[leaf_der], now_2026)
                .is_err()
        );

        // 2. ALPN carried as raw bytes during parsing & membership comparison before UTF-8 conversion.
        let non_utf8_proto: &[u8] = &[0xff, 0xfe];
        let mut alpn_ext = Vec::new();
        alpn_ext.extend_from_slice(&((1 + non_utf8_proto.len()) as u16).to_be_bytes());
        alpn_ext.push(non_utf8_proto.len() as u8);
        alpn_ext.extend_from_slice(non_utf8_proto);
        let mut ee_exts = Vec::new();
        push_ext(&mut ee_exts, 0x0010, &alpn_ext);
        let mut ee_msg = vec![
            HS_ENCRYPTED_EXTENSIONS,
            0x00,
            0x00,
            (2 + ee_exts.len()) as u8,
        ];
        ee_msg.extend_from_slice(&(ee_exts.len() as u16).to_be_bytes());
        ee_msg.extend_from_slice(&ee_exts);

        // Parser preserves raw bytes without rejecting non-UTF-8 early.
        let parsed = parse_encrypted_extensions_alpn(&ee_msg, &HashSet::from([0x0010])).unwrap();
        assert_eq!(parsed.as_deref(), Some(non_utf8_proto));

        // Unoffered non-UTF-8 protocol fails offer membership check FIRST (not UTF-8 check).
        let unoffered_err =
            select_verified_alpn(&[b"http/1.1".to_vec()], parsed.clone()).unwrap_err();
        assert!(
            unoffered_err.to_string().contains("unoffered ALPN"),
            "expected unoffered ALPN error, got: {unoffered_err}"
        );

        // Offered non-UTF-8 RFC 7301 protocol passes membership check and is preserved as raw bytes!
        assert_eq!(
            select_verified_alpn(&[non_utf8_proto.to_vec()], parsed)
                .unwrap()
                .as_deref(),
            Some(non_utf8_proto)
        );

        // Offered UTF-8 protocol alongside non-UTF-8 offer succeeds.
        assert_eq!(
            select_verified_alpn(
                &[non_utf8_proto.to_vec(), b"http/1.1".to_vec()],
                Some(b"http/1.1".to_vec())
            )
            .unwrap()
            .as_deref(),
            Some(b"http/1.1".as_slice())
        );
    }

    #[test]
    fn encrypted_extensions_and_certificate_extensions_strict_rfc8446_validation() {
        let make_ee = |exts: &[u8]| -> Vec<u8> {
            let body_len = 2 + exts.len();
            let mut msg = vec![
                HS_ENCRYPTED_EXTENSIONS,
                ((body_len >> 16) & 0xff) as u8,
                ((body_len >> 8) & 0xff) as u8,
                (body_len & 0xff) as u8,
            ];
            msg.extend_from_slice(&(exts.len() as u16).to_be_bytes());
            msg.extend_from_slice(exts);
            msg
        };
        let make_cert_msg = |entry_exts: &[u8]| -> Vec<u8> {
            let cert_der = [0x30u8, 0x03, 0x01, 0x01, 0xff];
            let list_len = 3 + cert_der.len() + 2 + entry_exts.len();
            let body_len = 1 + 3 + list_len;
            let mut msg = vec![
                HS_CERTIFICATE,
                ((body_len >> 16) & 0xff) as u8,
                ((body_len >> 8) & 0xff) as u8,
                (body_len & 0xff) as u8,
                0x00, // empty certificate_request_context
                ((list_len >> 16) & 0xff) as u8,
                ((list_len >> 8) & 0xff) as u8,
                (list_len & 0xff) as u8,
                0x00,
                0x00,
                cert_der.len() as u8,
            ];
            msg.extend_from_slice(&cert_der);
            msg.extend_from_slice(&(entry_exts.len() as u16).to_be_bytes());
            msg.extend_from_slice(entry_exts);
            msg
        };

        let std_ch_exts: HashSet<u16> =
            HashSet::from([0x0000, 0x000a, 0x000b, 0x000d, 0x0010, 0x0017, 0x002b, 0x002d, 0x0033]);

        // 1. Valid EE with offered server_name (empty), supported_groups, and ALPN -> ACCEPTED.
        let mut valid_ee_exts = Vec::new();
        push_ext(&mut valid_ee_exts, 0x0000, &[]);
        push_ext(
            &mut valid_ee_exts,
            0x000a,
            &[0x00, 0x04, 0x11, 0xec, 0x00, 0x1d],
        );
        push_ext(
            &mut valid_ee_exts,
            0x0010,
            &[0x00, 0x09, 0x08, b'h', b't', b't', b'p', b'/', b'1', b'.', b'1'],
        );
        let parsed_alpn =
            parse_encrypted_extensions_alpn(&make_ee(&valid_ee_exts), &std_ch_exts).unwrap();
        assert_eq!(parsed_alpn.as_deref(), Some(b"http/1.1".as_slice()));

        // 2. Unsolicited EE extension (e.g. server_name not offered for IP literal, or unknown 0xdead) -> REJECTED.
        let mut no_sni_exts = std_ch_exts.clone();
        no_sni_exts.remove(&0x0000);
        let mut sni_only = Vec::new();
        push_ext(&mut sni_only, 0x0000, &[]);
        let err_unsol_sni =
            parse_encrypted_extensions_alpn(&make_ee(&sni_only), &no_sni_exts).unwrap_err();
        assert!(err_unsol_sni.to_string().contains("unsolicited"));

        let mut unknown_ee = Vec::new();
        push_ext(&mut unknown_ee, 0xdead, &[0x01]);
        let err_unsol_unk =
            parse_encrypted_extensions_alpn(&make_ee(&unknown_ee), &std_ch_exts).unwrap_err();
        assert!(err_unsol_unk.to_string().contains("unsolicited"));

        // 3. Misplaced extension in EE even when offered in ClientHello (key_share, supported_versions,
        //    signature_algorithms, extended_master_secret, status_request) -> REJECTED.
        for (misplaced_typ, payload) in [
            (0x0033u16, &[0x00u8, 0x1d, 0x00, 0x00][..]),
            (0x002b, &[0x03u8, 0x04][..]),
            (0x000d, &[0x00u8, 0x02, 0x04, 0x03][..]),
            (0x0017, &b""[..]),
        ] {
            let mut misplaced = Vec::new();
            push_ext(&mut misplaced, misplaced_typ, payload);
            let err =
                parse_encrypted_extensions_alpn(&make_ee(&misplaced), &std_ch_exts).unwrap_err();
            assert!(
                err.to_string().contains("not permitted in EncryptedExtensions"),
                "expected misplaced error for 0x{misplaced_typ:04x}, got: {err}"
            );
        }

        // 4. Malformed server_name (non-empty) and malformed supported_groups in EE -> REJECTED.
        let mut bad_sni = Vec::new();
        push_ext(&mut bad_sni, 0x0000, &[0x00]);
        assert!(parse_encrypted_extensions_alpn(&make_ee(&bad_sni), &std_ch_exts).is_err());

        let mut bad_sg = Vec::new();
        push_ext(&mut bad_sg, 0x000a, &[0x00, 0x03, 0x00, 0x1d, 0x00]);
        assert!(parse_encrypted_extensions_alpn(&make_ee(&bad_sg), &std_ch_exts).is_err());

        // 5. Certificate with empty entry extensions -> ACCEPTED.
        let certs_empty = parse_tls13_certificates(&make_cert_msg(&[]), &std_ch_exts).unwrap();
        assert_eq!(certs_empty.len(), 1);

        // 6. Certificate with unsolicited status_request / SCT when NOT offered -> REJECTED.
        let valid_ocsp_data = [0x01u8, 0x00, 0x00, 0x03, 0x30, 0x01, 0x00];
        let valid_sct_data = [0x00u8, 0x05, 0x00, 0x03, 0x01, 0x02, 0x03];
        let mut ocsp_ext = Vec::new();
        push_ext(&mut ocsp_ext, 0x0005, &valid_ocsp_data);
        assert!(
            parse_tls13_certificates(&make_cert_msg(&ocsp_ext), &std_ch_exts)
                .unwrap_err()
                .to_string()
                .contains("unsolicited")
        );

        let mut sct_ext = Vec::new();
        push_ext(&mut sct_ext, 0x0012, &valid_sct_data);
        assert!(
            parse_tls13_certificates(&make_cert_msg(&sct_ext), &std_ch_exts)
                .unwrap_err()
                .to_string()
                .contains("unsolicited")
        );

        // 7. Certificate with offered SCT -> ACCEPTED; stapled OCSP (0x0005) -> REJECTED fail-closed
        //    even when offered (R7-C-M1); duplicates / truncated / misplaced -> REJECTED.
        let mut ch_with_ct_exts = std_ch_exts.clone();
        ch_with_ct_exts.insert(0x0005);
        ch_with_ct_exts.insert(0x0012);
        assert_eq!(
            parse_tls13_certificates(&make_cert_msg(&sct_ext), &ch_with_ct_exts)
                .unwrap()
                .len(),
            1
        );

        let err_ocsp_unsupported =
            parse_tls13_certificates(&make_cert_msg(&ocsp_ext), &ch_with_ct_exts).unwrap_err();
        assert!(
            err_ocsp_unsupported.to_string().contains("OCSP")
                && err_ocsp_unsupported.to_string().contains("unsupported"),
            "expected fail-closed unsupported OCSP rejection, got: {err_ocsp_unsupported}"
        );

        let mut both_ct_exts = ocsp_ext.clone();
        both_ct_exts.extend_from_slice(&sct_ext);
        assert!(parse_tls13_certificates(&make_cert_msg(&both_ct_exts), &ch_with_ct_exts).is_err());

        // Duplicate 0x0012 in same CertificateEntry -> REJECTED.
        let mut dup_sct = sct_ext.clone();
        dup_sct.extend_from_slice(&sct_ext);
        assert!(
            parse_tls13_certificates(&make_cert_msg(&dup_sct), &ch_with_ct_exts)
                .unwrap_err()
                .to_string()
                .contains("duplicate extension")
        );

        // Misplaced extension (0x0000 server_name) in CertificateEntry even when offered in CH -> REJECTED.
        assert!(
            parse_tls13_certificates(&make_cert_msg(&sni_only), &ch_with_ct_exts)
                .unwrap_err()
                .to_string()
                .contains("not permitted in Certificate")
        );

        // Truncated extension framing in CertificateEntry -> REJECTED.
        assert!(
            parse_tls13_certificates(&make_cert_msg(&[0x00, 0x05, 0x00]), &ch_with_ct_exts)
                .is_err()
        );
        assert!(
            parse_tls13_certificates(
                &make_cert_msg(&[0x00, 0x05, 0x00, 0x05, 0x01, 0x00]),
                &ch_with_ct_exts
            )
            .is_err()
        );

        // Malformed status_request (empty OCSP response) and malformed SCT -> REJECTED.
        let mut bad_ocsp = Vec::new();
        push_ext(&mut bad_ocsp, 0x0005, &[0x01, 0x00, 0x00, 0x00]);
        assert!(parse_tls13_certificates(&make_cert_msg(&bad_ocsp), &ch_with_ct_exts).is_err());

        let mut bad_sct = Vec::new();
        push_ext(&mut bad_sct, 0x0012, &[0x00, 0x02, 0x00, 0x00]);
        assert!(parse_tls13_certificates(&make_cert_msg(&bad_sct), &ch_with_ct_exts).is_err());
    }

    #[test]
    fn leaf_cert_key_usage_rejects_noncanonical_der_trailing_zero_bits() {
        // Canonical DER KeyUsage encodings with digitalSignature set -> ACCEPTED.
        for canonical in [
            &[0x07u8, 0x80][..],       // digitalSignature only
            &[0x05u8, 0xa0][..],       // digitalSignature | keyEncipherment
            &[0x00u8, 0x81][..],       // digitalSignature | encipherOnly
            &[0x07u8, 0x80, 0x80][..], // digitalSignature | decipherOnly
        ] {
            let cert =
                build_synthetic_x509_v3_cert(&[build_key_usage_ext(&der_tlv(0x03, canonical))]);
            verify_leaf_cert_key_usage_for_tls13(&cert)
                .unwrap_or_else(|e| panic!("canonical KeyUsage {canonical:02x?} rejected: {e}"));
        }

        // Non-canonical DER NamedBitList encodings with redundant trailing zero bits -> REJECTED.
        for non_canonical in [
            &[0x06u8, 0x80][..],       // 1 unstripped trailing zero bit
            &[0x00u8, 0x80][..],       // 7 unstripped trailing zero bits
            &[0x04u8, 0xa0][..],       // 1 unstripped trailing zero bit after keyEncipherment
            &[0x00u8, 0x80, 0x00][..], // redundant trailing 0x00 content octet
            &[0x01u8, 0x80, 0x00][..], // redundant trailing 0x00 content octet with unused=1
        ] {
            let cert = build_synthetic_x509_v3_cert(&[build_key_usage_ext(&der_tlv(
                0x03,
                non_canonical,
            ))]);
            let err = verify_leaf_cert_key_usage_for_tls13(&cert).unwrap_err();
            assert!(
                err.to_string().contains("non-canonical DER"),
                "expected non-canonical DER rejection for {non_canonical:02x?}, got: {err}"
            );
        }
    }

    #[test]
    fn tls13_record_enforces_exact_two_byte_alert_length() {
        let key16 = [0x44u8; 16];
        let key32 = [0x55u8; 32];
        let iv = [0x66u8; 12];

        let raw_enc_128 = |seq: u64, payload: &[u8]| -> RawRecord {
            let mut buf = payload.to_vec();
            buf.push(CONTENT_ALERT);
            let aad = tls13_record_aad(buf.len() + 16);
            let nonce = gcm_nonce(&iv, seq);
            let tag = Aes128Gcm::new((&key16).into())
                .encrypt_in_place_detached((&nonce).into(), &aad, &mut buf)
                .unwrap();
            buf.extend_from_slice(tag.as_slice());
            RawRecord {
                typ: CONTENT_APPLICATION_DATA,
                version: [0x03, 0x03],
                payload: buf,
            }
        };
        let raw_enc_256 = |seq: u64, payload: &[u8]| -> RawRecord {
            let mut buf = payload.to_vec();
            buf.push(CONTENT_ALERT);
            let aad = tls13_record_aad(buf.len() + 16);
            let nonce = gcm_nonce(&iv, seq);
            let tag = Aes256Gcm::new((&key32).into())
                .encrypt_in_place_detached((&nonce).into(), &aad, &mut buf)
                .unwrap();
            buf.extend_from_slice(tag.as_slice());
            RawRecord {
                typ: CONTENT_APPLICATION_DATA,
                version: [0x03, 0x03],
                payload: buf,
            }
        };

        // 0-byte, 1-byte, 3-byte, and 4-byte alerts MUST be rejected on BOTH encrypt and decrypt.
        for (i, bad_alert) in [&b""[..], &[0x01][..], &[0x01, 0x00, 0x00][..], &[0x02, 0x28, 0x01, 0x02][..]]
            .into_iter()
            .enumerate()
        {
            let seq = i as u64;
            assert!(
                encrypt_tls13_record(&key16, &iv, seq, CONTENT_ALERT, bad_alert)
                    .unwrap_err()
                    .to_string()
                    .contains("exactly 2 bytes")
            );
            assert!(
                encrypt_tls13_record_256(&key32, &iv, seq, CONTENT_ALERT, bad_alert)
                    .unwrap_err()
                    .to_string()
                    .contains("exactly 2 bytes")
            );

            let rec16 = raw_enc_128(seq, bad_alert);
            let rec32 = raw_enc_256(seq, bad_alert);
            assert!(
                decrypt_tls13_record(&key16, &iv, seq, &rec16)
                    .unwrap_err()
                    .to_string()
                    .contains("exactly 2 bytes")
            );
            assert!(
                decrypt_tls13_record_256(&key32, &iv, seq, &rec32)
                    .unwrap_err()
                    .to_string()
                    .contains("exactly 2 bytes")
            );
        }

        // Exact 2-byte alerts MUST succeed on both encrypt and decrypt (AES-128 and AES-256).
        for (seq, alert) in [(10u64, &[0x01u8, 0x00][..]), (11, &[0x02u8, 0x28][..])] {
            let rec16 = encrypt_tls13_record(&key16, &iv, seq, CONTENT_ALERT, alert).unwrap();
            assert_eq!(
                decrypt_tls13_record(&key16, &iv, seq, &rec16).unwrap(),
                (CONTENT_ALERT, alert.to_vec())
            );
            let rec32 = encrypt_tls13_record_256(&key32, &iv, seq, CONTENT_ALERT, alert).unwrap();
            assert_eq!(
                decrypt_tls13_record_256(&key32, &iv, seq, &rec32).unwrap(),
                (CONTENT_ALERT, alert.to_vec())
            );
        }
    }

    #[test]
    fn ccs_error_reports_length_only_without_hex_dump() {
        let (ch_hs, _) = build_client_hello_x25519(
            "example.com",
            &[0x01u8; 32],
            &[0x02u8; 32],
            &[0x03u8; 32],
            &[b"http/1.1"],
        );
        let huge_bad_ccs = RawRecord {
            typ: CONTENT_CHANGE_CIPHER_SPEC,
            version: [0x03, 0x03],
            payload: vec![0xabu8; 16_384],
        };

        let err_256 = decrypt_and_verify_server_handshake(
            "example.com",
            &ch_hs,
            b"",
            &[huge_bad_ccs.clone()],
            &[0x11u8; 32],
        )
        .unwrap_err()
        .to_string();
        assert!(err_256.contains("16384 bytes"), "got: {err_256}");
        assert!(err_256.len() < 256, "error message amplified payload: {} bytes", err_256.len());
        assert!(!err_256.contains("ab, ab"), "error message hex-dumped payload");

        let err_384 = decrypt_and_verify_server_handshake_384(
            "example.com",
            &ch_hs,
            b"",
            &[huge_bad_ccs],
            &[0x22u8; 48],
        )
        .unwrap_err()
        .to_string();
        assert!(err_384.contains("16384 bytes"), "got: {err_384}");
        assert!(err_384.len() < 256, "error message amplified payload: {} bytes", err_384.len());
        assert!(!err_384.contains("ab, ab"), "error message hex-dumped payload");
    }

    #[test]
    fn extract_client_hello_offers_enforces_null_compression_and_tls13_supported_versions() {
        let build_ch = |compression: &[u8], exts: &[u8]| -> Vec<u8> {
            let mut body = Vec::new();
            body.extend_from_slice(&[0x03, 0x03]);
            body.extend_from_slice(&[0x11u8; 32]);
            body.push(32);
            body.extend_from_slice(&[0x22u8; 32]);
            body.extend_from_slice(&2u16.to_be_bytes());
            body.extend_from_slice(&CIPHER_TLS_AES_128_GCM_SHA256.to_be_bytes());
            body.push(compression.len() as u8);
            body.extend_from_slice(compression);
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

        let mut valid_exts = Vec::new();
        push_ext(&mut valid_exts, 0x000d, &[0x00, 0x02, 0x04, 0x03]);
        push_ext(&mut valid_exts, 0x002b, &[0x04, 0x03, 0x04, 0x03, 0x03]); // TLS 1.3 + TLS 1.2
        assert!(extract_client_hello_offers(&build_ch(&[0x00], &valid_exts)).is_ok());

        // Non-null, multi-entry, and empty legacy_compression_methods MUST be rejected.
        for bad_comp in [&b""[..], &[0x01][..], &[0x00, 0x01][..], &[0x00, 0x00][..]] {
            let err = extract_client_hello_offers(&build_ch(bad_comp, &valid_exts))
                .err()
                .expect("expected compression rejection")
                .to_string();
            assert!(
                err.contains("legacy_compression_methods"),
                "expected compression rejection for {bad_comp:02x?}, got: {err}"
            );
        }

        // Missing supported_versions (0x002b) MUST be rejected.
        let mut no_sv_exts = Vec::new();
        push_ext(&mut no_sv_exts, 0x000d, &[0x00, 0x02, 0x04, 0x03]);
        let err_missing = extract_client_hello_offers(&build_ch(&[0x00], &no_sv_exts))
            .err()
            .expect("expected missing supported_versions rejection")
            .to_string();
        assert!(err_missing.contains("supported_versions"), "got: {err_missing}");

        // supported_versions without TLS 1.3 (0x0304) or malformed framing MUST be rejected.
        for bad_sv in [
            &b""[..],
            &[0x00][..],
            &[0x02, 0x03, 0x03][..],       // TLS 1.2 only
            &[0x03, 0x03, 0x04, 0x00][..], // odd length
            &[0x04, 0x03, 0x04][..],       // length mismatch
        ] {
            let mut exts = Vec::new();
            push_ext(&mut exts, 0x000d, &[0x00, 0x02, 0x04, 0x03]);
            push_ext(&mut exts, 0x002b, bad_sv);
            let err = extract_client_hello_offers(&build_ch(&[0x00], &exts))
                .err()
                .expect("expected supported_versions rejection")
                .to_string();
            assert!(
                err.contains("supported_versions"),
                "expected supported_versions rejection for {bad_sv:02x?}, got: {err}"
            );
        }
    }

    #[test]
    fn tls13_record_rejects_encrypted_ccs_and_unknown_inner_content_types() {
        let key16 = [0x44u8; 16];
        let key32 = [0x55u8; 32];
        let iv = [0x66u8; 12];

        let raw_enc_128 = |seq: u64, inner_type: u8, payload: &[u8]| -> RawRecord {
            let mut buf = payload.to_vec();
            buf.push(inner_type);
            let aad = tls13_record_aad(buf.len() + 16);
            let nonce = gcm_nonce(&iv, seq);
            let tag = Aes128Gcm::new((&key16).into())
                .encrypt_in_place_detached((&nonce).into(), &aad, &mut buf)
                .unwrap();
            buf.extend_from_slice(tag.as_slice());
            RawRecord {
                typ: CONTENT_APPLICATION_DATA,
                version: [0x03, 0x03],
                payload: buf,
            }
        };
        let raw_enc_256 = |seq: u64, inner_type: u8, payload: &[u8]| -> RawRecord {
            let mut buf = payload.to_vec();
            buf.push(inner_type);
            let aad = tls13_record_aad(buf.len() + 16);
            let nonce = gcm_nonce(&iv, seq);
            let tag = Aes256Gcm::new((&key32).into())
                .encrypt_in_place_detached((&nonce).into(), &aad, &mut buf)
                .unwrap();
            buf.extend_from_slice(tag.as_slice());
            RawRecord {
                typ: CONTENT_APPLICATION_DATA,
                version: [0x03, 0x03],
                payload: buf,
            }
        };

        for (i, bad_typ) in [CONTENT_CHANGE_CIPHER_SPEC, 0x01u8, 0x18, 0xff]
            .into_iter()
            .enumerate()
        {
            let seq = i as u64;
            assert!(
                encrypt_tls13_record(&key16, &iv, seq, bad_typ, &[0x01])
                    .unwrap_err()
                    .to_string()
                    .contains("invalid TLS 1.3 inner record content type")
            );
            assert!(
                encrypt_tls13_record_256(&key32, &iv, seq, bad_typ, &[0x01])
                    .unwrap_err()
                    .to_string()
                    .contains("invalid TLS 1.3 inner record content type")
            );

            let rec16 = raw_enc_128(seq, bad_typ, &[0x01]);
            let rec32 = raw_enc_256(seq, bad_typ, &[0x01]);
            assert!(
                decrypt_tls13_record(&key16, &iv, seq, &rec16)
                    .unwrap_err()
                    .to_string()
                    .contains("invalid TLS 1.3 inner record content type")
            );
            assert!(
                decrypt_tls13_record_256(&key32, &iv, seq, &rec32)
                    .unwrap_err()
                    .to_string()
                    .contains("invalid TLS 1.3 inner record content type")
            );
        }

        // Inner type 0x00 is also rejected on encrypt (and all-zero inner plaintext on decrypt).
        assert!(
            encrypt_tls13_record(&key16, &iv, 9, 0x00, &[0x01])
                .unwrap_err()
                .to_string()
                .contains("invalid TLS 1.3 inner record content type")
        );
        assert!(
            encrypt_tls13_record_256(&key32, &iv, 9, 0x00, &[0x01])
                .unwrap_err()
                .to_string()
                .contains("invalid TLS 1.3 inner record content type")
        );

        // Empty ApplicationData inner record remains valid per RFC 8446 §5.1.
        let empty16 = encrypt_tls13_record(&key16, &iv, 10, CONTENT_APPLICATION_DATA, b"").unwrap();
        assert_eq!(
            decrypt_tls13_record(&key16, &iv, 10, &empty16).unwrap(),
            (CONTENT_APPLICATION_DATA, Vec::new())
        );
        let empty32 =
            encrypt_tls13_record_256(&key32, &iv, 10, CONTENT_APPLICATION_DATA, b"").unwrap();
        assert_eq!(
            decrypt_tls13_record_256(&key32, &iv, 10, &empty32).unwrap(),
            (CONTENT_APPLICATION_DATA, Vec::new())
        );
    }

    #[test]
    fn leaf_cert_key_usage_rejects_explicit_der_critical_false() {
        let ku_ds_bs = der_tlv(0x03, &[0x07, 0x80]); // digitalSignature

        // Omitted critical BOOLEAN (DER default FALSE) -> ACCEPTED.
        let mut ku_omitted_crit = Vec::new();
        ku_omitted_crit.extend_from_slice(&der_tlv(0x06, &[0x55, 0x1d, 0x0f]));
        ku_omitted_crit.extend_from_slice(&der_tlv(0x04, &ku_ds_bs));
        let cert_omitted = build_synthetic_x509_v3_cert(&[der_tlv(0x30, &ku_omitted_crit)]);
        verify_leaf_cert_key_usage_for_tls13(&cert_omitted).unwrap();

        // Explicit critical = FALSE (0x00) on KeyUsage -> REJECTED.
        let mut ku_explicit_false = Vec::new();
        ku_explicit_false.extend_from_slice(&der_tlv(0x06, &[0x55, 0x1d, 0x0f]));
        ku_explicit_false.extend_from_slice(&der_tlv(0x01, &[0x00]));
        ku_explicit_false.extend_from_slice(&der_tlv(0x04, &ku_ds_bs));
        let cert_false = build_synthetic_x509_v3_cert(&[der_tlv(0x30, &ku_explicit_false)]);
        let err_false = verify_leaf_cert_key_usage_for_tls13(&cert_false)
            .unwrap_err()
            .to_string();
        assert!(err_false.contains("DER TRUE (0xff)"), "got: {err_false}");

        // Explicit critical = FALSE (0x00) on an unrelated extension -> REJECTED.
        let mut other_explicit_false = Vec::new();
        other_explicit_false.extend_from_slice(&der_tlv(0x06, &[0x55, 0x1d, 0x25])); // EKU OID
        other_explicit_false.extend_from_slice(&der_tlv(0x01, &[0x00]));
        other_explicit_false.extend_from_slice(&der_tlv(0x04, &[0x30, 0x00]));
        let cert_other_false =
            build_synthetic_x509_v3_cert(&[der_tlv(0x30, &other_explicit_false)]);
        let err_other = verify_leaf_cert_key_usage_for_tls13(&cert_other_false)
            .unwrap_err()
            .to_string();
        assert!(err_other.contains("DER TRUE (0xff)"), "got: {err_other}");

        // Non-canonical BER TRUE (0x01) -> REJECTED.
        let mut ku_ber_true = Vec::new();
        ku_ber_true.extend_from_slice(&der_tlv(0x06, &[0x55, 0x1d, 0x0f]));
        ku_ber_true.extend_from_slice(&der_tlv(0x01, &[0x01]));
        ku_ber_true.extend_from_slice(&der_tlv(0x04, &ku_ds_bs));
        let cert_ber = build_synthetic_x509_v3_cert(&[der_tlv(0x30, &ku_ber_true)]);
        assert!(verify_leaf_cert_key_usage_for_tls13(&cert_ber).is_err());
    }

    #[test]
    fn raw_record_try_header_and_try_to_wire_reject_oversized_payload_without_panicking() {
        let valid = RawRecord {
            typ: CONTENT_APPLICATION_DATA,
            version: [0x03, 0x03],
            payload: vec![0x42u8; u16::MAX as usize],
        };
        assert_eq!(
            valid.try_header().unwrap(),
            [CONTENT_APPLICATION_DATA, 0x03, 0x03, 0xff, 0xff]
        );
        assert_eq!(valid.try_to_wire().unwrap().len(), 5 + u16::MAX as usize);

        let oversized = RawRecord {
            typ: CONTENT_APPLICATION_DATA,
            version: [0x03, 0x03],
            payload: vec![0x42u8; (u16::MAX as usize) + 1],
        };
        let hdr_err = oversized.try_header().unwrap_err().to_string();
        assert!(hdr_err.contains("u16::MAX"), "got: {hdr_err}");
        let wire_err = oversized.try_to_wire().unwrap_err().to_string();
        assert!(wire_err.contains("u16::MAX"), "got: {wire_err}");
    }

    #[test]
    fn client_hello_builders_omit_p256_and_validate_aggregate_alpn_extension_lengths() {
        let pq_share = [0x42u8; 1216];
        let x25519_pub = [0x24u8; 32];

        // 1. Verify build_client_hello_x25519 advertises ONLY X25519 (no P-256 0x0017).
        let (ch_x25519, _) = try_build_client_hello_x25519(
            "api.openai.com",
            &[0x11u8; 32],
            &[0x22u8; 32],
            &x25519_pub,
            &[b"http/1.1"],
        )
        .unwrap();
        let b = &ch_x25519[4..];
        let cs_off = 35 + (b[34] as usize);
        let cs_len = u16::from_be_bytes([b[cs_off], b[cs_off + 1]]) as usize;
        let exts_off = cs_off + 2 + cs_len + 2;
        let exts_len = u16::from_be_bytes([b[exts_off], b[exts_off + 1]]) as usize;
        let mut pos = exts_off + 2;
        let end = pos + exts_len;
        let mut saw_sg = false;
        while pos < end {
            let etyp = u16::from_be_bytes([b[pos], b[pos + 1]]);
            let elen = u16::from_be_bytes([b[pos + 2], b[pos + 3]]) as usize;
            let edata = &b[pos + 4..pos + 4 + elen];
            pos += 4 + elen;
            if etyp == 0x000a {
                saw_sg = true;
                assert_eq!(edata, &[0x00, 0x02, 0x00, 0x1d]); // X25519 only
            }
        }
        assert!(saw_sg);

        // 2. Oversized ALPN list (> u16::MAX - 2) MUST return Err without panicking.
        let p255 = [b'a'; 255];
        let alpn_over_list: Vec<&[u8]> = vec![&p255; 257]; // 257 * 256 = 65792 > 65533
        assert!(
            try_build_client_hello_x25519("example.com", &[1u8; 32], &[2u8; 32], &x25519_pub, &alpn_over_list)
                .is_err()
        );
        assert!(
            try_build_client_hello_pq_cnsa2(
                "example.com",
                &[1u8; 32],
                &[2u8; 32],
                &pq_share,
                &x25519_pub,
                &alpn_over_list,
                true,
            )
            .is_err()
        );

        // 3. ALPN list fitting inside ALPN extension but overflowing total ClientHello extensions
        //    (> u16::MAX) MUST return Err without panicking (especially with 1216 B PQ key_share).
        let alpn_over_total: Vec<&[u8]> = vec![&p255; 254]; // 254 * 256 = 65024 <= 65533, but +1262 key_share > 65535
        assert!(
            try_build_client_hello_pq_cnsa2(
                "example.com",
                &[1u8; 32],
                &[2u8; 32],
                &pq_share,
                &x25519_pub,
                &alpn_over_total,
                true,
            )
            .is_err()
        );

        // 4. Empty ALPN entry, >255B ALPN entry, >255B SNI, and wrong PQ share length return Err.
        assert!(
            try_build_client_hello_x25519("example.com", &[1u8; 32], &[2u8; 32], &x25519_pub, &[b""])
                .is_err()
        );
        let p256 = [b'b'; 256];
        assert!(
            try_build_client_hello_x25519("example.com", &[1u8; 32], &[2u8; 32], &x25519_pub, &[&p256])
                .is_err()
        );
        let long_host = "a".repeat(256);
        assert!(
            try_build_client_hello_x25519(&long_host, &[1u8; 32], &[2u8; 32], &x25519_pub, &[])
                .is_err()
        );
        assert!(
            try_build_client_hello_pq_cnsa2(
                "example.com",
                &[1u8; 32],
                &[2u8; 32],
                &[0u8; 32],
                &x25519_pub,
                &[],
                true,
            )
            .is_err()
        );
    }

    #[test]
    fn parse_server_hello_supported_versions_error_reports_length_only() {
        let mut ks = Vec::new();
        ks.extend_from_slice(&GROUP_X25519.to_be_bytes());
        ks.extend_from_slice(&32u16.to_be_bytes());
        ks.extend_from_slice(&[0x77u8; 32]);

        let huge_sv = vec![0xabu8; 4096];
        let mut exts = Vec::new();
        push_ext(&mut exts, 0x002b, &huge_sv);
        push_ext(&mut exts, 0x0033, &ks);
        let sh = build_synthetic_server_hello(
            [0x03, 0x03],
            &[0x22u8; 32],
            CIPHER_TLS_AES_128_GCM_SHA256,
            &exts,
        );
        let err = parse_server_hello(&sh).unwrap_err().to_string();
        assert!(err.contains("4096"), "expected length in error, got: {err}");
        assert!(
            err.len() < 200,
            "supported_versions error amplified peer payload: {} bytes",
            err.len()
        );
        assert!(
            !err.contains("ab, ab"),
            "supported_versions error dumped peer bytes: {err}"
        );
    }

    #[test]
    fn iter_handshake_messages_streams_borrowed_slices_and_rejects_bad_first_message_lazily() {
        // 1. Borrowed streaming iterator yields exact slices pointing into input buffer.
        let buf = [
            HS_ENCRYPTED_EXTENSIONS, 0x00, 0x00, 0x02, 0x00, 0x00,
            HS_FINISHED, 0x00, 0x00, 0x01, 0xaa,
        ];
        let borrowed = parse_handshake_messages_borrowed(&buf).unwrap();
        assert_eq!(borrowed.len(), 2);
        assert_eq!(borrowed[0], (HS_ENCRYPTED_EXTENSIONS, &buf[..6]));
        assert_eq!(borrowed[1], (HS_FINISHED, &buf[6..11]));

        // 2. Both server-flight verifiers reject an out-of-order / unexpected first message
        //    BEFORE even scanning or parsing thousands of trailing messages (or trailing garbage).
        let (ch_hs, _) = build_client_hello_x25519(
            "example.com",
            &[0x01u8; 32],
            &[0x02u8; 32],
            &[0x03u8; 32],
            &[b"http/1.1"],
        );
        let s_hs_256 = [0x11u8; 32];
        let (k256, iv256) = derive_key_iv(&s_hs_256);
        let s_hs_384 = [0x22u8; 48];
        let (k384, iv384) = derive_key_iv_256(&s_hs_384);

        // First message is Certificate (out of order before EE), followed by a truncated tail
        // that eager parsing would have failed on as "truncated handshake message header" instead!
        let bad_first_with_truncated_tail = [
            HS_CERTIFICATE, 0x00, 0x00, 0x00, // valid 4-byte framing, invalid order (before EE)
            0xde, 0xad, // truncated second message header
        ];
        let rec256 = encrypt_tls13_record(
            &k256,
            &iv256,
            0,
            CONTENT_HANDSHAKE,
            &bad_first_with_truncated_tail,
        )
        .unwrap();
        let err256 = decrypt_and_verify_server_handshake(
            "example.com",
            &ch_hs,
            b"",
            &[rec256],
            &s_hs_256,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err256.contains("Certificate arrived before EncryptedExtensions"),
            "SHA-256 verifier must reject out-of-order first message lazily before parsing tail, got: {err256}"
        );

        let rec384 = encrypt_tls13_record_256(
            &k384,
            &iv384,
            0,
            CONTENT_HANDSHAKE,
            &bad_first_with_truncated_tail,
        )
        .unwrap();
        let err384 = decrypt_and_verify_server_handshake_384(
            "example.com",
            &ch_hs,
            b"",
            &[rec384],
            &s_hs_384,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err384.contains("Certificate arrived before EncryptedExtensions"),
            "SHA-384 verifier must reject out-of-order first message lazily before parsing tail, got: {err384}"
        );
    }

    #[test]
    fn decrypt_tls13_records_reject_authenticated_noncanonical_outer_version() {
        let key16 = [0x44u8; 16];
        let key32 = [0x55u8; 32];
        let iv = [0x66u8; 12];
        let seq = 0u64;
        let nonce = gcm_nonce(&iv, seq);

        // Craft VALIDLY AUTHENTICATED records whose outer legacy_record_version is [0x03, 0x01]
        // (matching the AAD used for encryption, so GCM tag verification would succeed if bounds
        // were not enforced first!).
        let noncanonical_ver = [0x03u8, 0x01];
        let make_noncanonical_aad = |total_len: usize| -> [u8; 5] {
            let [hi, lo] = (total_len as u16).to_be_bytes();
            [CONTENT_APPLICATION_DATA, noncanonical_ver[0], noncanonical_ver[1], hi, lo]
        };

        let mut buf16 = b"secret-body".to_vec();
        buf16.push(CONTENT_APPLICATION_DATA);
        let aad16 = make_noncanonical_aad(buf16.len() + 16);
        let tag16 = Aes128Gcm::new((&key16).into())
            .encrypt_in_place_detached((&nonce).into(), &aad16, &mut buf16)
            .unwrap();
        buf16.extend_from_slice(tag16.as_slice());
        let rec16 = RawRecord {
            typ: CONTENT_APPLICATION_DATA,
            version: noncanonical_ver,
            payload: buf16,
        };
        let err16 = decrypt_tls13_record(&key16, &iv, seq, &rec16)
            .unwrap_err()
            .to_string();
        assert!(
            err16.contains("legacy_record_version"),
            "AES-128 decryptor must enforce validate_app_record_bounds before AAD, got: {err16}"
        );

        let mut buf32 = b"secret-body-256".to_vec();
        buf32.push(CONTENT_APPLICATION_DATA);
        let aad32 = make_noncanonical_aad(buf32.len() + 16);
        let tag32 = Aes256Gcm::new((&key32).into())
            .encrypt_in_place_detached((&nonce).into(), &aad32, &mut buf32)
            .unwrap();
        buf32.extend_from_slice(tag32.as_slice());
        let rec32 = RawRecord {
            typ: CONTENT_APPLICATION_DATA,
            version: noncanonical_ver,
            payload: buf32,
        };
        let err32 = decrypt_tls13_record_256(&key32, &iv, seq, &rec32)
            .unwrap_err()
            .to_string();
        assert!(
            err32.contains("legacy_record_version"),
            "AES-256 decryptor must enforce validate_app_record_bounds before AAD, got: {err32}"
        );
    }

    #[test]
    fn advance_complete_finished_tracks_incremental_offset_across_records() {
        // Build a synthetic 3-message handshake sequence: EE (6B) || Cert (10B) || Finished (36B).
        let mut full = Vec::new();
        full.extend_from_slice(&[HS_ENCRYPTED_EXTENSIONS, 0x00, 0x00, 0x02, 0x00, 0x00]); // 0..6
        full.extend_from_slice(&[
            HS_CERTIFICATE, 0x00, 0x00, 0x06, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
        ]); // 6..16
        full.extend_from_slice(&[HS_FINISHED, 0x00, 0x00, 32]);
        full.extend_from_slice(&[0xABu8; 32]); // 16..52

        let mut buf = Vec::new();
        let mut scanned_offset = 0usize;

        // Chunk 1: partial EE header (2 bytes) -> offset stays at 0.
        buf.extend_from_slice(&full[..2]);
        assert!(!advance_complete_finished(&buf, &mut scanned_offset));
        assert_eq!(scanned_offset, 0);

        // Chunk 2: rest of EE + partial Cert header/body (up to byte 11) -> EE completed (offset=6).
        buf.extend_from_slice(&full[2..11]);
        assert!(!advance_complete_finished(&buf, &mut scanned_offset));
        assert_eq!(scanned_offset, 6);

        // Mutate already-scanned EE header (offset 0) to HS_FINISHED in a scratch copy:
        // incremental scanning starting at scanned_offset=6 MUST NOT re-scan bytes 0..6!
        let mut mutated = buf.clone();
        mutated[0] = HS_FINISHED;
        let mut probe_offset = scanned_offset;
        assert!(!advance_complete_finished(&mutated, &mut probe_offset));
        assert_eq!(probe_offset, 6);

        // Chunk 3: rest of Cert + partial Finished (up to byte 30) -> Cert completed (offset=16).
        buf.extend_from_slice(&full[11..30]);
        assert!(!advance_complete_finished(&buf, &mut scanned_offset));
        assert_eq!(scanned_offset, 16);

        // Chunk 4: remainder of Finished -> detects HS_FINISHED and advances offset to 52.
        buf.extend_from_slice(&full[30..]);
        assert!(advance_complete_finished(&buf, &mut scanned_offset));
        assert_eq!(scanned_offset, 52);
        assert!(has_complete_finished(&buf));

        // End-to-end check on both SHA-256 and SHA-384 verifiers: a multi-record fragmented
        // flight followed by an unexpected post-Finished record MUST be rejected cleanly.
        let (ch_hs, _) = build_client_hello_x25519(
            "example.com",
            &[0x01u8; 32],
            &[0x02u8; 32],
            &[0x03u8; 32],
            &[b"http/1.1"],
        );
        let s_hs_256 = [0x11u8; 32];
        let (k256, iv256) = derive_key_iv(&s_hs_256);
        let recs256 = vec![
            encrypt_tls13_record(&k256, &iv256, 0, CONTENT_HANDSHAKE, &full[..11]).unwrap(),
            encrypt_tls13_record(&k256, &iv256, 1, CONTENT_HANDSHAKE, &full[11..30]).unwrap(),
            encrypt_tls13_record(&k256, &iv256, 2, CONTENT_HANDSHAKE, &full[30..]).unwrap(),
            encrypt_tls13_record(&k256, &iv256, 3, CONTENT_HANDSHAKE, &[0x04, 0, 0, 0]).unwrap(),
        ];
        let err256 = decrypt_and_verify_server_handshake(
            "example.com",
            &ch_hs,
            b"",
            &recs256,
            &s_hs_256,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err256.contains("unexpected record after server Finished"),
            "SHA-256 verifier must detect Finished incrementally across fragments, got: {err256}"
        );

        let s_hs_384 = [0x22u8; 48];
        let (k384, iv384) = derive_key_iv_256(&s_hs_384);
        let recs384 = vec![
            encrypt_tls13_record_256(&k384, &iv384, 0, CONTENT_HANDSHAKE, &full[..11]).unwrap(),
            encrypt_tls13_record_256(&k384, &iv384, 1, CONTENT_HANDSHAKE, &full[11..30]).unwrap(),
            encrypt_tls13_record_256(&k384, &iv384, 2, CONTENT_HANDSHAKE, &full[30..]).unwrap(),
            encrypt_tls13_record_256(&k384, &iv384, 3, CONTENT_HANDSHAKE, &[0x04, 0, 0, 0])
                .unwrap(),
        ];
        let err384 = decrypt_and_verify_server_handshake_384(
            "example.com",
            &ch_hs,
            b"",
            &recs384,
            &s_hs_384,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err384.contains("unexpected record after server Finished"),
            "SHA-384 verifier must detect Finished incrementally across fragments, got: {err384}"
        );
    }

    #[test]
    fn client_hello_sni_enforces_rfc6066_strict_ascii_dns_hostname() {
        let pq_share = [0x42u8; 1216];
        let x25519_pub = [0x24u8; 32];

        // 1. Empty string and literal IPv4/IPv6 addresses omit SNI cleanly per RFC 6066 §3.
        for omitted in ["", "127.0.0.1", "::1", "2001:db8::1"] {
            assert_eq!(precheck_client_hello_sni(omitted).unwrap(), None);
            assert!(validate_client_hello_sni(omitted).is_ok());
            assert!(
                try_build_client_hello_x25519(omitted, &[1u8; 32], &[2u8; 32], &x25519_pub, &[])
                    .is_ok()
            );
            assert!(
                try_build_client_hello_pq_cnsa2(
                    omitted,
                    &[1u8; 32],
                    &[2u8; 32],
                    &pq_share,
                    &x25519_pub,
                    &[],
                    true,
                )
                .is_ok()
            );
        }

        // 2. Valid ASCII DNS hostnames (including max 253-byte 4-label FQDN without trailing dot).
        let max_valid_253 = format!(
            "{}.{}.{}.{}",
            "a".repeat(63),
            "b".repeat(63),
            "c".repeat(63),
            "d".repeat(61)
        );
        assert_eq!(max_valid_253.len(), 253);
        for valid in [
            "api.openai.com",
            "a-b.c1.example.com",
            "localhost",
            "API.Anthropic.COM",
            max_valid_253.as_str(),
        ] {
            assert_eq!(
                precheck_client_hello_sni(valid).unwrap(),
                Some(valid.as_bytes())
            );
            assert!(validate_client_hello_sni(valid).is_ok());
            assert!(
                try_build_client_hello_x25519(valid, &[1u8; 32], &[2u8; 32], &x25519_pub, &[])
                    .is_ok()
            );
            assert!(
                try_build_client_hello_pq_cnsa2(
                    valid,
                    &[1u8; 32],
                    &[2u8; 32],
                    &pq_share,
                    &x25519_pub,
                    &[],
                    true,
                )
                .is_ok()
            );
        }

        // 3. Invalid RFC 6066 SNI hostnames MUST be rejected by BOTH ClientHello builders.
        let over_label_64 = format!("{}.com", "a".repeat(64));
        let over_total_254 = format!(
            "{}.{}.{}.{}",
            "a".repeat(63),
            "b".repeat(63),
            "c".repeat(63),
            "d".repeat(62)
        );
        assert_eq!(over_total_254.len(), 254);

        for invalid in [
            "example.com.",           // trailing dot (RFC 6066 §3)
            ".",                      // bare dot
            ".example.com",           // leading dot / empty label
            "a..b.com",               // consecutive dots / empty label
            "exämple.com",            // non-ASCII UTF-8
            "例え.jp",                // non-ASCII IDN (not punycode)
            "example.com\r\n",        // CRLF control chars
            "example .com",           // whitespace
            "bad\0.example.com",      // NUL byte
            "example.com:443",        // port suffix
            "bad_label.example.com",  // underscore
            "example.com/path",       // path separator
            "[::1]",                  // bracketed IPv6
            "-leading.example.com",   // leading hyphen
            "trailing-.example.com",  // trailing hyphen
            "999.999.999.999",        // all-numeric pseudo-IP
            "12345",                  // numeric single label
            "example.123",            // numeric final label
            "0x7f000001",             // hex numeric label
            over_label_64.as_str(),   // >63-byte DNS label
            over_total_254.as_str(),  // >253-byte DNS hostname
        ] {
            assert!(
                precheck_client_hello_sni(invalid).is_err(),
                "precheck_client_hello_sni must reject invalid SNI {invalid:?}"
            );
            assert!(
                validate_client_hello_sni(invalid).is_err(),
                "validate_client_hello_sni must reject invalid SNI {invalid:?}"
            );
            assert!(
                try_build_client_hello_x25519(invalid, &[1u8; 32], &[2u8; 32], &x25519_pub, &[])
                    .is_err(),
                "try_build_client_hello_x25519 must reject invalid SNI {invalid:?}"
            );
            assert!(
                try_build_client_hello_pq_cnsa2(
                    invalid,
                    &[1u8; 32],
                    &[2u8; 32],
                    &pq_share,
                    &x25519_pub,
                    &[],
                    true,
                )
                .is_err(),
                "try_build_client_hello_pq_cnsa2 must reject invalid SNI {invalid:?}"
            );
        }
    }
}
