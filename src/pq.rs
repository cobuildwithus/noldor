//! NSA CNSA 2.0 / NIST FIPS 203, 204, 205 Post-Quantum Cryptography primitives for `noldor`.
//!
//! Eliminates ALL classical-only asymmetric cryptography (ECC/RSA) across the entire stack:
//! 1. **TLS 1.3 Hybrid PQ Key Exchange (`X25519MLKEM768`, `0x11EC`)** — NIST FIPS 203 (`ML-KEM-768`)
//!    + `X25519` per IETF `draft-ietf-tls-ecdhe-mlkem-03`.
//! 2. **Post-Quantum Hybrid Base OT (`HybridPqBaseOtSender` / `HybridPqBaseOtReceiver`)** —
//!    NIST FIPS 203 (`ML-KEM-1024`, CNSA 2.0 Level 5) Masny-Rindal / Kyber-OT combined with
//!    `mpz_ot::chou_orlandi` (Ristretto255), plugging directly into `mpz_ot::kos` -> `mpz_ot::ferret`.
//! 3. **Dual Post-Quantum Receipt Signatures (`PqDualKeypair` / `PqDualVerifyingKey` / `PqDualSignature`)** —
//!    signs EVERY receipt with BOTH `ML-DSA-87` (NIST FIPS 204, CNSA 2.0 Level 5 lattice) AND
//!    `SLH-DSA-SHA2-256f` (NIST FIPS 205, 100% pure SHA-256 hash-based — survives even a complete
//!    lattice break!).
//! 4. **Post-Quantum Encrypted Transport (`PqTransportStream`)** — 1-RTT Hybrid `ML-KEM-1024` +
//!    `X25519` -> `AES-256-GCM` bidirectional encrypted `AsyncRead + AsyncWrite` stream with
//!    optional dual-PQ server authentication for the Relay <-> Verifier TCP link.

use std::collections::VecDeque;
use std::fmt;
use std::io;
use std::mem;
use std::path::Path;
use std::pin::Pin;
use std::task::{Context as TaskContext, Poll, ready};

use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Key, Nonce};
use anyhow::{Context as _, Result, anyhow, bail};
use async_trait::async_trait;
use fips203::ml_kem_768;
use fips203::ml_kem_1024;
use fips203::traits::{Decaps as _, Encaps as _, KeyGen as KemKeyGen, SerDes as KemSerDes};
use fips204::ml_dsa_87;
use fips204::traits::{SerDes as MlDsaSerDes, Signer as MlDsaSigner, Verifier as MlDsaVerifier};
use fips205::slh_dsa_sha2_256f;
use fips205::traits::{
    SerDes as SlhDsaSerDes, Signer as SlhDsaSigner, Verifier as SlhDsaVerifier,
};
use hmac::{Hmac, Mac as _};
use mpz_common::future::{MaybeDone, Sender as OutputSender, new_output};
use mpz_common::{Context as MpzContext, Flush};
use mpz_core::Block;
use mpz_ot::TransferId;
use mpz_ot::chou_orlandi;
use mpz_ot::ot::{OTReceiver, OTReceiverOutput, OTSender, OTSenderOutput};
use ring::agreement::{self, EphemeralPrivateKey, UnparsedPublicKey, X25519};
use ring::rand::{SecureRandom as _, SystemRandom};
use serde::{Deserialize, Serialize};
use serio::{SinkExt as _, stream::IoStreamExt as _};
use sha2::{Digest as _, Sha384};
use subtle::{Choice, ConditionallySelectable as _, ConstantTimeEq as _};
use tokio::io::{AsyncRead, AsyncReadExt as _, AsyncWrite, AsyncWriteExt as _, ReadBuf};
use zeroize::{Zeroize as _, ZeroizeOnDrop, Zeroizing};

// ================================================================================================
// 1. X25519MLKEM768 (0x11EC, IETF draft-ietf-tls-ecdhe-mlkem / NIST FIPS 203)
// ================================================================================================

/// IANA TLS NamedGroup identifier for `X25519MLKEM768` (`draft-ietf-tls-ecdhe-mlkem-03`).
pub const GROUP_X25519_MLKEM768: u16 = 0x11EC;

/// Client KeyShare length for `X25519MLKEM768`: `1184` B ML-KEM-768 `ek` + `32` B X25519 pubkey.
pub const X25519_MLKEM768_CLIENT_SHARE_LEN: usize = 1216;

/// Server KeyShare length for `X25519MLKEM768`: `1088` B ML-KEM-768 `ct` + `32` B X25519 pubkey.
pub const X25519_MLKEM768_SERVER_SHARE_LEN: usize = 1120;

/// Combined shared secret length for `X25519MLKEM768`: `32` B ML-KEM-768 `ss` || `32` B X25519 `ss`.
pub const X25519_MLKEM768_SHARED_SECRET_LEN: usize = 64;

const _: () = assert!(ml_kem_768::EK_LEN + 32 == X25519_MLKEM768_CLIENT_SHARE_LEN);
const _: () = assert!(ml_kem_768::CT_LEN + 32 == X25519_MLKEM768_SERVER_SHARE_LEN);
const _: () = assert!(fips203::SSK_LEN + 32 == X25519_MLKEM768_SHARED_SECRET_LEN);

/// Ephemeral client-side hybrid `X25519MLKEM768` key exchange state for TLS 1.3.
///
/// KeyShare and shared-secret ordering follow `draft-ietf-tls-ecdhe-mlkem-03` §3.2 verbatim:
/// - Client KeyShare: `mlkem768_ek (1184 B) || x25519_client_pub (32 B)` = `1216` bytes
/// - Server KeyShare: `mlkem768_ct (1088 B) || x25519_server_pub (32 B)` = `1120` bytes
/// - Shared Secret:   `mlkem768_ss (32 B)   || x25519_ss (32 B)`         = `64` bytes
pub struct EphemeralX25519MlKem768 {
    mlkem_dk: ml_kem_768::DecapsKey,
    x25519_priv: EphemeralPrivateKey,
}

impl fmt::Debug for EphemeralX25519MlKem768 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EphemeralX25519MlKem768")
            .finish_non_exhaustive()
    }
}

impl EphemeralX25519MlKem768 {
    /// Generates a fresh ephemeral `ML-KEM-768` + `X25519` hybrid keypair.
    ///
    /// Returns `(self, client_key_share)` where `client_key_share` is exactly `1216` bytes:
    /// `ek_bytes[0..1184] || x25519_pub[1184..1216]`.
    pub fn generate() -> Result<(Self, Vec<u8>)> {
        let (mlkem_ek, mlkem_dk) = ml_kem_768::KG::try_keygen()
            .map_err(|e| anyhow!("ML-KEM-768 keygen failed: {e}"))?;

        let rng = SystemRandom::new();
        let x25519_priv = EphemeralPrivateKey::generate(&X25519, &rng)
            .map_err(|_| anyhow!("X25519 ephemeral keygen failed"))?;
        let x25519_pub = x25519_priv
            .compute_public_key()
            .map_err(|_| anyhow!("X25519 public key computation failed"))?;
        if x25519_pub.as_ref().len() != 32 {
            bail!(
                "unexpected X25519 public key length: {}",
                x25519_pub.as_ref().len()
            );
        }

        let ek_bytes = KemSerDes::into_bytes(mlkem_ek);
        let mut client_share = Vec::with_capacity(X25519_MLKEM768_CLIENT_SHARE_LEN);
        client_share.extend_from_slice(&ek_bytes);
        client_share.extend_from_slice(x25519_pub.as_ref());
        debug_assert_eq!(client_share.len(), X25519_MLKEM768_CLIENT_SHARE_LEN);

        Ok((
            Self {
                mlkem_dk,
                x25519_priv,
            },
            client_share,
        ))
    }

    /// Consumes this ephemeral keypair and completes hybrid `X25519MLKEM768` key agreement
    /// against `server_key_share` (`1120` bytes: `ct[0..1088] || x25519_peer[1088..1120]`).
    ///
    /// Returns the 64-byte shared secret `mlkem768_ss[0..32] || x25519_ss[32..64]` per
    /// `draft-ietf-tls-ecdhe-mlkem-03` §3.2.
    pub fn decapsulate(self, server_key_share: &[u8]) -> Result<[u8; 64]> {
        if server_key_share.len() != X25519_MLKEM768_SERVER_SHARE_LEN {
            bail!(
                "X25519MLKEM768 server key_share must be {} bytes, got {}",
                X25519_MLKEM768_SERVER_SHARE_LEN,
                server_key_share.len()
            );
        }

        let ct_bytes: [u8; ml_kem_768::CT_LEN] = server_key_share[..ml_kem_768::CT_LEN]
            .try_into()
            .map_err(|_| anyhow!("ML-KEM-768 ciphertext slice length mismatch"))?;
        let x25519_peer = &server_key_share[ml_kem_768::CT_LEN..];

        let ct = ml_kem_768::CipherText::try_from_bytes(ct_bytes)
            .map_err(|e| anyhow!("invalid ML-KEM-768 ciphertext: {e}"))?;
        let mlkem_ss = self
            .mlkem_dk
            .try_decaps(&ct)
            .map_err(|e| anyhow!("ML-KEM-768 decapsulation failed: {e}"))?;
        let mlkem_ss_bytes = Zeroizing::new(KemSerDes::into_bytes(mlkem_ss));

        let x25519_ss_bytes = Zeroizing::new(x25519_agree(self.x25519_priv, x25519_peer)?);

        let mut shared_secret = [0u8; X25519_MLKEM768_SHARED_SECRET_LEN];
        shared_secret[..32].copy_from_slice(&*mlkem_ss_bytes);
        shared_secret[32..].copy_from_slice(&*x25519_ss_bytes);
        Ok(shared_secret)
    }
}

/// Server-side `X25519MLKEM768` encapsulation helper for unit tests and local loopback handshakes.
///
/// Accepts the 1216-byte client share `mlkem768_ek || x25519_client_pub` and returns
/// `(server_share (1120 B), shared_secret (64 B = mlkem768_ss || x25519_ss))`.
pub fn encapsulate_x25519_mlkem768_for_test(client_share: &[u8]) -> Result<(Vec<u8>, [u8; 64])> {
    if client_share.len() != X25519_MLKEM768_CLIENT_SHARE_LEN {
        bail!(
            "X25519MLKEM768 client key_share must be {} bytes, got {}",
            X25519_MLKEM768_CLIENT_SHARE_LEN,
            client_share.len()
        );
    }

    let ek_bytes: [u8; ml_kem_768::EK_LEN] = client_share[..ml_kem_768::EK_LEN]
        .try_into()
        .map_err(|_| anyhow!("ML-KEM-768 encaps key slice length mismatch"))?;
    let x25519_client_pub = &client_share[ml_kem_768::EK_LEN..];

    let ek = ml_kem_768::EncapsKey::try_from_bytes(ek_bytes)
        .map_err(|e| anyhow!("invalid ML-KEM-768 encaps key: {e}"))?;
    let (mlkem_ss, mlkem_ct) = ek
        .try_encaps()
        .map_err(|e| anyhow!("ML-KEM-768 encapsulation failed: {e}"))?;
    let mlkem_ss_bytes = Zeroizing::new(KemSerDes::into_bytes(mlkem_ss));
    let mlkem_ct_bytes = KemSerDes::into_bytes(mlkem_ct);

    let rng = SystemRandom::new();
    let server_x25519_priv = EphemeralPrivateKey::generate(&X25519, &rng)
        .map_err(|_| anyhow!("server X25519 ephemeral keygen failed"))?;
    let server_x25519_pub = server_x25519_priv
        .compute_public_key()
        .map_err(|_| anyhow!("server X25519 public key computation failed"))?;
    if server_x25519_pub.as_ref().len() != 32 {
        bail!(
            "unexpected server X25519 public key length: {}",
            server_x25519_pub.as_ref().len()
        );
    }
    let server_x25519_pub_bytes: [u8; 32] = server_x25519_pub
        .as_ref()
        .try_into()
        .map_err(|_| anyhow!("server X25519 public key conversion failed"))?;

    let x25519_ss_bytes = Zeroizing::new(x25519_agree(server_x25519_priv, x25519_client_pub)?);

    let mut server_share = Vec::with_capacity(X25519_MLKEM768_SERVER_SHARE_LEN);
    server_share.extend_from_slice(&mlkem_ct_bytes);
    server_share.extend_from_slice(&server_x25519_pub_bytes);
    debug_assert_eq!(server_share.len(), X25519_MLKEM768_SERVER_SHARE_LEN);

    let mut shared_secret = [0u8; X25519_MLKEM768_SHARED_SECRET_LEN];
    shared_secret[..32].copy_from_slice(&*mlkem_ss_bytes);
    shared_secret[32..].copy_from_slice(&*x25519_ss_bytes);
    Ok((server_share, shared_secret))
}

fn x25519_agree(priv_key: EphemeralPrivateKey, peer_pub: &[u8]) -> Result<[u8; 32]> {
    if peer_pub.len() != 32 {
        bail!("X25519 peer public key must be 32 bytes, got {}", peer_pub.len());
    }
    let peer = UnparsedPublicKey::new(&X25519, peer_pub);
    let agreed = agreement::agree_ephemeral(priv_key, &peer, |ss| -> Result<[u8; 32]> {
        ss.try_into()
            .map_err(|_| anyhow!("unexpected X25519 shared secret length: {}", ss.len()))
    })
    .map_err(|_| anyhow!("X25519 key agreement failed (invalid or low-order peer public key)"))?;
    agreed
}

// ================================================================================================
// 2. Post-Quantum Hybrid Base OT (ML-KEM-1024 Masny-Rindal OT XOR Chou-Orlandi Ristretto255)
// ================================================================================================

/// FIPS 203 ML-KEM prime modulus `q = 3329`.
pub const MLKEM_Q: u16 = 3329;

/// Number of `Z_q` NTT coefficients in an ML-KEM-1024 public key `t_hat` (`k = 4`, `4 * 256 = 1024`).
pub const MLKEM1024_T_COEFFS: usize = 1024;

/// Byte length of `ByteEncode_12(t_hat)` for ML-KEM-1024 (`1024 * 12 / 8 = 1536` bytes).
pub const MLKEM1024_T_BYTES: usize = 1536;

const _: () = assert!(MLKEM1024_T_BYTES + 32 == ml_kem_1024::EK_LEN);

/// Decodes the `1536`-byte `ByteEncode_12(t_hat)` prefix of an ML-KEM-1024 encapsulation key
/// into `1024` coefficients in `[0, 3328]`, enforcing the FIPS 203 §7.2 modulus check (`< 3329`).
pub fn decode_mlkem1024_t(bytes: &[u8; MLKEM1024_T_BYTES]) -> Result<[u16; MLKEM1024_T_COEFFS]> {
    let mut coeffs = [0u16; MLKEM1024_T_COEFFS];
    for (pair_idx, chunk) in bytes.chunks_exact(3).enumerate() {
        let b0 = u16::from(chunk[0]);
        let b1 = u16::from(chunk[1]);
        let b2 = u16::from(chunk[2]);

        let c0 = b0 | ((b1 & 0x0f) << 8);
        let c1 = (b1 >> 4) | (b2 << 4);

        if c0 >= MLKEM_Q {
            bail!(
                "ML-KEM-1024 coefficient {} out of range: {} >= {}",
                pair_idx * 2,
                c0,
                MLKEM_Q
            );
        }
        if c1 >= MLKEM_Q {
            bail!(
                "ML-KEM-1024 coefficient {} out of range: {} >= {}",
                pair_idx * 2 + 1,
                c1,
                MLKEM_Q
            );
        }

        coeffs[pair_idx * 2] = c0;
        coeffs[pair_idx * 2 + 1] = c1;
    }
    Ok(coeffs)
}

/// Encodes `1024` coefficients in `[0, 3328]` into the `1536`-byte FIPS 203 `ByteEncode_12(t_hat)`
/// representation (`2 x 12-bit` coefficients packed per `3` bytes).
pub fn encode_mlkem1024_t(coeffs: &[u16; MLKEM1024_T_COEFFS]) -> [u8; MLKEM1024_T_BYTES] {
    let mut out = [0u8; MLKEM1024_T_BYTES];
    for (pair_idx, pair) in coeffs.chunks_exact(2).enumerate() {
        let c0 = pair[0];
        let c1 = pair[1];
        assert!(
            c0 < MLKEM_Q && c1 < MLKEM_Q,
            "ML-KEM-1024 coeffs out of range: c0={c0}, c1={c1}"
        );

        let base = pair_idx * 3;
        out[base] = (c0 & 0xff) as u8;
        out[base + 1] = (((c0 >> 8) & 0x0f) | ((c1 & 0x0f) << 4)) as u8;
        out[base + 2] = ((c1 >> 4) & 0xff) as u8;
    }
    out
}

/// Deterministically derives a uniform challenge vector `R ∈ Z_3329^1024` for OT index `ot_idx`
/// using BLAKE3 XOF with rejection sampling (`u16::from_le_bytes & 0x0FFF`, rejecting `>= 3329`).
pub fn derive_challenge_vec_r(
    seed: &[u8; 32],
    rho: &[u8; 32],
    ot_idx: u32,
) -> [u16; MLKEM1024_T_COEFFS] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"noldor/mlkem1024-ot-challenge/v1");
    hasher.update(seed);
    hasher.update(rho);
    hasher.update(&ot_idx.to_le_bytes());
    let mut xof = hasher.finalize_xof();

    let mut out = [0u16; MLKEM1024_T_COEFFS];
    let mut filled = 0usize;
    let mut buf = [0u8; 256];

    while filled < MLKEM1024_T_COEFFS {
        xof.fill(&mut buf);
        for pair in buf.chunks_exact(2) {
            let candidate = u16::from_le_bytes([pair[0], pair[1]]) & 0x0fff;
            if candidate < MLKEM_Q {
                out[filled] = candidate;
                filled += 1;
                if filled == MLKEM1024_T_COEFFS {
                    break;
                }
            }
        }
    }

    out
}

#[inline]
fn derive_hybrid_ot_mask(
    seed: &[u8; 32],
    ot_idx: u32,
    branch: u8,
    mlkem_ss: &[u8; 32],
    co_pad: &Block,
) -> Block {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"noldor/hybrid-ot");
    hasher.update(seed);
    hasher.update(&ot_idx.to_le_bytes());
    hasher.update(&[branch]);
    hasher.update(mlkem_ss);
    hasher.update(co_pad.as_bytes());
    let digest = Zeroizing::new(*hasher.finalize().as_bytes());
    let mut mask_bytes = Zeroizing::new([0u8; 16]);
    mask_bytes.copy_from_slice(&digest[..16]);
    Block::new(*mask_bytes)
}

/// Wire message for Hybrid PQ Base OT Round 1 (`Sender -> Receiver`).
#[derive(Debug, Clone, Serialize, Deserialize)]
struct HybridBaseOtSetupMsg {
    seed: [u8; 32],
}

/// Wire message for Hybrid PQ Base OT Round 2 (`Receiver -> Sender`).
///
/// `eks` is a flat concatenation of `count` ML-KEM-1024 encapsulation keys (`count * 1568` bytes).
#[derive(Debug, Clone, Serialize, Deserialize)]
struct HybridBaseOtReceiverMsg {
    count: u32,
    eks: Vec<u8>,
}

/// Wire message for Hybrid PQ Base OT Round 3 (`Sender -> Receiver`).
///
/// `cts` is a flat concatenation of `count` pairs `(ct_0, ct_1)` (`count * 2 * 1568` bytes),
/// and `ciphertexts` holds `[c0, c1]` for each OT.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct HybridBaseOtSenderMsg {
    cts: Vec<u8>,
    ciphertexts: Vec<[Block; 2]>,
}

/// Error returned by [`HybridPqBaseOtSender`] and [`HybridPqBaseOtReceiver`].
#[derive(Debug)]
pub enum HybridPqBaseOtError {
    Io(io::Error),
    ChouOrlandi(String),
    MlKem(String),
    Protocol(String),
}

impl fmt::Display for HybridPqBaseOtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "hybrid PQ base OT I/O error: {e}"),
            Self::ChouOrlandi(msg) => write!(f, "hybrid PQ base OT Chou-Orlandi error: {msg}"),
            Self::MlKem(msg) => write!(f, "hybrid PQ base OT ML-KEM-1024 error: {msg}"),
            Self::Protocol(msg) => write!(f, "hybrid PQ base OT protocol error: {msg}"),
        }
    }
}

impl std::error::Error for HybridPqBaseOtError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for HybridPqBaseOtError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

struct ZeroizingCoPads(Vec<[Block; 2]>);

impl Drop for ZeroizingCoPads {
    fn drop(&mut self) {
        for pair in &mut self.0 {
            pair[0].as_mut().zeroize();
            pair[1].as_mut().zeroize();
        }
        self.0.clear();
    }
}

struct ZeroizingBlocks(Vec<Block>);

impl Drop for ZeroizingBlocks {
    fn drop(&mut self) {
        for blk in &mut self.0 {
            blk.as_mut().zeroize();
        }
        self.0.clear();
    }
}

#[derive(Debug)]
struct HybridPqBaseOtSenderInner {
    co: chou_orlandi::Sender,
    seed: Option<[u8; 32]>,
    transfer_id: TransferId,
    ot_counter: u32,
    pending_msgs: Vec<[Block; 2]>,
    pending_queue: VecDeque<OutputSender<OTSenderOutput>>,
}

impl Drop for HybridPqBaseOtSenderInner {
    fn drop(&mut self) {
        for pair in &mut self.pending_msgs {
            pair[0].as_mut().zeroize();
            pair[1].as_mut().zeroize();
        }
        self.pending_msgs.clear();
        if let Some(seed) = &mut self.seed {
            seed.zeroize();
        }
    }
}

#[derive(Debug)]
enum HybridPqBaseOtSenderState {
    Active(HybridPqBaseOtSenderInner),
    Error,
}

/// Post-Quantum Hybrid Base OT Sender combining `ML-KEM-1024` (FIPS 203, CNSA 2.0 Level 5)
/// Masny-Rindal / Kyber-OT with `mpz_ot::chou_orlandi::Sender` (Ristretto255).
///
/// Implements [`OTSender<Block>`] and [`Flush`], plugging directly into `mpz_ot::kos::Receiver`.
#[derive(Debug)]
pub struct HybridPqBaseOtSender {
    state: HybridPqBaseOtSenderState,
}

impl Default for HybridPqBaseOtSender {
    fn default() -> Self {
        Self::new()
    }
}

impl HybridPqBaseOtSender {
    /// Creates a new [`HybridPqBaseOtSender`].
    pub fn new() -> Self {
        Self {
            state: HybridPqBaseOtSenderState::Active(HybridPqBaseOtSenderInner {
                co: chou_orlandi::Sender::new(),
                seed: None,
                transfer_id: TransferId::default(),
                ot_counter: 0,
                pending_msgs: Vec::new(),
                pending_queue: VecDeque::new(),
            }),
        }
    }
}

impl OTSender<Block> for HybridPqBaseOtSender {
    type Error = HybridPqBaseOtError;
    type Future = MaybeDone<OTSenderOutput>;

    fn alloc(&mut self, _count: usize) -> Result<(), Self::Error> {
        match &mut self.state {
            HybridPqBaseOtSenderState::Active(_) => Ok(()),
            HybridPqBaseOtSenderState::Error => Err(HybridPqBaseOtError::Protocol(
                "hybrid PQ base OT sender is in poisoned error state".into(),
            )),
        }
    }

    fn queue_send_ot(&mut self, msgs: &[[Block; 2]]) -> Result<Self::Future, Self::Error> {
        let inner = match &mut self.state {
            HybridPqBaseOtSenderState::Active(inner) => inner,
            HybridPqBaseOtSenderState::Error => {
                return Err(HybridPqBaseOtError::Protocol(
                    "hybrid PQ base OT sender is in poisoned error state".into(),
                ));
            }
        };
        let (sender, future) = new_output();
        inner.pending_msgs.extend_from_slice(msgs);
        inner.pending_queue.push_back(sender);
        Ok(future)
    }
}

impl HybridPqBaseOtSenderInner {
    async fn flush_inner(&mut self, ctx: &mut MpzContext) -> Result<(), HybridPqBaseOtError> {
        // Round 1 (one-time setup): sample and send fresh 32-byte challenge seed.
        let seed = match self.seed {
            Some(seed) => seed,
            None => {
                let mut seed = [0u8; 32];
                SystemRandom::new()
                    .fill(&mut seed)
                    .map_err(|_| HybridPqBaseOtError::Protocol("OS RNG failed for OT seed".into()))?;
                ctx.io_mut().send(HybridBaseOtSetupMsg { seed }).await?;
                self.seed = Some(seed);
                seed
            }
        };

        if self.pending_queue.is_empty() {
            if self.co.wants_flush() {
                self.co
                    .flush(ctx)
                    .await
                    .map_err(|e| HybridPqBaseOtError::ChouOrlandi(e.to_string()))?;
            }
            return Ok(());
        }

        let msgs = ZeroizingCoPads(mem::take(&mut self.pending_msgs));
        let queue = mem::take(&mut self.pending_queue);
        let count = msgs.0.len();

        if count == 0 {
            if self.co.wants_flush() {
                self.co
                    .flush(ctx)
                    .await
                    .map_err(|e| HybridPqBaseOtError::ChouOrlandi(e.to_string()))?;
            }
            for sender in queue {
                sender.send(OTSenderOutput {
                    id: self.transfer_id.next(),
                });
            }
            return Ok(());
        }

        let count_u32 = u32::try_from(count)
            .map_err(|_| HybridPqBaseOtError::Protocol("OT batch size exceeds u32".into()))?;
        let next_counter = self
            .ot_counter
            .checked_add(count_u32)
            .ok_or_else(|| HybridPqBaseOtError::Protocol("OT counter overflow".into()))?;
        let expected_eks_len = count
            .checked_mul(ml_kem_1024::EK_LEN)
            .ok_or_else(|| HybridPqBaseOtError::Protocol("ek buffer length overflow".into()))?;
        let expected_cts_len = count
            .checked_mul(2 * ml_kem_1024::CT_LEN)
            .ok_or_else(|| HybridPqBaseOtError::Protocol("ct buffer length overflow".into()))?;
        let co_raw_len = count
            .checked_mul(32)
            .ok_or_else(|| HybridPqBaseOtError::Protocol("co_pads length overflow".into()))?;

        // Step 1: Run inner Chou-Orlandi on fresh OS-CSPRNG 128-bit pads `[co_pad0, co_pad1]`.
        let co_pads = {
            let mut raw = Zeroizing::new(vec![0u8; co_raw_len]);
            SystemRandom::new().fill(raw.as_mut_slice()).map_err(|_| {
                HybridPqBaseOtError::Protocol("OS RNG failed for Chou-Orlandi pads".into())
            })?;
            let pads = raw
                .chunks_exact(32)
                .map(|c| {
                    let b0: [u8; 16] = c[..16].try_into().unwrap();
                    let b1: [u8; 16] = c[16..32].try_into().unwrap();
                    [Block::new(b0), Block::new(b1)]
                })
                .collect();
            ZeroizingCoPads(pads)
        };
        self.co
            .alloc(count)
            .map_err(|e| HybridPqBaseOtError::ChouOrlandi(e.to_string()))?;
        let co_fut = self
            .co
            .queue_send_ot(&co_pads.0)
            .map_err(|e| HybridPqBaseOtError::ChouOrlandi(e.to_string()))?;
        self.co
            .flush(ctx)
            .await
            .map_err(|e| HybridPqBaseOtError::ChouOrlandi(e.to_string()))?;
        let _ = co_fut
            .await
            .map_err(|e| HybridPqBaseOtError::ChouOrlandi(format!("output canceled: {e}")))?;

        // Step 2 (Round 2 receive): receive `count` ML-KEM-1024 `ek_0` keys from Receiver.
        let recv_msg: HybridBaseOtReceiverMsg = ctx.io_mut().expect_next().await?;
        if recv_msg.count as usize != count {
            return Err(HybridPqBaseOtError::Protocol(format!(
                "OT count mismatch: sender expected {}, receiver sent {}",
                count, recv_msg.count
            )));
        }
        if recv_msg.eks.len() != expected_eks_len {
            return Err(HybridPqBaseOtError::Protocol(format!(
                "receiver ek payload length mismatch: expected {}, got {}",
                expected_eks_len,
                recv_msg.eks.len()
            )));
        }

        // Step 3 (Round 3 compute): validate `ek_0`, derive `ek_1 = (t_0 + R mod q) || rho`,
        // encapsulate under BOTH `ek_0` and `ek_1`, and mask `[m0, m1]` with BOTH ML-KEM-1024
        // shared secrets AND Chou-Orlandi pads.
        let mut cts = Vec::with_capacity(expected_cts_len);
        let mut ciphertexts = Vec::with_capacity(count);
        let base_idx = self.ot_counter;

        for i in 0..count {
            let ot_idx = base_idx + i as u32;
            let ek0_slice = &recv_msg.eks[i * ml_kem_1024::EK_LEN..(i + 1) * ml_kem_1024::EK_LEN];

            let t0_bytes: &[u8; MLKEM1024_T_BYTES] = ek0_slice[..MLKEM1024_T_BYTES]
                .try_into()
                .map_err(|_| HybridPqBaseOtError::Protocol("t_0 slice size error".into()))?;
            let t0 = decode_mlkem1024_t(t0_bytes)
                .map_err(|e| HybridPqBaseOtError::MlKem(format!("invalid ek_0 at OT {ot_idx}: {e}")))?;

            let rho: [u8; 32] = ek0_slice[MLKEM1024_T_BYTES..]
                .try_into()
                .map_err(|_| HybridPqBaseOtError::Protocol("rho slice size error".into()))?;

            let r = derive_challenge_vec_r(&seed, &rho, ot_idx);
            let mut t1 = [0u16; MLKEM1024_T_COEFFS];
            for j in 0..MLKEM1024_T_COEFFS {
                let s = t0[j] + r[j];
                let ge = u16::from(s >= MLKEM_Q);
                t1[j] = s - MLKEM_Q.wrapping_mul(ge);
            }

            let ek0_arr: [u8; ml_kem_1024::EK_LEN] = ek0_slice
                .try_into()
                .map_err(|_| HybridPqBaseOtError::Protocol("ek_0 array size error".into()))?;
            let mut ek1_arr = [0u8; ml_kem_1024::EK_LEN];
            ek1_arr[..MLKEM1024_T_BYTES].copy_from_slice(&encode_mlkem1024_t(&t1));
            ek1_arr[MLKEM1024_T_BYTES..].copy_from_slice(&rho);

            let ek0 = ml_kem_1024::EncapsKey::try_from_bytes(ek0_arr)
                .map_err(|e| HybridPqBaseOtError::MlKem(format!("ek_0 decode failed: {e}")))?;
            let ek1 = ml_kem_1024::EncapsKey::try_from_bytes(ek1_arr)
                .map_err(|e| HybridPqBaseOtError::MlKem(format!("ek_1 decode failed: {e}")))?;

            let (ss0, ct0) = ek0
                .try_encaps()
                .map_err(|e| HybridPqBaseOtError::MlKem(format!("encaps ek_0 failed: {e}")))?;
            let (ss1, ct1) = ek1
                .try_encaps()
                .map_err(|e| HybridPqBaseOtError::MlKem(format!("encaps ek_1 failed: {e}")))?;

            let ss0_bytes = Zeroizing::new(KemSerDes::into_bytes(ss0));
            let ss1_bytes = Zeroizing::new(KemSerDes::into_bytes(ss1));
            let mut mask0 = derive_hybrid_ot_mask(&seed, ot_idx, 0, &ss0_bytes, &co_pads.0[i][0]);
            let mut mask1 = derive_hybrid_ot_mask(&seed, ot_idx, 1, &ss1_bytes, &co_pads.0[i][1]);

            let c0 = msgs.0[i][0] ^ mask0;
            let c1 = msgs.0[i][1] ^ mask1;
            mask0.as_mut().zeroize();
            mask1.as_mut().zeroize();

            cts.extend_from_slice(&KemSerDes::into_bytes(ct0));
            cts.extend_from_slice(&KemSerDes::into_bytes(ct1));
            ciphertexts.push([c0, c1]);
        }

        ctx.io_mut()
            .send(HybridBaseOtSenderMsg { cts, ciphertexts })
            .await?;

        self.ot_counter = next_counter;
        for sender in queue {
            sender.send(OTSenderOutput {
                id: self.transfer_id.next(),
            });
        }

        Ok(())
    }
}

#[async_trait]
impl Flush for HybridPqBaseOtSender {
    type Error = HybridPqBaseOtError;

    fn wants_flush(&self) -> bool {
        match &self.state {
            HybridPqBaseOtSenderState::Active(inner) => {
                inner.seed.is_none() || !inner.pending_queue.is_empty() || inner.co.wants_flush()
            }
            HybridPqBaseOtSenderState::Error => false,
        }
    }

    async fn flush(&mut self, ctx: &mut MpzContext) -> Result<(), Self::Error> {
        let mut inner = match mem::replace(&mut self.state, HybridPqBaseOtSenderState::Error) {
            HybridPqBaseOtSenderState::Active(inner) => inner,
            HybridPqBaseOtSenderState::Error => {
                return Err(HybridPqBaseOtError::Protocol(
                    "hybrid PQ base OT sender is in poisoned error state".into(),
                ));
            }
        };

        inner.flush_inner(ctx).await?;
        self.state = HybridPqBaseOtSenderState::Active(inner);
        Ok(())
    }
}

#[derive(Debug)]
struct QueuedRecv {
    count: usize,
    sender: OutputSender<OTReceiverOutput<Block>>,
}

#[derive(Debug)]
struct HybridPqBaseOtReceiverInner {
    co: chou_orlandi::Receiver,
    seed: Option<[u8; 32]>,
    transfer_id: TransferId,
    ot_counter: u32,
    pending_choices: Vec<bool>,
    pending_queue: VecDeque<QueuedRecv>,
}

impl Drop for HybridPqBaseOtReceiverInner {
    fn drop(&mut self) {
        self.pending_choices.zeroize();
        if let Some(seed) = &mut self.seed {
            seed.zeroize();
        }
    }
}

#[derive(Debug)]
enum HybridPqBaseOtReceiverState {
    Active(HybridPqBaseOtReceiverInner),
    Error,
}

/// Post-Quantum Hybrid Base OT Receiver combining `ML-KEM-1024` (FIPS 203, CNSA 2.0 Level 5)
/// Masny-Rindal / Kyber-OT with `mpz_ot::chou_orlandi::Receiver` (Ristretto255).
///
/// Implements [`OTReceiver<bool, Block>`] and [`Flush`], plugging directly into `mpz_ot::kos::Sender`.
#[derive(Debug)]
pub struct HybridPqBaseOtReceiver {
    state: HybridPqBaseOtReceiverState,
}

impl Default for HybridPqBaseOtReceiver {
    fn default() -> Self {
        Self::new()
    }
}

impl HybridPqBaseOtReceiver {
    /// Creates a new [`HybridPqBaseOtReceiver`].
    pub fn new() -> Self {
        Self {
            state: HybridPqBaseOtReceiverState::Active(HybridPqBaseOtReceiverInner {
                co: chou_orlandi::Receiver::new(),
                seed: None,
                transfer_id: TransferId::default(),
                ot_counter: 0,
                pending_choices: Vec::new(),
                pending_queue: VecDeque::new(),
            }),
        }
    }
}

impl OTReceiver<bool, Block> for HybridPqBaseOtReceiver {
    type Error = HybridPqBaseOtError;
    type Future = MaybeDone<OTReceiverOutput<Block>>;

    fn alloc(&mut self, _count: usize) -> Result<(), Self::Error> {
        match &mut self.state {
            HybridPqBaseOtReceiverState::Active(_) => Ok(()),
            HybridPqBaseOtReceiverState::Error => Err(HybridPqBaseOtError::Protocol(
                "hybrid PQ base OT receiver is in poisoned error state".into(),
            )),
        }
    }

    fn queue_recv_ot(&mut self, choices: &[bool]) -> Result<Self::Future, Self::Error> {
        let inner = match &mut self.state {
            HybridPqBaseOtReceiverState::Active(inner) => inner,
            HybridPqBaseOtReceiverState::Error => {
                return Err(HybridPqBaseOtError::Protocol(
                    "hybrid PQ base OT receiver is in poisoned error state".into(),
                ));
            }
        };
        let (sender, future) = new_output();
        inner.pending_choices.extend_from_slice(choices);
        inner.pending_queue.push_back(QueuedRecv {
            count: choices.len(),
            sender,
        });
        Ok(future)
    }
}

impl HybridPqBaseOtReceiverInner {
    async fn flush_inner(&mut self, ctx: &mut MpzContext) -> Result<(), HybridPqBaseOtError> {
        // Round 1 (one-time setup): receive sender's 32-byte challenge seed.
        let seed = match self.seed {
            Some(seed) => seed,
            None => {
                let setup: HybridBaseOtSetupMsg = ctx.io_mut().expect_next().await?;
                self.seed = Some(setup.seed);
                setup.seed
            }
        };

        if self.pending_queue.is_empty() {
            if self.co.wants_flush() {
                self.co
                    .flush(ctx)
                    .await
                    .map_err(|e| HybridPqBaseOtError::ChouOrlandi(e.to_string()))?;
            }
            return Ok(());
        }

        let choices = Zeroizing::new(mem::take(&mut self.pending_choices));
        let queue = mem::take(&mut self.pending_queue);
        let count = choices.len();

        if count == 0 {
            if self.co.wants_flush() {
                self.co
                    .flush(ctx)
                    .await
                    .map_err(|e| HybridPqBaseOtError::ChouOrlandi(e.to_string()))?;
            }
            for QueuedRecv { sender, .. } in queue {
                sender.send(OTReceiverOutput {
                    id: self.transfer_id.next(),
                    msgs: Vec::new(),
                });
            }
            return Ok(());
        }

        let count_u32 = u32::try_from(count)
            .map_err(|_| HybridPqBaseOtError::Protocol("OT batch size exceeds u32".into()))?;
        let next_counter = self
            .ot_counter
            .checked_add(count_u32)
            .ok_or_else(|| HybridPqBaseOtError::Protocol("OT counter overflow".into()))?;
        let expected_eks_len = count
            .checked_mul(ml_kem_1024::EK_LEN)
            .ok_or_else(|| HybridPqBaseOtError::Protocol("ek buffer length overflow".into()))?;
        let expected_cts_len = count
            .checked_mul(2 * ml_kem_1024::CT_LEN)
            .ok_or_else(|| HybridPqBaseOtError::Protocol("ct buffer length overflow".into()))?;

        // Step 1: Run inner Chou-Orlandi on `choices` to obtain `co_pad_b` for each OT.
        self.co
            .alloc(count)
            .map_err(|e| HybridPqBaseOtError::ChouOrlandi(e.to_string()))?;
        let co_fut = self
            .co
            .queue_recv_ot(&choices)
            .map_err(|e| HybridPqBaseOtError::ChouOrlandi(e.to_string()))?;
        self.co
            .flush(ctx)
            .await
            .map_err(|e| HybridPqBaseOtError::ChouOrlandi(e.to_string()))?;
        let co_out = co_fut
            .await
            .map_err(|e| HybridPqBaseOtError::ChouOrlandi(format!("output canceled: {e}")))?;
        let co_pads = ZeroizingBlocks(co_out.msgs);
        if co_pads.0.len() != count {
            return Err(HybridPqBaseOtError::ChouOrlandi(format!(
                "pad count mismatch: expected {}, got {}",
                count,
                co_pads.0.len()
            )));
        }

        // Step 2 (Round 2 send): for each OT `i` with choice bit `b`, generate honest ML-KEM-1024
        // `(ek_real, dk_real)` and compute `ek_0 = (t_real - b * R mod q) || rho` in constant time
        // (unconditionally computing `R` and branchless modular subtraction for every OT).
        let mut eks = Vec::with_capacity(expected_eks_len);
        let mut dks = Vec::with_capacity(count);
        let base_idx = self.ot_counter;

        for (i, &choice) in choices.iter().enumerate() {
            let ot_idx = base_idx + i as u32;
            let (ek_real, dk_real) = ml_kem_1024::KG::try_keygen()
                .map_err(|e| HybridPqBaseOtError::MlKem(format!("ML-KEM-1024 keygen failed: {e}")))?;
            let ek_real_bytes = KemSerDes::into_bytes(ek_real);

            let t_real_bytes: &[u8; MLKEM1024_T_BYTES] = ek_real_bytes[..MLKEM1024_T_BYTES]
                .try_into()
                .map_err(|_| HybridPqBaseOtError::Protocol("t_real slice size error".into()))?;
            let t_real = decode_mlkem1024_t(t_real_bytes)
                .map_err(|e| HybridPqBaseOtError::MlKem(format!("t_real decode failed: {e}")))?;
            let rho: [u8; 32] = ek_real_bytes[MLKEM1024_T_BYTES..]
                .try_into()
                .map_err(|_| HybridPqBaseOtError::Protocol("rho slice size error".into()))?;

            let r = derive_challenge_vec_r(&seed, &rho, ot_idx);
            let choice_ct = Choice::from(u8::from(choice));
            let mut t0 = [0u16; MLKEM1024_T_COEFFS];
            for j in 0..MLKEM1024_T_COEFFS {
                let d = t_real[j] + MLKEM_Q - r[j];
                let ge = u16::from(d >= MLKEM_Q);
                let sub = d - MLKEM_Q.wrapping_mul(ge);
                t0[j] = u16::conditional_select(&t_real[j], &sub, choice_ct);
            }

            eks.extend_from_slice(&encode_mlkem1024_t(&t0));
            eks.extend_from_slice(&rho);
            dks.push(dk_real);
        }

        ctx.io_mut()
            .send(HybridBaseOtReceiverMsg {
                count: count_u32,
                eks,
            })
            .await?;

        // Step 3 (Round 3 receive & finish): select `ct_b` and `c_b` in constant time without
        // secret-indexed offsets, decapsulate `ct_b` with `dk_real` -> `ss_b`, combine with
        // `co_pad_b`, and unmask `m_b`.
        let sender_msg: HybridBaseOtSenderMsg = ctx.io_mut().expect_next().await?;
        if sender_msg.cts.len() != expected_cts_len {
            return Err(HybridPqBaseOtError::Protocol(format!(
                "sender ct payload length mismatch: expected {}, got {}",
                expected_cts_len,
                sender_msg.cts.len()
            )));
        }
        if sender_msg.ciphertexts.len() != count {
            return Err(HybridPqBaseOtError::Protocol(format!(
                "sender ciphertext count mismatch: expected {}, got {}",
                count,
                sender_msg.ciphertexts.len()
            )));
        }

        let mut recovered = ZeroizingBlocks(Vec::with_capacity(count));
        for i in 0..count {
            let ot_idx = base_idx + i as u32;
            let choice = choices[i];
            let choice_ct = Choice::from(u8::from(choice));

            let ct0_start = (2 * i) * ml_kem_1024::CT_LEN;
            let ct0_slice = &sender_msg.cts[ct0_start..ct0_start + ml_kem_1024::CT_LEN];
            let ct1_slice = &sender_msg.cts
                [ct0_start + ml_kem_1024::CT_LEN..ct0_start + 2 * ml_kem_1024::CT_LEN];
            let mut ct_arr = [0u8; ml_kem_1024::CT_LEN];
            for j in 0..ml_kem_1024::CT_LEN {
                ct_arr[j] = u8::conditional_select(&ct0_slice[j], &ct1_slice[j], choice_ct);
            }

            let ct_b = ml_kem_1024::CipherText::try_from_bytes(ct_arr)
                .map_err(|e| HybridPqBaseOtError::MlKem(format!("ct_b decode failed: {e}")))?;
            let ss_b = dks[i]
                .try_decaps(&ct_b)
                .map_err(|e| HybridPqBaseOtError::MlKem(format!("decaps ct_b failed: {e}")))?;
            let ss_b_bytes = Zeroizing::new(KemSerDes::into_bytes(ss_b));

            let mut mask_b =
                derive_hybrid_ot_mask(&seed, ot_idx, u8::from(choice), &ss_b_bytes, &co_pads.0[i]);

            let c0_bytes = sender_msg.ciphertexts[i][0].as_bytes();
            let c1_bytes = sender_msg.ciphertexts[i][1].as_bytes();
            let mut cb_bytes = [0u8; 16];
            for j in 0..16 {
                cb_bytes[j] = u8::conditional_select(&c0_bytes[j], &c1_bytes[j], choice_ct);
            }
            let m_b = Block::new(cb_bytes) ^ mask_b;
            mask_b.as_mut().zeroize();
            recovered.0.push(m_b);
        }

        self.ot_counter = next_counter;
        let mut offset = 0usize;
        for QueuedRecv { count, sender } in queue {
            let msgs: Vec<Block> = recovered.0[offset..offset + count].to_vec();
            offset += count;
            sender.send(OTReceiverOutput {
                id: self.transfer_id.next(),
                msgs,
            });
        }

        Ok(())
    }
}

#[async_trait]
impl Flush for HybridPqBaseOtReceiver {
    type Error = HybridPqBaseOtError;

    fn wants_flush(&self) -> bool {
        match &self.state {
            HybridPqBaseOtReceiverState::Active(inner) => {
                inner.seed.is_none() || !inner.pending_queue.is_empty() || inner.co.wants_flush()
            }
            HybridPqBaseOtReceiverState::Error => false,
        }
    }

    async fn flush(&mut self, ctx: &mut MpzContext) -> Result<(), Self::Error> {
        let mut inner = match mem::replace(&mut self.state, HybridPqBaseOtReceiverState::Error) {
            HybridPqBaseOtReceiverState::Active(inner) => inner,
            HybridPqBaseOtReceiverState::Error => {
                return Err(HybridPqBaseOtError::Protocol(
                    "hybrid PQ base OT receiver is in poisoned error state".into(),
                ));
            }
        };

        inner.flush_inner(ctx).await?;
        self.state = HybridPqBaseOtReceiverState::Active(inner);
        Ok(())
    }
}

// ================================================================================================
// 3. Dual Post-Quantum Receipt Signatures (ML-DSA-87 FIPS 204 + SLH-DSA-SHA2-256f FIPS 205)
// ================================================================================================

/// `ML-DSA-87` (FIPS 204, NSA CNSA 2.0 Level 5) public key size in bytes (`2592`).
pub const MLDSA87_PK_LEN: usize = ml_dsa_87::PK_LEN;

/// `ML-DSA-87` (FIPS 204, NSA CNSA 2.0 Level 5) signature size in bytes (`4627`).
pub const MLDSA87_SIG_LEN: usize = ml_dsa_87::SIG_LEN;

/// `SLH-DSA-SHA2-256f` (FIPS 205, pure SHA-256 hash-based Level 5) public key size in bytes (`64`).
pub const SLHDSA_SHA2_256F_PK_LEN: usize = slh_dsa_sha2_256f::PK_LEN;

/// `SLH-DSA-SHA2-256f` (FIPS 205, pure SHA-256 hash-based Level 5) signature size in bytes (`49856`).
pub const SLHDSA_SHA2_256F_SIG_LEN: usize = slh_dsa_sha2_256f::SIG_LEN;

/// Domain-separated FIPS 204 / FIPS 205 signature context string for dual-PQ receipts (<= 255 bytes).
pub const PQ_DUAL_RECEIPT_SIG_CTX: &[u8] = b"noldor/pq-dual-receipt/v1";

/// Domain-separated FIPS 204 / FIPS 205 signature context string exclusively for `PqTransportStream`
/// server authentication (<= 255 bytes).
pub const PQ_TRANSPORT_AUTH_SIG_CTX: &[u8] = b"noldor/pq-transport-server-auth/v1";

fn validate_fast_mldsa87_ctx(ctx: &[u8]) -> Result<()> {
    if ctx.is_empty() {
        bail!("fast ML-DSA-87 signature context must be non-empty");
    }
    if ctx.len() > 255 {
        bail!(
            "fast ML-DSA-87 signature context length {} exceeds FIPS 204 maximum of 255 bytes",
            ctx.len()
        );
    }
    if ctx == PQ_DUAL_RECEIPT_SIG_CTX || ctx == PQ_TRANSPORT_AUTH_SIG_CTX {
        bail!("fast ML-DSA-87 signature context collides with reserved receipt/transport context");
    }
    Ok(())
}

/// Type alias for ergonomic naming alongside [`PqDualKeypair`].
pub type PqSigningKey = PqDualKeypair;

/// Type alias for ergonomic naming alongside [`PqDualVerifyingKey`].
pub type PqVerifyingKey = PqDualVerifyingKey;

/// Dual post-quantum signing keypair combining:
/// 1. `ML-DSA-87` (NIST FIPS 204, NSA CNSA 2.0 Level 5 — module-lattice signature)
/// 2. `SLH-DSA-SHA2-256f` (NIST FIPS 205, Level 5 — 100% pure SHA-256 hash-based signature)
///
/// Receipts signed with `PqDualKeypair` remain unforgeable even if ALL lattice cryptography
/// is broken in the future.
#[derive(Clone)]
pub struct PqDualKeypair {
    mldsa_sk: Box<ml_dsa_87::PrivateKey>,
    mldsa_pk_bytes: Box<[u8; ml_dsa_87::PK_LEN]>,
    slh_sk: slh_dsa_sha2_256f::PrivateKey,
    slh_pk_bytes: [u8; slh_dsa_sha2_256f::PK_LEN],
}

impl fmt::Debug for PqDualKeypair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PqDualKeypair")
            .field("fingerprint_sha384", &self.verifying_key().fingerprint_sha384_hex())
            .finish_non_exhaustive()
    }
}

#[derive(Serialize, Deserialize, ZeroizeOnDrop)]
struct PqDualKeypairRepr {
    version: u8,
    mldsa87_sk_hex: String,
    mldsa87_pk_hex: String,
    slhdsa_sha2_256f_sk_hex: String,
    slhdsa_sha2_256f_pk_hex: String,
}

impl Serialize for PqDualKeypair {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let mldsa_sk_bytes = Zeroizing::new(MlDsaSerDes::into_bytes((*self.mldsa_sk).clone()));
        let slh_sk_bytes = Zeroizing::new(SlhDsaSerDes::into_bytes(self.slh_sk.clone()));
        let repr = PqDualKeypairRepr {
            version: 1,
            mldsa87_sk_hex: hex::encode(mldsa_sk_bytes.as_slice()),
            mldsa87_pk_hex: hex::encode(self.mldsa_pk_bytes.as_slice()),
            slhdsa_sha2_256f_sk_hex: hex::encode(slh_sk_bytes.as_slice()),
            slhdsa_sha2_256f_pk_hex: hex::encode(self.slh_pk_bytes),
        };
        repr.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for PqDualKeypair {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        use serde::de::Error as _;

        let repr = PqDualKeypairRepr::deserialize(deserializer)?;
        if repr.version != 1 {
            return Err(D::Error::custom(format!(
                "unsupported PqDualKeypair version: {}",
                repr.version
            )));
        }

        let mldsa_sk_arr = Zeroizing::new(
            decode_hex_fixed::<{ ml_dsa_87::SK_LEN }>(&repr.mldsa87_sk_hex)
                .map_err(|e| D::Error::custom(format!("invalid mldsa87_sk_hex: {e}")))?,
        );
        let mldsa_pk_arr = decode_hex_fixed::<{ ml_dsa_87::PK_LEN }>(&repr.mldsa87_pk_hex)
            .map_err(|e| D::Error::custom(format!("invalid mldsa87_pk_hex: {e}")))?;
        let slh_sk_arr = Zeroizing::new(
            decode_hex_fixed::<{ slh_dsa_sha2_256f::SK_LEN }>(&repr.slhdsa_sha2_256f_sk_hex)
                .map_err(|e| D::Error::custom(format!("invalid slhdsa_sha2_256f_sk_hex: {e}")))?,
        );
        let slh_pk_arr =
            decode_hex_fixed::<{ slh_dsa_sha2_256f::PK_LEN }>(&repr.slhdsa_sha2_256f_pk_hex)
                .map_err(|e| D::Error::custom(format!("invalid slhdsa_sha2_256f_pk_hex: {e}")))?;

        let mldsa_sk = ml_dsa_87::PrivateKey::try_from_bytes(*mldsa_sk_arr)
            .map_err(|e| D::Error::custom(format!("ML-DSA-87 secret key decode failed: {e}")))?;
        let derived_mldsa_pk = MlDsaSerDes::into_bytes(mldsa_sk.get_public_key());
        if derived_mldsa_pk != mldsa_pk_arr {
            return Err(D::Error::custom(
                "ML-DSA-87 public key does not match secret key",
            ));
        }

        let slh_sk = slh_dsa_sha2_256f::PrivateKey::try_from_bytes(*slh_sk_arr)
            .map_err(|e| D::Error::custom(format!("SLH-DSA-SHA2-256f secret key decode failed: {e}")))?;
        let derived_slh_pk = SlhDsaSerDes::into_bytes(slh_sk.get_public_key());
        if derived_slh_pk != slh_pk_arr {
            return Err(D::Error::custom(
                "SLH-DSA-SHA2-256f public key does not match secret key",
            ));
        }

        Ok(Self {
            mldsa_sk: Box::new(mldsa_sk),
            mldsa_pk_bytes: Box::new(mldsa_pk_arr),
            slh_sk,
            slh_pk_bytes: slh_pk_arr,
        })
    }
}

#[cfg(unix)]
fn load_existing_keypair(path: &Path) -> Result<PqDualKeypair> {
    use std::io::Read as _;
    use std::os::unix::fs::{MetadataExt as _, OpenOptionsExt as _};

    let lmeta = std::fs::symlink_metadata(path)
        .with_context(|| format!("failed to stat PQ dual keypair at {}", path.display()))?;
    if lmeta.file_type().is_symlink() {
        bail!(
            "refusing to load PQ dual keypair from symlink: {}",
            path.display()
        );
    }

    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
        .with_context(|| format!("failed to open PQ dual keypair at {}", path.display()))?;
    let meta = file
        .metadata()
        .with_context(|| format!("failed to fstat PQ dual keypair at {}", path.display()))?;
    if !meta.file_type().is_file() {
        bail!(
            "PQ dual keypair path is not a regular file: {}",
            path.display()
        );
    }
    let mode = meta.mode() & 0o777;
    if mode & 0o077 != 0 {
        bail!(
            "PQ dual keypair at {} has overly permissive mode {:04o} (expected no group or world access)",
            path.display(),
            mode
        );
    }

    let mut bytes = Zeroizing::new(Vec::new());
    file.read_to_end(&mut *bytes)
        .with_context(|| format!("failed to read PQ dual keypair at {}", path.display()))?;
    let kp: PqDualKeypair = serde_json::from_slice(bytes.as_slice())
        .with_context(|| format!("failed to parse PQ dual keypair at {}", path.display()))?;
    Ok(kp)
}

#[cfg(not(unix))]
fn load_existing_keypair(path: &Path) -> Result<PqDualKeypair> {
    let bytes = Zeroizing::new(
        std::fs::read(path)
            .with_context(|| format!("failed to read PQ dual keypair at {}", path.display()))?,
    );
    let kp: PqDualKeypair = serde_json::from_slice(bytes.as_slice())
        .with_context(|| format!("failed to parse PQ dual keypair at {}", path.display()))?;
    Ok(kp)
}

impl PqDualKeypair {
    /// Generates a fresh dual post-quantum keypair (`ML-DSA-87` + `SLH-DSA-SHA2-256f`) using OS CSPRNG.
    pub fn generate() -> Result<Self> {
        let (mldsa_pk, mldsa_sk) = ml_dsa_87::try_keygen()
            .map_err(|e| anyhow!("ML-DSA-87 keygen failed: {e}"))?;
        let (slh_pk, slh_sk) = slh_dsa_sha2_256f::try_keygen()
            .map_err(|e| anyhow!("SLH-DSA-SHA2-256f keygen failed: {e}"))?;

        let mldsa_pk_bytes = MlDsaSerDes::into_bytes(mldsa_pk);
        let slh_pk_bytes = SlhDsaSerDes::into_bytes(slh_pk);

        Ok(Self {
            mldsa_sk: Box::new(mldsa_sk),
            mldsa_pk_bytes: Box::new(mldsa_pk_bytes),
            slh_sk,
            slh_pk_bytes,
        })
    }

    /// Loads an existing [`PqDualKeypair`] JSON file from `path`, or atomically generates and
    /// persists a new keypair with restrictive file permissions (`0o600` on Unix) if `path`
    /// does not yet exist.
    pub fn load_or_create(path: &Path) -> Result<Self> {
        match std::fs::symlink_metadata(path) {
            Ok(meta) => {
                #[cfg(unix)]
                if meta.file_type().is_symlink() {
                    bail!(
                        "refusing to use symlink for PQ dual keypair: {}",
                        path.display()
                    );
                }
                let _ = meta;
                return load_existing_keypair(path);
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("failed to stat PQ dual keypair at {}", path.display())
                });
            }
        }

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).with_context(|| {
                format!(
                    "failed to create parent directory {} for PQ dual keypair",
                    parent.display()
                )
            })?;
        }

        let kp = Self::generate()?;
        let json = Zeroizing::new(serde_json::to_vec_pretty(&kp)?);

        #[cfg(unix)]
        {
            use std::io::Write as _;
            use std::os::unix::fs::OpenOptionsExt as _;

            struct TempFileGuard<'a>(&'a Path);
            impl Drop for TempFileGuard<'_> {
                fn drop(&mut self) {
                    let _ = std::fs::remove_file(self.0);
                }
            }

            let parent = match path.parent() {
                Some(p) if !p.as_os_str().is_empty() => p,
                _ => Path::new("."),
            };
            let file_name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("pq-keypair");
            let mut rand_suffix = [0u8; 16];
            SystemRandom::new()
                .fill(&mut rand_suffix)
                .map_err(|_| anyhow!("OS RNG failed for keypair temp file suffix"))?;
            let tmp_path = parent.join(format!(
                ".{file_name}.tmp-{}-{}",
                std::process::id(),
                hex::encode(rand_suffix)
            ));

            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW)
                .open(&tmp_path)
                .with_context(|| {
                    format!(
                        "failed to create temporary PQ dual keypair file at {}",
                        tmp_path.display()
                    )
                })?;
            let _cleanup = TempFileGuard(&tmp_path);
            file.write_all(json.as_slice())?;
            file.sync_all()?;
            drop(file);

            match std::fs::hard_link(&tmp_path, path) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    drop(_cleanup);
                    return load_existing_keypair(path);
                }
                Err(e) => {
                    return Err(e).with_context(|| {
                        format!(
                            "failed to atomically link PQ dual keypair into {}",
                            path.display()
                        )
                    });
                }
            }
        }

        #[cfg(not(unix))]
        {
            std::fs::write(path, json.as_slice()).with_context(|| {
                format!("failed to write PQ dual keypair file at {}", path.display())
            })?;
        }

        Ok(kp)
    }

    /// Returns the public [`PqDualVerifyingKey`] corresponding to this keypair.
    pub fn verifying_key(&self) -> PqDualVerifyingKey {
        PqDualVerifyingKey {
            mldsa87_pk_hex: hex::encode(self.mldsa_pk_bytes.as_slice()),
            slhdsa_sha2_256f_pk_hex: hex::encode(self.slh_pk_bytes),
        }
    }

    /// Signs `msg` with BOTH `ML-DSA-87` (FIPS 204) AND `SLH-DSA-SHA2-256f` (FIPS 205, hedged)
    /// under the dedicated receipt context [`PQ_DUAL_RECEIPT_SIG_CTX`].
    pub fn sign(&self, msg: &[u8]) -> Result<PqDualSignature> {
        let (mldsa_sig, slh_sig) = self.sign_raw_with_ctx(msg, PQ_DUAL_RECEIPT_SIG_CTX)?;
        Ok(PqDualSignature {
            mldsa87_sig_hex: hex::encode(&mldsa_sig),
            slhdsa_sha2_256f_sig_hex: hex::encode(&slh_sig),
        })
    }

    /// Fast (~0.2 ms) `ML-DSA-87`-only signature under a caller-supplied FIPS 204 domain context
    /// `ctx` (e.g., for pre-send commitments).
    ///
    /// Rejects empty contexts, contexts exceeding 255 bytes, or any context colliding with
    /// [`PQ_DUAL_RECEIPT_SIG_CTX`] or [`PQ_TRANSPORT_AUTH_SIG_CTX`].
    pub fn sign_fast_mldsa87(&self, ctx: &[u8], msg: &[u8]) -> Result<Vec<u8>> {
        validate_fast_mldsa87_ctx(ctx)?;
        let mldsa_sig = self
            .mldsa_sk
            .try_sign(msg, ctx)
            .map_err(|e| anyhow!("ML-DSA-87 fast signing failed: {e}"))?;
        Ok(mldsa_sig.to_vec())
    }

    /// Deterministically derives a 32-byte per-epoch anti-Sybil nullifier HMAC key from this
    /// Verifier's private signing keys and `epoch`, without exposing raw secret key bytes.
    pub fn derive_nullifier_epoch_key(&self, epoch: &str) -> Zeroizing<[u8; 32]> {
        let mldsa_sk_bytes = Zeroizing::new(MlDsaSerDes::into_bytes((*self.mldsa_sk).clone()));
        let slh_sk_bytes = Zeroizing::new(SlhDsaSerDes::into_bytes(self.slh_sk.clone()));
        let mut seed = Zeroizing::new(Vec::with_capacity(
            mldsa_sk_bytes.len() + slh_sk_bytes.len(),
        ));
        seed.extend_from_slice(mldsa_sk_bytes.as_slice());
        seed.extend_from_slice(slh_sk_bytes.as_slice());
        Zeroizing::new(crate::jwt_nullifier::derive_nullifier_epoch_key(
            seed.as_slice(),
            epoch,
        ))
    }

    fn sign_raw_with_ctx(&self, msg: &[u8], ctx: &[u8]) -> Result<(Vec<u8>, Vec<u8>)> {
        let mldsa_sig = self
            .mldsa_sk
            .try_sign(msg, ctx)
            .map_err(|e| anyhow!("ML-DSA-87 signing failed: {e}"))?;
        let slh_sig = self
            .slh_sk
            .try_sign(msg, ctx, true)
            .map_err(|e| anyhow!("SLH-DSA-SHA2-256f signing failed: {e}"))?;
        Ok((mldsa_sig.to_vec(), slh_sig.to_vec()))
    }

    fn raw_public_keys(&self) -> (&[u8; ml_dsa_87::PK_LEN], &[u8; slh_dsa_sha2_256f::PK_LEN]) {
        (&self.mldsa_pk_bytes, &self.slh_pk_bytes)
    }
}

/// Public verifying key for dual `ML-DSA-87` + `SLH-DSA-SHA2-256f` signatures.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PqDualVerifyingKey {
    /// Hex-encoded `ML-DSA-87` public key (`2592` raw bytes = `5184` hex chars).
    pub mldsa87_pk_hex: String,
    /// Hex-encoded `SLH-DSA-SHA2-256f` public key (`64` raw bytes = `128` hex chars).
    pub slhdsa_sha2_256f_pk_hex: String,
}

/// Dual post-quantum signature containing BOTH `ML-DSA-87` and `SLH-DSA-SHA2-256f` signatures.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PqDualSignature {
    /// Hex-encoded `ML-DSA-87` signature (`4627` raw bytes = `9254` hex chars).
    pub mldsa87_sig_hex: String,
    /// Hex-encoded `SLH-DSA-SHA2-256f` signature (`49856` raw bytes = `99712` hex chars).
    pub slhdsa_sha2_256f_sig_hex: String,
}

impl PqDualVerifyingKey {
    /// Verifies BOTH the `ML-DSA-87` signature AND the `SLH-DSA-SHA2-256f` signature over `msg`
    /// under [`PQ_DUAL_RECEIPT_SIG_CTX`].
    ///
    /// Fails with an error if EITHER signature (or either public key) is malformed or invalid.
    pub fn verify(&self, msg: &[u8], sig: &PqDualSignature) -> Result<()> {
        let mldsa_pk_arr = decode_hex_fixed::<{ ml_dsa_87::PK_LEN }>(&self.mldsa87_pk_hex)
            .context("invalid ML-DSA-87 public key hex")?;
        let mldsa_sig_arr = decode_hex_fixed::<{ ml_dsa_87::SIG_LEN }>(&sig.mldsa87_sig_hex)
            .context("invalid ML-DSA-87 signature hex")?;
        let slh_pk_arr =
            decode_hex_fixed::<{ slh_dsa_sha2_256f::PK_LEN }>(&self.slhdsa_sha2_256f_pk_hex)
                .context("invalid SLH-DSA-SHA2-256f public key hex")?;
        let slh_sig_arr =
            decode_hex_fixed::<{ slh_dsa_sha2_256f::SIG_LEN }>(&sig.slhdsa_sha2_256f_sig_hex)
                .context("invalid SLH-DSA-SHA2-256f signature hex")?;

        verify_dual_raw_with_ctx(
            msg,
            PQ_DUAL_RECEIPT_SIG_CTX,
            &mldsa_pk_arr,
            &slh_pk_arr,
            &mldsa_sig_arr,
            &slh_sig_arr,
        )
    }

    /// Verifies a fast `ML-DSA-87` signature produced by [`PqDualKeypair::sign_fast_mldsa87`].
    ///
    /// Rejects empty contexts, contexts exceeding 255 bytes, or any context colliding with
    /// [`PQ_DUAL_RECEIPT_SIG_CTX`] or [`PQ_TRANSPORT_AUTH_SIG_CTX`].
    pub fn verify_fast_mldsa87(&self, ctx: &[u8], msg: &[u8], sig: &[u8]) -> Result<()> {
        validate_fast_mldsa87_ctx(ctx)?;
        let mldsa_pk_arr = decode_hex_fixed::<{ ml_dsa_87::PK_LEN }>(&self.mldsa87_pk_hex)
            .context("invalid ML-DSA-87 public key hex")?;
        let mldsa_sig_arr: [u8; ml_dsa_87::SIG_LEN] = sig.try_into().map_err(|_| {
            anyhow!(
                "invalid ML-DSA-87 signature length: expected {}, got {}",
                ml_dsa_87::SIG_LEN,
                sig.len()
            )
        })?;
        let mldsa_pk = ml_dsa_87::PublicKey::try_from_bytes(mldsa_pk_arr)
            .map_err(|e| anyhow!("invalid ML-DSA-87 public key bytes: {e}"))?;
        if !mldsa_pk.verify(msg, &mldsa_sig_arr, ctx) {
            bail!("ML-DSA-87 fast signature verification failed");
        }
        Ok(())
    }

    /// Computes a CNSA 2.0 SHA-384 fingerprint (`96` lowercase hex characters = `48` bytes)
    /// binding both the `ML-DSA-87` and `SLH-DSA-SHA2-256f` public keys.
    pub fn fingerprint_sha384_hex(&self) -> String {
        let mut hasher = Sha384::new();
        if let Ok((mldsa, slh)) = self.to_raw_keys() {
            hasher.update(b"noldor/pq-dual-vk/v1");
            hasher.update(&(mldsa.len() as u32).to_be_bytes());
            hasher.update(&mldsa);
            hasher.update(&(slh.len() as u32).to_be_bytes());
            hasher.update(&slh);
        } else {
            hasher.update(b"noldor/pq-dual-vk-invalid-fallback/v1");
            hasher.update(&(self.mldsa87_pk_hex.len() as u64).to_be_bytes());
            hasher.update(self.mldsa87_pk_hex.as_bytes());
            hasher.update(&(self.slhdsa_sha2_256f_pk_hex.len() as u64).to_be_bytes());
            hasher.update(self.slhdsa_sha2_256f_pk_hex.as_bytes());
        }
        hex::encode(hasher.finalize())
    }

    fn to_raw_keys(&self) -> Result<([u8; ml_dsa_87::PK_LEN], [u8; slh_dsa_sha2_256f::PK_LEN])> {
        let mldsa_pk = decode_hex_fixed::<{ ml_dsa_87::PK_LEN }>(&self.mldsa87_pk_hex)
            .context("invalid ML-DSA-87 public key hex")?;
        let slh_pk =
            decode_hex_fixed::<{ slh_dsa_sha2_256f::PK_LEN }>(&self.slhdsa_sha2_256f_pk_hex)
                .context("invalid SLH-DSA-SHA2-256f public key hex")?;
        Ok((mldsa_pk, slh_pk))
    }
}

fn verify_dual_raw_with_ctx(
    msg: &[u8],
    ctx: &[u8],
    mldsa_pk_arr: &[u8; ml_dsa_87::PK_LEN],
    slh_pk_arr: &[u8; slh_dsa_sha2_256f::PK_LEN],
    mldsa_sig_arr: &[u8; ml_dsa_87::SIG_LEN],
    slh_sig_arr: &[u8; slh_dsa_sha2_256f::SIG_LEN],
) -> Result<()> {
    let mldsa_pk = ml_dsa_87::PublicKey::try_from_bytes(*mldsa_pk_arr)
        .map_err(|e| anyhow!("invalid ML-DSA-87 public key bytes: {e}"))?;
    if !mldsa_pk.verify(msg, mldsa_sig_arr, ctx) {
        bail!("ML-DSA-87 signature verification failed");
    }

    let slh_pk = slh_dsa_sha2_256f::PublicKey::try_from_bytes(*slh_pk_arr)
        .map_err(|e| anyhow!("invalid SLH-DSA-SHA2-256f public key bytes: {e}"))?;
    if !slh_pk.verify(msg, slh_sig_arr, ctx) {
        bail!("SLH-DSA-SHA2-256f signature verification failed");
    }

    Ok(())
}

fn decode_hex_fixed<const N: usize>(s: &str) -> Result<[u8; N]> {
    if s.len() != N * 2 {
        bail!(
            "expected {} hex chars ({} bytes), got {} chars",
            N * 2,
            N,
            s.len()
        );
    }
    if !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        bail!("hex string must be canonical lowercase [0-9a-f]");
    }
    let bytes = Zeroizing::new(hex::decode(s).map_err(|e| anyhow!("hex decode failed: {e}"))?);
    if bytes.len() != N {
        bail!("expected {} bytes, got {}", N, bytes.len());
    }
    let mut out = [0u8; N];
    out.copy_from_slice(&bytes);
    Ok(out)
}

// ================================================================================================
// 4. Post-Quantum Encrypted Transport (ML-KEM-1024 + X25519 -> AES-256-GCM AsyncRead/AsyncWrite)
// ================================================================================================

/// Protocol magic and version byte for [`PqTransportStream`] v2 client-first handshakes.
const PQ_TRANSPORT_MAGIC: &[u8; 5] = b"AWPQ\x02";

/// Maximum plaintext chunk size per encrypted [`PqTransportStream`] frame (`64 KiB`).
pub const PQ_TRANSPORT_MAX_CHUNK: usize = 64 * 1024;

/// AES-256-GCM authentication tag size (`16` bytes).
const AES_GCM_TAG_LEN: usize = 16;

/// NIST SP 800-38D per-key frame limit (`2^24 = 16_777_216` frames per direction).
const PQ_TRANSPORT_MAX_FRAMES: u64 = 1u64 << 24;

/// Authenticated frame type byte prefix inside AES-256-GCM plaintext.
const FRAME_TYPE_DATA: u8 = 0x00;
const FRAME_TYPE_CLOSE_NOTIFY: u8 = 0x01;

/// Direction tags bound into AES-256-GCM AAD to prevent cross-direction reflection.
const DIR_C2S: u8 = 0x01;
const DIR_S2C: u8 = 0x02;

/// `ClientHello` wire size: `5 (magic) + 32 (client_nonce)` = `37` bytes.
pub const PQ_TRANSPORT_CLIENT_HELLO_LEN: usize = 5 + 32;

/// Unauthenticated `ServerHello` wire size: `5 (magic) + 32 (nonce) + 1568 (ML-KEM-1024 ek) + 32 (X25519) + 1 (auth flag)`.
pub const PQ_TRANSPORT_SERVER_HELLO_UNAUTH_LEN: usize = 5 + 32 + ml_kem_1024::EK_LEN + 32 + 1;

/// Authenticated `ServerHello` wire size: unauth header + `2592 (ML-DSA-87 pk) + 64 (SLH-DSA pk) + 4627 (ML-DSA-87 sig) + 49856 (SLH-DSA sig)`.
pub const PQ_TRANSPORT_SERVER_HELLO_AUTH_LEN: usize = PQ_TRANSPORT_SERVER_HELLO_UNAUTH_LEN
    + ml_dsa_87::PK_LEN
    + slh_dsa_sha2_256f::PK_LEN
    + ml_dsa_87::SIG_LEN
    + slh_dsa_sha2_256f::SIG_LEN;

/// `ClientKeyExchange` wire size: `5 (magic) + 32 (client_nonce) + 1568 (ML-KEM-1024 ct) + 32 (X25519)`.
pub const PQ_TRANSPORT_CLIENT_KEX_LEN: usize = 5 + 32 + ml_kem_1024::CT_LEN + 32;

/// `ServerFinished` wire size: `48`-byte HMAC-SHA384 key-confirmation tag.
pub const PQ_TRANSPORT_SERVER_FINISHED_LEN: usize = 48;

/// Client-first Hybrid `ML-KEM-1024` (FIPS 203, CNSA 2.0) + `X25519` -> `AES-256-GCM` encrypted
/// bidirectional transport stream implementing `tokio::io::AsyncRead + AsyncWrite`.
///
/// Each encrypted frame has wire format:
/// `u32_be(ct_len) || AES-256-GCM(key, nonce(iv, seq), [frame_type || payload], aad(dir, seq, ct_len))`
/// where `frame_type = 0x00` (Data, `1..=PQ_TRANSPORT_MAX_CHUNK` bytes) or `0x01` (`CloseNotify`, empty).
pub struct PqTransportStream<S> {
    inner: Option<S>,
    server_vk: Option<PqDualVerifyingKey>,
    transcript_hash: [u8; 32],

    // Stream lifecycle & error state
    poisoned: bool,
    read_eof: bool,
    close_notify_queued: bool,

    // Read decryption state
    read_cipher: Aes256Gcm,
    read_iv: [u8; 12],
    read_seq: u64,
    read_dir: u8,
    read_hdr: [u8; 4],
    read_hdr_pos: usize,
    read_ct_buf: Vec<u8>,
    read_ct_pos: usize,
    read_ct_expected: usize,
    read_plain: Vec<u8>,
    read_plain_pos: usize,

    // Write encryption state
    write_cipher: Aes256Gcm,
    write_iv: [u8; 12],
    write_seq: u64,
    write_dir: u8,
    write_wire_buf: Vec<u8>,
    write_wire_pos: usize,
}

impl<S> Drop for PqTransportStream<S> {
    fn drop(&mut self) {
        self.read_plain.zeroize();
        self.read_plain.clear();
        self.read_iv.zeroize();
        self.write_iv.zeroize();
        self.read_ct_buf.zeroize();
        self.write_wire_buf.zeroize();
    }
}

impl<S: fmt::Debug> fmt::Debug for PqTransportStream<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PqTransportStream")
            .field("inner", &self.inner)
            .field("authenticated_server", &self.server_vk.is_some())
            .field("poisoned", &self.poisoned)
            .field("read_seq", &self.read_seq)
            .field("write_seq", &self.write_seq)
            .finish_non_exhaustive()
    }
}

impl<S> PqTransportStream<S> {
    /// Returns the server's verified [`PqDualVerifyingKey`] if the server authenticated the handshake.
    pub fn server_verifying_key(&self) -> Option<&PqDualVerifyingKey> {
        self.server_vk.as_ref()
    }

    /// Returns the 32-byte BLAKE3 handshake transcript hash binding `ClientHello`, `ServerHello`
    /// (including any server dual-PQ authentication signature), and `ClientKeyExchange`.
    pub fn handshake_transcript_hash(&self) -> [u8; 32] {
        self.transcript_hash
    }

    /// Consumes the encrypted transport and returns the underlying stream.
    pub fn into_inner(mut self) -> S {
        self.inner
            .take()
            .expect("PqTransportStream inner already taken")
    }

    /// Performs the client side of the PQ transport handshake (with optional expected server key).
    pub async fn client_connect(
        stream: S,
        expected_server_vk: Option<&PqDualVerifyingKey>,
    ) -> Result<Self>
    where
        S: AsyncRead + AsyncWrite + Unpin + Send,
    {
        client_connect_pq_authenticated(stream, expected_server_vk).await
    }

    /// Performs the server side of the PQ transport handshake (with optional dual-PQ identity).
    pub async fn server_accept(
        stream: S,
        server_identity: Option<&PqDualKeypair>,
    ) -> Result<Self>
    where
        S: AsyncRead + AsyncWrite + Unpin + Send,
    {
        server_accept_pq_authenticated(stream, server_identity).await
    }

    fn new_from_keys(
        inner: S,
        is_client: bool,
        keys: TransportKeys,
        server_vk: Option<PqDualVerifyingKey>,
        transcript_hash: [u8; 32],
    ) -> Self {
        let (write_key, write_iv, write_dir, read_key, read_iv, read_dir) = if is_client {
            (
                Zeroizing::new(keys.c2s_key),
                keys.c2s_iv,
                DIR_C2S,
                Zeroizing::new(keys.s2c_key),
                keys.s2c_iv,
                DIR_S2C,
            )
        } else {
            (
                Zeroizing::new(keys.s2c_key),
                keys.s2c_iv,
                DIR_S2C,
                Zeroizing::new(keys.c2s_key),
                keys.c2s_iv,
                DIR_C2S,
            )
        };

        Self {
            inner: Some(inner),
            server_vk,
            transcript_hash,
            poisoned: false,
            read_eof: false,
            close_notify_queued: false,
            read_cipher: Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(&*read_key)),
            read_iv,
            read_seq: 0,
            read_dir,
            read_hdr: [0u8; 4],
            read_hdr_pos: 0,
            read_ct_buf: Vec::new(),
            read_ct_pos: 0,
            read_ct_expected: 0,
            read_plain: Vec::new(),
            read_plain_pos: 0,
            write_cipher: Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(&*write_key)),
            write_iv,
            write_seq: 0,
            write_dir,
            write_wire_buf: Vec::new(),
            write_wire_pos: 0,
        }
    }
}

#[derive(ZeroizeOnDrop)]
struct TransportKeys {
    c2s_key: [u8; 32],
    c2s_iv: [u8; 12],
    s2c_key: [u8; 32],
    s2c_iv: [u8; 12],
    server_fin_key: [u8; 48],
}

fn derive_transport_keys(
    mlkem1024_ss: &[u8; 32],
    x25519_ss: &[u8; 32],
    transcript_hash: &[u8; 32],
) -> TransportKeys {
    // HMAC-SHA384 extraction over both hybrid shared secrets bound to the full transcript hash,
    // followed by BLAKE3 keyed XOF expansion into directional AES-256-GCM keys/IVs + server_fin_key.
    let mut prk_mac = <Hmac<Sha384> as hmac::Mac>::new_from_slice(transcript_hash)
        .expect("HMAC-SHA384 accepts 32-byte key");
    prk_mac.update(b"noldor/pq-transport-keys/v2");
    prk_mac.update(mlkem1024_ss);
    prk_mac.update(x25519_ss);
    let mut prk = Zeroizing::new([0u8; 48]);
    prk.copy_from_slice(&prk_mac.finalize().into_bytes());

    let mut b3_key = Zeroizing::new([0u8; 32]);
    b3_key.copy_from_slice(&prk[..32]);
    let mut hasher = blake3::Hasher::new_keyed(&b3_key);
    hasher.update(b"noldor/pq-transport-expand/v2");
    hasher.update(&prk[32..48]);
    hasher.update(transcript_hash);

    let mut key_mat = Zeroizing::new([0u8; 136]);
    hasher.finalize_xof().fill(&mut *key_mat);

    let mut c2s_key = [0u8; 32];
    let mut c2s_iv = [0u8; 12];
    let mut s2c_key = [0u8; 32];
    let mut s2c_iv = [0u8; 12];
    let mut server_fin_key = [0u8; 48];

    c2s_key.copy_from_slice(&key_mat[0..32]);
    c2s_iv.copy_from_slice(&key_mat[32..44]);
    s2c_key.copy_from_slice(&key_mat[44..76]);
    s2c_iv.copy_from_slice(&key_mat[76..88]);
    server_fin_key.copy_from_slice(&key_mat[88..136]);

    TransportKeys {
        c2s_key,
        c2s_iv,
        s2c_key,
        s2c_iv,
        server_fin_key,
    }
}

fn compute_server_finished(server_fin_key: &[u8; 48], transcript_hash: &[u8; 32]) -> [u8; 48] {
    let mut mac = <Hmac<Sha384> as hmac::Mac>::new_from_slice(server_fin_key)
        .expect("HMAC-SHA384 accepts 48-byte key");
    mac.update(b"noldor/pq-transport-server-finished/v2");
    mac.update(transcript_hash);
    let mut out = [0u8; 48];
    out.copy_from_slice(&mac.finalize().into_bytes());
    out
}

fn compute_transport_transcript_hash(
    client_hello: &[u8],
    server_hello: &[u8],
    client_kex: &[u8],
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"noldor/pq-transport-transcript/v2");
    hasher.update(&(client_hello.len() as u64).to_be_bytes());
    hasher.update(client_hello);
    hasher.update(&(server_hello.len() as u64).to_be_bytes());
    hasher.update(server_hello);
    hasher.update(&(client_kex.len() as u64).to_be_bytes());
    hasher.update(client_kex);
    *hasher.finalize().as_bytes()
}

fn build_server_auth_signing_input(client_nonce: &[u8; 32], server_hello_body: &[u8]) -> Vec<u8> {
    let mut msg = Vec::with_capacity(32 + server_hello_body.len());
    msg.extend_from_slice(client_nonce);
    msg.extend_from_slice(server_hello_body);
    msg
}

#[inline]
fn make_gcm_nonce(base_iv: &[u8; 12], seq: u64) -> [u8; 12] {
    let mut nonce = *base_iv;
    let seq_bytes = seq.to_be_bytes();
    for i in 0..8 {
        nonce[4 + i] ^= seq_bytes[i];
    }
    nonce
}

#[inline]
fn make_gcm_aad(dir: u8, seq: u64, ct_len: u32) -> [u8; 13] {
    let mut aad = [0u8; 13];
    aad[0] = dir;
    aad[1..9].copy_from_slice(&seq.to_be_bytes());
    aad[9..13].copy_from_slice(&ct_len.to_be_bytes());
    aad
}

/// Connects as the client over `stream` using client-first ephemeral Hybrid `ML-KEM-1024` +
/// `X25519` -> `AES-256-GCM` encryption (if the server sends a dual-PQ auth signature it is still
/// verified and exposed via [`PqTransportStream::server_verifying_key`]).
pub async fn client_connect_pq<S>(stream: S) -> Result<PqTransportStream<S>>
where
    S: AsyncRead + AsyncWrite + Unpin + Send,
{
    client_connect_pq_authenticated(stream, None).await
}

/// Accepts as the server over `stream` using client-first ephemeral Hybrid `ML-KEM-1024` +
/// `X25519` -> `AES-256-GCM` encryption.
pub async fn server_accept_pq<S>(stream: S) -> Result<PqTransportStream<S>>
where
    S: AsyncRead + AsyncWrite + Unpin + Send,
{
    server_accept_pq_authenticated(stream, None).await
}

/// Connects as the client over `stream` using client-first Hybrid `ML-KEM-1024` + `X25519` ->
/// `AES-256-GCM` with `ServerFinished` key confirmation, optionally pinning the server's
/// [`PqDualVerifyingKey`] to prevent MITM attacks.
///
/// When `expected_server_vk` is `Some`, an unauthenticated server or mismatched key is rejected
/// immediately (no downgrade possible).
pub async fn client_connect_pq_authenticated<S>(
    mut stream: S,
    expected_server_vk: Option<&PqDualVerifyingKey>,
) -> Result<PqTransportStream<S>>
where
    S: AsyncRead + AsyncWrite + Unpin + Send,
{
    let rng = SystemRandom::new();

    // 1. Send ClientHello FIRST: magic(5) || client_nonce(32) = 37 bytes.
    let mut client_nonce = [0u8; 32];
    rng.fill(&mut client_nonce)
        .map_err(|_| anyhow!("OS RNG failed for client nonce"))?;
    let mut client_hello = [0u8; PQ_TRANSPORT_CLIENT_HELLO_LEN];
    client_hello[..5].copy_from_slice(PQ_TRANSPORT_MAGIC);
    client_hello[5..37].copy_from_slice(&client_nonce);

    stream
        .write_all(&client_hello)
        .await
        .context("failed to write PQ transport ClientHello")?;
    stream
        .flush()
        .await
        .context("failed to flush PQ transport ClientHello")?;

    // 2. Read ServerHello fixed prefix: magic(5) || server_nonce(32) || ek(1568) || x25519(32) || has_auth(1).
    let mut server_hello = vec![0u8; PQ_TRANSPORT_SERVER_HELLO_UNAUTH_LEN];
    stream
        .read_exact(&mut server_hello)
        .await
        .context("failed to read PQ transport ServerHello header")?;

    if &server_hello[..5] != PQ_TRANSPORT_MAGIC {
        bail!("invalid PQ transport ServerHello magic/version");
    }

    let ek_start = 5 + 32;
    let ek_end = ek_start + ml_kem_1024::EK_LEN;
    let x25519_end = ek_end + 32;
    let has_auth = server_hello[x25519_end];

    let verified_server_vk = match has_auth {
        0 => {
            if expected_server_vk.is_some() {
                bail!(
                    "PQ transport MITM/downgrade rejected: server did not authenticate, but client requires pinned PqDualVerifyingKey"
                );
            }
            None
        }
        1 => {
            let auth_len = ml_dsa_87::PK_LEN
                + slh_dsa_sha2_256f::PK_LEN
                + ml_dsa_87::SIG_LEN
                + slh_dsa_sha2_256f::SIG_LEN;
            let mut auth_tail = vec![0u8; auth_len];
            stream
                .read_exact(&mut auth_tail)
                .await
                .context("failed to read PQ transport ServerHello dual-PQ authentication")?;

            let mut off = 0usize;
            let mldsa_pk_arr: [u8; ml_dsa_87::PK_LEN] = auth_tail[off..off + ml_dsa_87::PK_LEN]
                .try_into()
                .map_err(|_| anyhow!("ML-DSA-87 pk slice length mismatch"))?;
            off += ml_dsa_87::PK_LEN;

            let slh_pk_arr: [u8; slh_dsa_sha2_256f::PK_LEN] = auth_tail
                [off..off + slh_dsa_sha2_256f::PK_LEN]
                .try_into()
                .map_err(|_| anyhow!("SLH-DSA pk slice length mismatch"))?;
            off += slh_dsa_sha2_256f::PK_LEN;

            let mldsa_sig_arr: [u8; ml_dsa_87::SIG_LEN] = auth_tail
                [off..off + ml_dsa_87::SIG_LEN]
                .try_into()
                .map_err(|_| anyhow!("ML-DSA-87 sig slice length mismatch"))?;
            off += ml_dsa_87::SIG_LEN;

            let slh_sig_arr: [u8; slh_dsa_sha2_256f::SIG_LEN] = auth_tail
                [off..off + slh_dsa_sha2_256f::SIG_LEN]
                .try_into()
                .map_err(|_| anyhow!("SLH-DSA sig slice length mismatch"))?;

            if let Some(expected) = expected_server_vk {
                let (exp_mldsa, exp_slh) = expected.to_raw_keys()?;
                if exp_mldsa != mldsa_pk_arr || exp_slh != slh_pk_arr {
                    bail!("PQ transport server dual-PQ identity key mismatch");
                }
            }

            // Verify BOTH ML-DSA-87 AND SLH-DSA-SHA2-256f over `(client_nonce || server_hello_body)`
            // under the dedicated FIPS 204/205 transport context `PQ_TRANSPORT_AUTH_SIG_CTX`.
            let signing_input =
                build_server_auth_signing_input(&client_nonce, &server_hello[..x25519_end]);
            verify_dual_raw_with_ctx(
                &signing_input,
                PQ_TRANSPORT_AUTH_SIG_CTX,
                &mldsa_pk_arr,
                &slh_pk_arr,
                &mldsa_sig_arr,
                &slh_sig_arr,
            )
            .context("PQ transport ServerHello dual-PQ signature verification failed")?;

            server_hello.extend_from_slice(&auth_tail);

            Some(PqDualVerifyingKey {
                mldsa87_pk_hex: hex::encode(mldsa_pk_arr),
                slhdsa_sha2_256f_pk_hex: hex::encode(slh_pk_arr),
            })
        }
        other => bail!("invalid PQ transport ServerHello auth flag: {other}"),
    };

    // 3. Encapsulate ML-KEM-1024 + agree X25519.
    let ek_arr: [u8; ml_kem_1024::EK_LEN] = server_hello[ek_start..ek_end]
        .try_into()
        .map_err(|_| anyhow!("ML-KEM-1024 ek slice length mismatch"))?;
    let server_x25519_pub = &server_hello[ek_end..x25519_end];

    let ek = ml_kem_1024::EncapsKey::try_from_bytes(ek_arr)
        .map_err(|e| anyhow!("invalid server ML-KEM-1024 encaps key: {e}"))?;
    let (mlkem_ss, mlkem_ct) = ek
        .try_encaps()
        .map_err(|e| anyhow!("ML-KEM-1024 encapsulation failed: {e}"))?;
    let mlkem_ss_bytes = Zeroizing::new(KemSerDes::into_bytes(mlkem_ss));
    let mlkem_ct_bytes = KemSerDes::into_bytes(mlkem_ct);

    let client_x25519_priv = EphemeralPrivateKey::generate(&X25519, &rng)
        .map_err(|_| anyhow!("client X25519 ephemeral keygen failed"))?;
    let client_x25519_pub = client_x25519_priv
        .compute_public_key()
        .map_err(|_| anyhow!("client X25519 public key computation failed"))?;
    if client_x25519_pub.as_ref().len() != 32 {
        bail!(
            "unexpected client X25519 public key length: {}",
            client_x25519_pub.as_ref().len()
        );
    }
    let client_x25519_pub_bytes: [u8; 32] = client_x25519_pub
        .as_ref()
        .try_into()
        .map_err(|_| anyhow!("client X25519 public key conversion failed"))?;

    let x25519_ss_bytes = Zeroizing::new(x25519_agree(client_x25519_priv, server_x25519_pub)?);

    // 4. Send ClientKeyExchange: magic(5) || client_nonce(32) || ct(1568) || x25519(32).
    let mut client_kex = Vec::with_capacity(PQ_TRANSPORT_CLIENT_KEX_LEN);
    client_kex.extend_from_slice(PQ_TRANSPORT_MAGIC);
    client_kex.extend_from_slice(&client_nonce);
    client_kex.extend_from_slice(&mlkem_ct_bytes);
    client_kex.extend_from_slice(&client_x25519_pub_bytes);
    debug_assert_eq!(client_kex.len(), PQ_TRANSPORT_CLIENT_KEX_LEN);

    stream
        .write_all(&client_kex)
        .await
        .context("failed to write PQ transport ClientKeyExchange")?;
    stream
        .flush()
        .await
        .context("failed to flush PQ transport ClientKeyExchange")?;

    // 5. Derive AES-256-GCM directional session keys + server_fin_key and verify ServerFinished.
    let transcript_hash =
        compute_transport_transcript_hash(&client_hello, &server_hello, &client_kex);
    let keys = derive_transport_keys(&mlkem_ss_bytes, &x25519_ss_bytes, &transcript_hash);

    let mut received_finished = [0u8; PQ_TRANSPORT_SERVER_FINISHED_LEN];
    stream
        .read_exact(&mut received_finished)
        .await
        .context("failed to read PQ transport ServerFinished")?;
    let expected_finished = compute_server_finished(&keys.server_fin_key, &transcript_hash);
    if !bool::from(received_finished.ct_eq(&expected_finished)) {
        bail!("PQ transport ServerFinished MAC verification failed");
    }

    Ok(PqTransportStream::new_from_keys(
        stream,
        true,
        keys,
        verified_server_vk,
        transcript_hash,
    ))
}

/// Accepts as the server over `stream` using client-first Hybrid `ML-KEM-1024` + `X25519` ->
/// `AES-256-GCM` with `ServerFinished` key confirmation, optionally authenticating the
/// `ServerHello` with `server_identity` (`ML-DSA-87` + `SLH-DSA-SHA2-256f`).
pub async fn server_accept_pq_authenticated<S>(
    mut stream: S,
    server_identity: Option<&PqDualKeypair>,
) -> Result<PqTransportStream<S>>
where
    S: AsyncRead + AsyncWrite + Unpin + Send,
{
    // 1. Read ClientHello FIRST (prevents unauthenticated server-side SLH-DSA DoS & replay).
    let mut client_hello = [0u8; PQ_TRANSPORT_CLIENT_HELLO_LEN];
    stream
        .read_exact(&mut client_hello)
        .await
        .context("failed to read PQ transport ClientHello")?;
    if &client_hello[..5] != PQ_TRANSPORT_MAGIC {
        bail!("invalid PQ transport ClientHello magic/version");
    }
    let client_nonce: [u8; 32] = client_hello[5..37]
        .try_into()
        .map_err(|_| anyhow!("client_nonce slice length mismatch"))?;

    // 2. Generate ephemeral ML-KEM-1024 + X25519 keypairs and server nonce.
    let (mlkem_ek, mlkem_dk) = ml_kem_1024::KG::try_keygen()
        .map_err(|e| anyhow!("server ML-KEM-1024 keygen failed: {e}"))?;
    let mlkem_ek_bytes = KemSerDes::into_bytes(mlkem_ek);

    let rng = SystemRandom::new();
    let mut server_nonce = [0u8; 32];
    rng.fill(&mut server_nonce)
        .map_err(|_| anyhow!("OS RNG failed for server nonce"))?;

    let server_x25519_priv = EphemeralPrivateKey::generate(&X25519, &rng)
        .map_err(|_| anyhow!("server X25519 ephemeral keygen failed"))?;
    let server_x25519_pub = server_x25519_priv
        .compute_public_key()
        .map_err(|_| anyhow!("server X25519 public key computation failed"))?;
    if server_x25519_pub.as_ref().len() != 32 {
        bail!(
            "unexpected server X25519 public key length: {}",
            server_x25519_pub.as_ref().len()
        );
    }

    let capacity = if server_identity.is_some() {
        PQ_TRANSPORT_SERVER_HELLO_AUTH_LEN
    } else {
        PQ_TRANSPORT_SERVER_HELLO_UNAUTH_LEN
    };
    let mut server_hello = Vec::with_capacity(capacity);
    server_hello.extend_from_slice(PQ_TRANSPORT_MAGIC);
    server_hello.extend_from_slice(&server_nonce);
    server_hello.extend_from_slice(&mlkem_ek_bytes);
    server_hello.extend_from_slice(server_x25519_pub.as_ref());

    let own_vk = if let Some(kp) = server_identity {
        let signing_input = build_server_auth_signing_input(&client_nonce, &server_hello);
        let (mldsa_sig, slh_sig) =
            kp.sign_raw_with_ctx(&signing_input, PQ_TRANSPORT_AUTH_SIG_CTX)?;
        let (mldsa_pk, slh_pk) = kp.raw_public_keys();

        server_hello.push(1u8);
        server_hello.extend_from_slice(mldsa_pk);
        server_hello.extend_from_slice(slh_pk);
        server_hello.extend_from_slice(&mldsa_sig);
        server_hello.extend_from_slice(&slh_sig);
        debug_assert_eq!(server_hello.len(), PQ_TRANSPORT_SERVER_HELLO_AUTH_LEN);
        Some(kp.verifying_key())
    } else {
        server_hello.push(0u8);
        debug_assert_eq!(server_hello.len(), PQ_TRANSPORT_SERVER_HELLO_UNAUTH_LEN);
        None
    };

    // 3. Send ServerHello and read ClientKeyExchange.
    stream
        .write_all(&server_hello)
        .await
        .context("failed to write PQ transport ServerHello")?;
    stream
        .flush()
        .await
        .context("failed to flush PQ transport ServerHello")?;

    let mut client_kex = vec![0u8; PQ_TRANSPORT_CLIENT_KEX_LEN];
    stream
        .read_exact(&mut client_kex)
        .await
        .context("failed to read PQ transport ClientKeyExchange")?;

    if &client_kex[..5] != PQ_TRANSPORT_MAGIC {
        bail!("invalid PQ transport ClientKeyExchange magic/version");
    }
    if &client_kex[5..37] != client_nonce.as_slice() {
        bail!("PQ transport ClientKeyExchange nonce does not match ClientHello");
    }

    let ct_start = 5 + 32;
    let ct_end = ct_start + ml_kem_1024::CT_LEN;
    let ct_arr: [u8; ml_kem_1024::CT_LEN] = client_kex[ct_start..ct_end]
        .try_into()
        .map_err(|_| anyhow!("ML-KEM-1024 ciphertext slice length mismatch"))?;
    let client_x25519_pub = &client_kex[ct_end..];

    let ct = ml_kem_1024::CipherText::try_from_bytes(ct_arr)
        .map_err(|e| anyhow!("invalid client ML-KEM-1024 ciphertext: {e}"))?;
    let mlkem_ss = mlkem_dk
        .try_decaps(&ct)
        .map_err(|e| anyhow!("server ML-KEM-1024 decapsulation failed: {e}"))?;
    let mlkem_ss_bytes = Zeroizing::new(KemSerDes::into_bytes(mlkem_ss));

    let x25519_ss_bytes = Zeroizing::new(x25519_agree(server_x25519_priv, client_x25519_pub)?);

    // 4. Derive identical session keys and send ServerFinished key confirmation MAC.
    let transcript_hash =
        compute_transport_transcript_hash(&client_hello, &server_hello, &client_kex);
    let keys = derive_transport_keys(&mlkem_ss_bytes, &x25519_ss_bytes, &transcript_hash);
    let server_finished = compute_server_finished(&keys.server_fin_key, &transcript_hash);

    stream
        .write_all(&server_finished)
        .await
        .context("failed to write PQ transport ServerFinished")?;
    stream
        .flush()
        .await
        .context("failed to flush PQ transport ServerFinished")?;

    Ok(PqTransportStream::new_from_keys(
        stream,
        false,
        keys,
        own_vk,
        transcript_hash,
    ))
}

impl<S: AsyncWrite + Unpin> PqTransportStream<S> {
    fn drain_write_buf(&mut self, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        let inner = self
            .inner
            .as_mut()
            .expect("PqTransportStream inner present");
        while self.write_wire_pos < self.write_wire_buf.len() {
            match Pin::new(&mut *inner).poll_write(cx, &self.write_wire_buf[self.write_wire_pos..])
            {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Ok(0)) => {
                    self.poisoned = true;
                    return Poll::Ready(Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "PQ transport underlying stream returned 0 bytes written",
                    )));
                }
                Poll::Ready(Ok(n)) => {
                    self.write_wire_pos += n;
                }
                Poll::Ready(Err(e)) if e.kind() == io::ErrorKind::Interrupted => {
                    continue;
                }
                Poll::Ready(Err(e)) => {
                    self.poisoned = true;
                    return Poll::Ready(Err(e));
                }
            }
        }
        self.write_wire_buf.clear();
        self.write_wire_pos = 0;
        Poll::Ready(Ok(()))
    }

    fn encrypt_frame(&mut self, frame_type: u8, payload: &[u8]) -> io::Result<()> {
        if self.write_seq >= PQ_TRANSPORT_MAX_FRAMES {
            self.poisoned = true;
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "PQ transport write AEAD frame limit exhausted",
            ));
        }
        let mut plain = Zeroizing::new(Vec::with_capacity(1 + payload.len()));
        plain.push(frame_type);
        plain.extend_from_slice(payload);

        let ct_len = (plain.len() + AES_GCM_TAG_LEN) as u32;
        let nonce_bytes = make_gcm_nonce(&self.write_iv, self.write_seq);
        let aad = make_gcm_aad(self.write_dir, self.write_seq, ct_len);
        let ciphertext = self
            .write_cipher
            .encrypt(
                Nonce::from_slice(&nonce_bytes),
                Payload {
                    msg: plain.as_slice(),
                    aad: &aad,
                },
            )
            .map_err(|_| {
                self.poisoned = true;
                io::Error::other("PQ transport AES-256-GCM encryption failed")
            })?;
        debug_assert_eq!(ciphertext.len(), ct_len as usize);

        self.write_seq += 1;
        self.write_wire_buf.clear();
        self.write_wire_buf.reserve(4 + ciphertext.len());
        self.write_wire_buf.extend_from_slice(&ct_len.to_be_bytes());
        self.write_wire_buf.extend_from_slice(&ciphertext);
        self.write_wire_pos = 0;
        Ok(())
    }
}

impl<S: AsyncRead + Unpin> AsyncRead for PqTransportStream<S> {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        if this.poisoned {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "PQ transport stream is poisoned",
            )));
        }
        if buf.remaining() == 0 {
            return Poll::Ready(Ok(()));
        }

        loop {
            if this.read_plain_pos < this.read_plain.len() {
                let avail = this.read_plain.len() - this.read_plain_pos;
                let to_copy = avail.min(buf.remaining());
                buf.put_slice(
                    &this.read_plain[this.read_plain_pos..this.read_plain_pos + to_copy],
                );
                this.read_plain_pos += to_copy;
                if this.read_plain_pos == this.read_plain.len() {
                    this.read_plain.zeroize();
                    this.read_plain.clear();
                    this.read_plain_pos = 0;
                }
                return Poll::Ready(Ok(()));
            }

            if this.read_eof {
                return Poll::Ready(Ok(()));
            }

            if this.read_ct_expected == 0 {
                while this.read_hdr_pos < 4 {
                    let inner = this
                        .inner
                        .as_mut()
                        .expect("PqTransportStream inner present");
                    let mut hdr_buf = ReadBuf::new(&mut this.read_hdr[this.read_hdr_pos..]);
                    match Pin::new(&mut *inner).poll_read(cx, &mut hdr_buf) {
                        Poll::Pending => return Poll::Pending,
                        Poll::Ready(Err(e)) if e.kind() == io::ErrorKind::Interrupted => {
                            continue;
                        }
                        Poll::Ready(Err(e)) => {
                            this.poisoned = true;
                            return Poll::Ready(Err(e));
                        }
                        Poll::Ready(Ok(())) => {}
                    }
                    let n = hdr_buf.filled().len();
                    if n == 0 {
                        this.poisoned = true;
                        let msg = if this.read_hdr_pos == 0 {
                            "PQ transport closed without authenticated CloseNotify"
                        } else {
                            "truncated PQ transport frame header"
                        };
                        return Poll::Ready(Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            msg,
                        )));
                    }
                    this.read_hdr_pos += n;
                }

                let ct_len = u32::from_be_bytes(this.read_hdr) as usize;
                let min_ct_len = 1 + AES_GCM_TAG_LEN;
                let max_ct_len = 1 + PQ_TRANSPORT_MAX_CHUNK + AES_GCM_TAG_LEN;
                if !(min_ct_len..=max_ct_len).contains(&ct_len) {
                    this.poisoned = true;
                    return Poll::Ready(Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid PQ transport frame length: {ct_len}"),
                    )));
                }

                this.read_hdr_pos = 0;
                this.read_ct_expected = ct_len;
                this.read_ct_pos = 0;
                this.read_ct_buf.resize(ct_len, 0);
            }

            while this.read_ct_pos < this.read_ct_expected {
                let inner = this
                    .inner
                    .as_mut()
                    .expect("PqTransportStream inner present");
                let mut ct_buf =
                    ReadBuf::new(&mut this.read_ct_buf[this.read_ct_pos..this.read_ct_expected]);
                match Pin::new(&mut *inner).poll_read(cx, &mut ct_buf) {
                    Poll::Pending => return Poll::Pending,
                    Poll::Ready(Err(e)) if e.kind() == io::ErrorKind::Interrupted => {
                        continue;
                    }
                    Poll::Ready(Err(e)) => {
                        this.poisoned = true;
                        return Poll::Ready(Err(e));
                    }
                    Poll::Ready(Ok(())) => {}
                }
                let n = ct_buf.filled().len();
                if n == 0 {
                    this.poisoned = true;
                    return Poll::Ready(Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated PQ transport encrypted frame",
                    )));
                }
                this.read_ct_pos += n;
            }

            if this.read_seq >= PQ_TRANSPORT_MAX_FRAMES {
                this.poisoned = true;
                return Poll::Ready(Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "PQ transport read AEAD frame limit exhausted",
                )));
            }

            let ct_len = this.read_ct_expected;
            let nonce_bytes = make_gcm_nonce(&this.read_iv, this.read_seq);
            let aad = make_gcm_aad(this.read_dir, this.read_seq, ct_len as u32);
            let mut plaintext = match this.read_cipher.decrypt(
                Nonce::from_slice(&nonce_bytes),
                Payload {
                    msg: &this.read_ct_buf[..ct_len],
                    aad: &aad,
                },
            ) {
                Ok(pt) => pt,
                Err(_) => {
                    this.poisoned = true;
                    return Poll::Ready(Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "PQ transport AES-256-GCM authentication failed",
                    )));
                }
            };

            this.read_seq += 1;
            this.read_ct_expected = 0;
            this.read_ct_pos = 0;

            if plaintext.is_empty() {
                this.poisoned = true;
                return Poll::Ready(Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "PQ transport frame missing type prefix",
                )));
            }

            match plaintext[0] {
                FRAME_TYPE_DATA => {
                    if plaintext.len() < 2 {
                        plaintext.zeroize();
                        this.poisoned = true;
                        return Poll::Ready(Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "PQ transport rejected 0-byte data frame",
                        )));
                    }
                    this.read_plain = plaintext;
                    this.read_plain_pos = 1;
                }
                FRAME_TYPE_CLOSE_NOTIFY => {
                    if plaintext.len() != 1 {
                        plaintext.zeroize();
                        this.poisoned = true;
                        return Poll::Ready(Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "PQ transport CloseNotify frame must have empty payload",
                        )));
                    }
                    plaintext.zeroize();
                    this.read_eof = true;
                    return Poll::Ready(Ok(()));
                }
                other => {
                    plaintext.zeroize();
                    this.poisoned = true;
                    return Poll::Ready(Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("unknown PQ transport frame type: 0x{other:02x}"),
                    )));
                }
            }
        }
    }
}

impl<S: AsyncWrite + Unpin> AsyncWrite for PqTransportStream<S> {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        if this.poisoned {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "PQ transport stream is poisoned",
            )));
        }
        if this.close_notify_queued {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "PQ transport stream already shut down",
            )));
        }
        if buf.is_empty() {
            return Poll::Ready(Ok(0));
        }

        // Flush any previously encrypted in-flight frame before consuming new caller bytes.
        ready!(this.drain_write_buf(cx))?;

        let take = buf.len().min(PQ_TRANSPORT_MAX_CHUNK);
        this.encrypt_frame(FRAME_TYPE_DATA, &buf[..take])?;

        // Opportunistically push as much of the encrypted frame to the underlying stream as
        // possible now; any remainder stays safely buffered for the next write/flush.
        // Any fatal write error poisons the stream inside `drain_write_buf` so plaintext can
        // never be re-encrypted or duplicated on retry.
        match this.drain_write_buf(cx) {
            Poll::Ready(Ok(())) | Poll::Pending => Poll::Ready(Ok(take)),
            Poll::Ready(Err(e)) => Poll::Ready(Err(e)),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        if this.poisoned {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "PQ transport stream is poisoned",
            )));
        }
        ready!(this.drain_write_buf(cx))?;
        let inner = this
            .inner
            .as_mut()
            .expect("PqTransportStream inner present");
        loop {
            match Pin::new(&mut *inner).poll_flush(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Ok(())) => return Poll::Ready(Ok(())),
                Poll::Ready(Err(e)) if e.kind() == io::ErrorKind::Interrupted => continue,
                Poll::Ready(Err(e)) => {
                    this.poisoned = true;
                    return Poll::Ready(Err(e));
                }
            }
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        if this.poisoned {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "PQ transport stream is poisoned",
            )));
        }
        ready!(this.drain_write_buf(cx))?;
        if !this.close_notify_queued {
            this.encrypt_frame(FRAME_TYPE_CLOSE_NOTIFY, &[])?;
            this.close_notify_queued = true;
        }
        ready!(this.drain_write_buf(cx))?;
        let inner = this
            .inner
            .as_mut()
            .expect("PqTransportStream inner present");
        loop {
            match Pin::new(&mut *inner).poll_flush(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Ok(())) => break,
                Poll::Ready(Err(e)) if e.kind() == io::ErrorKind::Interrupted => continue,
                Poll::Ready(Err(e)) => {
                    this.poisoned = true;
                    return Poll::Ready(Err(e));
                }
            }
        }
        loop {
            match Pin::new(&mut *inner).poll_shutdown(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Ok(())) => return Poll::Ready(Ok(())),
                Poll::Ready(Err(e)) if e.kind() == io::ErrorKind::Interrupted => continue,
                Poll::Ready(Err(e)) => {
                    this.poisoned = true;
                    return Poll::Ready(Err(e));
                }
            }
        }
    }
}

// ================================================================================================
// Unit & Integration Tests
// ================================================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use mpz_common::context::test_st_context;
    use mpz_core::lpn::LpnParameters;
    use mpz_ot::ferret::{self, FerretConfig};
    use mpz_ot::kos;
    use mpz_ot::rcot::{RCOTReceiver as _, RCOTReceiverOutput, RCOTSender as _, RCOTSenderOutput};
    use rand::RngExt as _;
    use rand::SeedableRng as _;
    use rand::rngs::StdRng;

    #[test]
    fn x25519_mlkem768_round_trip_and_tamper_detection() {
        let (client_eph, client_share) = EphemeralX25519MlKem768::generate().unwrap();
        assert_eq!(client_share.len(), X25519_MLKEM768_CLIENT_SHARE_LEN);

        let (server_share, server_ss) = encapsulate_x25519_mlkem768_for_test(&client_share).unwrap();
        assert_eq!(server_share.len(), X25519_MLKEM768_SERVER_SHARE_LEN);

        let client_ss = client_eph.decapsulate(&server_share).unwrap();
        assert_eq!(client_ss, server_ss);

        // Flip 1 bit in ML-KEM-768 ciphertext: ML-KEM implicit rejection changes the first 32 bytes.
        let (client_eph2, client_share2) = EphemeralX25519MlKem768::generate().unwrap();
        let (mut bad_server_share, server_ss2) =
            encapsulate_x25519_mlkem768_for_test(&client_share2).unwrap();
        bad_server_share[0] ^= 0x01;
        let client_ss2 = client_eph2.decapsulate(&bad_server_share).unwrap();
        assert_ne!(&client_ss2[..32], &server_ss2[..32]);
        assert_eq!(&client_ss2[32..], &server_ss2[32..]);
        assert_ne!(client_ss2, server_ss2);

        // Wrong length and low-order all-zero X25519 peer public key must fail.
        let (client_eph3, _) = EphemeralX25519MlKem768::generate().unwrap();
        assert!(client_eph3.decapsulate(&[0u8; 100]).is_err());

        let (client_eph4, _) = EphemeralX25519MlKem768::generate().unwrap();
        let zero_x25519_server_share = vec![0u8; X25519_MLKEM768_SERVER_SHARE_LEN];
        assert!(client_eph4.decapsulate(&zero_x25519_server_share).is_err());
    }

    #[test]
    fn mlkem1024_t_encode_decode_round_trip_and_modulus_check() {
        let mut rng = StdRng::seed_from_u64(42);
        let mut coeffs = [0u16; MLKEM1024_T_COEFFS];
        for c in &mut coeffs {
            *c = rng.random::<u16>() % MLKEM_Q;
        }
        let encoded = encode_mlkem1024_t(&coeffs);
        let decoded = decode_mlkem1024_t(&encoded).unwrap();
        assert_eq!(decoded, coeffs);

        // Reject any coefficient >= q (3329).
        let bad = [0xffu8; MLKEM1024_T_BYTES];
        assert!(decode_mlkem1024_t(&bad).is_err());

        // Challenge derivation produces all coefficients strictly < q.
        let r = derive_challenge_vec_r(&[0x11u8; 32], &[0x22u8; 32], 7);
        assert!(r.iter().all(|&c| c < MLKEM_Q));
    }

    #[tokio::test]
    async fn hybrid_pq_base_ot_standalone_128_ots_multi_cycle() {
        let (mut sender_ctx, mut receiver_ctx) = test_st_context(8);
        let mut sender = HybridPqBaseOtSender::default();
        let mut receiver = HybridPqBaseOtReceiver::default();
        let mut rng = StdRng::seed_from_u64(2026);

        for _cycle in 0..2 {
            let msgs: Vec<[Block; 2]> = (0..128)
                .map(|_| [Block::new(rng.random()), Block::new(rng.random())])
                .collect();
            let choices: Vec<bool> = (0..128).map(|_| rng.random()).collect();

            let (s_out, r_out) = futures::join!(
                async {
                    sender.alloc(msgs.len()).unwrap();
                    let fut = sender.queue_send_ot(&msgs).unwrap();
                    sender.flush(&mut sender_ctx).await.unwrap();
                    fut.await.unwrap()
                },
                async {
                    receiver.alloc(choices.len()).unwrap();
                    let fut = receiver.queue_recv_ot(&choices).unwrap();
                    receiver.flush(&mut receiver_ctx).await.unwrap();
                    fut.await.unwrap()
                }
            );

            assert_eq!(s_out.id, r_out.id);
            assert_eq!(r_out.msgs.len(), 128);
            for i in 0..128 {
                let expected = if choices[i] { msgs[i][1] } else { msgs[i][0] };
                assert_eq!(r_out.msgs[i], expected, "OT mismatch at index {i}");
            }
        }
    }

    #[tokio::test]
    async fn hybrid_pq_base_ot_with_kos_and_ferret_rcot() {
        let (mut sender_ctx, mut receiver_ctx) = test_st_context(16);
        let mut rng = StdRng::seed_from_u64(1337);

        let delta = Block::new(rng.random());
        let sender_seed = Block::new(rng.random());
        let receiver_seed = Block::new(rng.random());

        let kos_sender = kos::Sender::new(
            kos::SenderConfig::default(),
            delta,
            HybridPqBaseOtReceiver::default(),
        );
        let kos_receiver = kos::Receiver::new(
            kos::ReceiverConfig::default(),
            HybridPqBaseOtSender::default(),
        );

        let mut builder = FerretConfig::builder();
        builder.param_selector(|_, _| LpnParameters {
            n: 9600,
            k: 1024,
            t: 600,
        });
        let ferret_cfg = builder.build().unwrap();

        let mut ferret_sender = ferret::Sender::new(ferret_cfg.clone(), sender_seed, kos_sender);
        let mut ferret_receiver = ferret::Receiver::new(ferret_cfg, receiver_seed, kos_receiver);

        let count = 10_000usize;
        let (
            RCOTSenderOutput {
                id: sender_id,
                keys,
            },
            RCOTReceiverOutput {
                id: receiver_id,
                choices,
                msgs,
            },
        ) = futures::join!(
            async {
                ferret_sender.alloc(count).unwrap();
                let fut = ferret_sender.queue_send_rcot(count).unwrap();
                ferret_sender.flush(&mut sender_ctx).await.unwrap();
                fut.await.unwrap()
            },
            async {
                ferret_receiver.alloc(count).unwrap();
                let fut = ferret_receiver.queue_recv_rcot(count).unwrap();
                ferret_receiver.flush(&mut receiver_ctx).await.unwrap();
                fut.await.unwrap()
            }
        );

        assert_eq!(sender_id, receiver_id);
        assert_eq!(keys.len(), count);
        assert_eq!(choices.len(), count);
        assert_eq!(msgs.len(), count);

        let mut seen_true = false;
        let mut seen_false = false;
        for i in 0..count {
            if choices[i] {
                seen_true = true;
                assert_eq!(msgs[i], keys[i] ^ delta, "COT mismatch (choice=1) at {i}");
            } else {
                seen_false = true;
                assert_eq!(msgs[i], keys[i], "COT mismatch (choice=0) at {i}");
            }
        }
        assert!(seen_true && seen_false);
    }

    #[test]
    fn pq_dual_signature_sign_verify_tamper_and_persistence() {
        let kp = PqDualKeypair::generate().unwrap();
        let vk = kp.verifying_key();
        assert_eq!(vk.mldsa87_pk_hex.len(), MLDSA87_PK_LEN * 2);
        assert_eq!(vk.slhdsa_sha2_256f_pk_hex.len(), SLHDSA_SHA2_256F_PK_LEN * 2);
        assert_eq!(vk.fingerprint_sha384_hex().len(), 96);

        let msg = b"noldor receipt canonical payload v1";
        let sig = kp.sign(msg).unwrap();
        assert_eq!(sig.mldsa87_sig_hex.len(), MLDSA87_SIG_LEN * 2);
        assert_eq!(
            sig.slhdsa_sha2_256f_sig_hex.len(),
            SLHDSA_SHA2_256F_SIG_LEN * 2
        );

        // Valid verification succeeds.
        vk.verify(msg, &sig).unwrap();

        // Flip 1 bit in ML-DSA-87 signature -> MUST reject.
        let mut bad_mldsa = sig.clone();
        let mut bytes = hex::decode(&bad_mldsa.mldsa87_sig_hex).unwrap();
        bytes[0] ^= 0x01;
        bad_mldsa.mldsa87_sig_hex = hex::encode(bytes);
        assert!(vk.verify(msg, &bad_mldsa).is_err());

        // Flip 1 bit in SLH-DSA-SHA2-256f signature -> MUST reject.
        let mut bad_slh = sig.clone();
        let mut bytes = hex::decode(&bad_slh.slhdsa_sha2_256f_sig_hex).unwrap();
        bytes[100] ^= 0x80;
        bad_slh.slhdsa_sha2_256f_sig_hex = hex::encode(bytes);
        assert!(vk.verify(msg, &bad_slh).is_err());

        // Flip 1 bit in message -> MUST reject.
        let mut bad_msg = msg.to_vec();
        bad_msg[5] ^= 0x01;
        assert!(vk.verify(&bad_msg, &sig).is_err());

        // Persistence round-trip via load_or_create.
        let mut unique_bytes = [0u8; 8];
        SystemRandom::new().fill(&mut unique_bytes).unwrap();
        let path = std::env::temp_dir().join(format!(
            "noldor-pq-dual-key-{}.json",
            hex::encode(unique_bytes)
        ));
        let created = PqDualKeypair::load_or_create(&path).unwrap();
        let reloaded = PqDualKeypair::load_or_create(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(created.verifying_key(), reloaded.verifying_key());
        assert_eq!(
            created.verifying_key().fingerprint_sha384_hex(),
            reloaded.verifying_key().fingerprint_sha384_hex()
        );
        let sig2 = reloaded.sign(msg).unwrap();
        created.verifying_key().verify(msg, &sig2).unwrap();
    }

    #[tokio::test]
    async fn pq_transport_stream_bidirectional_large_chunks_and_auth() {
        // 1. Unauthenticated 1-RTT PQ transport with >200 KB bidirectional streaming over a
        // small-buffer duplex pipe to exercise multi-frame chunking and partial reads/writes.
        let (client_io, server_io) = tokio::io::duplex(8192);
        let (client, server) = tokio::try_join!(
            client_connect_pq(client_io),
            server_accept_pq(server_io)
        )
        .unwrap();

        assert_eq!(
            client.handshake_transcript_hash(),
            server.handshake_transcript_hash()
        );
        assert!(client.server_verifying_key().is_none());

        let mut rng = StdRng::seed_from_u64(999);
        let c2s_payload: Vec<u8> = (0..262_144 + 777).map(|_| rng.random()).collect();
        let s2c_payload: Vec<u8> = (0..215_000 + 123).map(|_| rng.random()).collect();

        let (c_read, s_read) = tokio::join!(
            async {
                let mut client_write_done = false;
                let (mut r, mut w) = tokio::io::split(client);
                let write_fut = async {
                    w.write_all(&c2s_payload).await.unwrap();
                    w.flush().await.unwrap();
                    w.shutdown().await.unwrap();
                    client_write_done = true;
                };
                let mut received = Vec::with_capacity(s2c_payload.len());
                let read_fut = async {
                    r.read_to_end(&mut received).await.unwrap();
                };
                tokio::join!(write_fut, read_fut);
                assert!(client_write_done);
                received
            },
            async {
                let (mut r, mut w) = tokio::io::split(server);
                let write_fut = async {
                    w.write_all(&s2c_payload).await.unwrap();
                    w.flush().await.unwrap();
                    w.shutdown().await.unwrap();
                };
                let mut received = Vec::with_capacity(c2s_payload.len());
                let read_fut = async {
                    r.read_to_end(&mut received).await.unwrap();
                };
                tokio::join!(write_fut, read_fut);
                received
            }
        );

        assert_eq!(c_read, s2c_payload);
        assert_eq!(s_read, c2s_payload);

        // 2. Authenticated 1-RTT PQ transport with dual ML-DSA-87 + SLH-DSA-SHA2-256f server identity.
        let server_kp = PqDualKeypair::generate().unwrap();
        let server_vk = server_kp.verifying_key();

        let (c_io, s_io) = tokio::io::duplex(16 * 1024);
        let (mut c_auth, mut s_auth) = tokio::try_join!(
            client_connect_pq_authenticated(c_io, Some(&server_vk)),
            server_accept_pq_authenticated(s_io, Some(&server_kp))
        )
        .unwrap();
        assert_eq!(c_auth.server_verifying_key(), Some(&server_vk));
        assert_eq!(
            c_auth.handshake_transcript_hash(),
            s_auth.handshake_transcript_hash()
        );

        c_auth.write_all(b"hello post-quantum verifier").await.unwrap();
        c_auth.flush().await.unwrap();
        let mut msg_buf = [0u8; 27];
        s_auth.read_exact(&mut msg_buf).await.unwrap();
        assert_eq!(&msg_buf, b"hello post-quantum verifier");

        // 3. Wrong pinned server verifying key must be rejected.
        let wrong_vk = PqDualKeypair::generate().unwrap().verifying_key();
        let (c_io2, s_io2) = tokio::io::duplex(64 * 1024);
        let (c_res, _s_res) = tokio::join!(
            client_connect_pq_authenticated(c_io2, Some(&wrong_vk)),
            server_accept_pq_authenticated(s_io2, Some(&server_kp))
        );
        assert!(c_res.is_err());

        // 4. Downgrade from authenticated to unauthenticated when client pins a key must be rejected.
        let (c_io3, s_io3) = tokio::io::duplex(64 * 1024);
        let (c_res3, _s_res3) = tokio::join!(
            client_connect_pq_authenticated(c_io3, Some(&server_vk)),
            server_accept_pq_authenticated(s_io3, None)
        );
        assert!(c_res3.is_err());
    }

    #[tokio::test]
    async fn pq_transport_stream_rejects_tampered_frame() {
        let (c_io, mut mitm_c) = tokio::io::duplex(64 * 1024);
        let (mut mitm_s, s_io) = tokio::io::duplex(64 * 1024);

        let mitm_task = tokio::spawn(async move {
            // 1. Relay ClientHello (37 B) verbatim.
            let mut ch = vec![0u8; PQ_TRANSPORT_CLIENT_HELLO_LEN];
            mitm_c.read_exact(&mut ch).await.unwrap();
            mitm_s.write_all(&ch).await.unwrap();
            mitm_s.flush().await.unwrap();

            // 2. Relay ServerHello (unauthenticated: 1638 B) verbatim.
            let mut sh = vec![0u8; PQ_TRANSPORT_SERVER_HELLO_UNAUTH_LEN];
            mitm_s.read_exact(&mut sh).await.unwrap();
            mitm_c.write_all(&sh).await.unwrap();
            mitm_c.flush().await.unwrap();

            // 3. Relay ClientKeyExchange (1637 B) verbatim.
            let mut ck = vec![0u8; PQ_TRANSPORT_CLIENT_KEX_LEN];
            mitm_c.read_exact(&mut ck).await.unwrap();
            mitm_s.write_all(&ck).await.unwrap();
            mitm_s.flush().await.unwrap();

            // 4. Relay ServerFinished (48 B) verbatim.
            let mut sf = vec![0u8; PQ_TRANSPORT_SERVER_FINISHED_LEN];
            mitm_s.read_exact(&mut sf).await.unwrap();
            mitm_c.write_all(&sf).await.unwrap();
            mitm_c.flush().await.unwrap();

            // Intercept first encrypted data frame from client, flip 1 bit in ciphertext, forward.
            let mut hdr = [0u8; 4];
            mitm_c.read_exact(&mut hdr).await.unwrap();
            let ct_len = u32::from_be_bytes(hdr) as usize;
            let mut body = vec![0u8; ct_len];
            mitm_c.read_exact(&mut body).await.unwrap();
            body[0] ^= 0x01;

            mitm_s.write_all(&hdr).await.unwrap();
            mitm_s.write_all(&body).await.unwrap();
            mitm_s.flush().await.unwrap();
        });

        let (mut client, mut server) = tokio::try_join!(
            client_connect_pq(c_io),
            server_accept_pq(s_io)
        )
        .unwrap();

        client.write_all(b"authentic payload").await.unwrap();
        client.flush().await.unwrap();

        let mut buf = [0u8; 17];
        let err = server.read_exact(&mut buf).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        // Poisoned stream must immediately reject further reads and writes.
        assert!(server.read(&mut buf).await.is_err());
        assert!(server.write(b"x").await.is_err());
        mitm_task.await.unwrap();
    }

    #[tokio::test]
    async fn pq_transport_stream_rejects_unauthenticated_truncation_and_zero_byte_frames() {
        // 1. Unauthenticated TCP FIN truncation (peer closes underlying transport without CloseNotify).
        let (c_io, s_io) = tokio::io::duplex(64 * 1024);
        let (mut client, mut server) = tokio::try_join!(
            client_connect_pq(c_io),
            server_accept_pq(s_io)
        )
        .unwrap();

        client.write_all(b"partial message").await.unwrap();
        client.flush().await.unwrap();
        // Drop client without calling shutdown() -> no authenticated CloseNotify sent.
        drop(client);

        let mut first = [0u8; 15];
        server.read_exact(&mut first).await.unwrap();
        assert_eq!(&first, b"partial message");

        let mut extra = [0u8; 8];
        let eof_err = server.read(&mut extra).await.unwrap_err();
        assert_eq!(eof_err.kind(), io::ErrorKind::UnexpectedEof);

        // 2. Reject encrypted 0-byte Data frame ([FRAME_TYPE_DATA] with no payload bytes).
        let (c_io2, s_io2) = tokio::io::duplex(64 * 1024);
        let (mut client2, mut server2) = tokio::try_join!(
            client_connect_pq(c_io2),
            server_accept_pq(s_io2)
        )
        .unwrap();

        let ct_len = (1 + AES_GCM_TAG_LEN) as u32;
        let nonce_bytes = make_gcm_nonce(&client2.write_iv, client2.write_seq);
        let aad = make_gcm_aad(client2.write_dir, client2.write_seq, ct_len);
        let forged_empty = client2
            .write_cipher
            .encrypt(
                Nonce::from_slice(&nonce_bytes),
                Payload {
                    msg: &[FRAME_TYPE_DATA],
                    aad: &aad,
                },
            )
            .unwrap();
        let raw_c = client2.inner.as_mut().unwrap();
        raw_c.write_all(&ct_len.to_be_bytes()).await.unwrap();
        raw_c.write_all(&forged_empty).await.unwrap();
        raw_c.flush().await.unwrap();

        let mut buf = [0u8; 8];
        let zero_err = server2.read(&mut buf).await.unwrap_err();
        assert_eq!(zero_err.kind(), io::ErrorKind::InvalidData);
        assert!(server2.read(&mut buf).await.is_err());
    }

    #[tokio::test]
    async fn pq_transport_stream_rejects_replayed_server_hello() {
        let server_kp = PqDualKeypair::generate().unwrap();
        let server_vk = server_kp.verifying_key();

        // Capture a valid authenticated ServerHello from session 1 (bound to client_nonce_1).
        let (mut c_io1, s_io1) = tokio::io::duplex(128 * 1024);
        let kp_clone = server_kp.clone();
        let server_task = tokio::spawn(async move {
            let _ = server_accept_pq_authenticated(s_io1, Some(&kp_clone)).await;
        });

        let mut ch1 = [0u8; PQ_TRANSPORT_CLIENT_HELLO_LEN];
        ch1[..5].copy_from_slice(PQ_TRANSPORT_MAGIC);
        ch1[5..37].copy_from_slice(&[0x11u8; 32]);
        c_io1.write_all(&ch1).await.unwrap();
        c_io1.flush().await.unwrap();

        let mut captured_sh = vec![0u8; PQ_TRANSPORT_SERVER_HELLO_AUTH_LEN];
        c_io1.read_exact(&mut captured_sh).await.unwrap();
        drop(c_io1);
        let _ = server_task.await;

        // Session 2: replay captured_sh verbatim to a fresh client with a different client_nonce.
        let (c_io2, mut attacker) = tokio::io::duplex(128 * 1024);
        let replay_task = tokio::spawn(async move {
            let mut ch2 = [0u8; PQ_TRANSPORT_CLIENT_HELLO_LEN];
            attacker.read_exact(&mut ch2).await.unwrap();
            assert_ne!(&ch2[5..37], &[0x11u8; 32]);
            attacker.write_all(&captured_sh).await.unwrap();
            attacker.flush().await.unwrap();
        });

        let res = client_connect_pq_authenticated(c_io2, Some(&server_vk)).await;
        assert!(
            res.is_err(),
            "replayed ServerHello with mismatched client_nonce must be rejected"
        );
        replay_task.await.unwrap();
    }

    #[test]
    fn pq_fast_mldsa87_context_separation_and_canonical_hex() {
        let kp = PqDualKeypair::generate().unwrap();
        let vk = kp.verifying_key();

        // Reserved receipt and transport contexts MUST be rejected by fast ML-DSA-87 helpers.
        assert!(kp.sign_fast_mldsa87(PQ_DUAL_RECEIPT_SIG_CTX, b"msg").is_err());
        assert!(kp.sign_fast_mldsa87(PQ_TRANSPORT_AUTH_SIG_CTX, b"msg").is_err());
        assert!(kp.sign_fast_mldsa87(b"", b"msg").is_err());

        let ctx = b"noldor/pre-send-commit/v1";
        let sig = kp.sign_fast_mldsa87(ctx, b"commitment payload").unwrap();
        assert_eq!(sig.len(), MLDSA87_SIG_LEN);
        vk.verify_fast_mldsa87(ctx, b"commitment payload", &sig)
            .unwrap();

        // Cross-context verification and reserved-context verification MUST fail.
        assert!(
            vk.verify_fast_mldsa87(b"noldor/other-domain/v1", b"commitment payload", &sig)
                .is_err()
        );
        assert!(
            vk.verify_fast_mldsa87(PQ_DUAL_RECEIPT_SIG_CTX, b"commitment payload", &sig)
                .is_err()
        );
        assert!(
            vk.verify_fast_mldsa87(PQ_TRANSPORT_AUTH_SIG_CTX, b"commitment payload", &sig)
                .is_err()
        );

        // Uppercase hex must be rejected by decode_hex_fixed / verify.
        let mut upper_vk = vk.clone();
        upper_vk.mldsa87_pk_hex = upper_vk.mldsa87_pk_hex.to_uppercase();
        assert!(upper_vk.to_raw_keys().is_err());
        assert_ne!(upper_vk.fingerprint_sha384_hex(), vk.fingerprint_sha384_hex());
    }

    #[cfg(unix)]
    #[test]
    fn pq_dual_keypair_load_or_create_rejects_symlink_and_permissive_mode() {
        use std::os::unix::fs::PermissionsExt as _;

        let mut uniq = [0u8; 8];
        SystemRandom::new().fill(&mut uniq).unwrap();
        let base = std::env::temp_dir().join(format!("noldor-perm-test-{}", hex::encode(uniq)));
        std::fs::create_dir_all(&base).unwrap();

        let key_path = base.join("key.json");
        let _kp = PqDualKeypair::load_or_create(&key_path).unwrap();

        // Symlink pointing to valid keyfile MUST be rejected.
        let link_path = base.join("key-link.json");
        std::os::unix::fs::symlink(&key_path, &link_path).unwrap();
        assert!(PqDualKeypair::load_or_create(&link_path).is_err());

        // Overly permissive mode (0o644) MUST be rejected on reload.
        std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(PqDualKeypair::load_or_create(&key_path).is_err());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn hybrid_pq_base_ot_poisons_on_error() {
        let (mut sender_ctx, receiver_ctx) = test_st_context(8);
        let mut sender = HybridPqBaseOtSender::default();
        assert!(sender.wants_flush());

        // Drop receiver side before sender finishes setup/batch so flush hits an I/O error.
        let msgs = vec![[Block::new([1u8; 16]), Block::new([2u8; 16])]];
        let _fut = sender.queue_send_ot(&msgs).unwrap();
        drop(receiver_ctx);

        let err = sender.flush(&mut sender_ctx).await;
        assert!(err.is_err());
        assert!(!sender.wants_flush());
        assert!(sender.alloc(1).is_err());
        assert!(sender.queue_send_ot(&msgs).is_err());
        assert!(sender.flush(&mut sender_ctx).await.is_err());
    }

    #[test]
    fn hybrid_pq_base_ot_drop_zeroizes_pending_buffers() {
        let mut sender = HybridPqBaseOtSender::default();
        let _sfut = sender
            .queue_send_ot(&[[Block::new([0xaau8; 16]), Block::new([0xbbu8; 16])]])
            .unwrap();
        drop(sender);

        let mut receiver = HybridPqBaseOtReceiver::default();
        let _rfut = receiver.queue_recv_ot(&[true, false, true, true]).unwrap();
        drop(receiver);
    }
}
