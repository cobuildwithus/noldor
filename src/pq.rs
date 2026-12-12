//! NSA CNSA 2.0 / NIST FIPS 203, 204, 205 Post-Quantum Cryptography primitives for `noldor`.
//!
//! Eliminates ALL classical-only asymmetric cryptography (ECC/RSA) across the entire stack:
//! 1. **TLS 1.3 Hybrid PQ Key Exchange (`X25519MLKEM768`, `0x11EC`)** — NIST FIPS 203 (`ML-KEM-768`)
//!    + `X25519` per IETF `draft-ietf-tls-ecdhe-mlkem-03`.
//! 2. **Post-Quantum Hybrid Base OT (`HybridPqBaseOtSender` / `HybridPqBaseOtReceiver`)** —
//!    NIST FIPS 203 (`ML-KEM-1024`, CNSA 2.0 Level 5) Masny-Rindal / Kyber-OT combined with
//!    `mpz_ot::chou_orlandi` (Ristretto255), plugging directly into `mpz_ot::kos` -> `mpz_ot::ferret`.
//!    Provides **hybrid Sender privacy** (`ML-KEM-1024 OR Ristretto255-CDH`) and **post-quantum
//!    Receiver privacy** (`ML-KEM-1024` MLWE + information-theoretically private Chou-Orlandi);
//!    note that Receiver choice-bit (`Delta`) secrecy relies on `ML-KEM-1024` MLWE without a
//!    classical fallback.
//! 3. **Dual Post-Quantum Receipt Signatures (`PqDualKeypair` / `PqDualVerifyingKey` / `PqDualSignature`)** —
//!    signs EVERY receipt with BOTH `ML-DSA-87` (NIST FIPS 204, CNSA 2.0 Level 5 lattice) AND
//!    `SLH-DSA-SHA2-256f` (NIST FIPS 205, 100% pure SHA-256 hash-based — receipt unforgeability
//!    survives even a complete lattice break, while interactive `HybridPqBaseOt` `Delta` privacy
//!    still relies on `ML-KEM-1024` MLWE).
//! 4. **Post-Quantum Encrypted Transport (`PqTransportStream`)** — 1-RTT Hybrid `ML-KEM-1024` +
//!    `X25519` -> `AES-256-GCM` bidirectional encrypted `AsyncRead + AsyncWrite` stream with
//!    optional dual-PQ server authentication for the Relay <-> Verifier TCP link.

use std::collections::VecDeque;
use std::fmt;
use std::io;
use std::mem;
use std::path::Path;
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::task::{Context as TaskContext, Poll, Waker, ready};
use std::time::Duration;

use aes_gcm::aead::{AeadInPlace, KeyInit};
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
use mpz_common::future::{
    Canceled as OutputCanceled, MaybeDone, Output as MpzOutput, Sender as OutputSender, new_output,
};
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
use tokio::sync::Semaphore;
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::vole_ghash::ZeroizeRawGuard;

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
    let mut hasher = ZeroizeRawGuard::new(blake3::Hasher::new());
    hasher.update(b"noldor/hybrid-ot");
    hasher.update(seed);
    hasher.update(&ot_idx.to_le_bytes());
    hasher.update(&[branch]);
    hasher.update(mlkem_ss);
    hasher.update(co_pad.as_bytes());
    let digest = ZeroizeRawGuard::new(hasher.finalize());
    let mut mask_bytes = Zeroizing::new([0u8; 16]);
    mask_bytes.copy_from_slice(&digest.as_bytes()[..16]);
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

/// Drop-zeroized `Vec<Block>` wrapper used both for internal base-OT buffers and for payloads
/// transferred through the base-OT receive oneshot channel.
///
/// If dropped without calling [`Self::into_inner`] (for example when a queued receive future is
/// canceled/dropped before delivery or before consumption), [`Drop`] overwrites every `Block` byte
/// via `zeroize` before releasing heap memory.
struct ZeroizeBlockVec(Vec<Block>);

impl ZeroizeBlockVec {
    #[inline]
    fn new(blocks: Vec<Block>) -> Self {
        Self(blocks)
    }

    #[inline]
    fn into_inner(mut self) -> Vec<Block> {
        mem::take(&mut self.0)
    }

    #[inline]
    fn zeroize_in_place(&mut self) {
        for blk in &mut self.0 {
            blk.as_mut().zeroize();
        }
    }
}

impl Drop for ZeroizeBlockVec {
    fn drop(&mut self) {
        self.zeroize_in_place();
        self.0.clear();
    }
}

struct ZeroizeOtReceiverOutput {
    id: TransferId,
    msgs: ZeroizeBlockVec,
}

impl ZeroizeOtReceiverOutput {
    #[inline]
    fn into_output(self) -> OTReceiverOutput<Block> {
        OTReceiverOutput {
            id: self.id,
            msgs: self.msgs.into_inner(),
        }
    }
}

/// Future returned by [`HybridPqBaseOtReceiver::queue_recv_ot`].
///
/// Holds a drop-zeroized payload inside the oneshot channel so dropping or canceling the future
/// before delivery or before consumption wipes all selected OT [`Block`]s before heap release,
/// transferring the underlying `Vec<Block>` only upon consumption.
#[must_use = "futures do nothing unless you `.await` or poll them"]
pub struct HybridPqBaseOtRecvFuture {
    inner: MaybeDone<ZeroizeOtReceiverOutput>,
}

impl fmt::Debug for HybridPqBaseOtRecvFuture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HybridPqBaseOtRecvFuture")
            .finish_non_exhaustive()
    }
}

impl std::future::Future for HybridPqBaseOtRecvFuture {
    type Output = std::result::Result<OTReceiverOutput<Block>, OutputCanceled>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.inner)
            .poll(cx)
            .map(|res| res.map(ZeroizeOtReceiverOutput::into_output))
    }
}

impl MpzOutput<OTReceiverOutput<Block>> for HybridPqBaseOtRecvFuture {
    fn try_recv(
        &mut self,
    ) -> std::result::Result<Option<OTReceiverOutput<Block>>, OutputCanceled> {
        self.inner
            .try_recv()
            .map(|opt| opt.map(ZeroizeOtReceiverOutput::into_output))
    }
}

struct QueuedSend {
    msgs: ZeroizingCoPads,
    sender: OutputSender<OTSenderOutput>,
}

struct HybridPqBaseOtSenderInner {
    co: chou_orlandi::Sender,
    seed: Option<[u8; 32]>,
    transfer_id: TransferId,
    ot_counter: u32,
    pending_queue: VecDeque<QueuedSend>,
}

impl HybridPqBaseOtSenderInner {
    fn pending_msgs_len(&self) -> usize {
        self.pending_queue.iter().map(|q| q.msgs.0.len()).sum()
    }
}

impl fmt::Debug for HybridPqBaseOtSenderInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HybridPqBaseOtSenderInner")
            .field("seed_initialized", &self.seed.is_some())
            .field("ot_counter", &self.ot_counter)
            .field("pending_msgs_len", &self.pending_msgs_len())
            .field("pending_queue_len", &self.pending_queue.len())
            .finish_non_exhaustive()
    }
}

impl Drop for HybridPqBaseOtSenderInner {
    fn drop(&mut self) {
        self.pending_queue.clear();
        if let Some(seed) = &mut self.seed {
            seed.zeroize();
        }
    }
}

enum HybridPqBaseOtSenderState {
    Active(HybridPqBaseOtSenderInner),
    Error,
}

impl fmt::Debug for HybridPqBaseOtSenderState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Active(inner) => f.debug_tuple("Active").field(inner).finish(),
            Self::Error => f.write_str("Error"),
        }
    }
}

/// Post-Quantum Hybrid Base OT Sender combining `ML-KEM-1024` (FIPS 203, CNSA 2.0 Level 5)
/// Masny-Rindal / Kyber-OT with `mpz_ot::chou_orlandi::Sender` (Ristretto255).
///
/// # Security Properties
/// - **Hybrid Sender privacy** (`ML-KEM-1024 OR Ristretto255-CDH`): each OT mask binds both the
///   `ML-KEM-1024` shared secret and the Chou-Orlandi pad via BLAKE3, so the unchosen sender
///   message remains hidden as long as either assumption holds.
/// - **Post-quantum Receiver privacy** (`ML-KEM-1024` MLWE + information-theoretically private
///   Chou-Orlandi): Chou-Orlandi hides the choice bit information-theoretically (in the ROM),
///   while `ek_0 = (t_real - b * R mod q) || rho` hides `b` under `ML-KEM-1024` MLWE. Note that
///   Receiver choice-bit (`Delta`) secrecy relies on `ML-KEM-1024` MLWE without a classical
///   fallback.
///
/// Implements [`OTSender<Block>`] and [`Flush`], plugging directly into `mpz_ot::kos::Receiver`.
pub struct HybridPqBaseOtSender {
    state: HybridPqBaseOtSenderState,
}

impl fmt::Debug for HybridPqBaseOtSender {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.state {
            HybridPqBaseOtSenderState::Active(inner) => f
                .debug_struct("HybridPqBaseOtSender")
                .field("state", &"Active")
                .field("seed_initialized", &inner.seed.is_some())
                .field("ot_counter", &inner.ot_counter)
                .field("pending_msgs_len", &inner.pending_msgs_len())
                .field("pending_queue_len", &inner.pending_queue.len())
                .finish_non_exhaustive(),
            HybridPqBaseOtSenderState::Error => f
                .debug_struct("HybridPqBaseOtSender")
                .field("state", &"Error")
                .finish(),
        }
    }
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
        inner.pending_queue.push_back(QueuedSend {
            msgs: ZeroizingCoPads(msgs.to_vec()),
            sender,
        });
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
                ctx.io_mut()
                    .with_limit(128)
                    .send(HybridBaseOtSetupMsg { seed })
                    .await?;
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

        let queue = mem::take(&mut self.pending_queue);
        let mut count = 0usize;
        for q in &queue {
            count = count
                .checked_add(q.msgs.0.len())
                .ok_or_else(|| HybridPqBaseOtError::Protocol("OT batch size overflow".into()))?;
        }

        if count == 0 {
            if self.co.wants_flush() {
                self.co
                    .flush(ctx)
                    .await
                    .map_err(|e| HybridPqBaseOtError::ChouOrlandi(e.to_string()))?;
            }
            for QueuedSend { msgs, sender } in queue {
                drop(msgs);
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
        let recv_frame_limit = 64usize.saturating_add(expected_eks_len);
        let recv_msg: HybridBaseOtReceiverMsg = ctx
            .io_mut()
            .with_limit(recv_frame_limit)
            .expect_next()
            .await?;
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

        for (i, msg_pair) in queue.iter().flat_map(|q| q.msgs.0.iter()).enumerate() {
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

            let c0 = msg_pair[0] ^ mask0;
            let c1 = msg_pair[1] ^ mask1;
            mask0.as_mut().zeroize();
            mask1.as_mut().zeroize();

            cts.extend_from_slice(&KemSerDes::into_bytes(ct0));
            cts.extend_from_slice(&KemSerDes::into_bytes(ct1));
            ciphertexts.push([c0, c1]);
        }

        let sender_frame_limit = 64usize
            .saturating_add(expected_cts_len)
            .saturating_add(count.saturating_mul(32));
        ctx.io_mut()
            .with_limit(sender_frame_limit)
            .send(HybridBaseOtSenderMsg { cts, ciphertexts })
            .await?;

        self.ot_counter = next_counter;
        for QueuedSend { msgs, sender } in queue {
            drop(msgs);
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

struct QueuedRecv {
    choices: Zeroizing<Vec<bool>>,
    sender: OutputSender<ZeroizeOtReceiverOutput>,
}

struct HybridPqBaseOtReceiverInner {
    co: chou_orlandi::Receiver,
    seed: Option<[u8; 32]>,
    transfer_id: TransferId,
    ot_counter: u32,
    pending_queue: VecDeque<QueuedRecv>,
}

impl HybridPqBaseOtReceiverInner {
    fn pending_choices_len(&self) -> usize {
        self.pending_queue.iter().map(|q| q.choices.len()).sum()
    }
}

impl fmt::Debug for HybridPqBaseOtReceiverInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HybridPqBaseOtReceiverInner")
            .field("seed_initialized", &self.seed.is_some())
            .field("ot_counter", &self.ot_counter)
            .field("pending_choices_len", &self.pending_choices_len())
            .field("pending_queue_len", &self.pending_queue.len())
            .finish_non_exhaustive()
    }
}

impl Drop for HybridPqBaseOtReceiverInner {
    fn drop(&mut self) {
        self.pending_queue.clear();
        if let Some(seed) = &mut self.seed {
            seed.zeroize();
        }
    }
}

enum HybridPqBaseOtReceiverState {
    Active(HybridPqBaseOtReceiverInner),
    Error,
}

impl fmt::Debug for HybridPqBaseOtReceiverState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Active(inner) => f.debug_tuple("Active").field(inner).finish(),
            Self::Error => f.write_str("Error"),
        }
    }
}

/// Post-Quantum Hybrid Base OT Receiver combining `ML-KEM-1024` (FIPS 203, CNSA 2.0 Level 5)
/// Masny-Rindal / Kyber-OT with `mpz_ot::chou_orlandi::Receiver` (Ristretto255).
///
/// # Security Properties
/// - **Hybrid Sender privacy** (`ML-KEM-1024 OR Ristretto255-CDH`): each OT mask binds both the
///   `ML-KEM-1024` shared secret and the Chou-Orlandi pad via BLAKE3, so the unchosen sender
///   message remains hidden as long as either assumption holds.
/// - **Post-quantum Receiver privacy** (`ML-KEM-1024` MLWE + information-theoretically private
///   Chou-Orlandi): Chou-Orlandi hides the choice bit information-theoretically (in the ROM),
///   while `ek_0 = (t_real - b * R mod q) || rho` hides `b` under `ML-KEM-1024` MLWE. Note that
///   Receiver choice-bit (`Delta`) secrecy relies on `ML-KEM-1024` MLWE without a classical
///   fallback.
///
/// Implements [`OTReceiver<bool, Block>`] and [`Flush`], plugging directly into `mpz_ot::kos::Sender`.
pub struct HybridPqBaseOtReceiver {
    state: HybridPqBaseOtReceiverState,
}

impl fmt::Debug for HybridPqBaseOtReceiver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.state {
            HybridPqBaseOtReceiverState::Active(inner) => f
                .debug_struct("HybridPqBaseOtReceiver")
                .field("state", &"Active")
                .field("seed_initialized", &inner.seed.is_some())
                .field("ot_counter", &inner.ot_counter)
                .field("pending_choices_len", &inner.pending_choices_len())
                .field("pending_queue_len", &inner.pending_queue.len())
                .finish_non_exhaustive(),
            HybridPqBaseOtReceiverState::Error => f
                .debug_struct("HybridPqBaseOtReceiver")
                .field("state", &"Error")
                .finish(),
        }
    }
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
                pending_queue: VecDeque::new(),
            }),
        }
    }
}

impl OTReceiver<bool, Block> for HybridPqBaseOtReceiver {
    type Error = HybridPqBaseOtError;
    type Future = HybridPqBaseOtRecvFuture;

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
        let (sender, inner_future) = new_output();
        inner.pending_queue.push_back(QueuedRecv {
            choices: Zeroizing::new(choices.to_vec()),
            sender,
        });
        Ok(HybridPqBaseOtRecvFuture {
            inner: inner_future,
        })
    }
}

impl HybridPqBaseOtReceiverInner {
    async fn flush_inner(&mut self, ctx: &mut MpzContext) -> Result<(), HybridPqBaseOtError> {
        // Round 1 (one-time setup): receive sender's 32-byte challenge seed.
        let seed = match self.seed {
            Some(seed) => seed,
            None => {
                let setup: HybridBaseOtSetupMsg =
                    ctx.io_mut().with_limit(128).expect_next().await?;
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

        let queue = mem::take(&mut self.pending_queue);
        let mut count = 0usize;
        for q in &queue {
            count = count
                .checked_add(q.choices.len())
                .ok_or_else(|| HybridPqBaseOtError::Protocol("OT batch size overflow".into()))?;
        }

        if count == 0 {
            if self.co.wants_flush() {
                self.co
                    .flush(ctx)
                    .await
                    .map_err(|e| HybridPqBaseOtError::ChouOrlandi(e.to_string()))?;
            }
            for QueuedRecv { choices, sender } in queue {
                drop(choices);
                sender.send(ZeroizeOtReceiverOutput {
                    id: self.transfer_id.next(),
                    msgs: ZeroizeBlockVec::new(Vec::new()),
                });
            }
            return Ok(());
        }

        // Pre-allocate exact total capacity so combining queued choice batches never reallocates.
        let mut choices = Zeroizing::new(Vec::with_capacity(count));
        for q in &queue {
            choices.extend_from_slice(&q.choices);
        }
        debug_assert_eq!(choices.len(), count);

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
        let co_pads = ZeroizeBlockVec::new(co_out.msgs);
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

        let recv_frame_limit = 64usize.saturating_add(expected_eks_len);
        ctx.io_mut()
            .with_limit(recv_frame_limit)
            .send(HybridBaseOtReceiverMsg {
                count: count_u32,
                eks,
            })
            .await?;

        // Step 3 (Round 3 receive & finish): select `ct_b` and `c_b` in constant time without
        // secret-indexed offsets, decapsulate `ct_b` with `dk_real` -> `ss_b`, combine with
        // `co_pad_b`, and unmask `m_b`.
        let sender_frame_limit = 64usize
            .saturating_add(expected_cts_len)
            .saturating_add(count.saturating_mul(32));
        let sender_msg: HybridBaseOtSenderMsg = ctx
            .io_mut()
            .with_limit(sender_frame_limit)
            .expect_next()
            .await?;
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

        let mut recovered = ZeroizeBlockVec::new(Vec::with_capacity(count));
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
        for QueuedRecv { choices, sender } in queue {
            let batch_len = choices.len();
            drop(choices);
            let msgs = ZeroizeBlockVec::new(recovered.0[offset..offset + batch_len].to_vec());
            offset += batch_len;
            sender.send(ZeroizeOtReceiverOutput {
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
/// Receipt signatures produced with `PqDualKeypair` remain unforgeable even if ALL lattice
/// cryptography is broken in the future (note: interactive `HybridPqBaseOt` choice-bit `Delta`
/// secrecy still relies on `ML-KEM-1024` MLWE without a classical fallback).
#[derive(Clone)]
pub struct PqDualKeypair {
    mldsa_sk: Arc<ml_dsa_87::PrivateKey>,
    mldsa_pk_bytes: Arc<[u8; ml_dsa_87::PK_LEN]>,
    slh_sk: Arc<slh_dsa_sha2_256f::PrivateKey>,
    slh_pk_bytes: [u8; slh_dsa_sha2_256f::PK_LEN],
}

impl fmt::Debug for PqDualKeypair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PqDualKeypair")
            .field("fingerprint_sha384", &self.verifying_key().fingerprint_sha384_hex())
            .finish_non_exhaustive()
    }
}

/// Deserializable string wrapper that zeroizes its heap buffer on drop, including when
/// enclosing struct deserialization fails partway through after a secret field was parsed.
#[derive(Zeroize, ZeroizeOnDrop)]
struct ZeroizingString(String);

impl ZeroizingString {
    #[inline]
    fn as_str(&self) -> &str {
        self.0.as_str()
    }
}

impl<'de> Deserialize<'de> for ZeroizingString {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct ZeroizingStringVisitor;

        impl serde::de::Visitor<'_> for ZeroizingStringVisitor {
            type Value = ZeroizingString;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a string")
            }

            fn visit_str<E>(self, v: &str) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(ZeroizingString(v.to_owned()))
            }

            fn visit_string<E>(self, v: String) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(ZeroizingString(v))
            }
        }

        deserializer.deserialize_string(ZeroizingStringVisitor)
    }
}

/// Deserializes [`PqDualKeypairRepr::version`] without ever formatting unexpected input strings
/// or byte buffers into an owned unzeroized heap `String` inside Serde's error value.
///
/// On self-describing/human-readable formats (such as JSON), routes through `deserialize_any`
/// because `serde_json::Deserializer::deserialize_u8` calls `peek_invalid_type` BEFORE reaching
/// a visitor when encountering a JSON string, which would format the unexpected string (e.g.
/// private-key hex placed in `version`) into an unzeroized heap allocation.
fn deserialize_keypair_version_redacted<'de, D>(deserializer: D) -> std::result::Result<u8, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct KeypairVersionVisitor;

    impl<'de> serde::de::Visitor<'de> for KeypairVersionVisitor {
        type Value = u8;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a keypair version integer")
        }

        fn visit_u8<E>(self, v: u8) -> std::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Ok(v)
        }

        fn visit_u16<E>(self, v: u16) -> std::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            u8::try_from(v).map_err(|_| E::custom("invalid keypair version value"))
        }

        fn visit_u32<E>(self, v: u32) -> std::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            u8::try_from(v).map_err(|_| E::custom("invalid keypair version value"))
        }

        fn visit_u64<E>(self, v: u64) -> std::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            u8::try_from(v).map_err(|_| E::custom("invalid keypair version value"))
        }

        fn visit_u128<E>(self, v: u128) -> std::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            u8::try_from(v).map_err(|_| E::custom("invalid keypair version value"))
        }

        fn visit_i8<E>(self, v: i8) -> std::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            u8::try_from(v).map_err(|_| E::custom("invalid keypair version value"))
        }

        fn visit_i16<E>(self, v: i16) -> std::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            u8::try_from(v).map_err(|_| E::custom("invalid keypair version value"))
        }

        fn visit_i32<E>(self, v: i32) -> std::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            u8::try_from(v).map_err(|_| E::custom("invalid keypair version value"))
        }

        fn visit_i64<E>(self, v: i64) -> std::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            u8::try_from(v).map_err(|_| E::custom("invalid keypair version value"))
        }

        fn visit_i128<E>(self, v: i128) -> std::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            u8::try_from(v).map_err(|_| E::custom("invalid keypair version value"))
        }

        fn visit_bool<E>(self, _v: bool) -> std::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Err(E::custom("invalid keypair version type"))
        }

        fn visit_f32<E>(self, _v: f32) -> std::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Err(E::custom("invalid keypair version type"))
        }

        fn visit_f64<E>(self, _v: f64) -> std::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Err(E::custom("invalid keypair version type"))
        }

        fn visit_char<E>(self, _v: char) -> std::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Err(E::custom("invalid keypair version type"))
        }

        fn visit_str<E>(self, _v: &str) -> std::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Err(E::custom("invalid keypair version type"))
        }

        fn visit_borrowed_str<E>(self, _v: &'de str) -> std::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Err(E::custom("invalid keypair version type"))
        }

        fn visit_string<E>(self, mut v: String) -> std::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            v.zeroize();
            Err(E::custom("invalid keypair version type"))
        }

        fn visit_bytes<E>(self, _v: &[u8]) -> std::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Err(E::custom("invalid keypair version type"))
        }

        fn visit_borrowed_bytes<E>(self, _v: &'de [u8]) -> std::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Err(E::custom("invalid keypair version type"))
        }

        fn visit_byte_buf<E>(self, mut v: Vec<u8>) -> std::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            v.zeroize();
            Err(E::custom("invalid keypair version type"))
        }

        fn visit_none<E>(self) -> std::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Err(E::custom("invalid keypair version type"))
        }

        fn visit_some<D2>(self, _deserializer: D2) -> std::result::Result<Self::Value, D2::Error>
        where
            D2: serde::Deserializer<'de>,
        {
            Err(serde::de::Error::custom("invalid keypair version type"))
        }

        fn visit_unit<E>(self) -> std::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Err(E::custom("invalid keypair version type"))
        }

        fn visit_seq<A>(self, _seq: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            Err(serde::de::Error::custom("invalid keypair version type"))
        }

        fn visit_map<A>(self, _map: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: serde::de::MapAccess<'de>,
        {
            Err(serde::de::Error::custom("invalid keypair version type"))
        }
    }

    if deserializer.is_human_readable() {
        deserializer.deserialize_any(KeypairVersionVisitor)
    } else {
        deserializer.deserialize_u8(KeypairVersionVisitor)
    }
}

struct RedactedKeypairVersion(u8);

impl<'de> Deserialize<'de> for RedactedKeypairVersion {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserialize_keypair_version_redacted(deserializer).map(Self)
    }
}

#[derive(ZeroizeOnDrop)]
struct PqDualKeypairRepr {
    version: u8,
    mldsa87_sk_hex: ZeroizingString,
    mldsa87_pk_hex: ZeroizingString,
    slhdsa_sha2_256f_sk_hex: ZeroizingString,
    slhdsa_sha2_256f_pk_hex: ZeroizingString,
}

impl<'de> Deserialize<'de> for PqDualKeypairRepr {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        const FIELDS: &[&str] = &[
            "version",
            "mldsa87_sk_hex",
            "mldsa87_pk_hex",
            "slhdsa_sha2_256f_sk_hex",
            "slhdsa_sha2_256f_pk_hex",
        ];
        const EXPECTED_OBJECT_ERR: &str = "expected PQ dual keypair JSON object";

        enum KeypairField {
            Version,
            Mldsa87SkHex,
            Mldsa87PkHex,
            SlhdsaSha2256fSkHex,
            SlhdsaSha2256fPkHex,
            Ignore,
        }

        impl<'de2> Deserialize<'de2> for KeypairField {
            fn deserialize<D2>(deserializer: D2) -> std::result::Result<Self, D2::Error>
            where
                D2: serde::Deserializer<'de2>,
            {
                struct FieldVisitor;

                impl FieldVisitor {
                    #[inline]
                    fn match_field(v: &str) -> KeypairField {
                        match v {
                            "version" => KeypairField::Version,
                            "mldsa87_sk_hex" => KeypairField::Mldsa87SkHex,
                            "mldsa87_pk_hex" => KeypairField::Mldsa87PkHex,
                            "slhdsa_sha2_256f_sk_hex" => KeypairField::SlhdsaSha2256fSkHex,
                            "slhdsa_sha2_256f_pk_hex" => KeypairField::SlhdsaSha2256fPkHex,
                            _ => KeypairField::Ignore,
                        }
                    }
                }

                impl<'de3> serde::de::Visitor<'de3> for FieldVisitor {
                    type Value = KeypairField;

                    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                        formatter.write_str("a PQ dual keypair field name")
                    }

                    fn visit_str<E>(self, v: &str) -> std::result::Result<Self::Value, E>
                    where
                        E: serde::de::Error,
                    {
                        Ok(Self::match_field(v))
                    }

                    fn visit_borrowed_str<E>(
                        self,
                        v: &'de3 str,
                    ) -> std::result::Result<Self::Value, E>
                    where
                        E: serde::de::Error,
                    {
                        Ok(Self::match_field(v))
                    }

                    fn visit_string<E>(self, mut v: String) -> std::result::Result<Self::Value, E>
                    where
                        E: serde::de::Error,
                    {
                        let field = Self::match_field(v.as_str());
                        v.zeroize();
                        Ok(field)
                    }

                    fn visit_bytes<E>(self, v: &[u8]) -> std::result::Result<Self::Value, E>
                    where
                        E: serde::de::Error,
                    {
                        match std::str::from_utf8(v) {
                            Ok(s) => Ok(Self::match_field(s)),
                            Err(_) => Ok(KeypairField::Ignore),
                        }
                    }

                    fn visit_byte_buf<E>(
                        self,
                        mut v: Vec<u8>,
                    ) -> std::result::Result<Self::Value, E>
                    where
                        E: serde::de::Error,
                    {
                        let field = match std::str::from_utf8(&v) {
                            Ok(s) => Self::match_field(s),
                            Err(_) => KeypairField::Ignore,
                        };
                        v.zeroize();
                        Ok(field)
                    }
                }

                deserializer.deserialize_identifier(FieldVisitor)
            }
        }

        struct PqDualKeypairReprVisitor {
            allow_seq: bool,
        }

        impl<'de2> serde::de::Visitor<'de2> for PqDualKeypairReprVisitor {
            type Value = PqDualKeypairRepr;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a PQ dual keypair JSON object")
            }

            fn visit_bool<E>(self, _v: bool) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Err(E::custom(EXPECTED_OBJECT_ERR))
            }

            fn visit_i8<E>(self, _v: i8) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Err(E::custom(EXPECTED_OBJECT_ERR))
            }

            fn visit_i16<E>(self, _v: i16) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Err(E::custom(EXPECTED_OBJECT_ERR))
            }

            fn visit_i32<E>(self, _v: i32) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Err(E::custom(EXPECTED_OBJECT_ERR))
            }

            fn visit_i64<E>(self, _v: i64) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Err(E::custom(EXPECTED_OBJECT_ERR))
            }

            fn visit_i128<E>(self, _v: i128) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Err(E::custom(EXPECTED_OBJECT_ERR))
            }

            fn visit_u8<E>(self, _v: u8) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Err(E::custom(EXPECTED_OBJECT_ERR))
            }

            fn visit_u16<E>(self, _v: u16) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Err(E::custom(EXPECTED_OBJECT_ERR))
            }

            fn visit_u32<E>(self, _v: u32) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Err(E::custom(EXPECTED_OBJECT_ERR))
            }

            fn visit_u64<E>(self, _v: u64) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Err(E::custom(EXPECTED_OBJECT_ERR))
            }

            fn visit_u128<E>(self, _v: u128) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Err(E::custom(EXPECTED_OBJECT_ERR))
            }

            fn visit_f32<E>(self, _v: f32) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Err(E::custom(EXPECTED_OBJECT_ERR))
            }

            fn visit_f64<E>(self, _v: f64) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Err(E::custom(EXPECTED_OBJECT_ERR))
            }

            fn visit_char<E>(self, _v: char) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Err(E::custom(EXPECTED_OBJECT_ERR))
            }

            fn visit_str<E>(self, _v: &str) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Err(E::custom(EXPECTED_OBJECT_ERR))
            }

            fn visit_borrowed_str<E>(self, _v: &'de2 str) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Err(E::custom(EXPECTED_OBJECT_ERR))
            }

            fn visit_string<E>(self, mut v: String) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                v.zeroize();
                Err(E::custom(EXPECTED_OBJECT_ERR))
            }

            fn visit_bytes<E>(self, _v: &[u8]) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Err(E::custom(EXPECTED_OBJECT_ERR))
            }

            fn visit_borrowed_bytes<E>(self, _v: &'de2 [u8]) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Err(E::custom(EXPECTED_OBJECT_ERR))
            }

            fn visit_byte_buf<E>(self, mut v: Vec<u8>) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                v.zeroize();
                Err(E::custom(EXPECTED_OBJECT_ERR))
            }

            fn visit_none<E>(self) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Err(E::custom(EXPECTED_OBJECT_ERR))
            }

            fn visit_some<D2>(self, _deserializer: D2) -> std::result::Result<Self::Value, D2::Error>
            where
                D2: serde::Deserializer<'de2>,
            {
                Err(serde::de::Error::custom(EXPECTED_OBJECT_ERR))
            }

            fn visit_unit<E>(self) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Err(E::custom(EXPECTED_OBJECT_ERR))
            }

            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de2>,
            {
                if !self.allow_seq {
                    return Err(serde::de::Error::custom(EXPECTED_OBJECT_ERR));
                }
                let version = seq
                    .next_element::<RedactedKeypairVersion>()?
                    .ok_or_else(|| serde::de::Error::invalid_length(0, &self))?
                    .0;
                let mldsa87_sk_hex = seq
                    .next_element::<ZeroizingString>()?
                    .ok_or_else(|| serde::de::Error::invalid_length(1, &self))?;
                let mldsa87_pk_hex = seq
                    .next_element::<ZeroizingString>()?
                    .ok_or_else(|| serde::de::Error::invalid_length(2, &self))?;
                let slhdsa_sha2_256f_sk_hex = seq
                    .next_element::<ZeroizingString>()?
                    .ok_or_else(|| serde::de::Error::invalid_length(3, &self))?;
                let slhdsa_sha2_256f_pk_hex = seq
                    .next_element::<ZeroizingString>()?
                    .ok_or_else(|| serde::de::Error::invalid_length(4, &self))?;
                Ok(PqDualKeypairRepr {
                    version,
                    mldsa87_sk_hex,
                    mldsa87_pk_hex,
                    slhdsa_sha2_256f_sk_hex,
                    slhdsa_sha2_256f_pk_hex,
                })
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de2>,
            {
                let mut version: Option<u8> = None;
                let mut mldsa87_sk_hex: Option<ZeroizingString> = None;
                let mut mldsa87_pk_hex: Option<ZeroizingString> = None;
                let mut slhdsa_sha2_256f_sk_hex: Option<ZeroizingString> = None;
                let mut slhdsa_sha2_256f_pk_hex: Option<ZeroizingString> = None;

                while let Some(key) = map.next_key::<KeypairField>()? {
                    match key {
                        KeypairField::Version => {
                            if version.is_some() {
                                return Err(serde::de::Error::duplicate_field("version"));
                            }
                            version = Some(map.next_value::<RedactedKeypairVersion>()?.0);
                        }
                        KeypairField::Mldsa87SkHex => {
                            if mldsa87_sk_hex.is_some() {
                                return Err(serde::de::Error::duplicate_field("mldsa87_sk_hex"));
                            }
                            mldsa87_sk_hex = Some(map.next_value::<ZeroizingString>()?);
                        }
                        KeypairField::Mldsa87PkHex => {
                            if mldsa87_pk_hex.is_some() {
                                return Err(serde::de::Error::duplicate_field("mldsa87_pk_hex"));
                            }
                            mldsa87_pk_hex = Some(map.next_value::<ZeroizingString>()?);
                        }
                        KeypairField::SlhdsaSha2256fSkHex => {
                            if slhdsa_sha2_256f_sk_hex.is_some() {
                                return Err(serde::de::Error::duplicate_field(
                                    "slhdsa_sha2_256f_sk_hex",
                                ));
                            }
                            slhdsa_sha2_256f_sk_hex = Some(map.next_value::<ZeroizingString>()?);
                        }
                        KeypairField::SlhdsaSha2256fPkHex => {
                            if slhdsa_sha2_256f_pk_hex.is_some() {
                                return Err(serde::de::Error::duplicate_field(
                                    "slhdsa_sha2_256f_pk_hex",
                                ));
                            }
                            slhdsa_sha2_256f_pk_hex = Some(map.next_value::<ZeroizingString>()?);
                        }
                        KeypairField::Ignore => {
                            let _ = map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                }

                let version =
                    version.ok_or_else(|| serde::de::Error::missing_field("version"))?;
                let mldsa87_sk_hex = mldsa87_sk_hex
                    .ok_or_else(|| serde::de::Error::missing_field("mldsa87_sk_hex"))?;
                let mldsa87_pk_hex = mldsa87_pk_hex
                    .ok_or_else(|| serde::de::Error::missing_field("mldsa87_pk_hex"))?;
                let slhdsa_sha2_256f_sk_hex = slhdsa_sha2_256f_sk_hex
                    .ok_or_else(|| serde::de::Error::missing_field("slhdsa_sha2_256f_sk_hex"))?;
                let slhdsa_sha2_256f_pk_hex = slhdsa_sha2_256f_pk_hex
                    .ok_or_else(|| serde::de::Error::missing_field("slhdsa_sha2_256f_pk_hex"))?;

                Ok(PqDualKeypairRepr {
                    version,
                    mldsa87_sk_hex,
                    mldsa87_pk_hex,
                    slhdsa_sha2_256f_sk_hex,
                    slhdsa_sha2_256f_pk_hex,
                })
            }
        }

        // Route human-readable / self-describing formats (such as JSON) through `deserialize_any`
        // so top-level scalar strings (e.g. quoted private-key hex) never pass through
        // `serde_json`'s struct-type error formatter (which allocates an unzeroized heap `String`
        // containing the entire scalar value).
        if deserializer.is_human_readable() {
            deserializer.deserialize_any(PqDualKeypairReprVisitor { allow_seq: false })
        } else {
            deserializer.deserialize_struct(
                "PqDualKeypairRepr",
                FIELDS,
                PqDualKeypairReprVisitor { allow_seq: true },
            )
        }
    }
}

/// Pre-allocated byte capacity for pretty-printed [`PqDualKeypair`] JSON (~15.5 KiB),
/// chosen so serialization into a `Zeroizing<Vec<u8>>` never triggers a moving reallocation
/// that would leave key-bearing memory unzeroized.
const PQ_DUAL_KEYPAIR_PRETTY_JSON_CAP: usize = 16_384;

impl Serialize for PqDualKeypair {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeStruct as _;

        let mldsa_sk_bytes = Zeroizing::new(MlDsaSerDes::into_bytes((*self.mldsa_sk).clone()));
        let slh_sk_bytes = Zeroizing::new(SlhDsaSerDes::into_bytes((*self.slh_sk).clone()));

        let mut mldsa_sk_hex = Zeroizing::new(vec![0u8; mldsa_sk_bytes.len() * 2]);
        hex::encode_to_slice(mldsa_sk_bytes.as_slice(), mldsa_sk_hex.as_mut_slice())
            .expect("exact ML-DSA-87 secret key hex buffer");
        let mldsa_sk_hex_str = std::str::from_utf8(mldsa_sk_hex.as_slice())
            .expect("hex output is valid ASCII/UTF-8");

        let mut slh_sk_hex = Zeroizing::new(vec![0u8; slh_sk_bytes.len() * 2]);
        hex::encode_to_slice(slh_sk_bytes.as_slice(), slh_sk_hex.as_mut_slice())
            .expect("exact SLH-DSA-SHA2-256f secret key hex buffer");
        let slh_sk_hex_str = std::str::from_utf8(slh_sk_hex.as_slice())
            .expect("hex output is valid ASCII/UTF-8");

        let mldsa_pk_hex = hex::encode(self.mldsa_pk_bytes.as_slice());
        let slh_pk_hex = hex::encode(self.slh_pk_bytes);

        let mut state = serializer.serialize_struct("PqDualKeypairRepr", 5)?;
        state.serialize_field("version", &1u8)?;
        state.serialize_field("mldsa87_sk_hex", mldsa_sk_hex_str)?;
        state.serialize_field("mldsa87_pk_hex", &mldsa_pk_hex)?;
        state.serialize_field("slhdsa_sha2_256f_sk_hex", slh_sk_hex_str)?;
        state.serialize_field("slhdsa_sha2_256f_pk_hex", &slh_pk_hex)?;
        state.end()
    }
}

/// FIPS 202 Keccak-f[1600] permutation for computing `SHAKE256(pk, 64)` (`tr`) per FIPS 204 §6.1.
fn keccak_f1600(state: &mut [u64; 25]) {
    const RC: [u64; 24] = [
        0x0000_0000_0000_0001,
        0x0000_0000_0000_8082,
        0x8000_0000_0000_808a,
        0x8000_0000_8000_8000,
        0x0000_0000_0000_808b,
        0x0000_0000_8000_0001,
        0x8000_0000_8000_8081,
        0x8000_0000_0000_8009,
        0x0000_0000_0000_008a,
        0x0000_0000_0000_0088,
        0x0000_0000_8000_8009,
        0x0000_0000_8000_000a,
        0x0000_0000_8000_808b,
        0x8000_0000_0000_008b,
        0x8000_0000_0000_8089,
        0x8000_0000_0000_8003,
        0x8000_0000_0000_8002,
        0x8000_0000_0000_0080,
        0x0000_0000_0000_800a,
        0x8000_0000_8000_000a,
        0x8000_0000_8000_8081,
        0x8000_0000_0000_8080,
        0x0000_0000_8000_0001,
        0x8000_0000_8000_8008,
    ];
    const ROTC: [u32; 24] = [
        1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
    ];
    const PILN: [usize; 24] = [
        10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
    ];

    for &rc in &RC {
        let mut bc = [0u64; 5];
        for i in 0..5 {
            bc[i] = state[i] ^ state[i + 5] ^ state[i + 10] ^ state[i + 15] ^ state[i + 20];
        }
        for i in 0..5 {
            let t = bc[(i + 4) % 5] ^ bc[(i + 1) % 5].rotate_left(1);
            for j in (0..25).step_by(5) {
                state[j + i] ^= t;
            }
        }

        let mut t = state[1];
        for i in 0..24 {
            let j = PILN[i];
            bc[0] = state[j];
            state[j] = t.rotate_left(ROTC[i]);
            t = bc[0];
        }

        for j in (0..25).step_by(5) {
            for i in 0..5 {
                bc[i] = state[j + i];
            }
            for i in 0..5 {
                state[j + i] ^= (!bc[(i + 1) % 5]) & bc[(i + 2) % 5];
            }
        }

        state[0] ^= rc;
    }
}

/// Computes the 64-byte FIPS 202 `SHAKE256(input, 512 bits)` digest used to verify the
/// `tr` field (`sk[64..128]`) of a FIPS 204 `ML-DSA-87` secret key (`rho(32) || K(32) || tr(64) || ...`).
fn shake256_64(input: &[u8]) -> [u8; 64] {
    const RATE: usize = 136; // 1088 bits = 17 u64 lanes
    let mut state = [0u64; 25];

    let mut chunks = input.chunks_exact(RATE);
    for block in &mut chunks {
        for (i, lane) in block.chunks_exact(8).enumerate() {
            state[i] ^= u64::from_le_bytes(lane.try_into().unwrap());
        }
        keccak_f1600(&mut state);
    }

    let rem = chunks.remainder();
    let mut padded = [0u8; RATE];
    padded[..rem.len()].copy_from_slice(rem);
    padded[rem.len()] ^= 0x1f; // FIPS 202 SHAKE domain separator + pad10*1 start
    padded[RATE - 1] ^= 0x80; // pad10*1 end
    for (i, lane) in padded.chunks_exact(8).enumerate() {
        state[i] ^= u64::from_le_bytes(lane.try_into().unwrap());
    }
    keccak_f1600(&mut state);

    let mut out = [0u8; 64];
    for (i, chunk) in out.chunks_exact_mut(8).enumerate() {
        chunk.copy_from_slice(&state[i].to_le_bytes());
    }
    state.zeroize();
    out
}

// FIPS 204 ML-DSA-87 parameters used for fallible `(sk, pk, tr, t0)` consistency verification
// during key import (pinned `fips204` 0.5.0 only checks `t0` in a `debug_assert_eq!` inside
// `get_public_key()`, which panics in debug builds and skips `t0` validation in release builds).
const MLDSA87_Q: i64 = 8_380_417;
const MLDSA87_ZETA: i64 = 1_753;
const MLDSA87_INV_256: i64 = 8_347_681; // 256^{-1} mod Q
const MLDSA87_D: u32 = 13;
const MLDSA87_K: usize = 8;
const MLDSA87_L: usize = 7;
const MLDSA87_ETA: i32 = 2;

const fn gen_mldsa_zetas() -> [i64; 256] {
    let mut table = [0i64; 256];
    let mut x = 1i64;
    let mut i = 0u32;
    while i < 256 {
        table[(i as u8).reverse_bits() as usize] = x;
        x = (x * MLDSA87_ZETA) % MLDSA87_Q;
        i += 1;
    }
    table
}

const MLDSA_ZETAS: [i64; 256] = gen_mldsa_zetas();

/// FIPS 204 Algorithm 30 (`RejNTTPoly`) over `SHAKE128(rho || s || r)`.
fn mldsa_rej_ntt_poly(rho: &[u8; 32], s: u8, r: u8) -> [i64; 256] {
    const RATE: usize = 168; // SHAKE128 rate: 1344 bits = 21 u64 lanes
    let mut state = [0u64; 25];
    let mut padded = [0u8; RATE];
    padded[..32].copy_from_slice(rho);
    padded[32] = s;
    padded[33] = r;
    padded[34] = 0x1f; // FIPS 202 SHAKE domain separator + pad10*1 start
    padded[RATE - 1] |= 0x80; // pad10*1 end
    for (i, lane) in padded.chunks_exact(8).enumerate() {
        state[i] ^= u64::from_le_bytes(lane.try_into().unwrap());
    }

    let mut poly = [0i64; 256];
    let mut j = 0usize;
    let mut block = [0u8; RATE];
    while j < 256 {
        keccak_f1600(&mut state);
        for (i, chunk) in block.chunks_exact_mut(8).enumerate() {
            chunk.copy_from_slice(&state[i].to_le_bytes());
        }
        // RATE = 168 = 56 * 3, so every squeezed block yields exact 3-byte chunks.
        for chunk in block.chunks_exact(3) {
            let z = (i64::from(chunk[2] & 0x7f) << 16)
                | (i64::from(chunk[1]) << 8)
                | i64::from(chunk[0]);
            if z < MLDSA87_Q {
                poly[j] = z;
                j += 1;
                if j == 256 {
                    break;
                }
            }
        }
    }
    poly
}

/// FIPS 204 Algorithm 41 (`NTT`) in `Z_q[X] / (X^256 + 1)`.
fn mldsa_ntt(poly: &[i32; 256]) -> [i64; 256] {
    let mut w = [0i64; 256];
    for i in 0..256 {
        w[i] = i64::from(poly[i]).rem_euclid(MLDSA87_Q);
    }
    let mut m = 0usize;
    let mut len = 128usize;
    while len >= 1 {
        let mut start = 0usize;
        while start < 256 {
            m += 1;
            let zeta = MLDSA_ZETAS[m];
            for j in start..(start + len) {
                let t = (zeta * w[j + len]) % MLDSA87_Q;
                w[j + len] = (w[j] + MLDSA87_Q - t) % MLDSA87_Q;
                w[j] = (w[j] + t) % MLDSA87_Q;
            }
            start += 2 * len;
        }
        len >>= 1;
    }
    w
}

/// FIPS 204 Algorithm 42 (`invNTT`) in `Z_q[X] / (X^256 + 1)`.
fn mldsa_inv_ntt(w_hat: &[i64; 256]) -> [i64; 256] {
    let mut w = *w_hat;
    let mut m = 256usize;
    let mut len = 1usize;
    while len < 256 {
        let mut start = 0usize;
        while start < 256 {
            m -= 1;
            let zeta = MLDSA87_Q - MLDSA_ZETAS[m];
            for j in start..(start + len) {
                let t = w[j];
                let u = w[j + len];
                w[j] = (t + u) % MLDSA87_Q;
                let diff = (t + MLDSA87_Q - u) % MLDSA87_Q;
                w[j + len] = (zeta * diff) % MLDSA87_Q;
            }
            start += 2 * len;
        }
        len <<= 1;
    }
    for coeff in &mut w {
        *coeff = (*coeff * MLDSA87_INV_256) % MLDSA87_Q;
    }
    w
}

/// FIPS 204 Algorithm 19 (`BitUnpack(v, eta=2, eta=2)`) with constant-time range enforcement.
fn mldsa87_unpack_eta2_poly(src: &[u8]) -> Result<[i32; 256]> {
    if src.len() != 96 {
        bail!(
            "invalid ML-DSA-87 eta=2 polynomial byte length: {}",
            src.len()
        );
    }
    let mut poly = [0i32; 256];
    let mut temp = 0u32;
    let mut bit_index = 0u32;
    let mut r_index = 0usize;
    for &byte in src {
        temp |= u32::from(byte) << bit_index;
        bit_index += 8;
        while bit_index >= 3 {
            let raw = (temp & 0x07) as i32;
            poly[r_index] = MLDSA87_ETA - raw;
            temp >>= 3;
            bit_index -= 3;
            r_index += 1;
        }
    }
    let mut bad = 0i32;
    for &x in &poly {
        bad |= (MLDSA87_ETA - x) | (x + MLDSA87_ETA);
    }
    if bad < 0 {
        poly.zeroize();
        bail!("ML-DSA-87 secret key s1/s2 coefficient out of range [-2, 2]");
    }
    Ok(poly)
}

/// FIPS 204 Algorithm 16 (`SimpleBitPack(t1, 2^10 - 1)`): 256 * 10 bits = 320 bytes.
fn mldsa87_pack_t1_poly(t1: &[i32; 256]) -> [u8; 320] {
    let mut out = [0u8; 320];
    let mut temp = 0u32;
    let mut bit_index = 0u32;
    let mut byte_index = 0usize;
    for &coeff in t1 {
        debug_assert!((0..1024).contains(&coeff));
        temp |= (coeff as u32) << bit_index;
        bit_index += 10;
        while bit_index >= 8 {
            out[byte_index] = temp as u8;
            temp >>= 8;
            byte_index += 1;
            bit_index -= 8;
        }
    }
    out
}

/// FIPS 204 Algorithm 17 (`BitPack(t0, 2^12 - 1, 2^12)`): 256 * 13 bits = 416 bytes.
fn mldsa87_pack_t0_poly(t0: &[i32; 256]) -> [u8; 416] {
    const TOP: i32 = 1 << (MLDSA87_D - 1);
    let mut out = [0u8; 416];
    let mut temp = 0u32;
    let mut bit_index = 0u32;
    let mut byte_index = 0usize;
    for &coeff in t0 {
        debug_assert!((-(TOP - 1)..=TOP).contains(&coeff));
        let encoded = (TOP - coeff) as u32;
        temp |= encoded << bit_index;
        bit_index += 13;
        while bit_index >= 8 {
            out[byte_index] = temp as u8;
            temp >>= 8;
            byte_index += 1;
            bit_index -= 8;
        }
    }
    out
}

/// Fallibly verifies full FIPS 204 Algorithm 6 / 24 / 25 consistency of an `ML-DSA-87`
/// `(sk, pk)` pair in both debug and release builds without panicking:
/// - `sk.rho == pk.rho`
/// - `sk.tr == SHAKE256(pk, 64)`
/// - `s1`, `s2` coefficients lie in `[-2, 2]`
/// - `(t1, t0) = Power2Round(As1 + s2)` matches BOTH `pk.t1` AND `sk.t0` bit-for-bit.
fn verify_mldsa87_sk_pk_consistency(
    sk: &[u8; ml_dsa_87::SK_LEN],
    pk: &[u8; ml_dsa_87::PK_LEN],
) -> Result<()> {
    const S1_OFF: usize = 128;
    const S2_OFF: usize = S1_OFF + MLDSA87_L * 96; // 800
    const T0_OFF: usize = S2_OFF + MLDSA87_K * 96; // 1568
    const _: () = assert!(T0_OFF + MLDSA87_K * 416 == ml_dsa_87::SK_LEN);
    const _: () = assert!(32 + MLDSA87_K * 320 == ml_dsa_87::PK_LEN);

    let rho: &[u8; 32] = sk[0..32].try_into().unwrap();
    if rho.as_slice() != &pk[0..32] {
        bail!("ML-DSA-87 public key does not match secret key");
    }

    let expected_tr = shake256_64(pk);
    if !bool::from(sk[64..128].ct_eq(&expected_tr)) {
        bail!("ML-DSA-87 secret key tr digest does not match SHAKE256(pk)");
    }

    let mut s1_hat = [[0i64; 256]; MLDSA87_L];
    for l in 0..MLDSA87_L {
        let mut s1_poly = match mldsa87_unpack_eta2_poly(&sk[S1_OFF + l * 96..S1_OFF + (l + 1) * 96])
        {
            Ok(p) => p,
            Err(e) => {
                s1_hat.zeroize();
                return Err(e);
            }
        };
        s1_hat[l] = mldsa_ntt(&s1_poly);
        s1_poly.zeroize();
    }

    let mut s2 = [[0i32; 256]; MLDSA87_K];
    for r in 0..MLDSA87_K {
        match mldsa87_unpack_eta2_poly(&sk[S2_OFF + r * 96..S2_OFF + (r + 1) * 96]) {
            Ok(p) => s2[r] = p,
            Err(e) => {
                s1_hat.zeroize();
                s2.zeroize();
                return Err(e);
            }
        }
    }

    let mut pk_ok = Choice::from(1u8);
    let mut t0_ok = Choice::from(1u8);
    for r in 0..MLDSA87_K {
        let mut acc = [0i64; 256];
        for s in 0..MLDSA87_L {
            let a_rs = mldsa_rej_ntt_poly(rho, s as u8, r as u8);
            for n in 0..256 {
                acc[n] = (acc[n] + a_rs[n] * s1_hat[s][n]) % MLDSA87_Q;
            }
        }
        let mut as1_r = mldsa_inv_ntt(&acc);
        acc.zeroize();

        let mut t1_r = [0i32; 256];
        let mut t0_r = [0i32; 256];
        for n in 0..256 {
            let t_n = (as1_r[n] + i64::from(s2[r][n])).rem_euclid(MLDSA87_Q) as i32;
            let r1 = (t_n + (1 << (MLDSA87_D - 1)) - 1) >> MLDSA87_D;
            t1_r[n] = r1;
            t0_r[n] = t_n - (r1 << MLDSA87_D);
        }
        as1_r.zeroize();

        let t1_packed = mldsa87_pack_t1_poly(&t1_r);
        pk_ok &= pk[32 + r * 320..32 + (r + 1) * 320].ct_eq(&t1_packed);
        t1_r.zeroize();

        let t0_packed = Zeroizing::new(mldsa87_pack_t0_poly(&t0_r));
        t0_ok &= sk[T0_OFF + r * 416..T0_OFF + (r + 1) * 416].ct_eq(t0_packed.as_slice());
        t0_r.zeroize();
    }

    s1_hat.zeroize();
    s2.zeroize();

    if !bool::from(pk_ok) {
        bail!("ML-DSA-87 public key does not match secret key");
    }
    if !bool::from(t0_ok) {
        bail!("ML-DSA-87 secret key t0 does not match recomputed Power2Round(As1 + s2)");
    }
    Ok(())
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

        let mldsa_sk_arr =
            decode_hex_fixed_zeroizing::<{ ml_dsa_87::SK_LEN }>(repr.mldsa87_sk_hex.as_str())
                .map_err(|e| D::Error::custom(format!("invalid mldsa87_sk_hex: {e}")))?;
        let mldsa_pk_arr =
            decode_hex_fixed_zeroizing::<{ ml_dsa_87::PK_LEN }>(repr.mldsa87_pk_hex.as_str())
                .map_err(|e| D::Error::custom(format!("invalid mldsa87_pk_hex: {e}")))?;
        let slh_sk_arr = decode_hex_fixed_zeroizing::<{ slh_dsa_sha2_256f::SK_LEN }>(
            repr.slhdsa_sha2_256f_sk_hex.as_str(),
        )
        .map_err(|e| D::Error::custom(format!("invalid slhdsa_sha2_256f_sk_hex: {e}")))?;
        let slh_pk_arr = decode_hex_fixed_zeroizing::<{ slh_dsa_sha2_256f::PK_LEN }>(
            repr.slhdsa_sha2_256f_pk_hex.as_str(),
        )
        .map_err(|e| D::Error::custom(format!("invalid slhdsa_sha2_256f_pk_hex: {e}")))?;

        // Fallibly verify full FIPS 204 consistency (rho, tr, s1, s2, t1 == pk, AND t0) BEFORE
        // calling `fips204`'s `get_public_key()`, which only asserts `t0` in debug builds.
        verify_mldsa87_sk_pk_consistency(&**mldsa_sk_arr, &**mldsa_pk_arr)
            .map_err(|e| D::Error::custom(e.to_string()))?;
        let mldsa_sk = ml_dsa_87::PrivateKey::try_from_bytes(**mldsa_sk_arr)
            .map_err(|e| D::Error::custom(format!("ML-DSA-87 secret key decode failed: {e}")))?;
        let derived_mldsa_pk = MlDsaSerDes::into_bytes(mldsa_sk.get_public_key());
        if !bool::from(derived_mldsa_pk.ct_eq(mldsa_pk_arr.as_slice())) {
            return Err(D::Error::custom(
                "ML-DSA-87 public key does not match secret key",
            ));
        }

        let slh_sk = slh_dsa_sha2_256f::PrivateKey::try_from_bytes(**slh_sk_arr)
            .map_err(|e| D::Error::custom(format!("SLH-DSA-SHA2-256f secret key decode failed: {e}")))?;
        let derived_slh_pk = SlhDsaSerDes::into_bytes(slh_sk.get_public_key());
        if !bool::from(derived_slh_pk.ct_eq(slh_pk_arr.as_slice())) {
            return Err(D::Error::custom(
                "SLH-DSA-SHA2-256f public key does not match secret key",
            ));
        }

        // Retain only the validated derived public keys while `mldsa_pk_arr` and `slh_pk_arr`
        // (and both secret-key decode buffers) are zeroized on drop.
        Ok(Self {
            mldsa_sk: Arc::new(mldsa_sk),
            mldsa_pk_bytes: Arc::new(derived_mldsa_pk),
            slh_sk: Arc::new(slh_sk),
            slh_pk_bytes: derived_slh_pk,
        })
    }
}

/// Maximum accepted on-disk serialized size for a `PqDualKeypair` JSON file (`128 KiB`).
const MAX_KEYPAIR_FILE_BYTES: usize = 128 * 1024;

/// Reads at most [`MAX_KEYPAIR_FILE_BYTES`] bytes into a pre-allocated fixed-capacity
/// `Zeroizing<Vec<u8>>` without ever reallocating, even if the underlying file grows
/// concurrently after `fstat`.
#[cfg_attr(not(unix), allow(dead_code))]
fn read_bounded_keypair_bytes<R: io::Read>(
    mut reader: R,
    path: &Path,
) -> Result<Zeroizing<Vec<u8>>> {
    let mut buf = Zeroizing::new(vec![0u8; MAX_KEYPAIR_FILE_BYTES + 1]);
    let mut total = 0usize;
    while total < buf.len() {
        match reader.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("failed to read PQ dual keypair at {}", path.display())
                });
            }
        }
    }
    if total > MAX_KEYPAIR_FILE_BYTES {
        bail!(
            "PQ dual keypair file at {} exceeds maximum allowed size ({MAX_KEYPAIR_FILE_BYTES} bytes)",
            path.display()
        );
    }
    buf.truncate(total);
    Ok(buf)
}

/// Parses a serialized on-disk [`PqDualKeypair`] JSON byte slice while rejecting any raw JSON
/// backslash escape (`\`) BEFORE invoking `serde_json::from_slice`.
///
/// Keypair files contain only plain ASCII JSON punctuation, integer version, field names, and
/// lowercase hex strings — never escape sequences. Rejecting `\` up front guarantees `serde_json`
/// borrows string values directly from the caller's `Zeroizing<Vec<u8>>` slice without allocating
/// an unzeroized decoder scratch buffer for private-key hex.
///
/// Never propagates raw `serde_json::Error` diagnostics (which can include unexpected field
/// values such as private-key hex placed in `version`); converts any parse error into a redacted
/// error containing only `classify()`, `line()`, and `column()` and discards the original chain.
#[cfg_attr(not(unix), allow(dead_code))]
fn parse_keypair_json_no_escapes(bytes: &[u8], path: &Path) -> Result<PqDualKeypair> {
    if bytes.contains(&b'\\') {
        bail!(
            "PQ dual keypair file at {} contains disallowed JSON backslash escape",
            path.display()
        );
    }
    let first_non_ws = bytes
        .iter()
        .copied()
        .find(|b| !matches!(b, b' ' | b'\t' | b'\n' | b'\r'));
    if first_non_ws != Some(b'{') {
        bail!(
            "PQ dual keypair file at {} must be a top-level JSON object (details redacted)",
            path.display()
        );
    }
    serde_json::from_slice(bytes).map_err(|err| {
        let category = err.classify();
        let line = err.line();
        let column = err.column();
        // [R10-C-M2] Discard the original `serde_json::Error` (and its source chain) so
        // unexpected input values (e.g., private-key hex in `version`) can never leak into
        // diagnostics, logs, or CLI stderr.
        drop(err);
        anyhow!(
            "failed to parse PQ dual keypair at {} (category={category:?}, line={line}, column={column}; details redacted)",
            path.display()
        )
    })
}

/// macOS `<sys/mount.h>` mount flags used for fail-closed local ownership-enforcing mount checks.
#[cfg(any(target_os = "macos", test))]
const MACOS_MNT_LOCAL: u32 = 0x0000_1000;
#[cfg(any(target_os = "macos", test))]
const MACOS_MNT_IGNORE_OWNERSHIP: u32 = 0x0020_0000;

#[cfg(target_os = "macos")]
const _: () = {
    assert!(MACOS_MNT_LOCAL == libc::MNT_LOCAL as u32);
    assert!(MACOS_MNT_IGNORE_OWNERSHIP == libc::MNT_IGNORE_OWNERSHIP as u32);
};

/// Validates macOS `statfs` mount flags and `f_fstypename`, failing closed on:
/// - volumes ignoring ownership (`MNT_IGNORE_OWNERSHIP`),
/// - non-local mounts (`MNT_LOCAL` unset, including NFS/SMB/WebDAV/AFP/remote FUSE),
/// - non-POSIX or FUSE/network/automount filesystem types (`msdos`, `exfat`, `ntfs`, `udf`,
///   `cd9660`, `webdav`, `smbfs`, `nfs`, `afpfs`, `macfuse`, `osxfuse`, `fusefs`, `lifs`,
///   `devicefs`, `autofs`, or any `*fuse*` type) and empty filesystem names.
#[cfg(any(target_os = "macos", test))]
fn validate_macos_mount_statfs(f_flags: u32, fstypename: &str, path: &Path) -> Result<()> {
    if (f_flags & MACOS_MNT_IGNORE_OWNERSHIP) != 0 {
        bail!(
            "refusing key path {} on macOS volume ignoring ownership (MNT_IGNORE_OWNERSHIP set, f_flags=0x{:x}, fs={fstypename:?})",
            path.display(),
            f_flags
        );
    }
    if (f_flags & MACOS_MNT_LOCAL) == 0 {
        bail!(
            "refusing key path {} on non-local macOS mount (MNT_LOCAL unset, f_flags=0x{:x}, fs={fstypename:?})",
            path.display(),
            f_flags
        );
    }
    let fs_lower = fstypename.trim().to_ascii_lowercase();
    if fs_lower.is_empty() {
        bail!(
            "refusing key path {} on macOS mount with empty filesystem type",
            path.display()
        );
    }
    let rejected = matches!(
        fs_lower.as_str(),
        "msdos"
            | "exfat"
            | "ntfs"
            | "udf"
            | "cd9660"
            | "webdav"
            | "smbfs"
            | "nfs"
            | "afpfs"
            | "macfuse"
            | "osxfuse"
            | "fusefs"
            | "lifs"
            | "devicefs"
            | "autofs"
    ) || fs_lower.contains("fuse");
    if rejected {
        bail!(
            "refusing key path {} on non-POSIX or FUSE/network macOS filesystem {:?}",
            path.display(),
            fstypename
        );
    }
    Ok(())
}

#[cfg(target_os = "macos")]
mod macos_acl {
    use super::*;

    pub(super) fn verify_trusted_local_mount(
        fd: std::os::unix::io::RawFd,
        path: &Path,
    ) -> Result<()> {
        let mut stfs = mem::MaybeUninit::<libc::statfs>::zeroed();
        // SAFETY: `fd` is an open file descriptor and `stfs` is valid for writes.
        let rc = unsafe { libc::fstatfs(fd, stfs.as_mut_ptr()) };
        if rc != 0 {
            return Err(io::Error::last_os_error()).with_context(|| {
                format!(
                    "failed to fstatfs {} for macOS local mount validation",
                    path.display()
                )
            });
        }
        // SAFETY: `fstatfs` initialized `stfs` on success.
        let stfs = unsafe { stfs.assume_init() };
        let mut fs_bytes = [0u8; 16];
        for (dst, &src) in fs_bytes.iter_mut().zip(stfs.f_fstypename.iter()) {
            *dst = src as u8;
        }
        let nul_pos = fs_bytes
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(fs_bytes.len());
        let fstypename = std::str::from_utf8(&fs_bytes[..nul_pos]).map_err(|_| {
            anyhow!(
                "refusing key path {} on macOS mount with non-UTF-8 f_fstypename",
                path.display()
            )
        })?;
        validate_macos_mount_statfs(stfs.f_flags, fstypename, path)
    }

    /// macOS `<sys/acl.h>`: `ACL_TYPE_EXTENDED = 0x00000100`.
    pub(super) const ACL_TYPE_EXTENDED: libc::c_int = 0x0000_0100;
    /// macOS `<sys/acl.h>`: `ACL_FIRST_ENTRY = 0`.
    pub(super) const ACL_FIRST_ENTRY: libc::c_int = 0;
    /// macOS `<sys/acl.h>`: `ACL_NEXT_ENTRY = -1`.
    pub(super) const ACL_NEXT_ENTRY: libc::c_int = -1;
    /// macOS `<sys/acl.h>`: `ACL_EXTENDED_ALLOW = 1`.
    pub(super) const ACL_EXTENDED_ALLOW: libc::c_uint = 1;
    /// macOS `<sys/acl.h>`: `ACL_EXTENDED_DENY = 2`.
    pub(super) const ACL_EXTENDED_DENY: libc::c_uint = 2;
    /// macOS `<sys/acl.h>` read/traverse/synchronize-only permission bits (`ACL_READ_DATA`,
    /// `ACL_EXECUTE`, `ACL_READ_ATTRIBUTES`, `ACL_READ_EXTATTRIBUTES`, `ACL_READ_SECURITY`,
    /// `ACL_SYNCHRONIZE`). Any ALLOW ACE setting a bit outside this mask (write/add/delete/
    /// chown/write_security or any unknown bit) is rejected on traversed ancestor directories.
    pub(super) const ACL_READ_ONLY_PERMS_MASK: u64 =
        (1 << 1) | (1 << 3) | (1 << 7) | (1 << 9) | (1 << 11) | (1 << 20);

    unsafe extern "C" {
        pub(super) fn acl_get_fd_np(fd: libc::c_int, type_: libc::c_int) -> *mut libc::c_void;
        pub(super) fn acl_get_entry(
            acl: *mut libc::c_void,
            entry_id: libc::c_int,
            entry_p: *mut *mut libc::c_void,
        ) -> libc::c_int;
        pub(super) fn acl_get_tag_type(
            entry_d: *mut libc::c_void,
            tag_type_p: *mut libc::c_uint,
        ) -> libc::c_int;
        pub(super) fn acl_get_permset_mask_np(
            entry_d: *mut libc::c_void,
            mask_p: *mut u64,
        ) -> libc::c_int;
        pub(super) fn acl_init(count: libc::c_int) -> *mut libc::c_void;
        pub(super) fn acl_set_fd_np(
            fd: libc::c_int,
            acl: *mut libc::c_void,
            type_: libc::c_int,
        ) -> libc::c_int;
        pub(super) fn acl_free(obj_p: *mut libc::c_void) -> libc::c_int;
    }

    pub(super) struct AclGuard(pub(super) *mut libc::c_void);

    impl Drop for AclGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was returned non-null by `acl_get_fd_np` or `acl_init`.
                unsafe {
                    let _ = acl_free(self.0);
                }
            }
        }
    }

    pub(super) fn fd_has_extended_acl(fd: std::os::unix::io::RawFd, path: &Path) -> Result<bool> {
        // SAFETY: `fd` is an open descriptor and `ACL_TYPE_EXTENDED` is a valid macOS `acl_type_t`.
        let acl = unsafe { acl_get_fd_np(fd, ACL_TYPE_EXTENDED) };
        if acl.is_null() {
            let err = io::Error::last_os_error();
            if matches!(
                err.raw_os_error(),
                Some(e) if e == libc::ENOENT || e == libc::ENOTSUP || e == libc::EOPNOTSUPP
            ) {
                return Ok(false);
            }
            return Err(err).with_context(|| {
                format!(
                    "failed to query extended macOS ACL on key file {}",
                    path.display()
                )
            });
        }
        let _acl_guard = AclGuard(acl);
        let mut entry: *mut libc::c_void = std::ptr::null_mut();
        // SAFETY: `acl` is a valid non-null `acl_t` and `entry` is a valid out-pointer.
        // On macOS, `acl_get_entry` returns 0 when an entry is found and -1 when empty.
        let rc = unsafe { acl_get_entry(acl, ACL_FIRST_ENTRY, &mut entry) };
        if rc == 0 {
            Ok(true)
        } else if rc == -1 {
            Ok(false)
        } else {
            bail!(
                "unexpected macOS acl_get_entry return value {rc} on key file {}",
                path.display()
            );
        }
    }

    /// Inspects an ancestor directory's extended macOS ACL: tolerates pure DENY ACEs (such as
    /// macOS `/Users/<user>`'s standard `group:everyone deny delete`) and read-only ALLOW ACEs,
    /// while failing closed on ANY ALLOW ACE granting write/mutation/admin rights or any
    /// unrecognized ACE tag.
    pub(super) fn fd_has_unsafe_ancestor_acl(
        fd: std::os::unix::io::RawFd,
        path: &Path,
    ) -> Result<bool> {
        // SAFETY: `fd` is an open descriptor and `ACL_TYPE_EXTENDED` is a valid macOS `acl_type_t`.
        let acl = unsafe { acl_get_fd_np(fd, ACL_TYPE_EXTENDED) };
        if acl.is_null() {
            let err = io::Error::last_os_error();
            if matches!(
                err.raw_os_error(),
                Some(e) if e == libc::ENOENT || e == libc::ENOTSUP || e == libc::EOPNOTSUPP
            ) {
                return Ok(false);
            }
            return Err(err).with_context(|| {
                format!(
                    "failed to query extended macOS ACL on ancestor directory {}",
                    path.display()
                )
            });
        }
        let _acl_guard = AclGuard(acl);
        let mut entry: *mut libc::c_void = std::ptr::null_mut();
        let mut entry_id = ACL_FIRST_ENTRY;
        loop {
            // SAFETY: `acl` is a valid non-null `acl_t` and `entry` is a valid out-pointer.
            let rc = unsafe { acl_get_entry(acl, entry_id, &mut entry) };
            if rc == -1 {
                return Ok(false);
            }
            if rc != 0 {
                bail!(
                    "unexpected macOS acl_get_entry return value {rc} on ancestor directory {}",
                    path.display()
                );
            }
            let mut tag: libc::c_uint = 0;
            // SAFETY: `entry` was returned by `acl_get_entry` and `tag` is valid writable memory.
            if unsafe { acl_get_tag_type(entry, &mut tag) } != 0 {
                return Err(io::Error::last_os_error()).with_context(|| {
                    format!(
                        "failed to inspect macOS ACL entry tag on ancestor directory {}",
                        path.display()
                    )
                });
            }
            if tag == ACL_EXTENDED_DENY {
                entry_id = ACL_NEXT_ENTRY;
                continue;
            }
            if tag == ACL_EXTENDED_ALLOW {
                let mut perm_mask: u64 = 0;
                // SAFETY: `entry` was returned by `acl_get_entry` and `perm_mask` is writable.
                if unsafe { acl_get_permset_mask_np(entry, &mut perm_mask) } != 0 {
                    return Err(io::Error::last_os_error()).with_context(|| {
                        format!(
                            "failed to inspect macOS ACL permission mask on ancestor directory {}",
                            path.display()
                        )
                    });
                }
                if (perm_mask & !ACL_READ_ONLY_PERMS_MASK) != 0 {
                    return Ok(true);
                }
                entry_id = ACL_NEXT_ENTRY;
                continue;
            }
            // Fail closed on any unrecognized macOS ACL tag.
            return Ok(true);
        }
    }

    pub(super) fn clear_extended_acl(fd: std::os::unix::io::RawFd, path: &Path) -> Result<()> {
        // SAFETY: `acl_init(0)` allocates an empty macOS `acl_t` with 0 entries.
        let empty_acl = unsafe { acl_init(0) };
        if empty_acl.is_null() {
            return Err(io::Error::last_os_error()).with_context(|| {
                format!(
                    "failed to allocate empty macOS ACL to strip inherited ACL on {}",
                    path.display()
                )
            });
        }
        let _acl_guard = AclGuard(empty_acl);
        // SAFETY: `fd` is an open descriptor and `empty_acl` is a valid empty `acl_t`.
        let rc = unsafe { acl_set_fd_np(fd, empty_acl, ACL_TYPE_EXTENDED) };
        if rc != 0 {
            return Err(io::Error::last_os_error()).with_context(|| {
                format!(
                    "failed to clear inherited extended macOS ACL on {}",
                    path.display()
                )
            });
        }
        Ok(())
    }
}

/// Positive allowlist of Linux `statfs::f_type` magic numbers for verified local
/// POSIX-permission-enforcing filesystems.
///
/// Any filesystem NOT on this allowlist — including `OVERLAYFS_SUPER_MAGIC` (`0x794C7630`, which
/// reports its own magic even when backed by remote lower layers such as NFS or FUSE),
/// `FUSE_SUPER_MAGIC` (`0x65735546`, e.g. SSHFS), `NFS_SUPER_MAGIC` (`0x6969`),
/// `CIFS`/`SMB`/`SMB2`, `VFAT`/`MSDOS`, `NTFS`/`NTFS3`, `9P`, `VIRTIOFS`, and unknown mounts —
/// fails closed.
#[cfg(any(target_os = "linux", test))]
const LINUX_EXT_SUPER_MAGIC: u64 = 0x0000_EF53;
#[cfg(any(target_os = "linux", test))]
const LINUX_TMPFS_MAGIC: u64 = 0x0102_1994;
#[cfg(any(target_os = "linux", test))]
const LINUX_XFS_SUPER_MAGIC: u64 = 0x5846_5342;
#[cfg(any(target_os = "linux", test))]
const LINUX_BTRFS_SUPER_MAGIC: u64 = 0x9123_683E;
#[cfg(any(target_os = "linux", test))]
const LINUX_ZFS_SUPER_MAGIC: u64 = 0x2FC1_2FC1;
#[cfg(any(target_os = "linux", test))]
const LINUX_F2FS_SUPER_MAGIC: u64 = 0xF2F5_2010;
#[cfg(any(target_os = "linux", test))]
const LINUX_RAMFS_MAGIC: u64 = 0x8584_58F6;
#[cfg(any(target_os = "linux", test))]
const LINUX_BCACHEFS_SUPER_MAGIC: u64 = 0xCA45_1A4E;
#[cfg(any(target_os = "linux", test))]
const LINUX_ECRYPTFS_SUPER_MAGIC: u64 = 0x0000_F15F;
#[cfg(any(target_os = "linux", test))]
const LINUX_JFS_SUPER_MAGIC: u64 = 0x3153_464A;
#[cfg(any(target_os = "linux", test))]
const LINUX_REISERFS_SUPER_MAGIC: u64 = 0x5265_4973;

/// Returns `Some(fs_name)` ONLY if `fs_type` is on the positive allowlist of local
/// POSIX-permission-enforcing Linux filesystems; returns `None` (fail-closed) for OverlayFS,
/// FUSE/SSHFS, NFS, CIFS/SMB/SMB2, VFAT/MSDOS, NTFS, 9P, virtiofs, and all other filesystems.
#[cfg(any(target_os = "linux", test))]
fn linux_trusted_local_posix_fs_name(fs_type: u64) -> Option<&'static str> {
    // Normalize sign-extended 32-bit `statfs::f_type` values on 32-bit Linux targets
    // (e.g. `BTRFS_SUPER_MAGIC = 0x9123683E` sign-extended to `0xFFFF_FFFF_9123_683E`).
    let normalized = if (fs_type >> 32) == 0xFFFF_FFFF {
        fs_type & 0xFFFF_FFFF
    } else {
        fs_type
    };
    match normalized {
        LINUX_EXT_SUPER_MAGIC => Some("ext2/3/4"),
        LINUX_TMPFS_MAGIC => Some("tmpfs"),
        LINUX_XFS_SUPER_MAGIC => Some("xfs"),
        LINUX_BTRFS_SUPER_MAGIC => Some("btrfs"),
        LINUX_ZFS_SUPER_MAGIC => Some("zfs"),
        LINUX_F2FS_SUPER_MAGIC => Some("f2fs"),
        LINUX_RAMFS_MAGIC => Some("ramfs"),
        LINUX_BCACHEFS_SUPER_MAGIC => Some("bcachefs"),
        LINUX_ECRYPTFS_SUPER_MAGIC => Some("ecryptfs"),
        LINUX_JFS_SUPER_MAGIC => Some("jfs"),
        LINUX_REISERFS_SUPER_MAGIC => Some("reiserfs"),
        _ => None,
    }
}

/// Parses a raw Linux `system.posix_acl_access` extended attribute and returns `true` if any
/// non-owner entry (`ACL_USER`, `ACL_GROUP_OBJ`, `ACL_GROUP`, `ACL_OTHER`) has effective write
/// permission (`ACL_WRITE = 0x02`), or if the xattr payload is malformed/unrecognized (fail-closed).
#[cfg(any(target_os = "linux", test))]
fn linux_posix_acl_grants_non_owner_write(raw: &[u8]) -> bool {
    const POSIX_ACL_XATTR_VERSION: u32 = 0x0002;
    const ACL_USER_OBJ: u16 = 0x01;
    const ACL_USER: u16 = 0x02;
    const ACL_GROUP_OBJ: u16 = 0x04;
    const ACL_GROUP: u16 = 0x08;
    const ACL_MASK: u16 = 0x10;
    const ACL_OTHER: u16 = 0x20;
    const ACL_WRITE: u16 = 0x02;

    if raw.len() < 4 || !(raw.len() - 4).is_multiple_of(8) {
        return true;
    }
    // Linux's `posix_acl_xattr_header` / `posix_acl_xattr_entry` wire ABI always encodes
    // `a_version` (`__le32`), `e_tag` (`__le16`), `e_perm` (`__le16`), and `e_id` (`__le32`)
    // in little-endian regardless of host CPU endianness.
    let version = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    if version != POSIX_ACL_XATTR_VERSION {
        return true;
    }
    let mut mask: Option<u16> = None;
    let mut entries = Vec::new();
    for chunk in raw[4..].chunks_exact(8) {
        let tag = u16::from_le_bytes([chunk[0], chunk[1]]);
        let perm = u16::from_le_bytes([chunk[2], chunk[3]]);
        if tag == ACL_MASK {
            mask = Some(perm);
        }
        entries.push((tag, perm));
    }
    for (tag, perm) in entries {
        match tag {
            ACL_USER_OBJ | ACL_MASK => {}
            ACL_OTHER => {
                if (perm & ACL_WRITE) != 0 {
                    return true;
                }
            }
            ACL_USER | ACL_GROUP_OBJ | ACL_GROUP => {
                let effective = match mask {
                    Some(m) => perm & m,
                    None => perm,
                };
                if (effective & ACL_WRITE) != 0 {
                    return true;
                }
            }
            _ => return true,
        }
    }
    false
}

#[cfg(target_os = "linux")]
mod linux_acl {
    use super::*;

    const POSIX_ACL_ACCESS_XATTR: &std::ffi::CStr = c"system.posix_acl_access";
    const POSIX_ACL_DEFAULT_XATTR: &std::ffi::CStr = c"system.posix_acl_default";
    const NFS4_ACL_XATTR: &std::ffi::CStr = c"system.nfs4_acl";

    fn fstatfs_unix(fd: std::os::unix::io::RawFd) -> io::Result<libc::statfs> {
        let mut st = mem::MaybeUninit::<libc::statfs>::zeroed();
        // SAFETY: `fd` is an open file descriptor and `st` is valid for writes.
        let rc = unsafe { libc::fstatfs(fd, st.as_mut_ptr()) };
        if rc == 0 {
            // SAFETY: `fstatfs` initialized `st` on success.
            Ok(unsafe { st.assume_init() })
        } else {
            Err(io::Error::last_os_error())
        }
    }

    pub(super) fn verify_fs_supports_acl_validation(
        fd: std::os::unix::io::RawFd,
        path: &Path,
    ) -> Result<()> {
        let st = fstatfs_unix(fd).with_context(|| {
            format!(
                "failed to fstatfs {} for Linux local POSIX filesystem validation",
                path.display()
            )
        })?;
        if linux_trusted_local_posix_fs_name(st.f_type as u64).is_none() {
            bail!(
                "refusing key path {} on untrusted or non-local Linux filesystem (f_type=0x{:x}; only verified local POSIX filesystems are allowed)",
                path.display(),
                st.f_type
            );
        }
        Ok(())
    }

    fn fd_has_xattr(
        fd: std::os::unix::io::RawFd,
        xattr: &std::ffi::CStr,
        label: &str,
        path: &Path,
    ) -> Result<bool> {
        // SAFETY: `fd` is an open file descriptor and the xattr name is NUL-terminated.
        let rc = unsafe { libc::fgetxattr(fd, xattr.as_ptr(), std::ptr::null_mut(), 0) };
        if rc >= 0 {
            return Ok(true);
        }
        let err = io::Error::last_os_error();
        if matches!(
            err.raw_os_error(),
            Some(e) if e == libc::ENODATA || e == libc::ENOTSUP || e == libc::EOPNOTSUPP
        ) {
            return Ok(false);
        }
        Err(err).with_context(|| {
            format!("failed to query {label} ACL xattr on {}", path.display())
        })
    }

    fn read_xattr_bytes(
        fd: std::os::unix::io::RawFd,
        xattr: &std::ffi::CStr,
        label: &str,
        path: &Path,
    ) -> Result<Option<Vec<u8>>> {
        // SAFETY: `fd` is an open file descriptor and `xattr` is NUL-terminated.
        let size = unsafe { libc::fgetxattr(fd, xattr.as_ptr(), std::ptr::null_mut(), 0) };
        if size < 0 {
            let err = io::Error::last_os_error();
            if matches!(
                err.raw_os_error(),
                Some(e) if e == libc::ENODATA || e == libc::ENOTSUP || e == libc::EOPNOTSUPP
            ) {
                return Ok(None);
            }
            return Err(err).with_context(|| {
                format!("failed to query {label} ACL xattr on {}", path.display())
            });
        }
        let size = size as usize;
        if size == 0 {
            return Ok(Some(Vec::new()));
        }
        if size > 65_536 {
            bail!(
                "{label} ACL xattr on {} exceeds 64 KiB (refusing unparseable ACL)",
                path.display()
            );
        }
        let mut buf = vec![0u8; size];
        // SAFETY: `fd` is open, `xattr` is NUL-terminated, and `buf` has `size` writable bytes.
        let n = unsafe {
            libc::fgetxattr(
                fd,
                xattr.as_ptr(),
                buf.as_mut_ptr().cast::<libc::c_void>(),
                buf.len(),
            )
        };
        if n < 0 {
            let err = io::Error::last_os_error();
            if matches!(
                err.raw_os_error(),
                Some(e) if e == libc::ENODATA || e == libc::ENOTSUP || e == libc::EOPNOTSUPP
            ) {
                return Ok(None);
            }
            return Err(err).with_context(|| {
                format!("failed to read {label} ACL xattr on {}", path.display())
            });
        }
        buf.truncate(n as usize);
        Ok(Some(buf))
    }

    pub(super) fn fd_has_nfs4_acl(fd: std::os::unix::io::RawFd, path: &Path) -> Result<bool> {
        fd_has_xattr(fd, NFS4_ACL_XATTR, "NFSv4", path)
    }

    pub(super) fn fd_has_posix_acl(fd: std::os::unix::io::RawFd, path: &Path) -> Result<bool> {
        if fd_has_xattr(fd, POSIX_ACL_ACCESS_XATTR, "POSIX access", path)? {
            return Ok(true);
        }
        let st = fstat_unix(fd)
            .with_context(|| format!("failed to fstat {} for POSIX ACL check", path.display()))?;
        if (st.st_mode & libc::S_IFMT) == libc::S_IFDIR
            && fd_has_xattr(fd, POSIX_ACL_DEFAULT_XATTR, "POSIX default", path)?
        {
            return Ok(true);
        }
        Ok(false)
    }

    pub(super) fn fd_has_unsafe_ancestor_acl(
        fd: std::os::unix::io::RawFd,
        path: &Path,
    ) -> Result<bool> {
        verify_fs_supports_acl_validation(fd, path)?;
        if fd_has_nfs4_acl(fd, path)? {
            return Ok(true);
        }
        if let Some(raw) = read_xattr_bytes(fd, POSIX_ACL_ACCESS_XATTR, "POSIX access", path)? {
            return Ok(linux_posix_acl_grants_non_owner_write(&raw));
        }
        Ok(false)
    }

    fn clear_xattr(
        fd: std::os::unix::io::RawFd,
        xattr: &std::ffi::CStr,
        label: &str,
        path: &Path,
    ) -> Result<()> {
        // SAFETY: `fd` is an open file descriptor and the xattr name is NUL-terminated.
        let rc = unsafe { libc::fremovexattr(fd, xattr.as_ptr()) };
        if rc == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if matches!(
            err.raw_os_error(),
            Some(e) if e == libc::ENODATA || e == libc::ENOTSUP || e == libc::EOPNOTSUPP
        ) {
            return Ok(());
        }
        Err(err).with_context(|| {
            format!(
                "failed to clear inherited POSIX {label} ACL xattr on {}",
                path.display()
            )
        })
    }

    pub(super) fn clear_posix_acl(fd: std::os::unix::io::RawFd, path: &Path) -> Result<()> {
        clear_xattr(fd, POSIX_ACL_ACCESS_XATTR, "access", path)?;
        let st = fstat_unix(fd)
            .with_context(|| format!("failed to fstat {} for POSIX ACL clear", path.display()))?;
        if (st.st_mode & libc::S_IFMT) == libc::S_IFDIR {
            clear_xattr(fd, POSIX_ACL_DEFAULT_XATTR, "default", path)?;
        }
        Ok(())
    }
}

/// Verifies via `fstatfs` that the open descriptor `fd` resides on a trusted local
/// POSIX-permission-enforcing mount:
/// - **Linux**: enforces a strict positive allowlist of local POSIX filesystems (rejecting
///   OverlayFS, FUSE/SSHFS, NFS, CIFS/SMB/SMB2, VFAT/MSDOS, NTFS, 9P, virtiofs, and all unknown
///   mounts).
/// - **macOS**: rejects volumes ignoring ownership (`MNT_IGNORE_OWNERSHIP`), non-local mounts
///   (`MNT_LOCAL` unset), and non-POSIX or FUSE/network `f_fstypename` values.
/// - **Other Unix**: fails closed with [`io::ErrorKind::Unsupported`].
#[cfg(unix)]
pub(crate) fn verify_trusted_local_mount_on_fd(
    fd: std::os::unix::io::RawFd,
    path: &Path,
) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        macos_acl::verify_trusted_local_mount(fd, path)
    }
    #[cfg(target_os = "linux")]
    {
        linux_acl::verify_fs_supports_acl_validation(fd, path)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = fd;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "refusing key path {} on Unix platform without trusted local mount verification support",
                path.display()
            ),
        )
        .into())
    }
}

/// Verifies that the open file descriptor `fd` resides on a trusted local POSIX mount and carries
/// no extended ACL that could grant another account access despite `0o600` POSIX mode bits.
///
/// Fails closed if `fd` resides on an untrusted mount (e.g. Linux FUSE/SSHFS/NFS/SMB/VFAT/NTFS or
/// macOS `MNT_IGNORE_OWNERSHIP`/non-local/non-POSIX mounts), if an extended ACL (including Linux
/// `system.nfs4_acl`) is present, or if querying the ACL fails for any reason other than absence
/// (`ENOENT` / `ENODATA`) or local filesystem non-support (`ENOTSUP` / `EOPNOTSUPP`).
#[cfg(unix)]
pub(crate) fn verify_no_unsafe_acl_on_fd(
    fd: std::os::unix::io::RawFd,
    path: &Path,
) -> Result<()> {
    verify_trusted_local_mount_on_fd(fd, path)?;
    #[cfg(target_os = "macos")]
    {
        if macos_acl::fd_has_extended_acl(fd, path)? {
            bail!(
                "refusing key path {} with extended macOS ACL (strip ACLs with `chmod -N`)",
                path.display()
            );
        }
        Ok(())
    }
    #[cfg(target_os = "linux")]
    {
        if linux_acl::fd_has_nfs4_acl(fd, path)? {
            bail!(
                "refusing key path {} with native NFSv4 ACL (`system.nfs4_acl`)",
                path.display()
            );
        }
        if linux_acl::fd_has_posix_acl(fd, path)? {
            bail!(
                "refusing key path {} with extended POSIX ACL (strip ACLs with `setfacl -b`)",
                path.display()
            );
        }
        Ok(())
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = fd;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "refusing key file {} on Unix platform without extended ACL verification support",
                path.display()
            ),
        )
        .into())
    }
}

/// Verifies that a traversed strict ancestor directory descriptor resides on a trusted local POSIX
/// mount and carries no write-granting extended ACL while tolerating macOS non-granting DENY
/// entries (such as `/Users/<user>`'s `group:everyone deny delete`) and read-only ACLs.
#[cfg(unix)]
fn verify_no_unsafe_ancestor_acl_on_fd(
    fd: std::os::unix::io::RawFd,
    path: &Path,
) -> Result<()> {
    verify_trusted_local_mount_on_fd(fd, path)?;
    #[cfg(target_os = "macos")]
    {
        if macos_acl::fd_has_unsafe_ancestor_acl(fd, path)? {
            bail!(
                "refusing ancestor directory {} with unsafe write-granting extended macOS ACL",
                path.display()
            );
        }
        Ok(())
    }
    #[cfg(target_os = "linux")]
    {
        if linux_acl::fd_has_unsafe_ancestor_acl(fd, path)? {
            bail!(
                "refusing ancestor directory {} with unsafe write-granting POSIX/NFSv4 ACL",
                path.display()
            );
        }
        Ok(())
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = fd;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "refusing ancestor directory {} on Unix platform without extended ACL verification support",
                path.display()
            ),
        )
        .into())
    }
}

/// Strips any inherited extended ACL from a newly created file descriptor `fd` on a trusted local
/// mount and immediately re-verifies via [`verify_no_unsafe_acl_on_fd`] that no extended ACL
/// remains BEFORE any private-key bytes are written.
#[cfg(unix)]
pub(crate) fn clear_and_verify_no_unsafe_acl_on_fd(
    fd: std::os::unix::io::RawFd,
    path: &Path,
) -> Result<()> {
    verify_trusted_local_mount_on_fd(fd, path)?;
    #[cfg(target_os = "macos")]
    {
        if macos_acl::fd_has_extended_acl(fd, path)? {
            macos_acl::clear_extended_acl(fd, path)?;
        }
        verify_no_unsafe_acl_on_fd(fd, path)
    }
    #[cfg(target_os = "linux")]
    {
        if linux_acl::fd_has_nfs4_acl(fd, path)? {
            bail!(
                "refusing key path {} with native NFSv4 ACL (`system.nfs4_acl`)",
                path.display()
            );
        }
        if linux_acl::fd_has_posix_acl(fd, path)? {
            linux_acl::clear_posix_acl(fd, path)?;
        }
        verify_no_unsafe_acl_on_fd(fd, path)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        verify_no_unsafe_acl_on_fd(fd, path)
    }
}

#[cfg(unix)]
fn fstat_unix(fd: std::os::unix::io::RawFd) -> io::Result<libc::stat> {
    let mut st = mem::MaybeUninit::<libc::stat>::zeroed();
    // SAFETY: `fd` is an open file descriptor and `st` is valid for writes.
    let rc = unsafe { libc::fstat(fd, st.as_mut_ptr()) };
    if rc == 0 {
        // SAFETY: `fstat` initialized `st` on success.
        Ok(unsafe { st.assume_init() })
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(unix)]
fn fstatat_nofollow_unix(
    dirfd: std::os::unix::io::RawFd,
    name: &std::ffi::CStr,
) -> io::Result<libc::stat> {
    let mut st = mem::MaybeUninit::<libc::stat>::zeroed();
    // SAFETY: `dirfd` is an open directory fd, `name` is NUL-terminated, and `st` is valid for writes.
    let rc = unsafe {
        libc::fstatat(
            dirfd,
            name.as_ptr(),
            st.as_mut_ptr(),
            libc::AT_SYMLINK_NOFOLLOW,
        )
    };
    if rc == 0 {
        // SAFETY: `fstatat` initialized `st` on success.
        Ok(unsafe { st.assume_init() })
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(unix)]
fn linkat_unix(
    dirfd: std::os::unix::io::RawFd,
    src: &std::ffi::CStr,
    dst: &std::ffi::CStr,
) -> io::Result<()> {
    // SAFETY: `dirfd` is an open directory fd and `src`/`dst` are NUL-terminated basenames.
    let rc = unsafe { libc::linkat(dirfd, src.as_ptr(), dirfd, dst.as_ptr(), 0) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(unix)]
fn unlinkat_unix(dirfd: std::os::unix::io::RawFd, name: &std::ffi::CStr) -> io::Result<()> {
    // SAFETY: `dirfd` is an open directory fd and `name` is NUL-terminated.
    let rc = unsafe { libc::unlinkat(dirfd, name.as_ptr(), 0) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(unix)]
const MAX_KEYPAIR_ANCESTOR_SYMLINKS: usize = 16;

#[cfg(unix)]
enum KeypairPathWalkComp {
    Parent,
    Normal(std::ffi::OsString),
}

#[cfg(unix)]
fn push_keypair_walk_comps_back(path: &Path, queue: &mut VecDeque<KeypairPathWalkComp>) {
    for comp in path.components() {
        match comp {
            std::path::Component::RootDir | std::path::Component::CurDir => {}
            std::path::Component::ParentDir => queue.push_back(KeypairPathWalkComp::Parent),
            std::path::Component::Normal(seg) => {
                queue.push_back(KeypairPathWalkComp::Normal(seg.to_os_string()));
            }
            std::path::Component::Prefix(_) => {}
        }
    }
}

#[cfg(unix)]
fn push_keypair_walk_comps_front(path: &Path, queue: &mut VecDeque<KeypairPathWalkComp>) {
    let mut comps = Vec::new();
    for comp in path.components() {
        match comp {
            std::path::Component::RootDir | std::path::Component::CurDir => {}
            std::path::Component::ParentDir => comps.push(KeypairPathWalkComp::Parent),
            std::path::Component::Normal(seg) => {
                comps.push(KeypairPathWalkComp::Normal(seg.to_os_string()));
            }
            std::path::Component::Prefix(_) => {}
        }
    }
    for comp in comps.into_iter().rev() {
        queue.push_front(comp);
    }
}

#[cfg(unix)]
fn readlinkat_os_string_unix(
    dirfd: std::os::unix::io::RawFd,
    name: &std::ffi::CStr,
    display_path: &Path,
) -> Result<std::ffi::OsString> {
    use std::os::unix::ffi::OsStringExt as _;

    let mut cap: usize = 256;
    loop {
        let mut buf = vec![0u8; cap];
        // SAFETY: `dirfd` is an open directory fd, `name` is NUL-terminated, and `buf` has
        // `cap` writable bytes.
        let n = unsafe {
            libc::readlinkat(
                dirfd,
                name.as_ptr(),
                buf.as_mut_ptr().cast::<libc::c_char>(),
                buf.len(),
            )
        };
        if n < 0 {
            return Err(io::Error::last_os_error()).with_context(|| {
                format!(
                    "failed to readlinkat ancestor symlink {} for PQ dual keypair",
                    display_path.display()
                )
            });
        }
        let n = n as usize;
        if n < buf.len() {
            buf.truncate(n);
            return Ok(std::ffi::OsString::from_vec(buf));
        }
        if cap >= 65_536 {
            bail!(
                "PQ dual keypair ancestor symlink target at {} exceeds 64 KiB",
                display_path.display()
            );
        }
        cap *= 2;
    }
}

#[cfg(unix)]
fn split_keypair_parent_and_name(path: &Path) -> Result<(&Path, std::ffi::CString)> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt as _;

    let raw = path.as_os_str().as_bytes();
    if raw.is_empty() {
        bail!("PQ dual keypair path must not be empty");
    }
    if raw.ends_with(b"/")
        || raw == b"."
        || raw == b".."
        || raw.ends_with(b"/.")
        || raw.ends_with(b"/..")
    {
        bail!(
            "PQ dual keypair path {} refers to a directory rather than a regular file",
            path.display()
        );
    }

    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let dst_name_os = path.file_name().ok_or_else(|| {
        anyhow!(
            "PQ dual keypair path {} does not have a valid file name",
            path.display()
        )
    })?;
    let dst_name_cstr = CString::new(dst_name_os.as_bytes()).map_err(|_| {
        anyhow!(
            "PQ dual keypair file name in {} contains an interior NUL byte",
            path.display()
        )
    })?;
    Ok((parent, dst_name_cstr))
}

/// Verifies that a traversed strict ancestor directory descriptor cannot be hijacked or replaced
/// by untrusted accounts: owned by `euid` or `root`, either non-group/world-writable
/// (`mode & 0o022 == 0`) or sticky (`mode & 0o1000 != 0`), AND carrying no write-granting
/// extended ACL (or unvalidatable Linux NFS/SMB mount).
#[cfg(unix)]
fn verify_ancestor_dir_safe_for_key_publication(
    dir_file: &std::fs::File,
    ancestor: &Path,
    euid: libc::uid_t,
) -> Result<()> {
    use std::os::unix::io::AsRawFd as _;

    let st = fstat_unix(dir_file.as_raw_fd()).with_context(|| {
        format!(
            "failed to fstat ancestor directory {} for PQ dual keypair publication",
            ancestor.display()
        )
    })?;
    if (st.st_mode & libc::S_IFMT) != libc::S_IFDIR {
        bail!(
            "PQ dual keypair ancestor path {} is not a directory",
            ancestor.display()
        );
    }
    let uid = st.st_uid;
    let mode = st.st_mode & 0o7777;
    let trusted_owner = uid == euid || uid == 0;
    let protected_write = (mode & 0o022 == 0) || (mode & 0o1000 != 0);
    if !trusted_owner || !protected_write {
        bail!(
            "refusing PQ dual keypair under unsafe ancestor directory {} (uid={uid}, euid={euid}, mode={mode:04o}; expected owned by current user or root and non-group/world-writable or sticky)",
            ancestor.display()
        );
    }
    verify_no_unsafe_ancestor_acl_on_fd(dir_file.as_raw_fd(), ancestor)?;
    Ok(())
}

/// Verifies that an open parent directory descriptor is protected against directory entry
/// replacement and ACL inheritance by other accounts: either owner-only writable
/// (`uid == euid && mode & 0o022 == 0`) or sticky and owned by the current user or root
/// (`mode & 0o1000 != 0 && (uid == euid || uid == 0)`), AND carries no extended/POSIX ACL
/// (including inherited/default ACLs).
#[cfg(unix)]
fn verify_parent_dir_safe_for_key_publication(
    dir_file: &std::fs::File,
    parent: &Path,
) -> Result<()> {
    use std::os::unix::fs::MetadataExt as _;
    use std::os::unix::io::AsRawFd as _;

    let meta = dir_file.metadata().with_context(|| {
        format!(
            "failed to fstat parent directory {} for PQ dual keypair publication",
            parent.display()
        )
    })?;
    if !meta.file_type().is_dir() {
        bail!(
            "PQ dual keypair parent path {} is not a directory",
            parent.display()
        );
    }
    // SAFETY: `geteuid()` has no preconditions and always succeeds.
    let euid = unsafe { libc::geteuid() };
    let uid = meta.uid();
    let mode = meta.mode() & 0o7777;
    let owner_only_writable = uid == euid && (mode & 0o022 == 0);
    let sticky_trusted_owner = (mode & 0o1000 != 0) && (uid == euid || uid == 0);
    if !owner_only_writable && !sticky_trusted_owner {
        bail!(
            "refusing to publish PQ dual keypair in unsafe parent directory {} (uid={uid}, euid={euid}, mode={mode:04o}; expected owner-only writable or sticky directory owned by current user or root)",
            parent.display()
        );
    }
    // Reject extended/POSIX ACLs (including inheritable macOS ACLs and Linux default ACLs) on
    // the retained parent directory fd BEFORE any temporary key file is created or existing key
    // file is loaded.
    verify_no_unsafe_acl_on_fd(dir_file.as_raw_fd(), parent).with_context(|| {
        format!(
            "refusing parent directory {} with extended ACL for PQ dual keypair",
            parent.display()
        )
    })?;
    Ok(())
}

#[cfg(unix)]
fn open_root_verified_dir_fd_for_key_publication(
    euid: libc::uid_t,
    is_final: bool,
) -> Result<std::fs::File> {
    use std::os::unix::io::FromRawFd as _;

    // SAFETY: static NUL-terminated path `"/"`.
    let fd = unsafe {
        libc::open(
            c"/".as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error())
            .context("failed to open root directory '/' for PQ dual keypair publication");
    }
    // SAFETY: `fd` was just returned by `libc::open` and is exclusively owned here.
    let root_file = unsafe { std::fs::File::from_raw_fd(fd) };
    if is_final {
        verify_parent_dir_safe_for_key_publication(&root_file, Path::new("/"))?;
    } else {
        verify_ancestor_dir_safe_for_key_publication(&root_file, Path::new("/"), euid)?;
    }
    Ok(root_file)
}

/// Bootstraps mode `0o700` on a directory we just created via `mkdirat` when a restrictive process
/// `umask` (e.g. `0o777` with no inherited default ACL) leaves the new directory unreadable
/// (`EACCES` on `openat(..., O_RDONLY | O_DIRECTORY | O_NOFOLLOW)`), then reopens it for reading
/// and verifies `(st_dev, st_ino)` identity match.
#[cfg(unix)]
fn bootstrap_mode_0700_on_just_created_dir(
    parent_fd: std::os::unix::io::RawFd,
    c_name: &std::ffi::CStr,
    next_path: &Path,
    euid: libc::uid_t,
) -> Result<std::fs::File> {
    use std::os::unix::io::{AsRawFd as _, FromRawFd as _};

    #[cfg(target_os = "linux")]
    {
        use std::ffi::CString;

        // Open a permission-independent handle (`O_PATH`) to the verified, just-created directory
        // so mode `0o000` does not block opening before `0o700` is applied.
        // SAFETY: `parent_fd` is a verified open directory fd and `c_name` is NUL-terminated.
        let opath_fd = unsafe {
            libc::openat(
                parent_fd,
                c_name.as_ptr(),
                libc::O_PATH | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if opath_fd < 0 {
            return Err(io::Error::last_os_error()).with_context(|| {
                format!(
                    "failed to open newly created directory {} with O_PATH|O_DIRECTORY|O_NOFOLLOW",
                    next_path.display()
                )
            });
        }
        // SAFETY: `opath_fd` was just returned by `openat` and is exclusively owned here.
        let opath_file = unsafe { std::fs::File::from_raw_fd(opath_fd) };
        let opath_st = fstat_unix(opath_file.as_raw_fd()).with_context(|| {
            format!(
                "failed to fstat O_PATH handle for newly created directory {}",
                next_path.display()
            )
        })?;
        if (opath_st.st_mode & libc::S_IFMT) != libc::S_IFDIR || opath_st.st_uid != euid {
            bail!(
                "newly created directory {} failed ownership/type check on O_PATH handle (uid={}, euid={euid}, mode={:06o})",
                next_path.display(),
                opath_st.st_uid,
                opath_st.st_mode
            );
        }

        // Apply `0o700` directly to the pinned `O_PATH` inode via `/proc/self/fd/<n>` (zero TOCTOU).
        // Fall back to symlink-safe `fchmodat(..., AT_SYMLINK_NOFOLLOW)` only if `/proc/self/fd` is
        // unavailable (e.g. minimal chroot without procfs or non-dumpable process).
        let proc_fd_path = CString::new(format!("/proc/self/fd/{}", opath_file.as_raw_fd()))
            .expect("decimal fd path contains no NUL bytes");
        // SAFETY: `proc_fd_path` is NUL-terminated and refers to the kernel-pinned `opath_file` inode.
        if unsafe { libc::chmod(proc_fd_path.as_ptr(), 0o700 as libc::mode_t) } != 0 {
            let proc_err = io::Error::last_os_error();
            if matches!(
                proc_err.raw_os_error(),
                Some(e)
                    if e == libc::ENOENT
                        || e == libc::ENOTDIR
                        || e == libc::EACCES
                        || e == libc::EPERM
            ) {
                // SAFETY: `parent_fd` is a verified open directory fd and `c_name` is NUL-terminated.
                if unsafe {
                    libc::fchmodat(
                        parent_fd,
                        c_name.as_ptr(),
                        0o700 as libc::mode_t,
                        libc::AT_SYMLINK_NOFOLLOW,
                    )
                } != 0
                {
                    let fchmodat_err = io::Error::last_os_error();
                    return Err(fchmodat_err).with_context(|| {
                        format!(
                            "failed to chmod 0700 newly created directory {} via /proc/self/fd ({proc_err}) or fchmodat(AT_SYMLINK_NOFOLLOW)",
                            next_path.display()
                        )
                    });
                }
            } else {
                return Err(proc_err).with_context(|| {
                    format!(
                        "failed to chmod 0700 newly created directory {} via /proc/self/fd",
                        next_path.display()
                    )
                });
            }
        }

        // Reopen with `O_RDONLY` while STILL holding `opath_file` open so `(st_dev, st_ino)`
        // cannot be recycled before identity verification succeeds.
        // SAFETY: `parent_fd` is a verified open directory fd and `c_name` is NUL-terminated.
        let reopened_fd = unsafe {
            libc::openat(
                parent_fd,
                c_name.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if reopened_fd < 0 {
            return Err(io::Error::last_os_error()).with_context(|| {
                format!(
                    "failed to reopen newly created directory {} with O_RDONLY|O_DIRECTORY|O_NOFOLLOW after chmod 0700",
                    next_path.display()
                )
            });
        }
        // SAFETY: `reopened_fd` was just returned by `openat` and is exclusively owned here.
        let reopened_file = unsafe { std::fs::File::from_raw_fd(reopened_fd) };
        let reopened_st = fstat_unix(reopened_file.as_raw_fd()).with_context(|| {
            format!(
                "failed to fstat reopened newly created directory {}",
                next_path.display()
            )
        })?;
        if (reopened_st.st_mode & libc::S_IFMT) != libc::S_IFDIR
            || reopened_st.st_uid != euid
            || reopened_st.st_dev != opath_st.st_dev
            || reopened_st.st_ino != opath_st.st_ino
        {
            bail!(
                "newly created directory {} changed identity across chmod 0700 reopen",
                next_path.display()
            );
        }
        drop(opath_file);
        Ok(reopened_file)
    }

    #[cfg(not(target_os = "linux"))]
    {
        // On macOS/BSD Unix (where Linux `O_PATH` does not exist and `O_EVTONLY`/`O_SEARCH` still
        // enforce permission bits on mode-`0000` directories), verify the just-created entry inside
        // the already-verified trusted `parent_fd` via `fstatat(AT_SYMLINK_NOFOLLOW)`, set `0o700`
        // without following symlinks via `fchmodat(AT_SYMLINK_NOFOLLOW)`, reopen with
        // `O_RDONLY|O_DIRECTORY|O_NOFOLLOW`, and verify `(st_dev, st_ino)` identity match.
        let before_st = fstatat_nofollow_unix(parent_fd, c_name).with_context(|| {
            format!(
                "failed to fstatat newly created directory {}",
                next_path.display()
            )
        })?;
        if (before_st.st_mode & libc::S_IFMT) != libc::S_IFDIR || before_st.st_uid != euid {
            bail!(
                "newly created directory {} failed ownership/type check before chmod 0700 (uid={}, euid={euid}, mode={:06o})",
                next_path.display(),
                before_st.st_uid,
                before_st.st_mode
            );
        }
        // SAFETY: `parent_fd` is a verified open directory fd and `c_name` is NUL-terminated.
        if unsafe {
            libc::fchmodat(
                parent_fd,
                c_name.as_ptr(),
                0o700 as libc::mode_t,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        } != 0
        {
            return Err(io::Error::last_os_error()).with_context(|| {
                format!(
                    "failed to fchmodat 0700 newly created directory {}",
                    next_path.display()
                )
            });
        }
        // SAFETY: `parent_fd` is a verified open directory fd and `c_name` is NUL-terminated.
        let reopened_fd = unsafe {
            libc::openat(
                parent_fd,
                c_name.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if reopened_fd < 0 {
            return Err(io::Error::last_os_error()).with_context(|| {
                format!(
                    "failed to reopen newly created directory {} with O_RDONLY|O_DIRECTORY|O_NOFOLLOW after fchmodat 0700",
                    next_path.display()
                )
            });
        }
        // SAFETY: `reopened_fd` was just returned by `openat` and is exclusively owned here.
        let reopened_file = unsafe { std::fs::File::from_raw_fd(reopened_fd) };
        let reopened_st = fstat_unix(reopened_file.as_raw_fd()).with_context(|| {
            format!(
                "failed to fstat reopened newly created directory {}",
                next_path.display()
            )
        })?;
        if (reopened_st.st_mode & libc::S_IFMT) != libc::S_IFDIR
            || reopened_st.st_uid != euid
            || reopened_st.st_dev != before_st.st_dev
            || reopened_st.st_ino != before_st.st_ino
        {
            bail!(
                "newly created directory {} changed identity across fchmodat 0700 reopen",
                next_path.display()
            );
        }
        Ok(reopened_file)
    }
}

/// Opens a directory immediately after `mkdirat` (or `EEXIST` race).
///
/// When `created_by_us` is `true` and `openat(O_RDONLY)` returns `EACCES` (e.g. a restrictive
/// process umask such as `0o777` stripped owner read bits from the freshly created directory),
/// safely bootstraps `0o700` on the verified, just-created directory via
/// [`bootstrap_mode_0700_on_just_created_dir`] before reopening for reading. Pre-existing
/// directories (`created_by_us == false`) are NEVER `chmod`'d.
#[cfg(unix)]
pub(crate) fn open_dir_after_mkdirat(
    parent_fd: std::os::unix::io::RawFd,
    c_name: &std::ffi::CStr,
    next_path: &Path,
    euid: libc::uid_t,
    created_by_us: bool,
) -> Result<std::fs::File> {
    use std::os::unix::io::FromRawFd as _;

    // SAFETY: `parent_fd` is a verified open directory fd and `c_name` is NUL-terminated.
    let new_fd = unsafe {
        libc::openat(
            parent_fd,
            c_name.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if new_fd >= 0 {
        // SAFETY: `new_fd` was just returned by `openat` and is exclusively owned here.
        return Ok(unsafe { std::fs::File::from_raw_fd(new_fd) });
    }
    let open_err = io::Error::last_os_error();
    if created_by_us && open_err.raw_os_error() == Some(libc::EACCES) {
        return bootstrap_mode_0700_on_just_created_dir(parent_fd, c_name, next_path, euid);
    }
    Err(open_err).with_context(|| {
        format!(
            "failed to open newly created directory {} with O_DIRECTORY|O_NOFOLLOW",
            next_path.display()
        )
    })
}

/// Walks from `/` down to `parent` component-by-component via
/// `openat(cur_fd, comp, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)`:
/// - Verifies EVERY traversed strict ancestor directory for ownership (`euid` or `root`),
///   non-untrusted-writability (`mode & 0o022 == 0` or sticky `0o1000`), trusted local POSIX mount,
///   and absence of write-granting extended ACLs (tolerating macOS DENY-only ACEs such as
///   `/Users/<user>`).
/// - Follows intermediate ancestor symlinks (e.g. macOS `/tmp -> private/tmp`, `/var -> private/var`)
///   ONLY up to bounded depth 16 when BOTH the enclosing directory and symlink are owned by `root`
///   or `euid` and the enclosing directory is protected, walking every symlink target component
///   through the exact same ancestor checks BEFORE creating any missing child directory.
/// - When `create_missing` is `true` and a component does not exist (`ENOENT`), creates it via
///   `mkdirat(cur_fd, comp, 0o700)` strictly relative to the ALREADY-VALIDATED `cur_fd`, fsyncs
///   `cur_fd`, opens the new child via [`open_dir_after_mkdirat`] (bootstrapping
///   `0o700` safely when a restrictive umask strips owner read bits on the just-created directory),
///   enforces `0o700` mode and ACL stripping via `fchmod` + `clear_and_verify_no_unsafe_acl_on_fd`,
///   fsyncs the new child, and runs the standard ancestor/final-parent checks.
/// - ALWAYS rejects a symlink for the final `parent` directory component and strictly verifies the
///   final parent directory via [`verify_parent_dir_safe_for_key_publication`].
#[cfg(unix)]
fn open_and_verify_parent_dir_for_key_publication_impl(
    parent: &Path,
    create_missing: bool,
    sync_ancestors: bool,
) -> Result<std::fs::File> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt as _;
    use std::os::unix::io::{AsRawFd as _, FromRawFd as _};
    use std::path::PathBuf;

    // SAFETY: `geteuid()` has no preconditions and always succeeds.
    let euid = unsafe { libc::geteuid() };

    let abs_parent = if parent.is_absolute() {
        parent.to_path_buf()
    } else {
        std::env::current_dir()
            .with_context(|| {
                format!(
                    "failed to determine current working directory for PQ dual keypair parent {}",
                    parent.display()
                )
            })?
            .join(parent)
    };

    let mut queue = VecDeque::new();
    push_keypair_walk_comps_back(&abs_parent, &mut queue);

    let mut cur_file = open_root_verified_dir_fd_for_key_publication(euid, queue.is_empty())?;
    let mut cur_path = PathBuf::from("/");
    let mut symlinks_followed: usize = 0;

    while let Some(comp) = queue.pop_front() {
        let is_final = queue.is_empty();
        match comp {
            KeypairPathWalkComp::Parent => {
                let next_path = cur_path
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("/"));
                // SAFETY: `cur_file` is an open directory fd and `".."` is NUL-terminated.
                let fd = unsafe {
                    libc::openat(
                        cur_file.as_raw_fd(),
                        c"..".as_ptr(),
                        libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
                    )
                };
                if fd < 0 {
                    return Err(io::Error::last_os_error()).with_context(|| {
                        format!(
                            "failed to open '..' from {} for PQ dual keypair publication",
                            cur_path.display()
                        )
                    });
                }
                // SAFETY: `fd` was just returned by `openat` and is exclusively owned here.
                let next_file = unsafe { std::fs::File::from_raw_fd(fd) };
                if is_final {
                    verify_parent_dir_safe_for_key_publication(&next_file, &next_path)?;
                } else {
                    verify_ancestor_dir_safe_for_key_publication(&next_file, &next_path, euid)?;
                }
                cur_file = next_file;
                cur_path = next_path;
            }
            KeypairPathWalkComp::Normal(seg) => {
                let c_name = CString::new(seg.as_bytes()).map_err(|_| {
                    anyhow!(
                        "PQ dual keypair parent directory component in {} contains an interior NUL byte",
                        parent.display()
                    )
                })?;
                let next_path = cur_path.join(&seg);
                // SAFETY: `cur_file` is a verified open directory fd and `c_name` is NUL-terminated.
                let fd = unsafe {
                    libc::openat(
                        cur_file.as_raw_fd(),
                        c_name.as_ptr(),
                        libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                    )
                };
                if fd >= 0 {
                    // SAFETY: `fd` was just returned by `openat` and is exclusively owned here.
                    let next_file = unsafe { std::fs::File::from_raw_fd(fd) };
                    if is_final {
                        verify_parent_dir_safe_for_key_publication(&next_file, &next_path)?;
                    } else {
                        verify_ancestor_dir_safe_for_key_publication(&next_file, &next_path, euid)?;
                    }
                    if sync_ancestors {
                        map_parent_dir_sync_result(&cur_path, cur_file.sync_all())?;
                    }
                    cur_file = next_file;
                    cur_path = next_path;
                    continue;
                }

                let open_err = io::Error::last_os_error();
                if create_missing && open_err.raw_os_error() == Some(libc::ENOENT) {
                    if queue.iter().any(|c| matches!(c, KeypairPathWalkComp::Parent)) {
                        bail!(
                            "refusing to create missing directory {} before '..' traversal in PQ dual keypair path {}",
                            next_path.display(),
                            parent.display()
                        );
                    }
                    // SAFETY: `cur_file` is an already-verified trusted open directory fd and
                    // `c_name` is NUL-terminated.
                    let mk_rc =
                        unsafe { libc::mkdirat(cur_file.as_raw_fd(), c_name.as_ptr(), 0o700) };
                    let created_by_us = if mk_rc == 0 {
                        true
                    } else {
                        let mk_err = io::Error::last_os_error();
                        if mk_err.raw_os_error() == Some(libc::EEXIST) {
                            false
                        } else {
                            return Err(mk_err).with_context(|| {
                                format!(
                                    "failed to mkdirat private 0o700 directory {} for PQ dual keypair publication",
                                    next_path.display()
                                )
                            });
                        }
                    };

                    // Establish containing-parent durability barrier immediately after `mkdirat`
                    // (and on `EEXIST` races where a concurrent creator has not yet synced).
                    map_parent_dir_sync_result(&cur_path, cur_file.sync_all())?;

                    let next_file = open_dir_after_mkdirat(
                        cur_file.as_raw_fd(),
                        &c_name,
                        &next_path,
                        euid,
                        created_by_us,
                    )?;
                    if created_by_us {
                        let st = fstat_unix(next_file.as_raw_fd()).with_context(|| {
                            format!(
                                "failed to fstat newly created directory {} for PQ dual keypair publication",
                                next_path.display()
                            )
                        })?;
                        if (st.st_mode & libc::S_IFMT) != libc::S_IFDIR || st.st_uid != euid {
                            bail!(
                                "newly created PQ dual keypair directory {} failed ownership/type check (uid={}, euid={euid}, mode={:06o})",
                                next_path.display(),
                                st.st_uid,
                                st.st_mode
                            );
                        }
                        // SAFETY: `next_file` is our exclusively owned newly created dir fd.
                        if unsafe { libc::fchmod(next_file.as_raw_fd(), 0o700 as libc::mode_t) }
                            != 0
                        {
                            return Err(io::Error::last_os_error()).with_context(|| {
                                format!(
                                    "failed to fchmod 0700 newly created directory {} for PQ dual keypair publication",
                                    next_path.display()
                                )
                            });
                        }
                        clear_and_verify_no_unsafe_acl_on_fd(next_file.as_raw_fd(), &next_path)?;
                        // SAFETY: `next_file` is our exclusively owned newly created dir fd.
                        if unsafe { libc::fchmod(next_file.as_raw_fd(), 0o700 as libc::mode_t) }
                            != 0
                        {
                            return Err(io::Error::last_os_error()).with_context(|| {
                                format!(
                                    "failed to re-apply fchmod 0700 on newly created directory {} for PQ dual keypair publication",
                                    next_path.display()
                                )
                            });
                        }
                        let verified_st = fstat_unix(next_file.as_raw_fd()).with_context(|| {
                            format!(
                                "failed to re-fstat newly created directory {} for PQ dual keypair publication",
                                next_path.display()
                            )
                        })?;
                        if (verified_st.st_mode & libc::S_IFMT) != libc::S_IFDIR
                            || verified_st.st_uid != euid
                            || (verified_st.st_mode & 0o7777) != 0o700
                        {
                            bail!(
                                "newly created PQ dual keypair directory {} failed post-chmod check (uid={}, euid={euid}, mode={:04o})",
                                next_path.display(),
                                verified_st.st_uid,
                                verified_st.st_mode & 0o7777
                            );
                        }
                        map_parent_dir_sync_result(&next_path, next_file.sync_all())?;
                    }
                    if is_final {
                        verify_parent_dir_safe_for_key_publication(&next_file, &next_path)?;
                    } else {
                        verify_ancestor_dir_safe_for_key_publication(&next_file, &next_path, euid)?;
                    }
                    cur_file = next_file;
                    cur_path = next_path;
                    continue;
                }

                if matches!(open_err.raw_os_error(), Some(libc::ELOOP | libc::ENOTDIR))
                    && let Ok(st) = fstatat_nofollow_unix(cur_file.as_raw_fd(), &c_name)
                    && (st.st_mode & libc::S_IFMT) == libc::S_IFLNK
                {
                    if is_final {
                        bail!(
                            "refusing symlinked parent directory {} for PQ dual keypair publication",
                            next_path.display()
                        );
                    }
                    let cur_st = fstat_unix(cur_file.as_raw_fd()).with_context(|| {
                        format!(
                            "failed to fstat enclosing directory {} of ancestor symlink {}",
                            cur_path.display(),
                            next_path.display()
                        )
                    })?;
                    let cur_mode = cur_st.st_mode & 0o7777;
                    let cur_trusted = (cur_st.st_uid == 0 || cur_st.st_uid == euid)
                        && ((cur_mode & 0o022 == 0) || (cur_mode & 0o1000 != 0));
                    if !cur_trusted {
                        bail!(
                            "refusing ancestor symlink {} inside unprotected directory {} (uid={}, euid={euid}, mode={cur_mode:04o})",
                            next_path.display(),
                            cur_path.display(),
                            cur_st.st_uid
                        );
                    }
                    if st.st_uid != 0 && st.st_uid != euid {
                        bail!(
                            "refusing untrusted ancestor symlink {} owned by uid {} (expected euid {euid} or root)",
                            next_path.display(),
                            st.st_uid
                        );
                    }
                    symlinks_followed += 1;
                    if symlinks_followed > MAX_KEYPAIR_ANCESTOR_SYMLINKS {
                        bail!(
                            "too many ancestor symlinks (> {MAX_KEYPAIR_ANCESTOR_SYMLINKS}) while resolving PQ dual keypair parent directory {}",
                            parent.display()
                        );
                    }
                    let link_target =
                        readlinkat_os_string_unix(cur_file.as_raw_fd(), &c_name, &next_path)?;
                    let target_bytes = link_target.as_bytes();
                    if target_bytes.is_empty() {
                        bail!(
                            "PQ dual keypair ancestor symlink {} has an empty target",
                            next_path.display()
                        );
                    }
                    push_keypair_walk_comps_front(Path::new(&link_target), &mut queue);
                    if target_bytes[0] == b'/' {
                        cur_file =
                            open_root_verified_dir_fd_for_key_publication(euid, queue.is_empty())?;
                        cur_path = PathBuf::from("/");
                    }
                    continue;
                }

                return Err(open_err).with_context(|| {
                    format!(
                        "failed to open {} directory {} for PQ dual keypair publication",
                        if is_final { "parent" } else { "ancestor" },
                        next_path.display()
                    )
                });
            }
        }
    }

    Ok(cur_file)
}

#[cfg(unix)]
fn open_and_verify_parent_dir_for_key_publication(parent: &Path) -> Result<std::fs::File> {
    open_and_verify_parent_dir_for_key_publication_impl(parent, false, false)
}

#[cfg(unix)]
fn open_or_create_and_verify_parent_dir_for_key_publication(
    parent: &Path,
) -> Result<std::fs::File> {
    open_and_verify_parent_dir_for_key_publication_impl(parent, true, true)
}

#[cfg(unix)]
fn sync_verified_parent_dir_chain_for_key_publication(parent: &Path) -> Result<()> {
    let dir_file = open_and_verify_parent_dir_for_key_publication_impl(parent, false, true)?;
    map_parent_dir_sync_result(parent, dir_file.sync_all())
}

/// Re-verifies after durability barriers that `parent` STILL resolves through verified ancestors
/// to the exact retained `parent_dir_file` `(dev, ino)` AND that `file_name` inside the freshly
/// resolved parent directory STILL resolves (`fstatat(..., AT_SYMLINK_NOFOLLOW)`) to the exact
/// STILL-OPEN `held_file` `(dev, ino)` with `st_nlink >= 1`, failing closed if any ancestor was
/// redirected, the containing directory moved, or the final file entry was unlinked/replaced.
#[cfg(unix)]
fn verify_final_resolved_parent_and_file_inodes(
    parent_dir_file: &std::fs::File,
    parent: &Path,
    held_file: &std::fs::File,
    file_name: &std::ffi::CStr,
    path: &Path,
) -> Result<()> {
    use std::os::unix::io::AsRawFd as _;

    let retained_parent_st = fstat_unix(parent_dir_file.as_raw_fd()).with_context(|| {
        format!(
            "failed to fstat retained parent directory {} for PQ dual keypair verification",
            parent.display()
        )
    })?;
    let resolved_parent_dir = open_and_verify_parent_dir_for_key_publication(parent).with_context(
        || {
            format!(
                "failed to re-verify final parent directory {} for PQ dual keypair verification",
                parent.display()
            )
        },
    )?;
    let resolved_parent_st = fstat_unix(resolved_parent_dir.as_raw_fd()).with_context(|| {
        format!(
            "failed to fstat final parent directory {} for PQ dual keypair verification",
            parent.display()
        )
    })?;
    if (resolved_parent_st.st_mode & libc::S_IFMT) != libc::S_IFDIR
        || resolved_parent_st.st_dev != retained_parent_st.st_dev
        || resolved_parent_st.st_ino != retained_parent_st.st_ino
    {
        bail!(
            "PQ dual keypair parent directory {} moved or changed before completion (expected dev={} ino={}, resolved dev={} ino={}, is_dir={})",
            parent.display(),
            retained_parent_st.st_dev,
            retained_parent_st.st_ino,
            resolved_parent_st.st_dev,
            resolved_parent_st.st_ino,
            (resolved_parent_st.st_mode & libc::S_IFMT) == libc::S_IFDIR
        );
    }

    let held_file_st = fstat_unix(held_file.as_raw_fd()).with_context(|| {
        format!(
            "failed to fstat held PQ dual keypair descriptor {} for verification",
            path.display()
        )
    })?;
    let resolved_file_st =
        fstatat_nofollow_unix(resolved_parent_dir.as_raw_fd(), file_name).with_context(|| {
            format!(
                "failed to fstatat final PQ dual keypair path {} for verification",
                path.display()
            )
        })?;
    if (held_file_st.st_mode & libc::S_IFMT) != libc::S_IFREG
        || (resolved_file_st.st_mode & libc::S_IFMT) != libc::S_IFREG
        || resolved_file_st.st_dev != held_file_st.st_dev
        || resolved_file_st.st_ino != held_file_st.st_ino
        || held_file_st.st_nlink < 1
    {
        bail!(
            "PQ dual keypair final path {} no longer resolves to expected inode (expected dev={} ino={} nlink={}, resolved dev={} ino={}, is_file={})",
            path.display(),
            held_file_st.st_dev,
            held_file_st.st_ino,
            held_file_st.st_nlink,
            resolved_file_st.st_dev,
            resolved_file_st.st_ino,
            (resolved_file_st.st_mode & libc::S_IFMT) == libc::S_IFREG
        );
    }

    Ok(())
}

#[cfg(unix)]
fn load_existing_keypair_from_file(
    file: std::fs::File,
    path: &Path,
) -> Result<(PqDualKeypair, std::fs::File)> {
    use std::os::unix::fs::MetadataExt as _;
    use std::os::unix::io::AsRawFd as _;

    let meta = file
        .metadata()
        .with_context(|| format!("failed to fstat PQ dual keypair at {}", path.display()))?;
    if !meta.file_type().is_file() {
        bail!(
            "PQ dual keypair path is not a regular file: {}",
            path.display()
        );
    }
    // SAFETY: `geteuid()` has no preconditions and always succeeds.
    let euid = unsafe { libc::geteuid() };
    if meta.uid() != euid {
        bail!(
            "PQ dual keypair at {} is owned by uid {} (expected effective uid {euid})",
            path.display(),
            meta.uid()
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
    verify_no_unsafe_acl_on_fd(file.as_raw_fd(), path)?;
    if meta.len() > MAX_KEYPAIR_FILE_BYTES as u64 {
        bail!(
            "PQ dual keypair file at {} exceeds maximum allowed size ({MAX_KEYPAIR_FILE_BYTES} bytes)",
            path.display()
        );
    }

    // Read through `&file` so the validated keyfile descriptor stays open until final inode
    // verification completes (making inode-number reuse impossible while held).
    let bytes = read_bounded_keypair_bytes(&file, path)?;
    let kp = parse_keypair_json_no_escapes(bytes.as_slice(), path)?;
    Ok((kp, file))
}

#[cfg(unix)]
#[cfg_attr(not(test), allow(dead_code))]
fn load_existing_keypair(path: &Path) -> Result<PqDualKeypair> {
    use std::os::unix::io::AsRawFd as _;

    let (parent, dst_name_cstr) = split_keypair_parent_and_name(path)?;
    let parent_dir_file = open_and_verify_parent_dir_for_key_publication(parent)?;
    let (kp, held_file) =
        load_existing_keypair_at(parent_dir_file.as_raw_fd(), &dst_name_cstr, path)?;
    verify_final_resolved_parent_and_file_inodes(
        &parent_dir_file,
        parent,
        &held_file,
        &dst_name_cstr,
        path,
    )?;
    drop(held_file);
    Ok(kp)
}

#[cfg(unix)]
fn load_existing_keypair_at(
    dirfd: std::os::unix::io::RawFd,
    name: &std::ffi::CStr,
    path: &Path,
) -> Result<(PqDualKeypair, std::fs::File)> {
    use std::os::unix::io::FromRawFd as _;

    let lst = fstatat_nofollow_unix(dirfd, name)
        .with_context(|| format!("failed to stat PQ dual keypair at {}", path.display()))?;
    let file_type = lst.st_mode & libc::S_IFMT;
    if file_type == libc::S_IFLNK {
        bail!(
            "refusing to load PQ dual keypair from symlink: {}",
            path.display()
        );
    }
    if file_type != libc::S_IFREG {
        bail!(
            "PQ dual keypair path is not a regular file: {}",
            path.display()
        );
    }

    // SAFETY: `dirfd` is an open directory fd and `name` is NUL-terminated.
    let fd = unsafe {
        libc::openat(
            dirfd,
            name.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error())
            .with_context(|| format!("failed to open PQ dual keypair at {}", path.display()));
    }
    // SAFETY: `fd` was just returned by `openat` and is exclusively owned here.
    let file = unsafe { std::fs::File::from_raw_fd(fd) };
    load_existing_keypair_from_file(file, path)
}

#[cfg_attr(unix, allow(dead_code))]
fn unsupported_non_unix_keypair_err(path: &Path, op: &str) -> anyhow::Error {
    io::Error::new(
        io::ErrorKind::Unsupported,
        format!(
            "refusing to {op} PQ dual private keypair at {} on non-Unix platform without owner-only ACL enforcement",
            path.display()
        ),
    )
    .into()
}

#[cfg(not(unix))]
#[allow(dead_code)]
fn load_existing_keypair(path: &Path) -> Result<PqDualKeypair> {
    Err(unsupported_non_unix_keypair_err(path, "load"))
}

#[cfg(unix)]
fn map_parent_dir_sync_result(dir: &Path, res: io::Result<()>) -> Result<()> {
    res.with_context(|| format!("failed to fsync parent directory {}", dir.display()))
}

#[cfg(all(test, unix))]
fn sync_parent_dir_unix(dir: &Path) -> Result<()> {
    use std::os::unix::fs::OpenOptionsExt as _;

    let dir_file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY)
        .open(dir)
        .with_context(|| {
            format!(
                "failed to open parent directory {} for fsync",
                dir.display()
            )
        })?;
    // [R10-C-M3] Propagate all directory fsync failures (including EINVAL, EROFS, ENOSYS)
    // fail-closed so identity publication never reports success without durability.
    map_parent_dir_sync_result(dir, dir_file.sync_all())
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
            mldsa_sk: Arc::new(mldsa_sk),
            mldsa_pk_bytes: Arc::new(mldsa_pk_bytes),
            slh_sk: Arc::new(slh_sk),
            slh_pk_bytes,
        })
    }

    /// Streams this keypair as pretty-printed JSON directly into `w` without growing an
    /// intermediate unzeroized `Vec<u8>` buffer.
    pub fn write_pretty_to<W: io::Write>(&self, w: &mut W) -> Result<()> {
        serde_json::to_writer_pretty(w, self)
            .context("failed to serialize PQ dual keypair JSON")
    }

    /// Serializes this keypair as pretty-printed JSON into a pre-allocated
    /// `Zeroizing<Vec<u8>>` (`16 KiB` capacity) so no moving reallocation releases
    /// unzeroized private-key bytes.
    pub fn to_pretty_json_zeroizing(&self) -> Result<Zeroizing<Vec<u8>>> {
        let mut buf = Zeroizing::new(Vec::with_capacity(PQ_DUAL_KEYPAIR_PRETTY_JSON_CAP));
        self.write_pretty_to(&mut *buf)?;
        Ok(buf)
    }

    /// Loads an existing [`PqDualKeypair`] JSON file from `path`, or atomically generates and
    /// persists a new keypair with restrictive file permissions (`0o600` on Unix) if `path`
    /// does not yet exist.
    ///
    /// Fails closed with [`io::ErrorKind::Unsupported`] on non-Unix platforms where owner-only
    /// file ACL enforcement is not implemented.
    pub fn load_or_create(path: &Path) -> Result<Self> {
        #[cfg(not(unix))]
        {
            Err(unsupported_non_unix_keypair_err(path, "load or create"))
        }

        #[cfg(unix)]
        {
            Self::load_or_create_core(
                path,
                sync_verified_parent_dir_chain_for_key_publication,
                |kp, file| kp.write_pretty_to(file),
                |file| file.sync_all(),
                |dirfd, tmp_name, dst_name, _tmp_path, _dst_path| {
                    linkat_unix(dirfd, tmp_name, dst_name)
                },
                |dirfd, tmp_name, _tmp_path| unlinkat_unix(dirfd, tmp_name),
                |dir_file, parent| map_parent_dir_sync_result(parent, dir_file.sync_all()),
            )
        }
    }

    #[cfg(all(test, unix))]
    fn load_or_create_with_linker<F>(path: &Path, link_fn: F) -> Result<Self>
    where
        F: FnOnce(&Path, &Path) -> io::Result<()>,
    {
        Self::load_or_create_with_hooks(path, link_fn, |p| std::fs::remove_file(p))
    }

    #[cfg(all(test, unix))]
    fn load_or_create_with_hooks<F, U>(path: &Path, link_fn: F, unlink_fn: U) -> Result<Self>
    where
        F: FnOnce(&Path, &Path) -> io::Result<()>,
        U: FnOnce(&Path) -> io::Result<()>,
    {
        Self::load_or_create_with_io_hooks(
            path,
            |kp, file| kp.write_pretty_to(file),
            |file| file.sync_all(),
            link_fn,
            unlink_fn,
        )
    }

    #[cfg(all(test, unix))]
    fn load_or_create_with_io_hooks<W, S, F, U>(
        path: &Path,
        write_fn: W,
        sync_fn: S,
        link_fn: F,
        unlink_fn: U,
    ) -> Result<Self>
    where
        W: FnOnce(&Self, &mut std::fs::File) -> Result<()>,
        S: FnOnce(&std::fs::File) -> io::Result<()>,
        F: FnOnce(&Path, &Path) -> io::Result<()>,
        U: FnOnce(&Path) -> io::Result<()>,
    {
        Self::load_or_create_with_all_io_hooks(
            path,
            write_fn,
            sync_fn,
            link_fn,
            unlink_fn,
            sync_parent_dir_unix,
        )
    }

    #[cfg(all(test, unix))]
    fn load_or_create_with_all_io_hooks<W, S, F, U, D>(
        path: &Path,
        write_fn: W,
        sync_fn: S,
        link_fn: F,
        unlink_fn: U,
        dir_sync_fn: D,
    ) -> Result<Self>
    where
        W: FnOnce(&Self, &mut std::fs::File) -> Result<()>,
        S: FnOnce(&std::fs::File) -> io::Result<()>,
        F: FnOnce(&Path, &Path) -> io::Result<()>,
        U: FnOnce(&Path) -> io::Result<()>,
        D: FnOnce(&Path) -> Result<()>,
    {
        Self::load_or_create_with_dir_and_io_hooks(
            path,
            sync_verified_parent_dir_chain_for_key_publication,
            write_fn,
            sync_fn,
            link_fn,
            unlink_fn,
            dir_sync_fn,
        )
    }

    #[cfg(all(test, unix))]
    fn load_or_create_with_dir_and_io_hooks<C, W, S, F, U, D>(
        path: &Path,
        dir_durable_fn: C,
        write_fn: W,
        sync_fn: S,
        link_fn: F,
        unlink_fn: U,
        dir_sync_fn: D,
    ) -> Result<Self>
    where
        C: FnMut(&Path) -> Result<()>,
        W: FnOnce(&Self, &mut std::fs::File) -> Result<()>,
        S: FnOnce(&std::fs::File) -> io::Result<()>,
        F: FnOnce(&Path, &Path) -> io::Result<()>,
        U: FnOnce(&Path) -> io::Result<()>,
        D: FnOnce(&Path) -> Result<()>,
    {
        Self::load_or_create_core(
            path,
            dir_durable_fn,
            write_fn,
            sync_fn,
            |_dirfd, _tmp_name, _dst_name, tmp_path, dst_path| link_fn(tmp_path, dst_path),
            |_dirfd, _tmp_name, tmp_path| unlink_fn(tmp_path),
            |_dir_file, parent| dir_sync_fn(parent),
        )
    }

    #[cfg(unix)]
    fn load_or_create_core<C, W, S, L, U, D>(
        path: &Path,
        mut dir_durable_fn: C,
        write_fn: W,
        sync_fn: S,
        link_fn: L,
        unlink_fn: U,
        dir_sync_fn: D,
    ) -> Result<Self>
    where
        C: FnMut(&Path) -> Result<()>,
        W: FnOnce(&Self, &mut std::fs::File) -> Result<()>,
        S: FnOnce(&std::fs::File) -> io::Result<()>,
        L: FnOnce(
            std::os::unix::io::RawFd,
            &std::ffi::CStr,
            &std::ffi::CStr,
            &Path,
            &Path,
        ) -> io::Result<()>,
        U: FnOnce(std::os::unix::io::RawFd, &std::ffi::CStr, &Path) -> io::Result<()>,
        D: FnOnce(&std::fs::File, &Path) -> Result<()>,
    {
        use std::ffi::{CStr, CString};
        use std::os::unix::io::{AsRawFd as _, FromRawFd as _, RawFd};

        let (parent, dst_name_cstr) = split_keypair_parent_and_name(path)?;

        match std::fs::symlink_metadata(path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    bail!(
                        "refusing to use symlink for PQ dual keypair: {}",
                        path.display()
                    );
                }
                // Validate and retain the containing parent directory fd (ownership, mode/sticky,
                // ancestor chain, and absence of extended/default ACLs) before loading relative to
                // `dirfd` so a writable ancestor or parent cannot swap two service-owned key files.
                let parent_dir_file = open_and_verify_parent_dir_for_key_publication(parent)?;
                let (kp, held_file) = load_existing_keypair_at(
                    parent_dir_file.as_raw_fd(),
                    &dst_name_cstr,
                    path,
                )?;
                // [R10-C-M4] Establish ancestor-directory durability barriers AND sync the
                // retained containing directory before returning a concurrently published identity
                // (a concurrent creator may have created ancestors and linked `path` before
                // finishing its own ancestor/parent fsync barriers), keeping `held_file` open
                // through final inode verification so inode-number reuse is impossible.
                dir_durable_fn(parent).with_context(|| {
                    format!(
                        "failed to durably sync parent directory chain {} for PQ dual keypair",
                        parent.display()
                    )
                })?;
                dir_sync_fn(&parent_dir_file, parent)?;
                verify_final_resolved_parent_and_file_inodes(
                    &parent_dir_file,
                    parent,
                    &held_file,
                    &dst_name_cstr,
                    path,
                )?;
                drop(held_file);
                return Ok(kp);
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("failed to stat PQ dual keypair at {}", path.display())
                });
            }
        }

        // Walk from `/` verifying EVERY ancestor BEFORE creating any missing parent directory
        // component via `mkdirat` relative to an already-validated parent descriptor, and retain
        // the verified parent directory descriptor across the entire
        // create -> chmod/ACL-strip -> write -> fsync -> link -> inode-verify -> unlink -> dir-fsync
        // sequence, refusing parents where another account can replace entries or where an
        // extended/default ACL could be inherited onto the temporary key file.
        let parent_dir_file =
            open_or_create_and_verify_parent_dir_for_key_publication(parent)?;
        dir_durable_fn(parent).with_context(|| {
            format!(
                "failed to durably sync parent directory chain {} for PQ dual keypair",
                parent.display()
            )
        })?;
        let dirfd = parent_dir_file.as_raw_fd();

        let kp = Self::generate()?;

        struct TempFileGuard<'a> {
            dirfd: RawFd,
            tmp_name: &'a CStr,
            tmp_path: &'a Path,
            armed: bool,
        }
        impl<'a> TempFileGuard<'a> {
            fn new(dirfd: RawFd, tmp_name: &'a CStr, tmp_path: &'a Path) -> Self {
                Self {
                    dirfd,
                    tmp_name,
                    tmp_path,
                    armed: true,
                }
            }
            fn unlink_with<F2>(&mut self, unlink_fn: F2) -> Result<()>
            where
                F2: FnOnce(RawFd, &CStr, &Path) -> io::Result<()>,
            {
                self.armed = false;
                match unlink_fn(self.dirfd, self.tmp_name, self.tmp_path) {
                    Ok(()) => Ok(()),
                    Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
                    Err(e) => Err(e).with_context(|| {
                        format!(
                            "failed to remove temporary PQ dual keypair file {}",
                            self.tmp_path.display()
                        )
                    }),
                }
            }
            fn fail_with_cleanup<F2>(
                &mut self,
                unlink_fn: F2,
                orig_err: anyhow::Error,
            ) -> anyhow::Error
            where
                F2: FnOnce(RawFd, &CStr, &Path) -> io::Result<()>,
            {
                match self.unlink_with(unlink_fn) {
                    Ok(()) => orig_err,
                    Err(unlink_err) => {
                        let orig_summary = format!("{orig_err:#}");
                        orig_err.context(format!(
                            "{orig_summary}; additionally failed to clean up temporary file: {unlink_err:#}"
                        ))
                    }
                }
            }
        }
        impl Drop for TempFileGuard<'_> {
            fn drop(&mut self) {
                // Panic-unwind fallback only; every normal and error return path unlinks
                // explicitly via `unlink_with` / `fail_with_cleanup` and propagates errors.
                if self.armed {
                    let _ = unlinkat_unix(self.dirfd, self.tmp_name);
                }
            }
        }

        // Fixed-length random temporary basename (<= 42 bytes) so valid long destination
        // basenames (e.g. 240 bytes) never fail temporary file creation with ENAMETOOLONG.
        let mut rand_suffix = [0u8; 8];
        SystemRandom::new()
            .fill(&mut rand_suffix)
            .map_err(|_| anyhow!("OS RNG failed for keypair temp file suffix"))?;
        let tmp_name = format!(
            ".noldor-kp-{}-{}.tmp",
            std::process::id(),
            hex::encode(rand_suffix)
        );
        let tmp_name_cstr = CString::new(tmp_name.as_str())
            .expect("ASCII temporary keypair filename never contains NUL");
        let tmp_path = parent.join(&tmp_name);

        // SAFETY: `dirfd` is an open directory fd, `tmp_name_cstr` is NUL-terminated, and
        // variadic `mode` is promoted to `libc::c_uint`.
        let tmp_fd = unsafe {
            libc::openat(
                dirfd,
                tmp_name_cstr.as_ptr(),
                libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o600 as libc::c_uint,
            )
        };
        if tmp_fd < 0 {
            return Err(io::Error::last_os_error()).with_context(|| {
                format!(
                    "failed to create temporary PQ dual keypair file at {}",
                    tmp_path.display()
                )
            });
        }
        // SAFETY: `tmp_fd` was just returned by `openat` and is exclusively owned here.
        let mut file = unsafe { std::fs::File::from_raw_fd(tmp_fd) };
        let mut cleanup = TempFileGuard::new(dirfd, &tmp_name_cstr, &tmp_path);

        // Enforce exact 0o600 on the open descriptor BEFORE stripping ACLs and BEFORE writing
        // any private-key bytes so a restrictive process umask (e.g. 0o777) can never leave the
        // published identity unreadable on restart.
        let fchmod_0600 = |fd: RawFd| -> Result<()> {
            // SAFETY: `fd` is our exclusively owned open temp file descriptor.
            if unsafe { libc::fchmod(fd, 0o600 as libc::mode_t) } != 0 {
                return Err(io::Error::last_os_error()).with_context(|| {
                    format!(
                        "failed to fchmod 0600 temporary PQ dual keypair file {}",
                        tmp_path.display()
                    )
                });
            }
            Ok(())
        };

        if let Err(e) = fchmod_0600(file.as_raw_fd())
            .and_then(|()| clear_and_verify_no_unsafe_acl_on_fd(file.as_raw_fd(), &tmp_path))
            .and_then(|()| fchmod_0600(file.as_raw_fd()))
        {
            drop(file);
            return Err(cleanup.fail_with_cleanup(unlink_fn, e));
        }

        let tmp_st = match fstat_unix(file.as_raw_fd()) {
            Ok(st) => st,
            Err(e) => {
                drop(file);
                let stat_err = anyhow::Error::from(e).context(format!(
                    "failed to fstat temporary PQ dual keypair file {}",
                    tmp_path.display()
                ));
                return Err(cleanup.fail_with_cleanup(unlink_fn, stat_err));
            }
        };
        // SAFETY: `geteuid()` has no preconditions and always succeeds.
        let euid = unsafe { libc::geteuid() };
        if (tmp_st.st_mode & libc::S_IFMT) != libc::S_IFREG
            || tmp_st.st_uid != euid
            || (tmp_st.st_mode & 0o777) != 0o600
        {
            drop(file);
            let mode_err = anyhow!(
                "temporary PQ dual keypair file {} failed pre-write ownership/mode check (uid={}, euid={euid}, mode={:04o})",
                tmp_path.display(),
                tmp_st.st_uid,
                tmp_st.st_mode & 0o777
            );
            return Err(cleanup.fail_with_cleanup(unlink_fn, mode_err));
        }

        // Stream directly into the private 0o600 ACL-free temp file to avoid growing an unzeroized Vec.
        if let Err(e) = write_fn(&kp, &mut file) {
            drop(file);
            return Err(cleanup.fail_with_cleanup(unlink_fn, e));
        }
        if let Err(e) = sync_fn(&file) {
            drop(file);
            let sync_err = anyhow::Error::from(e).context(format!(
                "failed to fsync temporary PQ dual keypair file {}",
                tmp_path.display()
            ));
            return Err(cleanup.fail_with_cleanup(unlink_fn, sync_err));
        }

        // Publish the fully written and fsynced temporary file via atomic no-replace hard-link
        // relative to `dirfd`, keeping `file` open across link + inode verification so `(st_dev, st_ino)`
        // cannot be recycled before we confirm the destination points to our exact synced inode.
        match link_fn(dirfd, &tmp_name_cstr, &dst_name_cstr, &tmp_path, path) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                drop(file);
                cleanup.unlink_with(unlink_fn)?;
                let (kp, held_file) = load_existing_keypair_at(dirfd, &dst_name_cstr, path)?;
                // [R10-C-M4] Re-establish ancestor-directory durability barriers and sync the
                // retained parent directory fd before returning the winning creator's keypair so
                // newly created ancestors, the published hard link, and our temp-file unlink are
                // all durable on disk, keeping `held_file` open through final inode verification.
                dir_durable_fn(parent).with_context(|| {
                    format!(
                        "failed to durably sync parent directory chain {} for PQ dual keypair",
                        parent.display()
                    )
                })?;
                dir_sync_fn(&parent_dir_file, parent)?;
                verify_final_resolved_parent_and_file_inodes(
                    &parent_dir_file,
                    parent,
                    &held_file,
                    &dst_name_cstr,
                    path,
                )?;
                drop(held_file);
                return Ok(kp);
            }
            Err(e) if e.kind() == io::ErrorKind::Unsupported => {
                drop(file);
                let link_err = anyhow::Error::from(e).context(format!(
                    "atomic no-replace publication of PQ dual keypair to {} is unsupported on this filesystem (refusing non-atomic fallback)",
                    path.display()
                ));
                return Err(cleanup.fail_with_cleanup(unlink_fn, link_err));
            }
            Err(e) => {
                drop(file);
                let link_err = anyhow::Error::from(e).context(format!(
                    "failed to atomically link PQ dual keypair into {}",
                    path.display()
                ));
                return Err(cleanup.fail_with_cleanup(unlink_fn, link_err));
            }
        }

        // Verify the published destination relative to `dirfd` refers to our exact synced inode
        // BEFORE dropping `file`, unlinking the temp entry, or returning the in-memory keypair.
        let dst_st = match fstatat_nofollow_unix(dirfd, &dst_name_cstr) {
            Ok(st) => st,
            Err(e) => {
                drop(file);
                let stat_err = anyhow::Error::from(e).context(format!(
                    "failed to verify published PQ dual keypair inode at {}",
                    path.display()
                ));
                return Err(cleanup.fail_with_cleanup(unlink_fn, stat_err));
            }
        };
        if (dst_st.st_mode & libc::S_IFMT) != libc::S_IFREG
            || dst_st.st_dev != tmp_st.st_dev
            || dst_st.st_ino != tmp_st.st_ino
        {
            drop(file);
            let mismatch_err = anyhow!(
                "published PQ dual keypair at {} resolved to unexpected inode (expected dev={} ino={}, got dev={} ino={}, mode={:06o})",
                path.display(),
                tmp_st.st_dev,
                tmp_st.st_ino,
                dst_st.st_dev,
                dst_st.st_ino,
                dst_st.st_mode
            );
            return Err(cleanup.fail_with_cleanup(unlink_fn, mismatch_err));
        }
        // [R10-C-M4] Keep `file` open across temp unlink, ancestor-directory durability barriers,
        // parent-directory fsync, AND final inode verification so concurrent unlink/rotation can
        // never reuse the published inode number before verification completes.
        cleanup.unlink_with(unlink_fn)?;
        dir_durable_fn(parent).with_context(|| {
            format!(
                "failed to durably sync parent directory chain {} for PQ dual keypair",
                parent.display()
            )
        })?;
        dir_sync_fn(&parent_dir_file, parent)?;
        verify_final_resolved_parent_and_file_inodes(
            &parent_dir_file,
            parent,
            &file,
            &dst_name_cstr,
            path,
        )?;
        drop(file);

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

    /// Holds the permit on the blocking thread even if the awaiting connection is cancelled.
    pub(crate) async fn with_signing_permit<T: Send + 'static>(
        keypair: Arc<Self>,
        sem: &Arc<Semaphore>,
        sign: impl FnOnce(&Self) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let permit = Arc::clone(sem).acquire_owned().await?;
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            sign(&keypair)
        })
        .await?
    }

    pub async fn sign_receipt_payload_offloaded(
        keypair: Arc<Self>,
        sem: &Arc<Semaphore>,
        payload_bytes: Vec<u8>,
    ) -> Result<PqDualSignature> {
        let bytes = Zeroizing::new(payload_bytes);
        Self::with_signing_permit(keypair, sem, move |kp| kp.sign(&bytes)).await
    }

    pub async fn sign_fast_mldsa87_offloaded(
        keypair: Arc<Self>,
        sem: &Arc<Semaphore>,
        ctx: &'static [u8],
        msg: Vec<u8>,
    ) -> Result<Vec<u8>> {
        Self::with_signing_permit(keypair, sem, move |kp| kp.sign_fast_mldsa87(ctx, &msg)).await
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
        let slh_sk_bytes = Zeroizing::new(SlhDsaSerDes::into_bytes((*self.slh_sk).clone()));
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
    let out = decode_hex_fixed_zeroizing::<N>(s)?;
    Ok(**out)
}

fn decode_hex_fixed_zeroizing<const N: usize>(s: &str) -> Result<Box<Zeroizing<[u8; N]>>> {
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
    let mut out = Box::new(Zeroizing::new([0u8; N]));
    hex::decode_to_slice(s, out.as_mut_slice()).map_err(|e| anyhow!("hex decode failed: {e}"))?;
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

/// Maximum application data frames per direction (`PQ_TRANSPORT_MAX_FRAMES - 1`),
/// reserving the final sequence slot exclusively for authenticated `CloseNotify`.
const PQ_TRANSPORT_MAX_DATA_FRAMES: u64 = PQ_TRANSPORT_MAX_FRAMES - 1;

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

/// `ServerHello` flag bit indicating dual-PQ (`ML-DSA-87` + `SLH-DSA-SHA2-256f`) server auth.
const PQ_SERVER_HELLO_FLAG_AUTH: u8 = 0x01;

/// `ServerHello` flag bit indicating an optional length-prefixed JSON [`PqServerHelloExtensions`] tail.
const PQ_SERVER_HELLO_FLAG_EXT: u8 = 0x02;

/// Maximum serialized wire size (`2 MiB`) for the optional `ServerHello` JSON extension tail.
///
/// Sized with headroom above the largest valid [`crate::tee::TeeAttestationBundle`] accepted by
/// `validate_well_formed()` (`256 KiB` decoded Base64 payload + `512 KiB` auxiliary collateral/PEM
/// plus JSON string-escaping overhead).
pub const PQ_TRANSPORT_MAX_SERVER_HELLO_EXT_BYTES: usize = 2 * 1024 * 1024;

/// Optional serde-extensible `ServerHello` metadata carried on the PQ transport handshake
/// when [`PQ_SERVER_HELLO_FLAG_EXT`] (`0x02`) is set.
///
/// Omitted completely from the wire when empty (`None`), preserving 100% byte-for-byte
/// backwards compatibility with v2 [`PqTransportStream`] peers that do not attach TEE attestation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PqServerHelloExtensions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tee_attestation: Option<crate::tee::TeeAttestationBundle>,
}

/// Client-first Hybrid `ML-KEM-1024` (FIPS 203, CNSA 2.0) + `X25519` -> `AES-256-GCM` encrypted
/// bidirectional transport stream implementing `tokio::io::AsyncRead + AsyncWrite`.
///
/// Each encrypted frame has wire format:
/// `u32_be(ct_len) || AES-256-GCM(key, nonce(iv, seq), [frame_type || payload], aad(dir, seq, ct_len))`
/// where `frame_type = 0x00` (Data, `1..=PQ_TRANSPORT_MAX_CHUNK` bytes) or `0x01` (`CloseNotify`, empty).
pub struct PqTransportStream<S> {
    inner: Option<S>,
    server_vk: Option<PqDualVerifyingKey>,
    tee_attestation: Option<crate::tee::TeeAttestationBundle>,
    transcript_hash: [u8; 32],

    // Stream lifecycle & error state
    poisoned: bool,
    read_waker: Option<Waker>,
    write_waker: Option<Waker>,
    read_eof: bool,
    close_notify_queued: bool,

    // Read decryption state
    read_cipher: ZeroizeRawGuard<Aes256Gcm>,
    read_iv: [u8; 12],
    read_seq: u64,
    read_dir: u8,
    read_hdr: [u8; 4],
    read_hdr_pos: usize,
    read_frame: Vec<u8>,
    read_ct_pos: usize,
    read_ct_expected: usize,
    // Nonzero only while delivering authenticated plaintext from read_frame.
    read_plain_pos: usize,

    // Write encryption state
    write_cipher: ZeroizeRawGuard<Aes256Gcm>,
    write_iv: [u8; 12],
    write_seq: u64,
    write_dir: u8,
    write_wire_buf: Vec<u8>,
    write_wire_pos: usize,
}

impl<S> Drop for PqTransportStream<S> {
    fn drop(&mut self) {
        self.read_iv.zeroize();
        self.write_iv.zeroize();
        self.read_frame.zeroize();
        self.write_wire_buf.zeroize();
    }
}

impl<S: fmt::Debug> fmt::Debug for PqTransportStream<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PqTransportStream")
            .field("inner", &self.inner)
            .field("authenticated_server", &self.server_vk.is_some())
            .field("has_tee_attestation", &self.tee_attestation.is_some())
            .field("poisoned", &self.poisoned)
            .field("read_seq", &self.read_seq)
            .field("write_seq", &self.write_seq)
            .finish_non_exhaustive()
    }
}

impl<S> PqTransportStream<S> {
    // Each poll clears its own registration on entry. Only the opposite direction
    // can still be asleep when an error makes further I/O impossible.
    fn poison(&mut self) {
        if self.poisoned {
            return;
        }
        self.poisoned = true;
        self.read_frame.zeroize();
        self.write_wire_buf.zeroize();
        if let Some(waker) = self.read_waker.take() {
            waker.wake();
        }
        if let Some(waker) = self.write_waker.take() {
            waker.wake();
        }
    }

    fn pending<T>(slot: &mut Option<Waker>, cx: &TaskContext<'_>) -> Poll<T> {
        *slot = Some(cx.waker().clone());
        Poll::Pending
    }

    /// Returns the server's verified [`PqDualVerifyingKey`] if the server authenticated the handshake.
    pub fn server_verifying_key(&self) -> Option<&PqDualVerifyingKey> {
        self.server_vk.as_ref()
    }

    /// Returns the server's optional [`crate::tee::TeeAttestationBundle`] received in `ServerHello`,
    /// if any.
    ///
    /// Note: callers enforcing hardware TEE pinning MUST still verify the returned bundle via
    /// [`crate::tee::verify_tee_attestation_pin`].
    pub fn tee_attestation(&self) -> Option<&crate::tee::TeeAttestationBundle> {
        self.tee_attestation.as_ref()
    }

    /// Returns the 32-byte BLAKE3 handshake transcript hash binding `ClientHello`, `ServerHello`
    /// (including any server dual-PQ authentication signature and optional TEE extension), and
    /// `ClientKeyExchange`.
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

    /// Performs the server side of the PQ transport handshake with optional dual-PQ identity and
    /// optional hardware TEE attestation bundle.
    pub async fn server_accept_with_attestation(
        stream: S,
        server_identity: Option<&PqDualKeypair>,
        tee_attestation: Option<&crate::tee::TeeAttestationBundle>,
    ) -> Result<Self>
    where
        S: AsyncRead + AsyncWrite + Unpin + Send,
    {
        server_accept_pq_authenticated_with_attestation(stream, server_identity, tee_attestation)
            .await
    }

    fn new_from_keys(
        inner: S,
        is_client: bool,
        keys: TransportKeys,
        server_vk: Option<PqDualVerifyingKey>,
        tee_attestation: Option<crate::tee::TeeAttestationBundle>,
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
            tee_attestation,
            transcript_hash,
            poisoned: false,
            read_waker: None,
            write_waker: None,
            read_eof: false,
            close_notify_queued: false,
            read_cipher: ZeroizeRawGuard::new(Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(
                &*read_key,
            ))),
            read_iv,
            read_seq: 0,
            read_dir,
            read_hdr: [0u8; 4],
            read_hdr_pos: 0,
            read_frame: Vec::new(),
            read_ct_pos: 0,
            read_ct_expected: 0,
            read_plain_pos: 0,
            write_cipher: ZeroizeRawGuard::new(Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(
                &*write_key,
            ))),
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
    let mut hasher = ZeroizeRawGuard::new(blake3::Hasher::new_keyed(&b3_key));
    hasher.update(b"noldor/pq-transport-expand/v2");
    hasher.update(&prk[32..48]);
    hasher.update(transcript_hash);

    let mut xof = ZeroizeRawGuard::new(hasher.finalize_xof());
    let mut key_mat = Zeroizing::new([0u8; 136]);
    xof.fill(&mut *key_mat);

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

fn build_server_auth_signing_input_with_ext(
    client_nonce: &[u8; 32],
    server_hello_body: &[u8],
    flags: u8,
    ext_bytes: &[u8],
) -> Vec<u8> {
    let mut msg = Vec::with_capacity(32 + server_hello_body.len() + 1 + 4 + ext_bytes.len());
    msg.extend_from_slice(client_nonce);
    msg.extend_from_slice(server_hello_body);
    msg.push(flags);
    msg.extend_from_slice(&(ext_bytes.len() as u32).to_be_bytes());
    msg.extend_from_slice(ext_bytes);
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
    let flags = server_hello[x25519_end];
    if flags & !(PQ_SERVER_HELLO_FLAG_AUTH | PQ_SERVER_HELLO_FLAG_EXT) != 0 {
        bail!("invalid PQ transport ServerHello auth/extension flags: 0x{flags:02x}");
    }
    let has_auth = (flags & PQ_SERVER_HELLO_FLAG_AUTH) != 0;
    let has_ext = (flags & PQ_SERVER_HELLO_FLAG_EXT) != 0;

    if !has_auth && expected_server_vk.is_some() {
        bail!(
            "PQ transport MITM/downgrade rejected: server did not authenticate, but client requires pinned PqDualVerifyingKey"
        );
    }

    let auth_parsed = if has_auth {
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

        let mldsa_sig_arr: [u8; ml_dsa_87::SIG_LEN] = auth_tail[off..off + ml_dsa_87::SIG_LEN]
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

        Some((auth_tail, mldsa_pk_arr, slh_pk_arr, mldsa_sig_arr, slh_sig_arr))
    } else {
        None
    };

    let ext_tail = if has_ext {
        let mut ext_len_be = [0u8; 4];
        stream
            .read_exact(&mut ext_len_be)
            .await
            .context("failed to read PQ transport ServerHello extension length")?;
        let ext_len = u32::from_be_bytes(ext_len_be) as usize;
        if ext_len == 0 || ext_len > PQ_TRANSPORT_MAX_SERVER_HELLO_EXT_BYTES {
            bail!(
                "invalid PQ transport ServerHello extension length: {ext_len} (must be in 1..={PQ_TRANSPORT_MAX_SERVER_HELLO_EXT_BYTES})"
            );
        }
        let mut ext_bytes = vec![0u8; ext_len];
        stream
            .read_exact(&mut ext_bytes)
            .await
            .context("failed to read PQ transport ServerHello extensions")?;
        Some((ext_len_be, ext_bytes))
    } else {
        None
    };

    let verified_server_vk = if let Some((
        auth_tail,
        mldsa_pk_arr,
        slh_pk_arr,
        mldsa_sig_arr,
        slh_sig_arr,
    )) = auth_parsed
    {
        // Verify BOTH ML-DSA-87 AND SLH-DSA-SHA2-256f under `PQ_TRANSPORT_AUTH_SIG_CTX`
        // BEFORE parsing untrusted extension JSON. When `has_ext` is set, the signature also
        // binds `flags || ext_len_be || ext_bytes` to prevent stripping or tampering.
        let signing_input = match &ext_tail {
            Some((_, ext_bytes)) => build_server_auth_signing_input_with_ext(
                &client_nonce,
                &server_hello[..x25519_end],
                flags,
                ext_bytes,
            ),
            None => build_server_auth_signing_input(&client_nonce, &server_hello[..x25519_end]),
        };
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
    } else {
        None
    };

    let server_tee_attestation = if let Some((ext_len_be, ext_bytes)) = ext_tail {
        server_hello.extend_from_slice(&ext_len_be);
        server_hello.extend_from_slice(&ext_bytes);

        let ext: PqServerHelloExtensions = serde_json::from_slice(&ext_bytes)
            .context("failed to parse PQ transport ServerHello extensions JSON")?;
        if let Some(ref bundle) = ext.tee_attestation {
            bundle
                .validate_well_formed()
                .context("PQ transport ServerHello TEE attestation bundle malformed")?;
        }
        ext.tee_attestation
    } else {
        None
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
        server_tee_attestation,
        transcript_hash,
    ))
}

/// Maximum concurrent server-side dual-PQ (`ML-DSA-87` + `SLH-DSA-SHA2-256f`) transport
/// handshake signers allowed at once (prevents Tokio async worker starvation and CPU DoS
/// from unauthenticated 37-byte `AWPQ` `ClientHello` floods).
const PQ_HANDSHAKE_SIGN_MAX_CONCURRENT: usize = 4;

/// Maximum time a server-side PQ transport handshake waits for a signing slot before failing fast.
const PQ_HANDSHAKE_SIGN_ACQUIRE_TIMEOUT: Duration = Duration::from_secs(5);

static PQ_HANDSHAKE_SIGN_SEM: OnceLock<Arc<Semaphore>> = OnceLock::new();

fn pq_handshake_sign_semaphore() -> &'static Arc<Semaphore> {
    PQ_HANDSHAKE_SIGN_SEM.get_or_init(|| {
        let permits = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, PQ_HANDSHAKE_SIGN_MAX_CONCURRENT))
            .unwrap_or(PQ_HANDSHAKE_SIGN_MAX_CONCURRENT);
        Arc::new(Semaphore::new(permits))
    })
}

/// Accepts as the server over `stream` using client-first Hybrid `ML-KEM-1024` + `X25519` ->
/// `AES-256-GCM` with `ServerFinished` key confirmation, optionally authenticating the
/// `ServerHello` with `server_identity` (`ML-DSA-87` + `SLH-DSA-SHA2-256f`).
pub async fn server_accept_pq_authenticated<S>(
    stream: S,
    server_identity: Option<&PqDualKeypair>,
) -> Result<PqTransportStream<S>>
where
    S: AsyncRead + AsyncWrite + Unpin + Send,
{
    server_accept_pq_authenticated_with_attestation(stream, server_identity, None).await
}

/// Accepts as the server over `stream` using client-first Hybrid `ML-KEM-1024` + `X25519` ->
/// `AES-256-GCM` with `ServerFinished` key confirmation, optionally authenticating the
/// `ServerHello` with `server_identity` (`ML-DSA-87` + `SLH-DSA-SHA2-256f`) and optionally
/// attaching a hardware [`crate::tee::TeeAttestationBundle`].
///
/// When `tee_attestation` is `None`, the emitted `ServerHello` wire bytes are 100% identical to
/// [`server_accept_pq_authenticated`].
pub async fn server_accept_pq_authenticated_with_attestation<S>(
    stream: S,
    server_identity: Option<&PqDualKeypair>,
    tee_attestation: Option<&crate::tee::TeeAttestationBundle>,
) -> Result<PqTransportStream<S>>
where
    S: AsyncRead + AsyncWrite + Unpin + Send,
{
    server_accept_pq_authenticated_with_attestation_and_sem(
        stream,
        server_identity.cloned().map(Arc::new),
        tee_attestation,
        pq_handshake_sign_semaphore(),
    )
    .await
}

pub async fn server_accept_pq_authenticated_with_attestation_and_sem<S>(
    mut stream: S,
    server_identity: Option<Arc<PqDualKeypair>>,
    tee_attestation: Option<&crate::tee::TeeAttestationBundle>,
    sign_sem: &Arc<Semaphore>,
) -> Result<PqTransportStream<S>>
where
    S: AsyncRead + AsyncWrite + Unpin + Send,
{
    let ext_bytes = if let Some(bundle) = tee_attestation {
        bundle
            .validate_well_formed()
            .context("refusing to send malformed TEE attestation bundle in PQ ServerHello")?;
        let ext = PqServerHelloExtensions {
            tee_attestation: Some(bundle.clone()),
        };
        let encoded =
            serde_json::to_vec(&ext).context("failed to serialize PQ ServerHello extensions")?;
        if encoded.is_empty() || encoded.len() > PQ_TRANSPORT_MAX_SERVER_HELLO_EXT_BYTES {
            bail!(
                "PQ ServerHello extensions length {} outside 1..={PQ_TRANSPORT_MAX_SERVER_HELLO_EXT_BYTES}",
                encoded.len()
            );
        }
        Some(encoded)
    } else {
        None
    };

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

    let base_capacity = if server_identity.is_some() {
        PQ_TRANSPORT_SERVER_HELLO_AUTH_LEN
    } else {
        PQ_TRANSPORT_SERVER_HELLO_UNAUTH_LEN
    };
    let ext_capacity = ext_bytes.as_ref().map_or(0, |b| 4 + b.len());
    let mut server_hello = Vec::with_capacity(base_capacity + ext_capacity);
    server_hello.extend_from_slice(PQ_TRANSPORT_MAGIC);
    server_hello.extend_from_slice(&server_nonce);
    server_hello.extend_from_slice(&mlkem_ek_bytes);
    server_hello.extend_from_slice(server_x25519_pub.as_ref());

    let flags = if server_identity.is_some() {
        PQ_SERVER_HELLO_FLAG_AUTH
    } else {
        0
    } | if ext_bytes.is_some() {
        PQ_SERVER_HELLO_FLAG_EXT
    } else {
        0
    };

    let own_vk = if let Some(kp) = server_identity {
        let signing_input = match &ext_bytes {
            Some(ext) => build_server_auth_signing_input_with_ext(
                &client_nonce,
                &server_hello,
                flags,
                ext,
            ),
            None => build_server_auth_signing_input(&client_nonce, &server_hello),
        };
        // Offload CPU-heavy SLH-DSA-SHA2-256f signing onto the blocking thread pool under a
        // bounded semaphore with a fail-fast timeout so unauthenticated 37-byte ClientHellos
        // cannot starve Tokio async worker threads.
        let permit = tokio::time::timeout(
            PQ_HANDSHAKE_SIGN_ACQUIRE_TIMEOUT,
            Arc::clone(sign_sem).acquire_owned(),
        )
        .await
        .map_err(|_| {
            anyhow!(
                "PQ transport handshake signing queue saturated (timed out after {}s)",
                PQ_HANDSHAKE_SIGN_ACQUIRE_TIMEOUT.as_secs()
            )
        })?
        .map_err(|_| anyhow!("PQ transport handshake signing semaphore closed"))?;
        let kp_for_sign = Arc::clone(&kp);
        let (mldsa_sig, slh_sig) = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            kp_for_sign.sign_raw_with_ctx(&signing_input, PQ_TRANSPORT_AUTH_SIG_CTX)
        })
        .await
        .map_err(|e| anyhow!("PQ transport handshake signing task panicked: {e}"))??;
        let (mldsa_pk, slh_pk) = kp.raw_public_keys();

        server_hello.push(flags);
        server_hello.extend_from_slice(mldsa_pk);
        server_hello.extend_from_slice(slh_pk);
        server_hello.extend_from_slice(&mldsa_sig);
        server_hello.extend_from_slice(&slh_sig);
        if ext_bytes.is_none() {
            debug_assert_eq!(server_hello.len(), PQ_TRANSPORT_SERVER_HELLO_AUTH_LEN);
        }
        Some(kp.verifying_key())
    } else {
        server_hello.push(flags);
        if ext_bytes.is_none() {
            debug_assert_eq!(server_hello.len(), PQ_TRANSPORT_SERVER_HELLO_UNAUTH_LEN);
        }
        None
    };

    if let Some(ref ext) = ext_bytes {
        server_hello.extend_from_slice(&(ext.len() as u32).to_be_bytes());
        server_hello.extend_from_slice(ext);
        debug_assert_eq!(server_hello.len(), base_capacity + ext_capacity);
    }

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
        tee_attestation.cloned(),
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
                Poll::Pending => return Self::pending(&mut self.write_waker, cx),
                Poll::Ready(Ok(0)) => {
                    self.poison();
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
                    self.poison();
                    return Poll::Ready(Err(e));
                }
            }
        }
        self.write_wire_buf.clear();
        self.write_wire_pos = 0;
        Poll::Ready(Ok(()))
    }

    fn encrypt_frame(&mut self, frame_type: u8, payload: &[u8]) -> io::Result<()> {
        if frame_type == FRAME_TYPE_DATA && self.write_seq >= PQ_TRANSPORT_MAX_DATA_FRAMES {
            // Do NOT poison the stream: the final sequence slot (`PQ_TRANSPORT_MAX_FRAMES - 1`)
            // remains reserved so `poll_shutdown` can still encrypt and send `CloseNotify`.
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "PQ transport write AEAD data frame limit exhausted (final slot reserved for CloseNotify)",
            ));
        }
        if self.write_seq >= PQ_TRANSPORT_MAX_FRAMES {
            self.poison();
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "PQ transport write AEAD frame limit exhausted",
            ));
        }
        let ct_len = (1 + payload.len() + AES_GCM_TAG_LEN) as u32;
        let nonce_bytes = make_gcm_nonce(&self.write_iv, self.write_seq);
        let aad = make_gcm_aad(self.write_dir, self.write_seq, ct_len);
        let wire = &mut self.write_wire_buf;
        wire.clear();
        wire.reserve(4 + ct_len as usize);
        wire.extend_from_slice(&ct_len.to_be_bytes());
        wire.push(frame_type);
        wire.extend_from_slice(payload);
        let Ok(tag) = self.write_cipher.encrypt_in_place_detached(
            Nonce::from_slice(&nonce_bytes),
            &aad,
            &mut wire[4..],
        ) else {
            self.poison();
            return Err(io::Error::other(
                "PQ transport AES-256-GCM encryption failed",
            ));
        };
        wire.extend_from_slice(&tag);
        self.write_seq += 1;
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
        this.read_waker = None;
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
            if this.read_plain_pos != 0 {
                let avail = this.read_frame.len() - this.read_plain_pos;
                let to_copy = avail.min(buf.remaining());
                buf.put_slice(&this.read_frame[this.read_plain_pos..this.read_plain_pos + to_copy]);
                this.read_plain_pos += to_copy;
                if this.read_plain_pos == this.read_frame.len() {
                    // Every completed frame scrubs its full plaintext. Wiping the
                    // allocation's high-water mark here would also clear tens of
                    // kilobytes for each following small mux header.
                    this.read_frame.as_mut_slice().zeroize();
                    this.read_frame.clear();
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
                        Poll::Pending => return Self::pending(&mut this.read_waker, cx),
                        Poll::Ready(Err(e)) if e.kind() == io::ErrorKind::Interrupted => {
                            continue;
                        }
                        Poll::Ready(Err(e)) => {
                            this.poison();
                            return Poll::Ready(Err(e));
                        }
                        Poll::Ready(Ok(())) => {}
                    }
                    let n = hdr_buf.filled().len();
                    if n == 0 {
                        this.poison();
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
                    this.poison();
                    return Poll::Ready(Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid PQ transport frame length: {ct_len}"),
                    )));
                }

                this.read_hdr_pos = 0;
                this.read_ct_expected = ct_len;
                this.read_ct_pos = 0;
                this.read_frame.resize(ct_len, 0);
            }

            while this.read_ct_pos < this.read_ct_expected {
                let inner = this
                    .inner
                    .as_mut()
                    .expect("PqTransportStream inner present");
                let mut ct_buf =
                    ReadBuf::new(&mut this.read_frame[this.read_ct_pos..this.read_ct_expected]);
                match Pin::new(&mut *inner).poll_read(cx, &mut ct_buf) {
                    Poll::Pending => return Self::pending(&mut this.read_waker, cx),
                    Poll::Ready(Err(e)) if e.kind() == io::ErrorKind::Interrupted => {
                        continue;
                    }
                    Poll::Ready(Err(e)) => {
                        this.poison();
                        return Poll::Ready(Err(e));
                    }
                    Poll::Ready(Ok(())) => {}
                }
                let n = ct_buf.filled().len();
                if n == 0 {
                    this.poison();
                    return Poll::Ready(Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated PQ transport encrypted frame",
                    )));
                }
                this.read_ct_pos += n;
            }

            if this.read_seq >= PQ_TRANSPORT_MAX_FRAMES {
                this.poison();
                return Poll::Ready(Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "PQ transport read AEAD frame limit exhausted",
                )));
            }

            let frame_seq = this.read_seq;
            let ct_len = this.read_ct_expected;
            let nonce_bytes = make_gcm_nonce(&this.read_iv, frame_seq);
            let aad = make_gcm_aad(this.read_dir, frame_seq, ct_len as u32);
            // The length check above guarantees a type byte and a full tag.
            let plain_len = ct_len - AES_GCM_TAG_LEN;
            let (body, tag) = this.read_frame.split_at_mut(plain_len);
            if this
                .read_cipher
                .decrypt_in_place_detached(
                    Nonce::from_slice(&nonce_bytes),
                    &aad,
                    body,
                    aes_gcm::Tag::from_slice(tag),
                )
                .is_err()
            {
                this.poison();
                return Poll::Ready(Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "PQ transport AES-256-GCM authentication failed",
                )));
            }
            tag.zeroize();
            this.read_frame.truncate(plain_len);
            this.read_seq += 1;
            this.read_ct_expected = 0;
            this.read_ct_pos = 0;

            match this.read_frame[0] {
                FRAME_TYPE_DATA => {
                    if frame_seq >= PQ_TRANSPORT_MAX_DATA_FRAMES {
                        this.poison();
                        return Poll::Ready(Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "PQ transport rejected application data frame in final sequence slot reserved for CloseNotify",
                        )));
                    }
                    if plain_len < 2 {
                        this.poison();
                        return Poll::Ready(Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "PQ transport rejected 0-byte data frame",
                        )));
                    }
                    this.read_plain_pos = 1;
                }
                FRAME_TYPE_CLOSE_NOTIFY => {
                    if plain_len != 1 {
                        this.poison();
                        return Poll::Ready(Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "PQ transport CloseNotify frame must have empty payload",
                        )));
                    }
                    this.read_frame.zeroize();
                    this.read_eof = true;
                    return Poll::Ready(Ok(()));
                }
                other => {
                    this.poison();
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
        this.write_waker = None;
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
            Poll::Ready(Ok(())) => Poll::Ready(Ok(take)),
            Poll::Pending => {
                this.write_waker = None;
                Poll::Ready(Ok(take))
            }
            Poll::Ready(Err(e)) => Poll::Ready(Err(e)),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        this.write_waker = None;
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
                Poll::Pending => return Self::pending(&mut this.write_waker, cx),
                Poll::Ready(Ok(())) => return Poll::Ready(Ok(())),
                Poll::Ready(Err(e)) if e.kind() == io::ErrorKind::Interrupted => continue,
                Poll::Ready(Err(e)) => {
                    this.poison();
                    return Poll::Ready(Err(e));
                }
            }
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        this.write_waker = None;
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
                Poll::Pending => return Self::pending(&mut this.write_waker, cx),
                Poll::Ready(Ok(())) => break,
                Poll::Ready(Err(e)) if e.kind() == io::ErrorKind::Interrupted => continue,
                Poll::Ready(Err(e)) => {
                    this.poison();
                    return Poll::Ready(Err(e));
                }
            }
        }
        loop {
            match Pin::new(&mut *inner).poll_shutdown(cx) {
                Poll::Pending => return Self::pending(&mut this.write_waker, cx),
                Poll::Ready(Ok(())) => return Poll::Ready(Ok(())),
                Poll::Ready(Err(e)) if e.kind() == io::ErrorKind::Interrupted => continue,
                Poll::Ready(Err(e)) => {
                    this.poison();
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

    use aes_gcm::aead::{Aead, Payload};
    use mpz_common::context::test_st_context;
    use mpz_core::lpn::LpnParameters;
    use mpz_ot::ferret::{self, FerretConfig};
    use mpz_ot::kos;
    use mpz_ot::rcot::{RCOTReceiver as _, RCOTReceiverOutput, RCOTSender as _, RCOTSenderOutput};
    use rand::RngExt as _;
    use rand::SeedableRng as _;
    use rand::rngs::StdRng;

    #[tokio::test]
    async fn fleet_handshake_queue_isolated_from_session_signing() -> Result<()> {
        let key = Arc::new(PqDualKeypair::generate()?);
        let vk = key.verifying_key();
        let handshake = Arc::new(Semaphore::new(1));
        let session = Arc::new(Semaphore::new(1));
        let held = handshake.try_acquire()?;
        let (client, server) = tokio::io::duplex(65536);
        let work = async {
            tokio::try_join!(
                client_connect_pq_authenticated(client, Some(&vk)),
                server_accept_pq_authenticated_with_attestation_and_sem(
                    server,
                    Some(key.clone()),
                    None,
                    &handshake
                )
            )
        };
        tokio::pin!(work);
        assert!(
            tokio::time::timeout(Duration::from_millis(25), &mut work)
                .await
                .is_err()
        );
        let payload = b"test fixture";
        let sig =
            PqDualKeypair::sign_receipt_payload_offloaded(key.clone(), &session, payload.to_vec())
                .await?;
        vk.verify(payload, &sig)?;
        let fast = PqDualKeypair::sign_fast_mldsa87_offloaded(
            key.clone(),
            &session,
            b"test/context",
            payload.to_vec(),
        )
        .await?;
        vk.verify_fast_mldsa87(b"test/context", payload, &fast)?;
        drop(held);
        let (client, server) = work.await?;
        assert_eq!(
            client.handshake_transcript_hash(),
            server.handshake_transcript_hash()
        );
        Ok(())
    }

    #[tokio::test]
    async fn fleet_cancelled_signer_holds_permit_until_blocking_work_exits() -> Result<()> {
        let key = Arc::new(PqDualKeypair::generate()?);
        let sem = Arc::new(Semaphore::new(1));
        let (started, running) = tokio::sync::oneshot::channel();
        let (release, wait) = std::sync::mpsc::channel();
        let sem_task = Arc::clone(&sem);
        let runtime_thread = std::thread::current().id();
        let task = tokio::spawn(async move {
            PqDualKeypair::with_signing_permit(key, &sem_task, move |_| {
                assert_ne!(runtime_thread, std::thread::current().id());
                started.send(()).unwrap();
                wait.recv_timeout(Duration::from_secs(5))?;
                Ok(())
            })
            .await
        });
        running.await?;
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert!(sem.try_acquire().is_err());
        release.send(())?;
        let _permit = tokio::time::timeout(Duration::from_secs(2), sem.acquire()).await??;
        Ok(())
    }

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

        // Persistence round-trip via load_or_create (Unix only; non-Unix fails closed with Unsupported).
        #[cfg(unix)]
        {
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
    }

    #[tokio::test]
    async fn pending_flush_wakes_on_unauthenticated_eof() {
        use std::sync::atomic::{AtomicBool, Ordering};
        struct Signal(AtomicBool);
        impl std::task::Wake for Signal {
            fn wake(self: Arc<Self>) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        let (io, mut peer) = tokio::io::duplex(1);
        let stream = PqTransportStream::new_from_keys(
            io,
            true,
            derive_transport_keys(&[1; 32], &[2; 32], &[3; 32]),
            None,
            None,
            [3; 32],
        );
        let (mut reader, mut writer) = tokio::io::split(stream);
        writer.write_all(b"x").await.unwrap();
        let signal = Arc::new(Signal(AtomicBool::new(false)));
        let waker = Waker::from(signal.clone());
        let mut cx = TaskContext::from_waker(&waker);
        assert!(Pin::new(&mut writer).poll_flush(&mut cx).is_pending());

        // Half-close only. The peer never drains the full outbound buffer.
        peer.shutdown().await.unwrap();
        assert!(!signal.0.load(Ordering::SeqCst));
        assert_eq!(
            reader.read_u8().await.unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
        assert!(signal.0.load(Ordering::SeqCst));
        assert!(matches!(Pin::new(&mut writer).poll_flush(&mut cx),
            Poll::Ready(Err(err)) if err.kind() == io::ErrorKind::BrokenPipe));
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

        // Directory (non-regular file) MUST be rejected before opening.
        assert!(PqDualKeypair::load_or_create(&base).is_err());

        // Oversized (>128 KiB) keypair file MUST be rejected even with 0o600 permissions.
        let big_path = base.join("oversized-key.json");
        std::fs::write(&big_path, vec![b' '; MAX_KEYPAIR_FILE_BYTES + 1]).unwrap();
        std::fs::set_permissions(&big_path, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert!(PqDualKeypair::load_or_create(&big_path).is_err());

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

    #[test]
    fn pq_server_hello_extensions_serde_backwards_compat() {
        let empty = PqServerHelloExtensions::default();
        let json = serde_json::to_string(&empty).unwrap();
        assert_eq!(json, "{}");
        assert_eq!(
            serde_json::from_str::<PqServerHelloExtensions>("{}").unwrap(),
            empty
        );
    }

    #[tokio::test]
    async fn pq_transport_stream_tee_attestation_round_trip_and_tamper_strip_rejection() {
        let server_kp = PqDualKeypair::generate().unwrap();
        let server_vk = server_kp.verifying_key();
        let binding_hex = crate::tee::compute_tee_key_binding_hex(
            &server_vk.fingerprint_sha384_hex(),
            "default-epoch-v1",
            &hex::encode([0x44u8; 48]),
            None,
        );
        let bundle = crate::tee::TeeAttestationBundle::IntelTdx {
            quote_b64: "dGVzdC10ZHgtcXVvdGU=".into(),
            collateral_json: Some(r#"{"version":4}"#.into()),
            measurement_hex: hex::encode([0x12u8; 48]),
            binding_sha384_hex: binding_hex,
        };

        // 1. Authenticated PQ transport carrying optional TEE attestation bundle.
        let (c_io, s_io) = tokio::io::duplex(128 * 1024);
        let (mut client, mut server) = tokio::try_join!(
            client_connect_pq_authenticated(c_io, Some(&server_vk)),
            server_accept_pq_authenticated_with_attestation(s_io, Some(&server_kp), Some(&bundle))
        )
        .unwrap();
        assert_eq!(client.server_verifying_key(), Some(&server_vk));
        assert_eq!(client.tee_attestation(), Some(&bundle));
        assert_eq!(server.tee_attestation(), Some(&bundle));
        assert_eq!(
            client.handshake_transcript_hash(),
            server.handshake_transcript_hash()
        );

        client.write_all(b"tee-bound-msg").await.unwrap();
        client.flush().await.unwrap();
        let mut recv = [0u8; 13];
        server.read_exact(&mut recv).await.unwrap();
        assert_eq!(&recv, b"tee-bound-msg");

        // 2. Unauthenticated PQ transport with optional TEE attestation bundle (flags == 0x02).
        let (c_io_u, s_io_u) = tokio::io::duplex(128 * 1024);
        let (client_u, server_u) = tokio::try_join!(
            client_connect_pq(c_io_u),
            server_accept_pq_authenticated_with_attestation(s_io_u, None, Some(&bundle))
        )
        .unwrap();
        assert!(client_u.server_verifying_key().is_none());
        assert_eq!(client_u.tee_attestation(), Some(&bundle));
        assert_eq!(server_u.tee_attestation(), Some(&bundle));

        // 3. Server refuses to transmit a malformed TEE attestation bundle.
        let bad_bundle = crate::tee::TeeAttestationBundle::AwsNitro {
            cose_sign1_b64: String::new(),
            pcr0_hex: "bad".into(),
            binding_sha384_hex: "bad".into(),
        };
        let (_c_unused, s_bad) = tokio::io::duplex(1024);
        assert!(
            server_accept_pq_authenticated_with_attestation(
                s_bad,
                Some(&server_kp),
                Some(&bad_bundle)
            )
            .await
            .is_err()
        );

        // 4. MITM stripping TEE attestation from an authenticated ServerHello (0x03 -> 0x01) MUST fail.
        let (c_io_strip, mut mitm_c) = tokio::io::duplex(128 * 1024);
        let (mut mitm_s, s_io_strip) = tokio::io::duplex(128 * 1024);
        let kp_strip = server_kp.clone();
        let bundle_strip = bundle.clone();
        let server_task = tokio::spawn(async move {
            let _ = server_accept_pq_authenticated_with_attestation(
                s_io_strip,
                Some(&kp_strip),
                Some(&bundle_strip),
            )
            .await;
        });
        let mitm_task = tokio::spawn(async move {
            let mut ch = [0u8; PQ_TRANSPORT_CLIENT_HELLO_LEN];
            mitm_c.read_exact(&mut ch).await.unwrap();
            mitm_s.write_all(&ch).await.unwrap();
            mitm_s.flush().await.unwrap();

            let mut sh_auth = vec![0u8; PQ_TRANSPORT_SERVER_HELLO_AUTH_LEN];
            mitm_s.read_exact(&mut sh_auth).await.unwrap();
            let flag_idx = PQ_TRANSPORT_SERVER_HELLO_UNAUTH_LEN - 1;
            assert_eq!(
                sh_auth[flag_idx],
                PQ_SERVER_HELLO_FLAG_AUTH | PQ_SERVER_HELLO_FLAG_EXT
            );
            // Strip extension flag bit and drop trailing extension payload.
            sh_auth[flag_idx] = PQ_SERVER_HELLO_FLAG_AUTH;
            mitm_c.write_all(&sh_auth).await.unwrap();
            mitm_c.flush().await.unwrap();
        });
        let strip_res = client_connect_pq_authenticated(c_io_strip, Some(&server_vk)).await;
        assert!(
            strip_res.is_err(),
            "stripping TEE attestation from authenticated ServerHello must break dual-PQ signature"
        );
        mitm_task.await.unwrap();
        let _ = server_task.await;

        // 5. MITM tampering with 1 byte of the TEE attestation JSON in authenticated ServerHello MUST fail.
        let (c_io_tamper, mut mitm_c2) = tokio::io::duplex(128 * 1024);
        let (mut mitm_s2, s_io_tamper) = tokio::io::duplex(128 * 1024);
        let kp_tamper = server_kp.clone();
        let bundle_tamper = bundle.clone();
        let server_task2 = tokio::spawn(async move {
            let _ = server_accept_pq_authenticated_with_attestation(
                s_io_tamper,
                Some(&kp_tamper),
                Some(&bundle_tamper),
            )
            .await;
        });
        let mitm_task2 = tokio::spawn(async move {
            let mut ch = [0u8; PQ_TRANSPORT_CLIENT_HELLO_LEN];
            mitm_c2.read_exact(&mut ch).await.unwrap();
            mitm_s2.write_all(&ch).await.unwrap();
            mitm_s2.flush().await.unwrap();

            let mut sh_auth = vec![0u8; PQ_TRANSPORT_SERVER_HELLO_AUTH_LEN];
            mitm_s2.read_exact(&mut sh_auth).await.unwrap();
            let mut ext_len_be = [0u8; 4];
            mitm_s2.read_exact(&mut ext_len_be).await.unwrap();
            let ext_len = u32::from_be_bytes(ext_len_be) as usize;
            let mut ext_body = vec![0u8; ext_len];
            mitm_s2.read_exact(&mut ext_body).await.unwrap();

            // Flip 1 byte in the TEE JSON payload.
            ext_body[ext_len / 2] ^= 0x01;
            mitm_c2.write_all(&sh_auth).await.unwrap();
            mitm_c2.write_all(&ext_len_be).await.unwrap();
            mitm_c2.write_all(&ext_body).await.unwrap();
            mitm_c2.flush().await.unwrap();
        });
        let tamper_res = client_connect_pq_authenticated(c_io_tamper, Some(&server_vk)).await;
        assert!(
            tamper_res.is_err(),
            "tampering with TEE attestation JSON in authenticated ServerHello must break dual-PQ signature"
        );
        mitm_task2.await.unwrap();
        let _ = server_task2.await;
    }

    #[test]
    fn shake256_64_kat_and_mldsa87_tr_consistency_and_corruption_rejected() {
        // 1. NIST FIPS 202 KAT: SHAKE256("", 512 bits).
        assert_eq!(
            hex::encode(shake256_64(b"")),
            "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762fd75dc4ddd8c0f200cb05019d67b592f6fc821c49479ab48640292eacb3b7c4be"
        );

        // 2. Empirically verify FIPS 204 ML-DSA-87 secret key layout: bytes 64..128 == SHAKE256(pk, 64).
        let (pk, sk) = ml_dsa_87::try_keygen().unwrap();
        let pk_bytes = MlDsaSerDes::into_bytes(pk);
        let sk_bytes = Zeroizing::new(MlDsaSerDes::into_bytes(sk));
        assert_eq!(
            &sk_bytes[64..128],
            &shake256_64(&pk_bytes)[..],
            "ML-DSA-87 sk[64..128] must equal SHAKE256(pk, 64)"
        );

        // 3. Corrupting any byte inside tr (64..128) in serialized PqDualKeypair MUST be rejected.
        let kp = PqDualKeypair::generate().unwrap();
        let valid_json = Zeroizing::new(serde_json::to_vec(&kp).unwrap());
        let parsed_ok: PqDualKeypair = serde_json::from_slice(valid_json.as_slice()).unwrap();
        assert_eq!(parsed_ok.verifying_key(), kp.verifying_key());

        for offset in [64usize, 96, 127] {
            let mut val: serde_json::Value = serde_json::from_slice(valid_json.as_slice()).unwrap();
            let mut sk_raw = Zeroizing::new(
                hex::decode(val["mldsa87_sk_hex"].as_str().unwrap()).unwrap(),
            );
            sk_raw[offset] ^= 0x01;
            val["mldsa87_sk_hex"] = serde_json::Value::String(hex::encode(sk_raw.as_slice()));
            let tampered_json = Zeroizing::new(serde_json::to_vec(&val).unwrap());

            let err = serde_json::from_slice::<PqDualKeypair>(tampered_json.as_slice())
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("tr digest"),
                "expected tr digest rejection at offset {offset}, got: {err}"
            );
        }
    }

    #[tokio::test]
    async fn hybrid_pq_base_ot_debug_redacts_secrets() {
        let mut sender = HybridPqBaseOtSender::default();
        let m0 = Block::new([0xdeu8; 16]);
        let m1 = Block::new([0xadu8; 16]);
        let m2 = Block::new([0xbeu8; 16]);
        let m3 = Block::new([0xefu8; 16]);
        let _sfut = sender.queue_send_ot(&[[m0, m1], [m2, m3]]).unwrap();

        let dbg_sender = format!("{sender:?}");
        assert!(dbg_sender.contains("Active"));
        assert!(dbg_sender.contains("pending_msgs_len: 2"));
        assert!(dbg_sender.contains("pending_queue_len: 1"));
        assert!(!dbg_sender.contains(&format!("{m0:?}")));
        assert!(!dbg_sender.contains(&format!("{m1:?}")));
        assert!(!dbg_sender.contains("222")); // 0xde decimal
        assert!(!dbg_sender.contains("173")); // 0xad decimal
        assert!(!dbg_sender.contains("pending_msgs:"));

        let dbg_sender_state = format!("{:?}", sender.state);
        assert!(dbg_sender_state.contains("pending_msgs_len: 2"));
        assert!(!dbg_sender_state.contains("222"));

        let mut receiver = HybridPqBaseOtReceiver::default();
        let choices = [true, false, true, true, false];
        let _rfut = receiver.queue_recv_ot(&choices).unwrap();

        let dbg_receiver = format!("{receiver:?}");
        assert!(dbg_receiver.contains("Active"));
        assert!(dbg_receiver.contains("pending_choices_len: 5"));
        assert!(dbg_receiver.contains("pending_queue_len: 1"));
        assert!(!dbg_receiver.contains("true"));
        assert!(!dbg_receiver.contains("pending_choices:"));

        let dbg_receiver_state = format!("{:?}", receiver.state);
        assert!(dbg_receiver_state.contains("pending_choices_len: 5"));
        assert!(!dbg_receiver_state.contains("true"));

        // Poisoned Error state Debug output also stays redacted and concise.
        let (mut sender_ctx, receiver_ctx) = test_st_context(8);
        drop(receiver_ctx);
        let _ = sender.flush(&mut sender_ctx).await;
        let dbg_err = format!("{sender:?}");
        assert!(dbg_err.contains("Error"));
        assert!(!dbg_err.contains("222"));
    }

    #[tokio::test]
    async fn pq_transport_reserves_final_seq_for_close_notify() {
        let (c_io, s_io) = tokio::io::duplex(64 * 1024);
        let (mut client, mut server) = tokio::try_join!(
            client_connect_pq(c_io),
            server_accept_pq(s_io)
        )
        .unwrap();

        // Advance both sides to the final reserved sequence slot (`PQ_TRANSPORT_MAX_FRAMES - 1`).
        client.write_seq = PQ_TRANSPORT_MAX_FRAMES - 1;
        server.read_seq = PQ_TRANSPORT_MAX_FRAMES - 1;

        // Application data MUST be rejected WITHOUT poisoning the stream.
        let write_err = client.write(b"blocked-at-final-slot").await.unwrap_err();
        assert_eq!(write_err.kind(), io::ErrorKind::InvalidData);
        assert!(
            !client.poisoned,
            "rejecting app data at reserved final seq must NOT poison PqTransportStream"
        );
        assert_eq!(client.write_seq, PQ_TRANSPORT_MAX_FRAMES - 1);

        // Clean shutdown MUST still succeed, encrypting CloseNotify on the reserved final slot.
        client.shutdown().await.unwrap();
        assert_eq!(client.write_seq, PQ_TRANSPORT_MAX_FRAMES);
        assert!(client.close_notify_queued);

        // Peer MUST receive the authenticated CloseNotify as clean EOF (Ok(0)), not UnexpectedEof.
        let mut buf = [0u8; 16];
        let n = server.read(&mut buf).await.unwrap();
        assert_eq!(n, 0);
        assert_eq!(server.read_seq, PQ_TRANSPORT_MAX_FRAMES);
    }

    #[cfg(unix)]
    #[test]
    fn pq_dual_keypair_concurrent_load_or_create_returns_same_key() {
        let mut uniq = [0u8; 8];
        SystemRandom::new().fill(&mut uniq).unwrap();
        let base = std::env::temp_dir().join(format!("noldor-concurrent-kp-{}", hex::encode(uniq)));
        std::fs::create_dir_all(&base).unwrap();
        let key_path = Arc::new(base.join("dual-key.json"));

        let barrier = Arc::new(std::sync::Barrier::new(4));
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let p = key_path.clone();
                let b = barrier.clone();
                std::thread::spawn(move || {
                    b.wait();
                    PqDualKeypair::load_or_create(&p).unwrap().verifying_key()
                })
            })
            .collect();

        let vks: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        for vk in &vks[1..] {
            assert_eq!(
                vk, &vks[0],
                "all concurrent load_or_create callers must observe the same winning keypair"
            );
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn mldsa87_deserialize_rejects_corrupted_t0_without_panicking() {
        let kp = PqDualKeypair::generate().unwrap();
        let valid_json = Zeroizing::new(serde_json::to_vec(&kp).unwrap());

        // Valid serialized keypair passes full FIPS 204 consistency check.
        let parsed: PqDualKeypair = serde_json::from_slice(valid_json.as_slice()).unwrap();
        assert_eq!(parsed.verifying_key(), kp.verifying_key());

        // Flipping any bit in t0 (sk[1568..4896]) MUST return Err cleanly in BOTH debug and
        // release builds (never panicking inside fips204::get_public_key's debug_assert_eq!).
        for offset in [1568usize, 2400, 4895] {
            let mut val: serde_json::Value =
                serde_json::from_slice(valid_json.as_slice()).unwrap();
            let mut sk_raw = Zeroizing::new(
                hex::decode(val["mldsa87_sk_hex"].as_str().unwrap()).unwrap(),
            );
            sk_raw[offset] ^= 0x01;
            val["mldsa87_sk_hex"] = serde_json::Value::String(hex::encode(sk_raw.as_slice()));
            let tampered_json = Zeroizing::new(serde_json::to_vec(&val).unwrap());

            let err = serde_json::from_slice::<PqDualKeypair>(tampered_json.as_slice())
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("t0"),
                "expected fallible t0 consistency rejection at offset {offset}, got: {err}"
            );
        }

        // Flipping a bit in pk (with matching tr untouched) also fails cleanly.
        let mut val_pk: serde_json::Value = serde_json::from_slice(valid_json.as_slice()).unwrap();
        let mut pk_raw = hex::decode(val_pk["mldsa87_pk_hex"].as_str().unwrap()).unwrap();
        pk_raw[32] ^= 0x01;
        val_pk["mldsa87_pk_hex"] = serde_json::Value::String(hex::encode(&pk_raw));
        let tampered_pk_json = Zeroizing::new(serde_json::to_vec(&val_pk).unwrap());
        assert!(serde_json::from_slice::<PqDualKeypair>(tampered_pk_json.as_slice()).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn pq_dual_keypair_load_or_create_fails_closed_on_unsupported_hard_link() {
        let mut uniq = [0u8; 8];
        SystemRandom::new().fill(&mut uniq).unwrap();
        let base = std::env::temp_dir().join(format!("noldor-nolink-kp-{}", hex::encode(uniq)));
        std::fs::create_dir_all(&base).unwrap();
        let key_path = base.join("dual-key.json");

        let err = PqDualKeypair::load_or_create_with_linker(&key_path, |_src, _dst| {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "simulated filesystem without hard-link support",
            ))
        })
        .unwrap_err();

        assert!(
            err.to_string().contains("unsupported"),
            "unexpected error on Unsupported hard_link: {err}"
        );
        let root_io = err
            .downcast_ref::<io::Error>()
            .expect("root error should remain io::Error");
        assert_eq!(root_io.kind(), io::ErrorKind::Unsupported);
        assert!(
            !key_path.exists(),
            "destination key file must NEVER be created when atomic publication is unsupported"
        );
        assert_eq!(
            std::fs::read_dir(&base).unwrap().count(),
            0,
            "temporary keypair file must be cleaned up on Unsupported hard_link"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn pq_transport_reuses_frame_storage_across_partial_reads() -> Result<()> {
        let (c_io, s_io) = tokio::io::duplex(2 * PQ_TRANSPORT_MAX_CHUNK);
        let (mut client, mut server) =
            tokio::try_join!(client_connect_pq(c_io), server_accept_pq(s_io))?;
        for n in [PQ_TRANSPORT_MAX_CHUNK, 14, 1, 1025, 16] {
            let bytes = vec![0xa3; n];
            client.write_all(&bytes).await?;
            let mut out = vec![0; n];
            server.read_exact(&mut out[..1]).await?;
            server.read_exact(&mut out[1..]).await?;
            assert_eq!(out, bytes);
            assert!(server.read_frame.is_empty());
            assert_eq!(server.read_plain_pos, 0);
            assert!(server.read_frame.capacity() >= 1 + PQ_TRANSPORT_MAX_CHUNK + AES_GCM_TAG_LEN);
        }
        Ok(())
    }

    #[tokio::test]
    async fn pq_transport_reader_rejects_data_frame_in_final_close_notify_slot() {
        let (c_io, s_io) = tokio::io::duplex(64 * 1024);
        let (mut client, mut server) = tokio::try_join!(
            client_connect_pq(c_io),
            server_accept_pq(s_io)
        )
        .unwrap();

        // Advance server reader to the final reserved sequence slot (`PQ_TRANSPORT_MAX_FRAMES - 1`).
        let final_seq = PQ_TRANSPORT_MAX_FRAMES - 1;
        server.read_seq = final_seq;

        // Craft an authenticated DATA frame in that reserved final slot and inject it on the wire.
        let mut plain = vec![FRAME_TYPE_DATA];
        plain.extend_from_slice(b"forbidden-data-in-close-slot");
        let ct_len = (plain.len() + AES_GCM_TAG_LEN) as u32;
        let nonce_bytes = make_gcm_nonce(&client.write_iv, final_seq);
        let aad = make_gcm_aad(client.write_dir, final_seq, ct_len);
        let ct = client
            .write_cipher
            .encrypt(
                Nonce::from_slice(&nonce_bytes),
                Payload {
                    msg: plain.as_slice(),
                    aad: &aad,
                },
            )
            .unwrap();
        let inner = client.inner.as_mut().unwrap();
        inner.write_all(&ct_len.to_be_bytes()).await.unwrap();
        inner.write_all(&ct).await.unwrap();
        inner.flush().await.unwrap();

        // Reader MUST reject the DATA frame BEFORE exposing any payload bytes and poison the stream.
        let mut buf = [0xAAu8; 32];
        let read_err = server.read(&mut buf).await.unwrap_err();
        assert_eq!(read_err.kind(), io::ErrorKind::InvalidData);
        assert!(
            read_err.to_string().contains("reserved for CloseNotify"),
            "unexpected error for data frame in final slot: {read_err}"
        );
        assert_eq!(
            buf, [0xAAu8; 32],
            "reader must not expose any payload bytes from rejected final-slot data frame"
        );
        assert!(server.read_frame.is_empty());
        assert!(server.poisoned);
    }

    #[test]
    fn pq_dual_keypair_write_pretty_to_and_zeroizing_json_avoid_reallocation() {
        let kp = PqDualKeypair::generate().unwrap();

        let mut buf = Zeroizing::new(Vec::with_capacity(PQ_DUAL_KEYPAIR_PRETTY_JSON_CAP));
        let orig_ptr = buf.as_ptr();
        kp.write_pretty_to(&mut *buf).unwrap();
        assert_eq!(
            buf.as_ptr(),
            orig_ptr,
            "write_pretty_to into pre-allocated buffer must not reallocate"
        );
        assert_eq!(buf.capacity(), PQ_DUAL_KEYPAIR_PRETTY_JSON_CAP);
        assert!(buf.len() < PQ_DUAL_KEYPAIR_PRETTY_JSON_CAP);

        let json = kp.to_pretty_json_zeroizing().unwrap();
        assert_eq!(json.as_slice(), buf.as_slice());
        assert_eq!(json.capacity(), PQ_DUAL_KEYPAIR_PRETTY_JSON_CAP);

        let parsed: PqDualKeypair = serde_json::from_slice(json.as_slice()).unwrap();
        assert_eq!(parsed.verifying_key(), kp.verifying_key());
    }

    #[test]
    fn pq_dual_keypair_non_unix_error_is_unsupported() {
        let err = unsupported_non_unix_keypair_err(Path::new("dual-key.json"), "load or create");
        let root_io = err
            .downcast_ref::<io::Error>()
            .expect("non-Unix keypair refusal must wrap io::Error");
        assert_eq!(root_io.kind(), io::ErrorKind::Unsupported);
        assert!(
            err.to_string().contains("non-Unix") && err.to_string().contains("ACL"),
            "unexpected non-Unix error message: {err}"
        );
    }

    #[cfg(not(unix))]
    #[test]
    fn pq_dual_keypair_load_or_create_refuses_non_unix_platform() {
        let mut uniq = [0u8; 8];
        SystemRandom::new().fill(&mut uniq).unwrap();
        let path = std::env::temp_dir().join(format!("noldor-nonunix-{}.json", hex::encode(uniq)));
        let err = PqDualKeypair::load_or_create(&path).unwrap_err();
        let root_io = err
            .downcast_ref::<io::Error>()
            .expect("root error should be io::Error");
        assert_eq!(root_io.kind(), io::ErrorKind::Unsupported);
        assert!(!path.exists());
    }

    #[cfg(unix)]
    #[test]
    fn pq_dual_keypair_load_or_create_propagates_temp_unlink_errors() {
        let mut uniq = [0u8; 8];
        SystemRandom::new().fill(&mut uniq).unwrap();
        let base = std::env::temp_dir().join(format!("noldor-unlink-kp-{}", hex::encode(uniq)));
        std::fs::create_dir_all(&base).unwrap();

        // 1. Success path: non-NotFound temp unlink error MUST be propagated.
        let key_fail_success = base.join("success-unlink-fail.json");
        let err_success = PqDualKeypair::load_or_create_with_hooks(
            &key_fail_success,
            |src, dst| std::fs::hard_link(src, dst),
            |_tmp| {
                Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "simulated temp unlink failure on success path",
                ))
            },
        )
        .unwrap_err();
        assert_eq!(
            err_success
                .downcast_ref::<io::Error>()
                .expect("root error should be io::Error")
                .kind(),
            io::ErrorKind::PermissionDenied
        );

        // 2. Success path: NotFound on temp unlink is tolerated and succeeds.
        let key_notfound_success = base.join("success-unlink-notfound.json");
        let ok_kp = PqDualKeypair::load_or_create_with_hooks(
            &key_notfound_success,
            |src, dst| std::fs::hard_link(src, dst),
            |tmp| {
                std::fs::remove_file(tmp)?;
                Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    "simulated already-removed temp file",
                ))
            },
        )
        .unwrap();
        assert_eq!(
            PqDualKeypair::load_or_create(&key_notfound_success)
                .unwrap()
                .verifying_key(),
            ok_kp.verifying_key()
        );

        // 3. Race-loser path: non-NotFound temp unlink error MUST be propagated instead of
        //    silently returning the winning keypair with an orphan temp private-key file.
        let winner_path = base.join("winner.json");
        let winner_kp = PqDualKeypair::load_or_create(&winner_path).unwrap();

        let race_fail_path = base.join("race-unlink-fail.json");
        let err_race = PqDualKeypair::load_or_create_with_hooks(
            &race_fail_path,
            |_src, dst| {
                std::fs::hard_link(&winner_path, dst)?;
                Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "simulated concurrent winner",
                ))
            },
            |_tmp| {
                Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "simulated temp unlink failure on race-loser path",
                ))
            },
        )
        .unwrap_err();
        assert_eq!(
            err_race
                .downcast_ref::<io::Error>()
                .expect("root error should be io::Error")
                .kind(),
            io::ErrorKind::PermissionDenied
        );

        // 4. Race-loser path: NotFound on temp unlink is tolerated and loads the winner cleanly.
        let race_ok_path = base.join("race-unlink-notfound.json");
        let loaded_winner = PqDualKeypair::load_or_create_with_hooks(
            &race_ok_path,
            |_src, dst| {
                std::fs::hard_link(&winner_path, dst)?;
                Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "simulated concurrent winner",
                ))
            },
            |tmp| {
                std::fs::remove_file(tmp)?;
                Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    "simulated already-removed temp file",
                ))
            },
        )
        .unwrap();
        assert_eq!(loaded_winner.verifying_key(), winner_kp.verifying_key());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn pq_dual_keypair_load_or_create_combines_cleanup_errors_on_write_sync_and_link_failures() {
        let mut uniq = [0u8; 8];
        SystemRandom::new().fill(&mut uniq).unwrap();
        let base =
            std::env::temp_dir().join(format!("noldor-cleanup-err-kp-{}", hex::encode(uniq)));
        std::fs::create_dir_all(&base).unwrap();

        // 1. Write failure + unlink failure MUST propagate BOTH write and cleanup errors.
        let p_write = base.join("write-fail.json");
        let err_write = PqDualKeypair::load_or_create_with_io_hooks(
            &p_write,
            |_kp, _f| Err(anyhow!("simulated write failure")),
            |f| f.sync_all(),
            |src, dst| std::fs::hard_link(src, dst),
            |_tmp| {
                Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "simulated unlink failure after write",
                ))
            },
        )
        .unwrap_err();
        let write_msg = format!("{err_write:#}");
        assert!(write_msg.contains("simulated write failure"), "got: {write_msg}");
        assert!(
            write_msg.contains("simulated unlink failure after write"),
            "got: {write_msg}"
        );

        // 2. Sync failure + unlink failure MUST propagate BOTH sync and cleanup errors.
        let p_sync = base.join("sync-fail.json");
        let err_sync = PqDualKeypair::load_or_create_with_io_hooks(
            &p_sync,
            |kp, f| kp.write_pretty_to(f),
            |_f| Err(io::Error::other("simulated fsync failure")),
            |src, dst| std::fs::hard_link(src, dst),
            |_tmp| {
                Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "simulated unlink failure after sync",
                ))
            },
        )
        .unwrap_err();
        let sync_msg = format!("{err_sync:#}");
        assert!(sync_msg.contains("simulated fsync failure"), "got: {sync_msg}");
        assert!(
            sync_msg.contains("simulated unlink failure after sync"),
            "got: {sync_msg}"
        );

        // 3. Unsupported hard-link failure + unlink failure MUST propagate BOTH errors AND keep
        //    root io::ErrorKind::Unsupported downcastable.
        let p_unsup = base.join("unsup-link-fail.json");
        let err_unsup = PqDualKeypair::load_or_create_with_hooks(
            &p_unsup,
            |_src, _dst| {
                Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "simulated unsupported link",
                ))
            },
            |_tmp| {
                Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "simulated unlink failure after unsupported link",
                ))
            },
        )
        .unwrap_err();
        let unsup_msg = format!("{err_unsup:#}");
        assert!(unsup_msg.contains("unsupported"), "got: {unsup_msg}");
        assert!(
            unsup_msg.contains("simulated unlink failure after unsupported link"),
            "got: {unsup_msg}"
        );
        assert_eq!(
            err_unsup
                .downcast_ref::<io::Error>()
                .expect("root io::Error preserved")
                .kind(),
            io::ErrorKind::Unsupported
        );

        // 4. Non-collision link failure + unlink failure MUST propagate BOTH errors.
        let p_link = base.join("other-link-fail.json");
        let err_link = PqDualKeypair::load_or_create_with_hooks(
            &p_link,
            |_src, _dst| {
                Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "simulated link error",
                ))
            },
            |_tmp| {
                Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "simulated unlink failure after link error",
                ))
            },
        )
        .unwrap_err();
        let link_msg = format!("{err_link:#}");
        assert!(link_msg.contains("simulated link error"), "got: {link_msg}");
        assert!(
            link_msg.contains("simulated unlink failure after link error"),
            "got: {link_msg}"
        );
        assert_eq!(
            err_link
                .downcast_ref::<io::Error>()
                .expect("root io::Error preserved")
                .kind(),
            io::ErrorKind::InvalidInput
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn zeroizing_string_wipes_on_zeroize_and_handles_partial_keypair_deserialize_failure() {
        fn assert_zeroize_on_drop<T: Zeroize + ZeroizeOnDrop>() {}
        assert_zeroize_on_drop::<ZeroizingString>();

        let mut zs: ZeroizingString = serde_json::from_str(r#""deadbeef01234567""#).unwrap();
        assert_eq!(zs.as_str(), "deadbeef01234567");
        zs.zeroize();
        assert!(zs.as_str().is_empty());

        // Partial PqDualKeypair JSON where mldsa87_sk_hex parses into ZeroizingString before
        // deserialization fails on a missing trailing field MUST fail cleanly (dropping the
        // ZeroizingString field immediately).
        let partial_json = r#"{"version":1,"mldsa87_sk_hex":"0011223344556677","mldsa87_pk_hex":"aabb"}"#;
        assert!(serde_json::from_str::<PqDualKeypair>(partial_json).is_err());
    }

    #[tokio::test]
    async fn hybrid_pq_base_ot_queued_batches_keep_separate_buffers_and_bounded_reader_never_reallocates() {
        // 1. Multi-batch OT queueing stores each batch in its own separately owned wiping buffer
        //    so VecDeque growth never reallocates/copies prior batch payloads.
        let mut sender = HybridPqBaseOtSender::default();
        let mut receiver = HybridPqBaseOtReceiver::default();

        let mut send_futs = Vec::new();
        let mut recv_futs = Vec::new();
        let mut expected_msgs = Vec::new();
        for batch in 0u8..10 {
            let b0 = Block::new([batch.wrapping_mul(3).wrapping_add(1); 16]);
            let b1 = Block::new([batch.wrapping_mul(5).wrapping_add(2); 16]);
            let choice = (batch % 2) == 1;
            send_futs.push(sender.queue_send_ot(&[[b0, b1]]).unwrap());
            recv_futs.push(receiver.queue_recv_ot(&[choice]).unwrap());
            expected_msgs.push(if choice { b1 } else { b0 });
        }

        // Capture first batch heap pointers before queueing more batches that grow VecDeque.
        let first_send_ptr = match &sender.state {
            HybridPqBaseOtSenderState::Active(inner) => inner.pending_queue[0].msgs.0.as_ptr(),
            HybridPqBaseOtSenderState::Error => panic!("unexpected sender error state"),
        };
        let first_recv_ptr = match &receiver.state {
            HybridPqBaseOtReceiverState::Active(inner) => inner.pending_queue[0].choices.as_ptr(),
            HybridPqBaseOtReceiverState::Error => panic!("unexpected receiver error state"),
        };
        for batch in 10u8..20 {
            let b0 = Block::new([batch.wrapping_mul(7).wrapping_add(3); 16]);
            let b1 = Block::new([batch.wrapping_mul(11).wrapping_add(4); 16]);
            let choice = (batch % 3) == 0;
            send_futs.push(sender.queue_send_ot(&[[b0, b1]]).unwrap());
            recv_futs.push(receiver.queue_recv_ot(&[choice]).unwrap());
            expected_msgs.push(if choice { b1 } else { b0 });
        }
        match &sender.state {
            HybridPqBaseOtSenderState::Active(inner) => {
                assert_eq!(inner.pending_queue[0].msgs.0.as_ptr(), first_send_ptr);
                assert_eq!(inner.pending_msgs_len(), 20);
            }
            HybridPqBaseOtSenderState::Error => panic!("unexpected sender error state"),
        }
        match &receiver.state {
            HybridPqBaseOtReceiverState::Active(inner) => {
                assert_eq!(inner.pending_queue[0].choices.as_ptr(), first_recv_ptr);
                assert_eq!(inner.pending_choices_len(), 20);
            }
            HybridPqBaseOtReceiverState::Error => panic!("unexpected receiver error state"),
        }

        // Complete the multi-batch OT exchange end-to-end and verify all 20 outputs match.
        let (mut sender_ctx, mut receiver_ctx) = test_st_context(16);
        tokio::try_join!(sender.flush(&mut sender_ctx), receiver.flush(&mut receiver_ctx))
            .unwrap();
        for (sf, (rf, exp)) in send_futs
            .into_iter()
            .zip(recv_futs.into_iter().zip(expected_msgs))
        {
            sf.await.unwrap();
            let out = rf.await.unwrap();
            assert_eq!(out.msgs, vec![exp]);
        }

        // 2. Bounded keypair reader allocates exact fixed capacity (MAX_KEYPAIR_FILE_BYTES + 1)
        //    and never reallocates even across chunked reads up to the maximum allowed size.
        struct ChunkedReader {
            data: Vec<u8>,
            pos: usize,
            chunk: usize,
        }
        impl io::Read for ChunkedReader {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if self.pos >= self.data.len() {
                    return Ok(0);
                }
                let take = (self.data.len() - self.pos).min(self.chunk).min(buf.len());
                buf[..take].copy_from_slice(&self.data[self.pos..self.pos + take]);
                self.pos += take;
                Ok(take)
            }
        }

        let max_payload = vec![0x5Au8; MAX_KEYPAIR_FILE_BYTES];
        let got = read_bounded_keypair_bytes(
            ChunkedReader {
                data: max_payload.clone(),
                pos: 0,
                chunk: 4096,
            },
            Path::new("test-max.json"),
        )
        .unwrap();
        assert_eq!(got.as_slice(), max_payload.as_slice());
        assert_eq!(got.capacity(), MAX_KEYPAIR_FILE_BYTES + 1);

        let over_payload = vec![0x5Au8; MAX_KEYPAIR_FILE_BYTES + 1];
        let err_over = read_bounded_keypair_bytes(
            ChunkedReader {
                data: over_payload,
                pos: 0,
                chunk: 4096,
            },
            Path::new("test-over.json"),
        )
        .unwrap_err();
        assert!(err_over.to_string().contains("exceeds maximum allowed size"));
    }

    #[cfg(unix)]
    #[test]
    fn pq_dual_keypair_load_or_create_syncs_parent_dir_on_existing_and_race_paths() {
        let mut uniq = [0u8; 8];
        SystemRandom::new().fill(&mut uniq).unwrap();
        let base = std::env::temp_dir().join(format!("noldor-dirsync-kp-{}", hex::encode(uniq)));
        std::fs::create_dir_all(&base).unwrap();
        let key_path = base.join("dual-key.json");

        // 1. Winning creator path syncs parent directory.
        let synced_dirs = std::cell::RefCell::new(Vec::<std::path::PathBuf>::new());
        let created = PqDualKeypair::load_or_create_with_all_io_hooks(
            &key_path,
            |kp, f| kp.write_pretty_to(f),
            |f| f.sync_all(),
            |src, dst| std::fs::hard_link(src, dst),
            |p| std::fs::remove_file(p),
            |dir| {
                synced_dirs.borrow_mut().push(dir.to_path_buf());
                sync_parent_dir_unix(dir)
            },
        )
        .unwrap();
        assert_eq!(synced_dirs.borrow().as_slice(), &[base.clone()]);

        // 2. Initial existing-file observation path MUST sync parent dir before returning Ok(kp).
        synced_dirs.borrow_mut().clear();
        let loaded_existing = PqDualKeypair::load_or_create_with_all_io_hooks(
            &key_path,
            |_kp, _f| panic!("existing-file path must not write a temp file"),
            |_f| panic!("existing-file path must not fsync a temp file"),
            |_src, _dst| panic!("existing-file path must not hard-link"),
            |_p| panic!("existing-file path must not unlink"),
            |dir| {
                synced_dirs.borrow_mut().push(dir.to_path_buf());
                sync_parent_dir_unix(dir)
            },
        )
        .unwrap();
        assert_eq!(loaded_existing.verifying_key(), created.verifying_key());
        assert_eq!(synced_dirs.borrow().as_slice(), &[base.clone()]);

        // Parent dir sync error on existing-file path MUST fail closed instead of returning Ok(kp).
        let err_existing_sync = PqDualKeypair::load_or_create_with_all_io_hooks(
            &key_path,
            |_kp, _f| panic!("existing-file path must not write"),
            |_f| panic!("existing-file path must not sync file"),
            |_src, _dst| panic!("existing-file path must not link"),
            |_p| panic!("existing-file path must not unlink"),
            |_dir| Err(anyhow!("simulated existing-path dir fsync failure")),
        )
        .unwrap_err();
        assert!(
            err_existing_sync
                .to_string()
                .contains("simulated existing-path dir fsync failure"),
            "unexpected error: {err_existing_sync}"
        );

        // 3. Hard-link AlreadyExists race-loser path MUST unlink temp file, load winner, AND
        //    sync parent dir before returning Ok(kp).
        synced_dirs.borrow_mut().clear();
        let race_path = base.join("race-sync.json");
        let unlinked_before_sync = std::cell::Cell::new(false);
        let loaded_race = PqDualKeypair::load_or_create_with_all_io_hooks(
            &race_path,
            |kp, f| kp.write_pretty_to(f),
            |f| f.sync_all(),
            |_src, dst| {
                std::fs::hard_link(&key_path, dst)?;
                Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "simulated concurrent winner",
                ))
            },
            |tmp| {
                std::fs::remove_file(tmp)?;
                unlinked_before_sync.set(true);
                Ok(())
            },
            |dir| {
                assert!(
                    unlinked_before_sync.get(),
                    "race-loser temp file must be unlinked before parent dir sync"
                );
                synced_dirs.borrow_mut().push(dir.to_path_buf());
                sync_parent_dir_unix(dir)
            },
        )
        .unwrap();
        assert_eq!(loaded_race.verifying_key(), created.verifying_key());
        assert_eq!(synced_dirs.borrow().as_slice(), &[base.clone()]);

        // Parent dir sync error on AlreadyExists race-loser path MUST fail closed.
        let race_fail_path = base.join("race-sync-fail.json");
        let err_race_sync = PqDualKeypair::load_or_create_with_all_io_hooks(
            &race_fail_path,
            |kp, f| kp.write_pretty_to(f),
            |f| f.sync_all(),
            |_src, dst| {
                std::fs::hard_link(&key_path, dst)?;
                Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "simulated concurrent winner",
                ))
            },
            |tmp| std::fs::remove_file(tmp),
            |_dir| Err(anyhow!("simulated race-path dir fsync failure")),
        )
        .unwrap_err();
        assert!(
            err_race_sync
                .to_string()
                .contains("simulated race-path dir fsync failure"),
            "unexpected error: {err_race_sync}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn pq_dual_keypair_rejects_json_backslash_escapes_before_serde() {
        let kp = PqDualKeypair::generate().unwrap();
        let valid_json = kp.to_pretty_json_zeroizing().unwrap();
        let valid_str = Zeroizing::new(String::from_utf8(valid_json.to_vec()).unwrap());

        let make_escaped = |src: &str, field: &str| -> Zeroizing<Vec<u8>> {
            let key_pat = format!("\"{field}\"");
            let key_pos = src.find(&key_pat).expect("field key must exist");
            let after_key = &src[key_pos + key_pat.len()..];
            let colon_off = after_key.find(':').expect("colon after key");
            let after_colon = &after_key[colon_off + 1..];
            let quote_off = after_colon.find('"').expect("opening quote of hex value");
            let first_hex_idx = key_pos + key_pat.len() + colon_off + 1 + quote_off + 1;
            let first_byte = src.as_bytes()[first_hex_idx];
            let mut out = Zeroizing::new(Vec::with_capacity(src.len() + 8));
            out.extend_from_slice(&src.as_bytes()[..first_hex_idx]);
            out.extend_from_slice(format!("\\u{first_byte:04x}").as_bytes());
            out.extend_from_slice(&src.as_bytes()[first_hex_idx + 1..]);
            out
        };

        let escaped_mldsa = make_escaped(valid_str.as_str(), "mldsa87_sk_hex");
        let escaped_slh = make_escaped(valid_str.as_str(), "slhdsa_sha2_256f_sk_hex");

        // Sanity check: raw serde_json::from_slice would accept the escaped JSON (using its
        // unzeroized scratch escape-decode buffer).
        assert_eq!(
            serde_json::from_slice::<PqDualKeypair>(escaped_mldsa.as_slice())
                .unwrap()
                .verifying_key(),
            kp.verifying_key()
        );

        // parse_keypair_json_no_escapes rejects ANY JSON backslash escape up front.
        for escaped in [&escaped_mldsa, &escaped_slh] {
            let err = parse_keypair_json_no_escapes(escaped.as_slice(), Path::new("escaped.json"))
                .unwrap_err();
            assert!(
                err.to_string().contains("disallowed JSON backslash escape"),
                "expected escape rejection, got: {err}"
            );
        }

        // Unescaped valid keypair JSON parses cleanly.
        let parsed =
            parse_keypair_json_no_escapes(valid_json.as_slice(), Path::new("valid.json")).unwrap();
        assert_eq!(parsed.verifying_key(), kp.verifying_key());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;

            let mut uniq = [0u8; 8];
            SystemRandom::new().fill(&mut uniq).unwrap();
            let base =
                std::env::temp_dir().join(format!("noldor-escape-kp-{}", hex::encode(uniq)));
            std::fs::create_dir_all(&base).unwrap();

            let escaped_path = base.join("escaped-key.json");
            std::fs::write(&escaped_path, escaped_mldsa.as_slice()).unwrap();
            std::fs::set_permissions(&escaped_path, std::fs::Permissions::from_mode(0o600))
                .unwrap();

            let err_load = load_existing_keypair(&escaped_path).unwrap_err();
            assert!(
                err_load
                    .to_string()
                    .contains("disallowed JSON backslash escape"),
                "load_existing_keypair must reject JSON escapes, got: {err_load}"
            );
            let err_loc = PqDualKeypair::load_or_create(&escaped_path).unwrap_err();
            assert!(
                err_loc
                    .to_string()
                    .contains("disallowed JSON backslash escape"),
                "load_or_create must reject JSON escapes, got: {err_loc}"
            );

            let valid_path = base.join("valid-key.json");
            std::fs::write(&valid_path, valid_json.as_slice()).unwrap();
            std::fs::set_permissions(&valid_path, std::fs::Permissions::from_mode(0o600)).unwrap();
            assert_eq!(
                PqDualKeypair::load_or_create(&valid_path)
                    .unwrap()
                    .verifying_key(),
                kp.verifying_key()
            );

            let _ = std::fs::remove_dir_all(&base);
        }
    }

    #[test]
    fn pq_dual_keypair_parse_redacts_serde_error_and_discards_source_chain() {
        let sentinel_secret_hex =
            "deadbeefcafebabe0123456789abcdef0123456789abcdefdeadbeefcafebabe";

        // 1. Type mismatch in numeric `version` field: standard serde `u8` leaks the entire
        //    unexpected string value into its heap-allocated error message, whereas
        //    `PqDualKeypair`'s custom `deserialize_keypair_version_redacted` visitor rejects it
        //    with a constant message without ever formatting the secret into heap memory.
        #[derive(Debug, Deserialize)]
        struct PlainU8VersionControl {
            #[allow(dead_code)]
            version: u8,
        }
        let bad_version_json = format!(
            r#"{{"version":"{sentinel_secret_hex}","mldsa87_sk_hex":"","mldsa87_pk_hex":"","slhdsa_sha2_256f_sk_hex":"","slhdsa_sha2_256f_pk_hex":""}}"#
        );
        let control_err = serde_json::from_slice::<PlainU8VersionControl>(bad_version_json.as_bytes())
            .unwrap_err()
            .to_string();
        assert!(
            control_err.contains(sentinel_secret_hex),
            "control check: plain serde u8 error must include the unexpected string value"
        );
        let raw_err = serde_json::from_slice::<PqDualKeypair>(bad_version_json.as_bytes())
            .unwrap_err()
            .to_string();
        assert!(
            !raw_err.contains(sentinel_secret_hex),
            "PqDualKeypair version visitor must NEVER format unexpected string values into serde error: {raw_err}"
        );
        assert!(
            raw_err.contains("invalid keypair version type"),
            "unexpected raw serde error for bad version type: {raw_err}"
        );

        let err = parse_keypair_json_no_escapes(
            bad_version_json.as_bytes(),
            Path::new("malformed-version.json"),
        )
        .unwrap_err();
        let display = format!("{err}");
        let alt = format!("{err:#}");
        let dbg = format!("{err:?}");
        for rendered in [&display, &alt, &dbg] {
            assert!(
                !rendered.contains(sentinel_secret_hex),
                "redacted parse error must NEVER contain secret hex: {rendered}"
            );
        }
        assert!(
            err.source().is_none() && err.chain().count() == 1,
            "original serde_json::Error chain must be completely discarded"
        );
        assert!(
            err.downcast_ref::<serde_json::Error>().is_none(),
            "serde_json::Error must not remain attached to returned anyhow::Error"
        );
        assert!(display.contains("category=Data"), "got: {display}");
        assert!(display.contains("line=1"), "got: {display}");
        assert!(display.contains("column="), "got: {display}");

        // 2. Syntax error and unexpected EOF also redact content and discard the source chain.
        let bad_syntax = format!(r#"{{"version":1,"mldsa87_sk_hex":"{sentinel_secret_hex}", !}}"#);
        let err_syntax =
            parse_keypair_json_no_escapes(bad_syntax.as_bytes(), Path::new("bad-syntax.json"))
                .unwrap_err();
        assert!(!format!("{err_syntax:?}").contains(sentinel_secret_hex));
        assert!(err_syntax.source().is_none());
        assert!(err_syntax.to_string().contains("category=Syntax"));

        let bad_eof = format!(r#"{{"version":1,"mldsa87_sk_hex":"{sentinel_secret_hex}"#);
        let err_eof = parse_keypair_json_no_escapes(bad_eof.as_bytes(), Path::new("bad-eof.json"))
            .unwrap_err();
        assert!(!format!("{err_eof:?}").contains(sentinel_secret_hex));
        assert!(err_eof.source().is_none());
        assert!(err_eof.to_string().contains("category=Eof"));

        // 3. End-to-end on Unix through PqDualKeypair::load_or_create on a 0o600 key file.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;

            let mut uniq = [0u8; 8];
            SystemRandom::new().fill(&mut uniq).unwrap();
            let base =
                std::env::temp_dir().join(format!("noldor-redact-kp-{}", hex::encode(uniq)));
            std::fs::create_dir_all(&base).unwrap();
            let bad_path = base.join("malformed.json");
            std::fs::write(&bad_path, bad_version_json.as_bytes()).unwrap();
            std::fs::set_permissions(&bad_path, std::fs::Permissions::from_mode(0o600)).unwrap();

            let err_loc = PqDualKeypair::load_or_create(&bad_path).unwrap_err();
            assert!(!format!("{err_loc:?}").contains(sentinel_secret_hex));
            assert!(err_loc.source().is_none());
            assert!(err_loc.to_string().contains("category=Data"));

            let _ = std::fs::remove_dir_all(&base);
        }
    }

    #[cfg(unix)]
    #[test]
    fn sync_parent_dir_unix_propagates_einval_erofs_enosys_fail_closed() {
        let dir = Path::new("/tmp/noldor-simulated-dir");
        for errno in [libc::EINVAL, libc::EROFS, libc::ENOSYS, libc::EIO] {
            let err =
                map_parent_dir_sync_result(dir, Err(io::Error::from_raw_os_error(errno)))
                    .unwrap_err();
            let root = err
                .downcast_ref::<io::Error>()
                .expect("original io::Error must be preserved");
            assert_eq!(
                root.raw_os_error(),
                Some(errno),
                "errno {errno} must NOT be converted into Ok(())"
            );
        }
        assert!(map_parent_dir_sync_result(dir, Ok(())).is_ok());

        // Real directory sync succeeds; regular file rejected by O_DIRECTORY.
        let mut uniq = [0u8; 8];
        SystemRandom::new().fill(&mut uniq).unwrap();
        let base = std::env::temp_dir().join(format!("noldor-sync-err-{}", hex::encode(uniq)));
        std::fs::create_dir_all(&base).unwrap();
        sync_parent_dir_unix(&base).unwrap();
        let file_path = base.join("not-a-dir");
        std::fs::write(&file_path, b"x").unwrap();
        assert!(sync_parent_dir_unix(&file_path).is_err());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn pq_dual_keypair_load_or_create_durably_creates_0700_ancestors_and_syncs_all_paths() {
        use std::os::unix::fs::PermissionsExt as _;

        let mut uniq = [0u8; 8];
        SystemRandom::new().fill(&mut uniq).unwrap();
        let base = std::env::temp_dir().join(format!("noldor-anc-kp-{}", hex::encode(uniq)));
        std::fs::create_dir_all(&base).unwrap();

        // 1. Missing nested parent directories are created with strict 0o700 permissions and
        //    containing-parent fsync barriers via `create_dir_all_private_durable`.
        let lvl1 = base.join("lvl1");
        let lvl2 = lvl1.join("lvl2");
        let deep_key = lvl2.join("dual-key.json");
        let created = PqDualKeypair::load_or_create(&deep_key).unwrap();
        for dir in [&lvl1, &lvl2] {
            assert_eq!(
                std::fs::metadata(dir).unwrap().permissions().mode() & 0o777,
                0o700,
                "newly created ancestor {} must have 0o700 mode",
                dir.display()
            );
        }
        assert_eq!(
            std::fs::metadata(&deep_key).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(
            PqDualKeypair::load_or_create(&deep_key)
                .unwrap()
                .verifying_key(),
            created.verifying_key()
        );

        // Symlink final parent directory MUST fail closed on existing-file load because
        // `create_dir_all_private_durable` runs on the initial `Exists` path.
        let sym_dir = base.join("sym-lvl2");
        std::os::unix::fs::symlink(&lvl2, &sym_dir).unwrap();
        assert!(
            PqDualKeypair::load_or_create(&sym_dir.join("dual-key.json")).is_err(),
            "existing keypair under symlink parent dir must be rejected"
        );

        // 2. Verify ancestor durability hook runs on ALL 3 paths (creator win, initial Exists,
        //    and AlreadyExists race) and fails closed whenever ancestor durability fails.
        let creator_dir = base.join("creator-nested").join("leaf");
        let creator_key = creator_dir.join("key.json");
        let durable_calls = std::cell::RefCell::new(Vec::<std::path::PathBuf>::new());
        let kp_win = PqDualKeypair::load_or_create_with_dir_and_io_hooks(
            &creator_key,
            |d| {
                durable_calls.borrow_mut().push(d.to_path_buf());
                crate::summary::create_dir_all_private_durable(d)
            },
            |kp, f| kp.write_pretty_to(f),
            |f| f.sync_all(),
            |src, dst| std::fs::hard_link(src, dst),
            |p| std::fs::remove_file(p),
            sync_parent_dir_unix,
        )
        .unwrap();
        assert_eq!(
            durable_calls.borrow().as_slice(),
            &[creator_dir.clone(), creator_dir.clone()],
            "creator-win path must invoke ancestor durability before create AND before return"
        );

        // Creator-win post-unlink ancestor durability failure MUST fail closed.
        let creator_fail_key = base.join("creator-fail").join("key.json");
        let creator_call_num = std::cell::Cell::new(0usize);
        let err_creator_anc = PqDualKeypair::load_or_create_with_dir_and_io_hooks(
            &creator_fail_key,
            |d| {
                let n = creator_call_num.get();
                creator_call_num.set(n + 1);
                if n == 0 {
                    crate::summary::create_dir_all_private_durable(d)
                } else {
                    Err(anyhow!("simulated post-link creator ancestor sync failure"))
                }
            },
            |kp, f| kp.write_pretty_to(f),
            |f| f.sync_all(),
            |src, dst| std::fs::hard_link(src, dst),
            |p| std::fs::remove_file(p),
            sync_parent_dir_unix,
        )
        .unwrap_err();
        assert!(
            format!("{err_creator_anc:#}")
                .contains("simulated post-link creator ancestor sync failure")
        );

        // Initial `Exists` path invokes ancestor durability before returning and fails closed on error.
        durable_calls.borrow_mut().clear();
        let kp_existing = PqDualKeypair::load_or_create_with_dir_and_io_hooks(
            &creator_key,
            |d| {
                durable_calls.borrow_mut().push(d.to_path_buf());
                crate::summary::create_dir_all_private_durable(d)
            },
            |_kp, _f| panic!("existing path must not write"),
            |_f| panic!("existing path must not sync file"),
            |_s, _d| panic!("existing path must not link"),
            |_p| panic!("existing path must not unlink"),
            sync_parent_dir_unix,
        )
        .unwrap();
        assert_eq!(kp_existing.verifying_key(), kp_win.verifying_key());
        assert_eq!(durable_calls.borrow().as_slice(), &[creator_dir.clone()]);

        let err_existing_anc = PqDualKeypair::load_or_create_with_dir_and_io_hooks(
            &creator_key,
            |_d| Err(anyhow!("simulated existing-path ancestor sync failure")),
            |_kp, _f| panic!("existing path must not write"),
            |_f| panic!("existing path must not sync file"),
            |_s, _d| panic!("existing path must not link"),
            |_p| panic!("existing path must not unlink"),
            sync_parent_dir_unix,
        )
        .unwrap_err();
        assert!(
            format!("{err_existing_anc:#}").contains("simulated existing-path ancestor sync failure")
        );

        // `AlreadyExists` race path invokes ancestor durability before create AND after unlink/load,
        // and fails closed on error.
        durable_calls.borrow_mut().clear();
        let race_key = creator_dir.join("race-key.json");
        let kp_race = PqDualKeypair::load_or_create_with_dir_and_io_hooks(
            &race_key,
            |d| {
                durable_calls.borrow_mut().push(d.to_path_buf());
                crate::summary::create_dir_all_private_durable(d)
            },
            |kp, f| kp.write_pretty_to(f),
            |f| f.sync_all(),
            |_src, dst| {
                std::fs::hard_link(&creator_key, dst)?;
                Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "simulated concurrent winner",
                ))
            },
            |tmp| std::fs::remove_file(tmp),
            sync_parent_dir_unix,
        )
        .unwrap();
        assert_eq!(kp_race.verifying_key(), kp_win.verifying_key());
        assert_eq!(
            durable_calls.borrow().as_slice(),
            &[creator_dir.clone(), creator_dir.clone()],
            "AlreadyExists race path must invoke ancestor durability before returning"
        );

        let race_fail_key = creator_dir.join("race-fail-key.json");
        let race_call_num = std::cell::Cell::new(0usize);
        let err_race_anc = PqDualKeypair::load_or_create_with_dir_and_io_hooks(
            &race_fail_key,
            |d| {
                let n = race_call_num.get();
                race_call_num.set(n + 1);
                if n == 0 {
                    crate::summary::create_dir_all_private_durable(d)
                } else {
                    Err(anyhow!("simulated race-path ancestor sync failure"))
                }
            },
            |kp, f| kp.write_pretty_to(f),
            |f| f.sync_all(),
            |_src, dst| {
                std::fs::hard_link(&creator_key, dst)?;
                Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "simulated concurrent winner",
                ))
            },
            |tmp| std::fs::remove_file(tmp),
            sync_parent_dir_unix,
        )
        .unwrap_err();
        assert!(format!("{err_race_anc:#}").contains("simulated race-path ancestor sync failure"));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn pq_dual_keypair_version_visitor_rejects_non_u8_without_formatting_input() {
        let secret = "feedface0123456789abcdef0123456789abcdefdeadbeefcafebabe99887766";

        // Borrowed JSON string, bool, float, null, array, object, negative int, and >255 int.
        let bad_cases = [
            (
                format!(
                    r#"{{"version":"{secret}","mldsa87_sk_hex":"","mldsa87_pk_hex":"","slhdsa_sha2_256f_sk_hex":"","slhdsa_sha2_256f_pk_hex":""}}"#
                ),
                "invalid keypair version type",
            ),
            (
                r#"{"version":true,"mldsa87_sk_hex":"","mldsa87_pk_hex":"","slhdsa_sha2_256f_sk_hex":"","slhdsa_sha2_256f_pk_hex":""}"#.to_string(),
                "invalid keypair version type",
            ),
            (
                r#"{"version":1.5,"mldsa87_sk_hex":"","mldsa87_pk_hex":"","slhdsa_sha2_256f_sk_hex":"","slhdsa_sha2_256f_pk_hex":""}"#.to_string(),
                "invalid keypair version type",
            ),
            (
                r#"{"version":null,"mldsa87_sk_hex":"","mldsa87_pk_hex":"","slhdsa_sha2_256f_sk_hex":"","slhdsa_sha2_256f_pk_hex":""}"#.to_string(),
                "invalid keypair version type",
            ),
            (
                format!(
                    r#"{{"version":["{secret}"],"mldsa87_sk_hex":"","mldsa87_pk_hex":"","slhdsa_sha2_256f_sk_hex":"","slhdsa_sha2_256f_pk_hex":""}}"#
                ),
                "invalid keypair version type",
            ),
            (
                format!(
                    r#"{{"version":{{"k":"{secret}"}},"mldsa87_sk_hex":"","mldsa87_pk_hex":"","slhdsa_sha2_256f_sk_hex":"","slhdsa_sha2_256f_pk_hex":""}}"#
                ),
                "invalid keypair version type",
            ),
            (
                r#"{"version":-1,"mldsa87_sk_hex":"","mldsa87_pk_hex":"","slhdsa_sha2_256f_sk_hex":"","slhdsa_sha2_256f_pk_hex":""}"#.to_string(),
                "invalid keypair version value",
            ),
            (
                r#"{"version":256,"mldsa87_sk_hex":"","mldsa87_pk_hex":"","slhdsa_sha2_256f_sk_hex":"","slhdsa_sha2_256f_pk_hex":""}"#.to_string(),
                "invalid keypair version value",
            ),
        ];

        for (payload, expected_msg) in bad_cases {
            let err = serde_json::from_slice::<PqDualKeypair>(payload.as_bytes())
                .unwrap_err()
                .to_string();
            assert!(
                !err.contains(secret),
                "version visitor must NEVER echo unexpected input into serde error: {err}"
            );
            assert!(
                err.contains(expected_msg),
                "expected `{expected_msg}` in error, got: {err}"
            );
        }

        // Owned Value::String exercises `visit_string` without formatting the secret.
        let owned_val = serde_json::json!({
            "version": secret,
            "mldsa87_sk_hex": "",
            "mldsa87_pk_hex": "",
            "slhdsa_sha2_256f_sk_hex": "",
            "slhdsa_sha2_256f_pk_hex": ""
        });
        let err_owned = serde_json::from_value::<PqDualKeypair>(owned_val)
            .unwrap_err()
            .to_string();
        assert!(!err_owned.contains(secret), "got: {err_owned}");
        assert!(err_owned.contains("invalid keypair version type"), "got: {err_owned}");

        // Valid serialized keypair still deserializes cleanly with version == 1.
        let kp = PqDualKeypair::generate().unwrap();
        let bytes = kp.to_pretty_json_zeroizing().unwrap();
        let parsed: PqDualKeypair = serde_json::from_slice(bytes.as_slice()).unwrap();
        assert_eq!(parsed.verifying_key(), kp.verifying_key());
    }

    #[cfg(unix)]
    #[test]
    fn pq_dual_keypair_load_or_create_supports_long_240_byte_basename() {
        use std::os::unix::fs::PermissionsExt as _;

        let mut uniq = [0u8; 8];
        SystemRandom::new().fill(&mut uniq).unwrap();
        let base = std::env::temp_dir().join(format!("noldor-longname-{}", hex::encode(uniq)));
        std::fs::create_dir_all(&base).unwrap();

        let long_name = format!("{}.json", "k".repeat(235));
        assert_eq!(long_name.len(), 240);
        let key_path = base.join(&long_name);

        let created = PqDualKeypair::load_or_create(&key_path)
            .expect("240-byte destination basename must not trigger ENAMETOOLONG");
        assert_eq!(
            std::fs::metadata(&key_path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        // Only the final destination keyfile should exist (no leftover temp files).
        let entries: Vec<_> = std::fs::read_dir(&base)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0], std::ffi::OsStr::new(&long_name));

        let reloaded = PqDualKeypair::load_or_create(&key_path).unwrap();
        assert_eq!(reloaded.verifying_key(), created.verifying_key());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn pq_dual_keypair_load_or_create_rejects_unsafe_parent_dir_and_inode_mismatch() {
        use std::os::unix::fs::PermissionsExt as _;

        let mut uniq = [0u8; 8];
        SystemRandom::new().fill(&mut uniq).unwrap();
        let base = std::env::temp_dir().join(format!("noldor-parent-safe-{}", hex::encode(uniq)));
        std::fs::create_dir_all(&base).unwrap();

        // 1. Group-writable (0o775) non-sticky parent directory MUST be rejected.
        let group_dir = base.join("group-writable");
        std::fs::create_dir(&group_dir).unwrap();
        std::fs::set_permissions(&group_dir, std::fs::Permissions::from_mode(0o775)).unwrap();
        let err_group = PqDualKeypair::load_or_create(&group_dir.join("k.json")).unwrap_err();
        assert!(
            err_group.to_string().contains("unsafe parent directory"),
            "expected unsafe parent dir rejection for 0o775, got: {err_group}"
        );
        assert!(!group_dir.join("k.json").exists());

        // 2. World-writable non-sticky (0o777) parent directory MUST be rejected.
        let world_dir = base.join("world-writable");
        std::fs::create_dir(&world_dir).unwrap();
        std::fs::set_permissions(&world_dir, std::fs::Permissions::from_mode(0o777)).unwrap();
        let err_world = PqDualKeypair::load_or_create(&world_dir.join("k.json")).unwrap_err();
        assert!(
            err_world.to_string().contains("unsafe parent directory"),
            "expected unsafe parent dir rejection for 0o777, got: {err_world}"
        );
        assert!(!world_dir.join("k.json").exists());

        // 3. Sticky owned directory (0o1777) IS protected against non-owner replacement and succeeds.
        let sticky_dir = base.join("sticky-owned");
        std::fs::create_dir(&sticky_dir).unwrap();
        std::fs::set_permissions(&sticky_dir, std::fs::Permissions::from_mode(0o1777)).unwrap();
        let sticky_key = sticky_dir.join("k.json");
        let kp_sticky = PqDualKeypair::load_or_create(&sticky_key).unwrap();
        assert_eq!(
            std::fs::metadata(&sticky_key).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(
            PqDualKeypair::load_or_create(&sticky_key)
                .unwrap()
                .verifying_key(),
            kp_sticky.verifying_key()
        );

        // 4. If publication resolves destination to a DIFFERENT inode than the synced temp fd,
        //    `load_or_create` MUST fail closed and clean up the temporary file.
        let private_dir = base.join("inode-check");
        std::fs::create_dir(&private_dir).unwrap();
        std::fs::set_permissions(&private_dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        let decoy = private_dir.join("decoy.json");
        std::fs::write(&decoy, b"unrelated-inode").unwrap();
        let swapped_dst = private_dir.join("swapped.json");
        let err_swap = PqDualKeypair::load_or_create_with_linker(&swapped_dst, |_src, dst| {
            // Link the unrelated decoy inode instead of `src` and return Ok(()).
            std::fs::hard_link(&decoy, dst)
        })
        .unwrap_err();
        assert!(
            err_swap.to_string().contains("unexpected inode"),
            "expected inode mismatch error, got: {err_swap}"
        );
        // Temporary keypair file must be cleaned up (only `decoy.json` and `swapped.json` remain).
        let remaining: Vec<_> = std::fs::read_dir(&private_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert!(
            !remaining.iter().any(|name| name.starts_with(".noldor-kp-")),
            "temporary file must be unlinked on inode mismatch; remaining={remaining:?}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    #[ignore = "invoked in isolated child process by pq_dual_keypair_load_or_create_enforces_0600_under_restrictive_umask"]
    fn pq_dual_keypair_umask_subprocess_helper() {
        use std::os::unix::fs::PermissionsExt as _;

        let Some(key_path) = std::env::var_os("NOLDOR_TEST_UMASK_KEY_PATH") else {
            return;
        };
        let key_path = std::path::PathBuf::from(key_path);

        // Restrictive umask removing all owner/group/world bits (0o777): without explicit
        // `fchmod(fd, 0o600)` before writing, the created file would have mode 0o000 and
        // reload would fail with EACCES!
        // SAFETY: isolated single-threaded child process.
        let prev_umask = unsafe { libc::umask(0o777) };
        let created = PqDualKeypair::load_or_create(&key_path)
            .expect("load_or_create must enforce 0o600 via fchmod despite umask 0o777");
        let mode = std::fs::metadata(&key_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "published keyfile mode must be exact 0o600");
        let reloaded = PqDualKeypair::load_or_create(&key_path)
            .expect("published keyfile must remain readable on restart despite umask 0o777");
        assert_eq!(reloaded.verifying_key(), created.verifying_key());
        unsafe {
            libc::umask(prev_umask);
        }
    }

    #[cfg(unix)]
    #[test]
    fn pq_dual_keypair_load_or_create_enforces_0600_under_restrictive_umask() {
        use std::os::unix::fs::PermissionsExt as _;

        let mut uniq = [0u8; 8];
        SystemRandom::new().fill(&mut uniq).unwrap();
        let base = std::env::temp_dir().join(format!("noldor-umask-kp-{}", hex::encode(uniq)));
        std::fs::create_dir_all(&base).unwrap();
        std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o700)).unwrap();
        let key_path = base.join("umask-key.json");

        // 1. Verify `0o600` is enforced on the open fd BEFORE `write_fn` writes any bytes.
        let pre_write_path = base.join("pre-write-mode.json");
        let _ = PqDualKeypair::load_or_create_with_io_hooks(
            &pre_write_path,
            |kp, file| {
                let mode = file.metadata().unwrap().permissions().mode() & 0o777;
                assert_eq!(
                    mode, 0o600,
                    "temp keyfile fd must be 0o600 BEFORE writing any private-key bytes"
                );
                kp.write_pretty_to(file)
            },
            |f| f.sync_all(),
            |src, dst| std::fs::hard_link(src, dst),
            |p| std::fs::remove_file(p),
        )
        .unwrap();

        // 2. Run real `libc::umask(0o777)` in an isolated single-threaded child process so
        //    concurrent test threads in this process are never affected.
        let exe = std::env::current_exe().expect("resolve test binary path");
        let output = std::process::Command::new(exe)
            .args([
                "--exact",
                "pq::tests::pq_dual_keypair_umask_subprocess_helper",
                "--ignored",
                "--test-threads=1",
                "--nocapture",
            ])
            .env("NOLDOR_TEST_UMASK_KEY_PATH", &key_path)
            .output()
            .expect("spawn umask helper test subprocess");
        assert!(
            output.status.success(),
            "umask helper failed: stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            std::fs::metadata(&key_path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let _ = PqDualKeypair::load_or_create(&key_path).unwrap();

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn pq_dual_keypair_macos_extended_acl_rejected_on_load_and_cleared_on_create() {
        use std::os::unix::fs::PermissionsExt as _;
        use std::os::unix::io::AsRawFd as _;

        let mut uniq = [0u8; 8];
        SystemRandom::new().fill(&mut uniq).unwrap();
        let base = std::env::temp_dir().join(format!("noldor-acl-kp-{}", hex::encode(uniq)));
        std::fs::create_dir_all(&base).unwrap();
        std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o700)).unwrap();

        // Probe whether the temp filesystem supports macOS extended ACLs.
        let probe_file = base.join("acl-probe");
        std::fs::write(&probe_file, b"probe").unwrap();
        let probe_status = std::process::Command::new("/bin/chmod")
            .args(["+a", "everyone allow read"])
            .arg(&probe_file)
            .status()
            .expect("invoke /bin/chmod");
        if !probe_status.success() {
            let _ = std::fs::remove_dir_all(&base);
            return;
        }
        let _ = std::fs::remove_file(&probe_file);

        // 1. Existing 0o600 keypair with an extended macOS ACL MUST be rejected on load BEFORE
        //    reading private-key bytes, and succeeds again once cleared.
        let existing_key = base.join("existing-acl.json");
        let created = PqDualKeypair::load_or_create(&existing_key).unwrap();
        let add_acl = std::process::Command::new("/bin/chmod")
            .args(["+a", "everyone allow read"])
            .arg(&existing_key)
            .status()
            .expect("invoke /bin/chmod +a");
        assert!(add_acl.success(), "chmod +a must succeed on APFS temp file");
        // Mode bits remain strictly 0o600 despite the extended ACL granting `everyone allow read`!
        assert_eq!(
            std::fs::metadata(&existing_key)
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );

        let err_load = load_existing_keypair(&existing_key).unwrap_err();
        assert!(
            err_load.to_string().contains("extended macOS ACL"),
            "load_existing_keypair must reject extended macOS ACL, got: {err_load}"
        );
        let err_loc = PqDualKeypair::load_or_create(&existing_key).unwrap_err();
        assert!(
            err_loc.to_string().contains("extended macOS ACL"),
            "load_or_create must reject existing keypair with extended macOS ACL, got: {err_loc}"
        );

        // Explicitly clearing via `clear_and_verify_no_unsafe_acl_on_fd` removes the ACL cleanly.
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&existing_key)
            .unwrap();
        assert!(verify_no_unsafe_acl_on_fd(f.as_raw_fd(), &existing_key).is_err());
        clear_and_verify_no_unsafe_acl_on_fd(f.as_raw_fd(), &existing_key).unwrap();
        verify_no_unsafe_acl_on_fd(f.as_raw_fd(), &existing_key).unwrap();
        drop(f);
        assert_eq!(
            PqDualKeypair::load_or_create(&existing_key)
                .unwrap()
                .verifying_key(),
            created.verifying_key()
        );

        // Normal macOS `$TMPDIR` and freshly created `0o700` temp dirs MUST pass parent validation.
        let tmp_parent = std::env::temp_dir();
        open_and_verify_parent_dir_for_key_publication(&tmp_parent)
            .expect("normal macOS $TMPDIR must pass parent directory ACL validation");
        open_and_verify_parent_dir_for_key_publication(&base)
            .expect("fresh 0o700 temp directory must pass parent directory ACL validation");

        // 2. [R12-H1] Parent directory with an inheritable `file_inherit` extended ACL MUST be
        //    rejected BEFORE creating ANY named temporary key file (preventing the open-before-
        //    clear key-disclosure window on macOS).
        let inherit_dir = base.join("inherit-acl-dir");
        std::fs::create_dir(&inherit_dir).unwrap();
        std::fs::set_permissions(&inherit_dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        let add_dir_acl = std::process::Command::new("/bin/chmod")
            .args(["+a", "everyone allow read,file_inherit"])
            .arg(&inherit_dir)
            .status()
            .expect("invoke /bin/chmod +a file_inherit");
        assert!(add_dir_acl.success());

        // Control check: a plain newly created file in `inherit_dir` DOES inherit the extended ACL,
        // and `clear_and_verify_no_unsafe_acl_on_fd` still clears it cleanly as defense-in-depth.
        let plain_child = inherit_dir.join("plain-child");
        let plain_f = std::fs::File::create(&plain_child).unwrap();
        assert!(
            verify_no_unsafe_acl_on_fd(plain_f.as_raw_fd(), &plain_child).is_err(),
            "control check: plain file created in file_inherit dir must inherit extended ACL"
        );
        clear_and_verify_no_unsafe_acl_on_fd(plain_f.as_raw_fd(), &plain_child).unwrap();
        verify_no_unsafe_acl_on_fd(plain_f.as_raw_fd(), &plain_child).unwrap();
        drop(plain_f);
        std::fs::remove_file(&plain_child).unwrap();

        // Attempting to create a keypair in `inherit_dir` MUST fail closed BEFORE creating any
        // temporary file or invoking `write_fn`.
        let new_key = inherit_dir.join("created-clean.json");
        let err_create_hooks = PqDualKeypair::load_or_create_with_io_hooks(
            &new_key,
            |_kp, _file| panic!("write_fn must NEVER run when parent dir has an extended ACL"),
            |_f| panic!("sync_fn must NEVER run when parent dir has an extended ACL"),
            |_src, _dst| panic!("link_fn must NEVER run when parent dir has an extended ACL"),
            |_p| panic!("unlink_fn must NEVER run because no temp file may be created"),
        )
        .unwrap_err();
        assert!(
            format!("{err_create_hooks:#}").contains("extended macOS ACL"),
            "expected extended macOS ACL rejection on parent dir, got: {err_create_hooks:#}"
        );
        let err_create_pub = PqDualKeypair::load_or_create(&new_key).unwrap_err();
        assert!(
            format!("{err_create_pub:#}").contains("extended macOS ACL"),
            "expected extended macOS ACL rejection on parent dir, got: {err_create_pub:#}"
        );
        let remaining: Vec<_> = std::fs::read_dir(&inherit_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert!(
            remaining.is_empty(),
            "no temporary or destination key file may be created in ACL-bearing parent dir; found {remaining:?}"
        );

        // Once the directory ACL is stripped via `chmod -N`, creation succeeds cleanly.
        let strip_dir_acl = std::process::Command::new("/bin/chmod")
            .args(["-N"])
            .arg(&inherit_dir)
            .status()
            .expect("invoke /bin/chmod -N");
        assert!(strip_dir_acl.success());
        let created_clean = PqDualKeypair::load_or_create(&new_key).unwrap();
        let published_f = std::fs::File::open(&new_key).unwrap();
        verify_no_unsafe_acl_on_fd(published_f.as_raw_fd(), &new_key).unwrap();
        drop(published_f);
        assert_eq!(
            std::fs::metadata(&new_key).unwrap().permissions().mode() & 0o777,
            0o600
        );

        // 3. [R12-M2] Existing clean 0o600 keypair inside a parent directory carrying an extended
        //    macOS ACL MUST also be rejected by both `load_existing_keypair` and `load_or_create`.
        let add_dir_acl_again = std::process::Command::new("/bin/chmod")
            .args(["+a", "everyone allow read"])
            .arg(&inherit_dir)
            .status()
            .expect("invoke /bin/chmod +a on existing parent dir");
        assert!(add_dir_acl_again.success());
        let err_existing_dir_acl = load_existing_keypair(&new_key).unwrap_err();
        assert!(
            format!("{err_existing_dir_acl:#}").contains("extended macOS ACL"),
            "load_existing_keypair must reject parent dir with extended macOS ACL, got: {err_existing_dir_acl:#}"
        );
        let err_loc_dir_acl = PqDualKeypair::load_or_create(&new_key).unwrap_err();
        assert!(
            format!("{err_loc_dir_acl:#}").contains("extended macOS ACL"),
            "load_or_create existing path must reject parent dir with extended macOS ACL, got: {err_loc_dir_acl:#}"
        );

        let strip_dir_acl_final = std::process::Command::new("/bin/chmod")
            .args(["-N"])
            .arg(&inherit_dir)
            .status()
            .expect("invoke /bin/chmod -N");
        assert!(strip_dir_acl_final.success());
        assert_eq!(
            PqDualKeypair::load_or_create(&new_key)
                .unwrap()
                .verifying_key(),
            created_clean.verifying_key()
        );
        assert_eq!(
            load_existing_keypair(&new_key).unwrap().verifying_key(),
            created_clean.verifying_key()
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn pq_dual_keypair_existing_load_rejects_unsafe_parent_dir() {
        use std::os::unix::fs::PermissionsExt as _;

        let mut uniq = [0u8; 8];
        SystemRandom::new().fill(&mut uniq).unwrap();
        let base = std::env::temp_dir().join(format!("noldor-exist-parent-{}", hex::encode(uniq)));
        let dir = base.join("keys");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();

        let key_path = dir.join("identity.json");
        let created = PqDualKeypair::load_or_create(&key_path).unwrap();
        assert_eq!(
            std::fs::metadata(&key_path).unwrap().permissions().mode() & 0o777,
            0o600
        );

        // 1. Group-writable non-sticky (0o775) parent dir MUST be rejected on existing-file load
        //    even though `identity.json` itself remains strictly owner-owned 0o600.
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o775)).unwrap();
        let err_load_775 = load_existing_keypair(&key_path).unwrap_err();
        assert!(
            err_load_775.to_string().contains("unsafe parent directory"),
            "load_existing_keypair must reject 0o775 parent dir, got: {err_load_775}"
        );
        let err_loc_775 = PqDualKeypair::load_or_create(&key_path).unwrap_err();
        assert!(
            err_loc_775.to_string().contains("unsafe parent directory"),
            "load_or_create existing path must reject 0o775 parent dir, got: {err_loc_775}"
        );

        // 2. World-writable non-sticky (0o777) parent dir MUST also be rejected on existing load.
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o777)).unwrap();
        let err_load_777 = load_existing_keypair(&key_path).unwrap_err();
        assert!(
            err_load_777.to_string().contains("unsafe parent directory"),
            "load_existing_keypair must reject 0o777 parent dir, got: {err_load_777}"
        );
        let err_loc_777 = PqDualKeypair::load_or_create(&key_path).unwrap_err();
        assert!(
            err_loc_777.to_string().contains("unsafe parent directory"),
            "load_or_create existing path must reject 0o777 parent dir, got: {err_loc_777}"
        );

        // 3. Sticky owned parent dir (0o1777) succeeds cleanly on both load paths.
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o1777)).unwrap();
        assert_eq!(
            load_existing_keypair(&key_path).unwrap().verifying_key(),
            created.verifying_key()
        );
        assert_eq!(
            PqDualKeypair::load_or_create(&key_path)
                .unwrap()
                .verifying_key(),
            created.verifying_key()
        );

        // 4. Symlink parent dir MUST be rejected on both `load_existing_keypair` and `load_or_create`.
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        let sym_dir = base.join("sym-keys");
        std::os::unix::fs::symlink(&dir, &sym_dir).unwrap();
        assert!(
            load_existing_keypair(&sym_dir.join("identity.json")).is_err(),
            "load_existing_keypair must reject symlink parent directory"
        );
        assert!(
            PqDualKeypair::load_or_create(&sym_dir.join("identity.json")).is_err(),
            "load_or_create must reject symlink parent directory"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn pq_dual_keypair_load_or_create_rejects_moved_parent_dir_and_swapped_final_file() {
        use std::os::unix::fs::PermissionsExt as _;

        let mut uniq = [0u8; 8];
        SystemRandom::new().fill(&mut uniq).unwrap();
        let base = std::env::temp_dir().join(format!("noldor-moved-dir-{}", hex::encode(uniq)));
        std::fs::create_dir_all(&base).unwrap();
        std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o700)).unwrap();

        // 1. Creator-win path: parent directory is renamed away right before the final durability
        //    walk, which recreates an empty directory at `parent`. Even though both `dir_durable_fn`
        //    and `dir_sync_fn` succeed, final inode verification MUST detect the moved parent dir!
        let creator_dir = base.join("creator-dir");
        let creator_moved = base.join("creator-dir-moved");
        let creator_key = creator_dir.join("key.json");
        let call_num = std::cell::Cell::new(0usize);
        let err_moved_creator = PqDualKeypair::load_or_create_with_dir_and_io_hooks(
            &creator_key,
            |d| {
                let n = call_num.get();
                call_num.set(n + 1);
                if n == 1 {
                    std::fs::rename(d, &creator_moved).unwrap();
                }
                crate::summary::create_dir_all_private_durable(d)
            },
            |kp, f| kp.write_pretty_to(f),
            |f| f.sync_all(),
            |src, dst| std::fs::hard_link(src, dst),
            |p| std::fs::remove_file(p),
            sync_parent_dir_unix,
        )
        .unwrap_err();
        assert!(
            err_moved_creator
                .to_string()
                .contains("parent directory")
                && err_moved_creator.to_string().contains("moved or changed"),
            "creator path must fail closed when parent directory moved, got: {err_moved_creator}"
        );
        assert!(
            !creator_key.exists(),
            "recreated parent directory has no published key file at requested path"
        );

        // 2. Creator-win path: parent directory stays put, but final destination file is replaced
        //    with a different inode before completion. Final file inode verification MUST reject it!
        let swapped_dir = base.join("swapped-final-dir");
        std::fs::create_dir(&swapped_dir).unwrap();
        std::fs::set_permissions(&swapped_dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        let swapped_key = swapped_dir.join("key.json");
        let swapped_key_clone = swapped_key.clone();
        let err_swapped_file = PqDualKeypair::load_or_create_with_dir_and_io_hooks(
            &swapped_key,
            crate::summary::create_dir_all_private_durable,
            |kp, f| kp.write_pretty_to(f),
            |f| f.sync_all(),
            |src, dst| std::fs::hard_link(src, dst),
            |p| std::fs::remove_file(p),
            |dir| {
                // Swap destination to a brand-new inode after publication.
                let replacement = dir.join("replacement.json");
                std::fs::write(&replacement, b"{}").unwrap();
                std::fs::rename(&replacement, &swapped_key_clone).unwrap();
                sync_parent_dir_unix(dir)
            },
        )
        .unwrap_err();
        assert!(
            err_swapped_file
                .to_string()
                .contains("no longer resolves to expected inode"),
            "creator path must fail closed when final file inode changed, got: {err_swapped_file}"
        );

        // 3. Initial existing-file path: parent directory moved and recreated during durability sync.
        let exist_dir = base.join("exist-dir");
        let exist_moved = base.join("exist-dir-moved");
        let exist_key = exist_dir.join("key.json");
        let _exist_kp = PqDualKeypair::load_or_create(&exist_key).unwrap();
        let err_moved_exist = PqDualKeypair::load_or_create_with_dir_and_io_hooks(
            &exist_key,
            |d| {
                std::fs::rename(d, &exist_moved).unwrap();
                crate::summary::create_dir_all_private_durable(d)
            },
            |_kp, _f| panic!("existing path must not write"),
            |_f| panic!("existing path must not sync file"),
            |_src, _dst| panic!("existing path must not link"),
            |_p| panic!("existing path must not unlink"),
            sync_parent_dir_unix,
        )
        .unwrap_err();
        assert!(
            err_moved_exist.to_string().contains("moved or changed"),
            "existing path must fail closed when parent directory moved, got: {err_moved_exist}"
        );

        // 4. AlreadyExists race-loser path: parent directory moved and recreated during final sync.
        let race_dir = base.join("race-dir");
        let race_moved = base.join("race-dir-moved");
        std::fs::create_dir(&race_dir).unwrap();
        std::fs::set_permissions(&race_dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        let winner_key = race_dir.join("winner.json");
        let _winner_kp = PqDualKeypair::load_or_create(&winner_key).unwrap();
        let race_key = race_dir.join("race.json");
        let race_call = std::cell::Cell::new(0usize);
        let err_moved_race = PqDualKeypair::load_or_create_with_dir_and_io_hooks(
            &race_key,
            |d| {
                let n = race_call.get();
                race_call.set(n + 1);
                if n == 1 {
                    std::fs::rename(d, &race_moved).unwrap();
                }
                crate::summary::create_dir_all_private_durable(d)
            },
            |kp, f| kp.write_pretty_to(f),
            |f| f.sync_all(),
            |_src, dst| {
                std::fs::hard_link(&winner_key, dst)?;
                Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "simulated concurrent winner",
                ))
            },
            |tmp| std::fs::remove_file(tmp),
            sync_parent_dir_unix,
        )
        .unwrap_err();
        assert!(
            err_moved_race.to_string().contains("moved or changed"),
            "AlreadyExists race path must fail closed when parent directory moved, got: {err_moved_race}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn pq_dual_keypair_rejects_top_level_non_object_without_formatting_scalar_strings() {
        let sentinel_secret =
            "aabbccddeeff00112233445566778899deadbeefcafebabe1122334455667788";
        let quoted_secret = format!(r#""{sentinel_secret}""#);

        // Control check: default derived struct `Deserialize` DOES leak the entire quoted scalar
        // string into `serde_json::Error`'s heap-allocated message!
        #[derive(Debug, Deserialize)]
        struct PlainStructControl {
            #[allow(dead_code)]
            version: u8,
        }
        let control_err = serde_json::from_slice::<PlainStructControl>(quoted_secret.as_bytes())
            .unwrap_err()
            .to_string();
        assert!(
            control_err.contains(sentinel_secret),
            "control check: plain serde struct error must format unexpected top-level string"
        );

        // 1. Direct `serde_json::from_slice::<PqDualKeypair>` rejects all non-object JSON forms
        //    with a constant diagnostic and NEVER formats scalar string contents into the error.
        let non_object_inputs = [
            quoted_secret.clone(),
            format!("  \t\r\n\"{sentinel_secret}\"  "),
            format!(r#"["{sentinel_secret}"]"#),
            "123".to_string(),
            "-42".to_string(),
            "1.5".to_string(),
            "true".to_string(),
            "null".to_string(),
        ];
        for input in &non_object_inputs {
            let err = serde_json::from_slice::<PqDualKeypair>(input.as_bytes())
                .unwrap_err()
                .to_string();
            assert!(
                !err.contains(sentinel_secret),
                "direct PqDualKeypair deserialize must NEVER leak scalar string: {err}"
            );
            assert!(
                err.contains("expected PQ dual keypair JSON object"),
                "expected constant non-object diagnostic, got: {err}"
            );
        }

        // Owned `serde_json::Value::String` exercises `visit_string` (zeroizing the owned String).
        let err_owned_val =
            serde_json::from_value::<PqDualKeypair>(serde_json::Value::String(
                sentinel_secret.to_string(),
            ))
            .unwrap_err()
            .to_string();
        assert!(!err_owned_val.contains(sentinel_secret), "got: {err_owned_val}");
        assert!(
            err_owned_val.contains("expected PQ dual keypair JSON object"),
            "got: {err_owned_val}"
        );

        // 2. `parse_keypair_json_no_escapes` rejects non-object JSON (including quoted strings and
        //    whitespace-only / empty files) UP FRONT before invoking `serde_json::from_slice`.
        for input in [
            quoted_secret.as_bytes(),
            format!(" \t\r\n\"{sentinel_secret}\"").as_bytes(),
            format!(r#"["{sentinel_secret}"]"#).as_bytes(),
            b"123",
            b"   \n\t  ",
            b"",
        ] {
            let err = parse_keypair_json_no_escapes(input, Path::new("non-object.json"))
                .unwrap_err();
            let rendered = format!("{err:?}");
            assert!(
                !rendered.contains(sentinel_secret),
                "parse_keypair_json_no_escapes must NEVER leak scalar string: {rendered}"
            );
            assert!(
                err.to_string().contains("must be a top-level JSON object"),
                "expected top-level JSON object rejection, got: {err}"
            );
            assert!(
                err.source().is_none() && err.downcast_ref::<serde_json::Error>().is_none(),
                "must fail before serde_json runs with no attached serde_json::Error"
            );
        }

        // 3. End-to-end on Unix through `PqDualKeypair::load_or_create`.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;

            let mut uniq = [0u8; 8];
            SystemRandom::new().fill(&mut uniq).unwrap();
            let base =
                std::env::temp_dir().join(format!("noldor-nonobj-kp-{}", hex::encode(uniq)));
            std::fs::create_dir_all(&base).unwrap();
            std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o700)).unwrap();
            let bad_path = base.join("quoted-secret.json");
            std::fs::write(&bad_path, quoted_secret.as_bytes()).unwrap();
            std::fs::set_permissions(&bad_path, std::fs::Permissions::from_mode(0o600)).unwrap();

            let err_loc = PqDualKeypair::load_or_create(&bad_path).unwrap_err();
            assert!(!format!("{err_loc:?}").contains(sentinel_secret));
            assert!(err_loc.to_string().contains("must be a top-level JSON object"));
            assert!(err_loc.source().is_none());

            let _ = std::fs::remove_dir_all(&base);
        }

        // 4. Non-human-readable bincode round-trip still works cleanly via `deserialize_struct`.
        let kp = PqDualKeypair::generate().unwrap();
        let encoded = bincode::serialize(&kp).unwrap();
        let decoded: PqDualKeypair = bincode::deserialize(&encoded).unwrap();
        assert_eq!(decoded.verifying_key(), kp.verifying_key());
    }

    #[test]
    fn linux_network_fs_and_posix_acl_classifiers_fail_closed() {
        // [H1] Strict positive allowlist of local POSIX-permission-enforcing Linux filesystems
        // (including 32-bit sign-extended forms for magic numbers with bit 31 set).
        assert_eq!(linux_trusted_local_posix_fs_name(0x0000_EF53), Some("ext2/3/4"));
        assert_eq!(linux_trusted_local_posix_fs_name(0x0102_1994), Some("tmpfs"));
        assert_eq!(linux_trusted_local_posix_fs_name(0x5846_5342), Some("xfs"));
        assert_eq!(linux_trusted_local_posix_fs_name(0x9123_683E), Some("btrfs"));
        assert_eq!(
            linux_trusted_local_posix_fs_name(0xFFFF_FFFF_9123_683E),
            Some("btrfs")
        );
        assert_eq!(linux_trusted_local_posix_fs_name(0x2FC1_2FC1), Some("zfs"));
        assert_eq!(linux_trusted_local_posix_fs_name(0xF2F5_2010), Some("f2fs"));
        assert_eq!(
            linux_trusted_local_posix_fs_name(0xFFFF_FFFF_F2F5_2010),
            Some("f2fs")
        );
        assert_eq!(linux_trusted_local_posix_fs_name(0x8584_58F6), Some("ramfs"));
        assert_eq!(
            linux_trusted_local_posix_fs_name(0xFFFF_FFFF_8584_58F6),
            Some("ramfs")
        );
        assert_eq!(linux_trusted_local_posix_fs_name(0xCA45_1A4E), Some("bcachefs"));
        assert_eq!(
            linux_trusted_local_posix_fs_name(0xFFFF_FFFF_CA45_1A4E),
            Some("bcachefs")
        );
        assert_eq!(linux_trusted_local_posix_fs_name(0x0000_F15F), Some("ecryptfs"));
        assert_eq!(linux_trusted_local_posix_fs_name(0x3153_464A), Some("jfs"));
        assert_eq!(linux_trusted_local_posix_fs_name(0x5265_4973), Some("reiserfs"));

        // Fail closed on OverlayFS (which may overlay remote NFS/FUSE lower layers), FUSE/SSHFS,
        // NFS, CIFS/SMB/SMB2, VFAT/MSDOS, NTFS/NTFS3, 9P, virtiofs, and arbitrary unknown
        // filesystems.
        for rejected_magic in [
            0x794C_7630u64,        // OVERLAYFS_SUPER_MAGIC (may overlay remote NFS/FUSE lower layer)
            0xFFFF_FFFF_794C_7630, // sign-extended OVERLAYFS_SUPER_MAGIC
            0x6573_5546,           // FUSE_SUPER_MAGIC (SSHFS, etc.)
            0x0000_6969,           // NFS_SUPER_MAGIC
            0xFF53_4D42,           // CIFS_SUPER_MAGIC
            0xFFFF_FFFF_FF53_4D42, // sign-extended CIFS
            0xFE53_4D42,           // SMB2_SUPER_MAGIC
            0xFFFF_FFFF_FE53_4D42, // sign-extended SMB2
            0x0000_517B,           // SMB_SUPER_MAGIC
            0x0000_4D44,           // MSDOS / VFAT
            0x5346_544E,           // NTFS
            0x7366_746E,           // NTFS3
            0x0102_1997,           // V9FS (9P)
            0x6573_5543,           // virtiofs / FUSE ctl
            0xDEAD_BEEF,           // unknown
            0x0000_0000,           // zero/unknown
        ] {
            assert_eq!(
                linux_trusted_local_posix_fs_name(rejected_magic),
                None,
                "magic 0x{rejected_magic:x} must fail closed"
            );
        }

        // Helper to encode Linux `posix_acl_xattr_header` + entries in little-endian
        // (`__le32`/`__le16`, matching Linux's `posix_acl_xattr.h` wire ABI on all architectures).
        fn encode_posix_acl(version: u32, entries: &[(u16, u16, u32)]) -> Vec<u8> {
            let mut out = Vec::with_capacity(4 + entries.len() * 8);
            out.extend_from_slice(&version.to_le_bytes());
            for &(tag, perm, id) in entries {
                out.extend_from_slice(&tag.to_le_bytes());
                out.extend_from_slice(&perm.to_le_bytes());
                out.extend_from_slice(&id.to_le_bytes());
            }
            out
        }

        const ACL_USER_OBJ: u16 = 0x01;
        const ACL_USER: u16 = 0x02;
        const ACL_GROUP_OBJ: u16 = 0x04;
        const ACL_GROUP: u16 = 0x08;
        const ACL_MASK: u16 = 0x10;
        const ACL_OTHER: u16 = 0x20;

        // Read/exec-only non-owner ACL entries on an ancestor are safe.
        let safe_ro = encode_posix_acl(
            2,
            &[
                (ACL_USER_OBJ, 0o7, u32::MAX),
                (ACL_USER, 0o5, 1001),
                (ACL_GROUP_OBJ, 0o5, u32::MAX),
                (ACL_MASK, 0o5, u32::MAX),
                (ACL_OTHER, 0o5, u32::MAX),
            ],
        );
        assert!(!linux_posix_acl_grants_non_owner_write(&safe_ro));

        // Write bit masked off by `ACL_MASK = r-x` is not effective write.
        let masked_write = encode_posix_acl(
            2,
            &[
                (ACL_USER_OBJ, 0o7, u32::MAX),
                (ACL_USER, 0o7, 1001),
                (ACL_MASK, 0o5, u32::MAX),
                (ACL_OTHER, 0o0, u32::MAX),
            ],
        );
        assert!(!linux_posix_acl_grants_non_owner_write(&masked_write));

        // Effective write granted to named user, group, or other MUST fail closed.
        let unsafe_user_write = encode_posix_acl(
            2,
            &[
                (ACL_USER_OBJ, 0o7, u32::MAX),
                (ACL_USER, 0o7, 1001),
                (ACL_MASK, 0o7, u32::MAX),
                (ACL_OTHER, 0o5, u32::MAX),
            ],
        );
        assert!(linux_posix_acl_grants_non_owner_write(&unsafe_user_write));

        let unsafe_group_write = encode_posix_acl(
            2,
            &[
                (ACL_USER_OBJ, 0o7, u32::MAX),
                (ACL_GROUP, 0o6, 42),
                (ACL_MASK, 0o6, u32::MAX),
                (ACL_OTHER, 0o0, u32::MAX),
            ],
        );
        assert!(linux_posix_acl_grants_non_owner_write(&unsafe_group_write));

        let unsafe_other_write = encode_posix_acl(
            2,
            &[
                (ACL_USER_OBJ, 0o7, u32::MAX),
                (ACL_GROUP_OBJ, 0o5, u32::MAX),
                (ACL_OTHER, 0o7, u32::MAX),
            ],
        );
        assert!(linux_posix_acl_grants_non_owner_write(&unsafe_other_write));

        // Malformed payload, wrong version, and unknown tag all fail closed.
        assert!(linux_posix_acl_grants_non_owner_write(&[]));
        assert!(linux_posix_acl_grants_non_owner_write(&[2, 0, 0, 0, 1, 2]));
        assert!(linux_posix_acl_grants_non_owner_write(&encode_posix_acl(
            99,
            &[(ACL_USER_OBJ, 0o7, u32::MAX)]
        )));
        assert!(linux_posix_acl_grants_non_owner_write(&encode_posix_acl(
            2,
            &[(0x99, 0o0, 0)]
        )));

        // Explicit little-endian wire ABI checks (independent of host endianness):
        // 1. Valid little-endian read-only ACL bytes are accepted as non-writable.
        let raw_le_ro: &[u8] = &[
            0x02, 0x00, 0x00, 0x00, // a_version = 2 (__le32)
            0x01, 0x00, 0x07, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, // ACL_USER_OBJ rwx
            0x20, 0x00, 0x05, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, // ACL_OTHER r-x
        ];
        assert!(!linux_posix_acl_grants_non_owner_write(raw_le_ro));

        // 2. Valid little-endian ACL granting ACL_OTHER write fails closed.
        let raw_le_other_w: &[u8] = &[
            0x02, 0x00, 0x00, 0x00, // a_version = 2 (__le32)
            0x01, 0x00, 0x07, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, // ACL_USER_OBJ rwx
            0x20, 0x00, 0x02, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, // ACL_OTHER -w-
        ];
        assert!(linux_posix_acl_grants_non_owner_write(raw_le_other_w));

        // 3. Big-endian encoded header/entries fail closed.
        let raw_be_ro: &[u8] = &[
            0x00, 0x00, 0x00, 0x02, // big-endian 2 != little-endian 2
            0x00, 0x01, 0x00, 0x07, 0xFF, 0xFF, 0xFF, 0xFF,
            0x00, 0x20, 0x00, 0x05, 0xFF, 0xFF, 0xFF, 0xFF,
        ];
        assert!(linux_posix_acl_grants_non_owner_write(raw_be_ro));
    }

    #[cfg(unix)]
    #[test]
    fn pq_dual_keypair_walks_and_verifies_every_ancestor_component() {
        use std::os::unix::fs::PermissionsExt as _;

        let mut uniq = [0u8; 8];
        SystemRandom::new().fill(&mut uniq).unwrap();
        let tag = hex::encode(uniq);

        // 1. Live macOS/Unix check: BOTH `$TMPDIR` (`/var/folders/...`) and `/tmp/<subdir>`
        //    traverse root-owned OS symlinks (`/var -> private/var`, `/tmp -> private/tmp`) and
        //    MUST pass full root-anchored ancestor verification.
        let tmp_sub = Path::new("/tmp").join(format!("noldor-anc-tmp-{tag}"));
        std::fs::create_dir(&tmp_sub).unwrap();
        std::fs::set_permissions(&tmp_sub, std::fs::Permissions::from_mode(0o700)).unwrap();
        let tmp_key = tmp_sub.join("key.json");
        let kp_tmp = PqDualKeypair::load_or_create(&tmp_key)
            .expect("/tmp/<subdir> must succeed through trusted root symlink /tmp -> private/tmp");
        assert_eq!(
            load_existing_keypair(&tmp_key).unwrap().verifying_key(),
            kp_tmp.verifying_key()
        );
        let _ = std::fs::remove_dir_all(&tmp_sub);

        let base = std::env::temp_dir().join(format!("noldor-anc-walk-{tag}"));
        let ancestor = base.join("ancestor");
        let leaf = ancestor.join("leaf-0700");
        std::fs::create_dir_all(&leaf).unwrap();
        std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o700)).unwrap();
        std::fs::set_permissions(&ancestor, std::fs::Permissions::from_mode(0o700)).unwrap();
        std::fs::set_permissions(&leaf, std::fs::Permissions::from_mode(0o700)).unwrap();

        let key_path = leaf.join("identity.json");
        let created = PqDualKeypair::load_or_create(&key_path).unwrap();

        // 2. Group-writable (`0o775`) and world-writable non-sticky (`0o777`) STRICT ANCESTOR above
        //    a strict `0o700` parent dir MUST be rejected on BOTH load and create paths.
        for bad_mode in [0o775u32, 0o777u32] {
            std::fs::set_permissions(&ancestor, std::fs::Permissions::from_mode(bad_mode)).unwrap();
            let err_load = load_existing_keypair(&key_path).unwrap_err();
            assert!(
                format!("{err_load:#}").contains("unsafe ancestor directory"),
                "load_existing_keypair must reject {bad_mode:04o} ancestor, got: {err_load:#}"
            );
            let err_loc = PqDualKeypair::load_or_create(&key_path).unwrap_err();
            assert!(
                format!("{err_loc:#}").contains("unsafe ancestor directory"),
                "load_or_create existing path must reject {bad_mode:04o} ancestor, got: {err_loc:#}"
            );
            let fresh_key = leaf.join(format!("fresh-{bad_mode:o}.json"));
            let err_create = PqDualKeypair::load_or_create(&fresh_key).unwrap_err();
            assert!(
                format!("{err_create:#}").contains("unsafe ancestor directory"),
                "load_or_create create path must reject {bad_mode:04o} ancestor, got: {err_create:#}"
            );
            assert!(!fresh_key.exists());
        }

        // 3. Sticky owned ancestor (`0o1777`) protects child directory entries and succeeds.
        std::fs::set_permissions(&ancestor, std::fs::Permissions::from_mode(0o1777)).unwrap();
        assert_eq!(
            load_existing_keypair(&key_path).unwrap().verifying_key(),
            created.verifying_key()
        );
        std::fs::set_permissions(&ancestor, std::fs::Permissions::from_mode(0o700)).unwrap();

        // 4. Intermediate ancestor symlink owned by `euid` inside a protected dir:
        //    - pointing to a safe dir SUCCEEDS;
        //    - pointing through an unsafe `0o777` dir FAILS CLOSED;
        //    - symlink loop exceeding depth 16 FAILS CLOSED;
        //    - final parent symlink (even with trailing `/.`) ALWAYS FAILS CLOSED.
        let safe_link = base.join("safe-anc-link");
        std::os::unix::fs::symlink(&ancestor, &safe_link).unwrap();
        assert_eq!(
            load_existing_keypair(&safe_link.join("leaf-0700").join("identity.json"))
                .unwrap()
                .verifying_key(),
            created.verifying_key()
        );

        let evil_parent = base.join("evil-777");
        let evil_leaf = evil_parent.join("leaf");
        std::fs::create_dir_all(&evil_leaf).unwrap();
        std::fs::set_permissions(&evil_leaf, std::fs::Permissions::from_mode(0o700)).unwrap();
        std::fs::set_permissions(&evil_parent, std::fs::Permissions::from_mode(0o777)).unwrap();
        let link_to_evil = base.join("link-to-evil");
        std::os::unix::fs::symlink(&evil_parent, &link_to_evil).unwrap();
        let err_evil_link =
            open_and_verify_parent_dir_for_key_publication(&link_to_evil.join("leaf")).unwrap_err();
        assert!(
            format!("{err_evil_link:#}").contains("unsafe ancestor directory"),
            "symlink target traversing 0o777 ancestor must fail closed, got: {err_evil_link:#}"
        );

        let loop_a = base.join("loop-a");
        let loop_b = base.join("loop-b");
        std::os::unix::fs::symlink(&loop_b, &loop_a).unwrap();
        std::os::unix::fs::symlink(&loop_a, &loop_b).unwrap();
        let err_loop =
            open_and_verify_parent_dir_for_key_publication(&loop_a.join("leaf")).unwrap_err();
        assert!(
            format!("{err_loop:#}").contains("too many ancestor symlinks"),
            "ancestor symlink loop must fail closed at bounded depth 16, got: {err_loop:#}"
        );

        let final_sym = base.join("final-sym");
        std::os::unix::fs::symlink(&leaf, &final_sym).unwrap();
        assert!(open_and_verify_parent_dir_for_key_publication(&final_sym).is_err());
        assert!(open_and_verify_parent_dir_for_key_publication(&final_sym.join(".")).is_err());

        // 5. macOS-specific ancestor ACL checks:
        //    - `everyone deny delete` (standard on `/Users/<user>`) is ALLOWED on strict ancestor
        //      but REJECTED on the final parent directory;
        //    - `everyone allow read` is ALLOWED on strict ancestor;
        //    - `everyone allow add_subdirectory` / `delete_child` is REJECTED on strict ancestor!
        #[cfg(target_os = "macos")]
        {
            let probe_status = std::process::Command::new("/bin/chmod")
                .args(["+a", "everyone deny delete"])
                .arg(&ancestor)
                .status()
                .expect("invoke /bin/chmod +a deny delete");
            if probe_status.success() {
                open_and_verify_parent_dir_for_key_publication(&leaf)
                    .expect("strict ancestor with pure DENY ACE (like /Users/<user>) must pass");
                assert!(
                    open_and_verify_parent_dir_for_key_publication(&ancestor).is_err(),
                    "final parent dir itself must still reject even DENY extended ACL"
                );
                assert!(
                    std::process::Command::new("/bin/chmod")
                        .args(["-N"])
                        .arg(&ancestor)
                        .status()
                        .unwrap()
                        .success()
                );

                // Read-only ALLOW ACE on ancestor is tolerated.
                assert!(
                    std::process::Command::new("/bin/chmod")
                        .args(["+a", "everyone allow read"])
                        .arg(&ancestor)
                        .status()
                        .unwrap()
                        .success()
                );
                open_and_verify_parent_dir_for_key_publication(&leaf)
                    .expect("strict ancestor with read-only ALLOW ACE must pass");
                assert!(
                    std::process::Command::new("/bin/chmod")
                        .args(["-N"])
                        .arg(&ancestor)
                        .status()
                        .unwrap()
                        .success()
                );

                // Write-granting ALLOW ACE on ancestor MUST be rejected!
                assert!(
                    std::process::Command::new("/bin/chmod")
                        .args(["+a", "everyone allow add_subdirectory,delete_child"])
                        .arg(&ancestor)
                        .status()
                        .unwrap()
                        .success()
                );
                let err_anc_acl =
                    open_and_verify_parent_dir_for_key_publication(&leaf).unwrap_err();
                assert!(
                    format!("{err_anc_acl:#}").contains("write-granting extended macOS ACL"),
                    "ancestor with write-granting ALLOW ACL must fail closed, got: {err_anc_acl:#}"
                );
                assert!(load_existing_keypair(&key_path).is_err());
                assert!(PqDualKeypair::load_or_create(&key_path).is_err());
                assert!(
                    std::process::Command::new("/bin/chmod")
                        .args(["-N"])
                        .arg(&ancestor)
                        .status()
                        .unwrap()
                        .success()
                );
            }
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn pq_dual_keypair_retains_keyfile_fd_through_final_inode_verification() {
        use std::ffi::CString;
        use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};

        fn process_holds_open_fd_for_inode(target_dev: u64, target_ino: u64) -> bool {
            let fd_dir = if Path::new("/dev/fd").is_dir() {
                Path::new("/dev/fd")
            } else {
                Path::new("/proc/self/fd")
            };
            let Ok(entries) = std::fs::read_dir(fd_dir) else {
                return false;
            };
            for entry in entries.flatten() {
                let Ok(name) = entry.file_name().into_string() else {
                    continue;
                };
                let Ok(fd) = name.parse::<libc::c_int>() else {
                    continue;
                };
                if let Ok(st) = fstat_unix(fd)
                    && (st.st_mode & libc::S_IFMT) == libc::S_IFREG
                    && st.st_dev as u64 == target_dev
                    && st.st_ino as u64 == target_ino
                {
                    return true;
                }
            }
            false
        }

        let mut uniq = [0u8; 8];
        SystemRandom::new().fill(&mut uniq).unwrap();
        let base = std::env::temp_dir().join(format!("noldor-held-fd-{}", hex::encode(uniq)));
        let dir = base.join("keys");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o700)).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();

        // 1. Creator-win path: keyfile fd MUST remain open across `dir_sync_fn` (after temp unlink).
        let creator_key = dir.join("creator.json");
        let creator_key_check = creator_key.clone();
        let saw_open_creator = std::cell::Cell::new(false);
        let kp_creator = PqDualKeypair::load_or_create_with_dir_and_io_hooks(
            &creator_key,
            crate::summary::create_dir_all_private_durable,
            |kp, f| kp.write_pretty_to(f),
            |f| f.sync_all(),
            |src, dst| std::fs::hard_link(src, dst),
            |tmp| std::fs::remove_file(tmp),
            |parent| {
                let meta = std::fs::symlink_metadata(&creator_key_check).unwrap();
                saw_open_creator.set(process_holds_open_fd_for_inode(meta.dev(), meta.ino()));
                sync_parent_dir_unix(parent)
            },
        )
        .unwrap();
        assert!(
            saw_open_creator.get(),
            "creator-win path must hold validated keyfile fd open across dir_sync_fn"
        );

        // 2. Existing-file path: keyfile fd MUST remain open across `dir_sync_fn`.
        let saw_open_existing = std::cell::Cell::new(false);
        let creator_key_check2 = creator_key.clone();
        let kp_existing = PqDualKeypair::load_or_create_with_dir_and_io_hooks(
            &creator_key,
            crate::summary::create_dir_all_private_durable,
            |_kp, _f| panic!("existing path must not write"),
            |_f| panic!("existing path must not sync file"),
            |_s, _d| panic!("existing path must not link"),
            |_t| panic!("existing path must not unlink"),
            |parent| {
                let meta = std::fs::symlink_metadata(&creator_key_check2).unwrap();
                saw_open_existing.set(process_holds_open_fd_for_inode(meta.dev(), meta.ino()));
                sync_parent_dir_unix(parent)
            },
        )
        .unwrap();
        assert_eq!(kp_existing.verifying_key(), kp_creator.verifying_key());
        assert!(
            saw_open_existing.get(),
            "existing-file path must hold validated keyfile fd open across dir_sync_fn"
        );

        // 3. `AlreadyExists` race-loser path: loaded winning keyfile fd MUST remain open across `dir_sync_fn`.
        let race_key = dir.join("race.json");
        let race_key_check = race_key.clone();
        let saw_open_race = std::cell::Cell::new(false);
        let kp_race = PqDualKeypair::load_or_create_with_dir_and_io_hooks(
            &race_key,
            crate::summary::create_dir_all_private_durable,
            |kp, f| kp.write_pretty_to(f),
            |f| f.sync_all(),
            |_src, dst| {
                std::fs::hard_link(&creator_key, dst)?;
                Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "simulated concurrent winner",
                ))
            },
            |tmp| std::fs::remove_file(tmp),
            |parent| {
                let meta = std::fs::symlink_metadata(&race_key_check).unwrap();
                saw_open_race.set(process_holds_open_fd_for_inode(meta.dev(), meta.ino()));
                sync_parent_dir_unix(parent)
            },
        )
        .unwrap();
        assert_eq!(kp_race.verifying_key(), kp_creator.verifying_key());
        assert!(
            saw_open_race.get(),
            "AlreadyExists race-loser path must hold validated keyfile fd open across dir_sync_fn"
        );

        // 4. Direct check on `verify_final_resolved_parent_and_file_inodes`: while `held_file` is
        //    kept open, unlinking and recreating `creator.json` MUST fail closed (cannot match
        //    inode AND `st_nlink == 0`), and making an ancestor `0o777` before final verification
        //    also fails closed.
        let parent_fd = open_and_verify_parent_dir_for_key_publication(&dir).unwrap();
        let held_file = std::fs::File::open(&creator_key).unwrap();
        let fname = CString::new("creator.json").unwrap();
        verify_final_resolved_parent_and_file_inodes(
            &parent_fd,
            &dir,
            &held_file,
            &fname,
            &creator_key,
        )
        .expect("matching retained parent and held keyfile must pass final verification");

        // Making ancestor `base` world-writable before final verification MUST fail closed.
        std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o777)).unwrap();
        let err_anc = verify_final_resolved_parent_and_file_inodes(
            &parent_fd,
            &dir,
            &held_file,
            &fname,
            &creator_key,
        )
        .unwrap_err();
        assert!(
            format!("{err_anc:#}").contains("unsafe ancestor directory"),
            "final verification must re-walk ancestors, got: {err_anc:#}"
        );
        std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o700)).unwrap();

        // Unlinking & recreating while `held_file` stays open MUST fail closed.
        std::fs::remove_file(&creator_key).unwrap();
        std::fs::remove_file(&race_key).unwrap();
        std::fs::write(&creator_key, b"{}").unwrap();
        let err_unlinked = verify_final_resolved_parent_and_file_inodes(
            &parent_fd,
            &dir,
            &held_file,
            &fname,
            &creator_key,
        )
        .unwrap_err();
        assert!(
            err_unlinked
                .to_string()
                .contains("no longer resolves to expected inode"),
            "unlinked+recreated file must fail closed while held fd stays open, got: {err_unlinked}"
        );
        drop(held_file);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn pq_dual_keypair_public_key_slots_deserialize_into_zeroizing_strings() {
        // [L6] Compile-time proof that BOTH public-key slots on `PqDualKeypairRepr` are
        // `ZeroizingString` (satisfying `ZeroizeOnDrop`) from deserialization onward.
        fn assert_zeroizing_slot(_slot: &ZeroizingString) {}

        let kp = PqDualKeypair::generate().unwrap();
        let json = kp.to_pretty_json_zeroizing().unwrap();
        let repr: PqDualKeypairRepr = serde_json::from_slice(&json).unwrap();
        assert_zeroizing_slot(&repr.mldsa87_sk_hex);
        assert_zeroizing_slot(&repr.mldsa87_pk_hex);
        assert_zeroizing_slot(&repr.slhdsa_sha2_256f_sk_hex);
        assert_zeroizing_slot(&repr.slhdsa_sha2_256f_pk_hex);

        // Misplaced private-key hex in either public-key field with a missing required field MUST
        // deserialize into `ZeroizingString` (wiped immediately on unwind/drop) and fail cleanly
        // without leaking the sentinel secret into errors.
        let sentinel_secret =
            "deadbeefcafebabe00112233445566778899aabbccddeeff0123456789abcdef";
        for malformed in [
            format!(r#"{{"version":1,"mldsa87_pk_hex":"{sentinel_secret}"}}"#),
            format!(r#"{{"version":1,"slhdsa_sha2_256f_pk_hex":"{sentinel_secret}"}}"#),
            format!(
                r#"{{"version":1,"mldsa87_pk_hex":"{sentinel_secret}","slhdsa_sha2_256f_pk_hex":"{sentinel_secret}"}}"#
            ),
        ] {
            let err_repr = serde_json::from_str::<PqDualKeypairRepr>(&malformed)
                .err()
                .expect("missing required fields must fail PqDualKeypairRepr deserialize");
            assert!(!err_repr.to_string().contains(sentinel_secret));
            let err_parse = parse_keypair_json_no_escapes(
                malformed.as_bytes(),
                Path::new("misplaced-pk.json"),
            )
            .unwrap_err();
            assert!(!format!("{err_parse:?}").contains(sentinel_secret));
        }

        // Truncated bincode sequence (`visit_seq`) after parsing `mldsa87_pk_hex` also fails cleanly.
        let encoded = bincode::serialize(&kp).unwrap();
        let truncated = &encoded[..encoded.len() / 2];
        assert!(bincode::deserialize::<PqDualKeypairRepr>(truncated).is_err());
    }

    #[test]
    fn macos_mount_statfs_validation_and_live_local_mount_checks() {
        let p = Path::new("/Volumes/test/key.json");

        // [H2] Trusted local POSIX macOS filesystems with MNT_LOCAL and without MNT_IGNORE_OWNERSHIP.
        for ok_fs in ["apfs", "hfs", "devfs", "tmpfs", "zfs"] {
            validate_macos_mount_statfs(MACOS_MNT_LOCAL, ok_fs, p)
                .unwrap_or_else(|e| panic!("expected {ok_fs} local mount to pass: {e}"));
        }

        // Reject MNT_IGNORE_OWNERSHIP even on local APFS/HFS volumes.
        for fs in ["apfs", "hfs"] {
            let err = validate_macos_mount_statfs(
                MACOS_MNT_LOCAL | MACOS_MNT_IGNORE_OWNERSHIP,
                fs,
                p,
            )
            .unwrap_err();
            assert!(
                err.to_string().contains("MNT_IGNORE_OWNERSHIP"),
                "expected MNT_IGNORE_OWNERSHIP error for {fs}, got: {err}"
            );
        }

        // Reject non-local mounts (MNT_LOCAL unset) even if f_fstypename looks POSIX.
        let err_nonlocal = validate_macos_mount_statfs(0, "apfs", p).unwrap_err();
        assert!(
            err_nonlocal.to_string().contains("MNT_LOCAL"),
            "expected MNT_LOCAL error, got: {err_nonlocal}"
        );

        // Reject non-POSIX, network, and FUSE filesystem types even if MNT_LOCAL is set.
        for bad_fs in [
            "msdos", "exfat", "EXFAT", "ntfs", "udf", "cd9660", "webdav", "smbfs", "nfs", "afpfs",
            "macfuse", "MACFUSE", "osxfuse", "fusefs", "fuse-t", "lifs", "devicefs", "autofs", "",
            "   ",
        ] {
            assert!(
                validate_macos_mount_statfs(MACOS_MNT_LOCAL, bad_fs, p).is_err(),
                "macOS filesystem {bad_fs:?} must be rejected"
            );
        }

        // Live verification on host Unix `$TMPDIR` and `/tmp`: mount + ACL validation and full
        // `PqDualKeypair::load_or_create` round-trip succeed cleanly.
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd as _;

            let mut uniq = [0u8; 8];
            SystemRandom::new().fill(&mut uniq).unwrap();
            let suffix = hex::encode(uniq);

            for (label, root) in [
                ("temp_dir", std::env::temp_dir()),
                ("slash_tmp", std::path::PathBuf::from("/tmp")),
            ] {
                if !root.is_dir() {
                    continue;
                }
                let root_fd = std::fs::File::open(&root).unwrap();
                verify_trusted_local_mount_on_fd(root_fd.as_raw_fd(), &root)
                    .unwrap_or_else(|e| panic!("{label} ({}) must pass trusted mount check: {e}", root.display()));
                verify_no_unsafe_ancestor_acl_on_fd(root_fd.as_raw_fd(), &root)
                    .unwrap_or_else(|e| panic!("{label} ({}) must pass ancestor check: {e}", root.display()));

                let dir = root.join(format!("noldor-r14-mnt-{label}-{suffix}"));
                let key_path = dir.join("nested").join("key.json");
                let created = PqDualKeypair::load_or_create(&key_path).unwrap_or_else(|e| {
                    panic!("{label} ({}) load_or_create failed: {e:#}", key_path.display())
                });
                let key_file = std::fs::File::open(&key_path).unwrap();
                verify_no_unsafe_acl_on_fd(key_file.as_raw_fd(), &key_path).unwrap();
                clear_and_verify_no_unsafe_acl_on_fd(key_file.as_raw_fd(), &key_path).unwrap();
                let reloaded = PqDualKeypair::load_or_create(&key_path).unwrap();
                assert_eq!(reloaded.verifying_key(), created.verifying_key());
                let _ = std::fs::remove_dir_all(&dir);
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn pq_dual_keypair_load_or_create_validates_ancestors_before_mkdirat() {
        use std::os::unix::fs::PermissionsExt as _;

        let mut uniq = [0u8; 8];
        SystemRandom::new().fill(&mut uniq).unwrap();
        let base = std::env::temp_dir().join(format!("noldor-r14-m1-{}", hex::encode(uniq)));
        std::fs::create_dir_all(&base).unwrap();
        std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o700)).unwrap();

        let trusted = base.join("trusted");
        let untrusted = base.join("untrusted");
        std::fs::create_dir(&trusted).unwrap();
        std::fs::create_dir(&untrusted).unwrap();
        std::fs::set_permissions(&trusted, std::fs::Permissions::from_mode(0o700)).unwrap();
        std::fs::set_permissions(&untrusted, std::fs::Permissions::from_mode(0o777)).unwrap();

        // 1. Missing nested dirs under a world-writable non-sticky ancestor MUST fail BEFORE
        //    creating any missing component.
        let bad_sub1 = untrusted.join("should-not-exist-1");
        let err1 = PqDualKeypair::load_or_create(&bad_sub1.join("sub2").join("key.json"))
            .unwrap_err();
        assert!(
            format!("{err1:#}").contains("unsafe ancestor directory"),
            "expected unsafe ancestor error, got: {err1:#}"
        );
        assert!(
            !bad_sub1.exists(),
            "missing dir must NEVER be created under untrusted ancestor"
        );

        // 2. Intermediate symlink inside an untrusted ancestor pointing into a trusted directory
        //    MUST be rejected BEFORE following the symlink or creating any directory at target.
        let sym_in_untrusted = untrusted.join("sym-to-trusted");
        std::os::unix::fs::symlink(&trusted, &sym_in_untrusted).unwrap();
        let escaped_leaf = trusted.join("escaped-leaf");
        let err2 = PqDualKeypair::load_or_create(
            &sym_in_untrusted.join("escaped-leaf").join("key.json"),
        )
        .unwrap_err();
        assert!(
            format!("{err2:#}").contains("unsafe ancestor directory"),
            "expected unsafe ancestor error before symlink follow, got: {err2:#}"
        );
        assert!(
            !escaped_leaf.exists(),
            "symlink inside untrusted ancestor must NEVER cause directory creation at target"
        );

        // 3. Intermediate symlink inside a trusted ancestor pointing into an untrusted directory
        //    MUST fail closed BEFORE creating missing child directories inside the target.
        let sym_to_untrusted = trusted.join("sym-to-untrusted");
        std::os::unix::fs::symlink(&untrusted, &sym_to_untrusted).unwrap();
        let untrusted_leaf = untrusted.join("leaf-via-sym");
        let err3 = PqDualKeypair::load_or_create(
            &sym_to_untrusted.join("leaf-via-sym").join("key.json"),
        )
        .unwrap_err();
        assert!(
            format!("{err3:#}").contains("unsafe ancestor directory"),
            "expected unsafe target ancestor error, got: {err3:#}"
        );
        assert!(
            !untrusted_leaf.exists(),
            "missing dir must NEVER be created through symlink targeting untrusted ancestor"
        );

        // 4. Dangling symlink as final parent directory MUST fail closed without creating target.
        let dangling_target = trusted.join("dangling-target");
        let dangling_sym = trusted.join("dangling-parent");
        std::os::unix::fs::symlink(&dangling_target, &dangling_sym).unwrap();
        let err4 = PqDualKeypair::load_or_create(&dangling_sym.join("key.json")).unwrap_err();
        assert!(
            format!("{err4:#}").contains("symlinked parent directory"),
            "expected symlinked parent rejection, got: {err4:#}"
        );
        assert!(
            !dangling_target.exists(),
            "dangling final parent symlink must NEVER create its target"
        );

        // 5. Missing directory followed by `..` traversal MUST fail without creating the dir.
        let before_dotdot = trusted.join("missing-before-dotdot");
        let err5 = PqDualKeypair::load_or_create(
            &before_dotdot.join("..").join("sibling").join("key.json"),
        )
        .unwrap_err();
        assert!(
            format!("{err5:#}").contains("before '..' traversal"),
            "expected '..' creation guard error, got: {err5:#}"
        );
        assert!(
            !before_dotdot.exists(),
            "missing component before '..' must NEVER be created"
        );

        // 6. Valid missing nested hierarchy under trusted ancestor creates every dir with 0o700.
        let ok_a = trusted.join("a");
        let ok_b = ok_a.join("b");
        let ok_c = ok_b.join("c");
        let ok_key = ok_c.join("dual.json");
        let kp = PqDualKeypair::load_or_create(&ok_key).unwrap();
        for d in [&ok_a, &ok_b, &ok_c] {
            assert_eq!(std::fs::metadata(d).unwrap().permissions().mode() & 0o7777, 0o700);
        }
        assert_eq!(
            PqDualKeypair::load_or_create(&ok_key).unwrap().verifying_key(),
            kp.verifying_key()
        );

        std::fs::set_permissions(&untrusted, std::fs::Permissions::from_mode(0o700)).unwrap();
        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn split_keypair_parent_and_name_and_load_or_create_reject_directory_only_paths() {
        use std::os::unix::fs::PermissionsExt as _;

        // [L1] Reject empty paths and all directory-only path endings before touching the FS.
        for bad in [
            "",
            "/",
            "///",
            ".",
            "..",
            "/tmp/dir/key.json/",
            "/tmp/dir/key.json//",
            "/tmp/dir/key.json/.",
            "/tmp/dir/key.json/..",
            "key.json/",
            "key.json/.",
            "key.json/..",
        ] {
            assert!(
                split_keypair_parent_and_name(Path::new(bad)).is_err(),
                "directory-only/empty key path {bad:?} must be rejected"
            );
        }

        // Valid regular filenames (including leading/trailing/interior dots) are accepted.
        for (good, exp_name) in [
            ("key.json", "key.json"),
            ("/tmp/dir/key.json", "key.json"),
            ("/tmp/dir/.hidden", ".hidden"),
            ("/tmp/dir/a..b", "a..b"),
            ("/tmp/dir/foo.", "foo."),
        ] {
            let (_parent, cname) = split_keypair_parent_and_name(Path::new(good)).unwrap();
            assert_eq!(cname.to_str().unwrap(), exp_name);
        }

        // End-to-end: `load_or_create` with trailing `/` or `/.` under an absent parent MUST fail
        // immediately without creating the parent directory or any regular file!
        let mut uniq = [0u8; 8];
        SystemRandom::new().fill(&mut uniq).unwrap();
        let base = std::env::temp_dir().join(format!("noldor-r14-l1-{}", hex::encode(uniq)));
        std::fs::create_dir_all(&base).unwrap();
        std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o700)).unwrap();

        let absent_parent = base.join("never-created");
        for suffix in ["key.json/", "key.json/.", "key.json/.."] {
            let bad_path = std::path::PathBuf::from(format!("{}/{suffix}", absent_parent.display()));
            let err = PqDualKeypair::load_or_create(&bad_path).unwrap_err();
            assert!(
                err.to_string().contains("refers to a directory"),
                "expected directory-only path rejection for {}, got: {err}",
                bad_path.display()
            );
            assert!(
                !absent_parent.exists(),
                "invalid path {} must fail before creating parent dir",
                bad_path.display()
            );
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn hybrid_pq_base_ot_recv_future_zeroizes_blocks_on_cancel_and_transfers_on_consume() {
        // [M3] Verify ZeroizeBlockVec wipes block bytes in place and transfers ownership with
        // zero extra copy upon consumption (`into_inner`).
        assert!(std::mem::needs_drop::<ZeroizeBlockVec>());
        assert!(std::mem::needs_drop::<ZeroizeOtReceiverOutput>());

        let mut zb = ZeroizeBlockVec::new(vec![Block::new([0xAAu8; 16]), Block::new([0x55u8; 16])]);
        zb.zeroize_in_place();
        assert_eq!(zb.0[0], Block::ZERO);
        assert_eq!(zb.0[1], Block::ZERO);
        drop(zb);

        let orig = vec![Block::new([0x12u8; 16]), Block::new([0x34u8; 16])];
        let orig_ptr = orig.as_ptr();
        let wrapped = ZeroizeBlockVec::new(orig);
        let unwrapped = wrapped.into_inner();
        assert_eq!(unwrapped.as_ptr(), orig_ptr);
        assert_eq!(unwrapped, vec![Block::new([0x12u8; 16]), Block::new([0x34u8; 16])]);

        // Direct channel tests:
        // 1. `try_recv()` when pending returns `Ok(None)` without invalidating the future;
        //    subsequent send + `try_recv()` delivers the exact blocks.
        let (tx, inner) = new_output::<ZeroizeOtReceiverOutput>();
        let mut fut = HybridPqBaseOtRecvFuture { inner };
        assert!(fut.try_recv().unwrap().is_none());
        let expected_blocks = vec![Block::new([0x77u8; 16]), Block::new([0x88u8; 16])];
        tx.send(ZeroizeOtReceiverOutput {
            id: TransferId::default(),
            msgs: ZeroizeBlockVec::new(expected_blocks.clone()),
        });
        let got = fut.try_recv().unwrap().expect("output must be ready");
        assert_eq!(got.msgs, expected_blocks);

        // 2. Dropping receiver before send AND dropping receiver after send without polling both
        //    cleanly drop the `ZeroizeOtReceiverOutput` (triggering `ZeroizeBlockVec::drop`).
        let (tx_pre, inner_pre) = new_output::<ZeroizeOtReceiverOutput>();
        drop(HybridPqBaseOtRecvFuture { inner: inner_pre });
        tx_pre.send(ZeroizeOtReceiverOutput {
            id: TransferId::default(),
            msgs: ZeroizeBlockVec::new(vec![Block::new([0xCCu8; 16]); 4]),
        });

        let (tx_post, inner_post) = new_output::<ZeroizeOtReceiverOutput>();
        let fut_post = HybridPqBaseOtRecvFuture { inner: inner_post };
        tx_post.send(ZeroizeOtReceiverOutput {
            id: TransferId::default(),
            msgs: ZeroizeBlockVec::new(vec![Block::new([0xDDu8; 16]); 4]),
        });
        drop(fut_post);

        // 3. End-to-end through `HybridPqBaseOtSender` / `HybridPqBaseOtReceiver`: canceling
        //    queued receive futures before and after flush leaves subsequent batches intact.
        let (mut sender_ctx, mut receiver_ctx) = test_st_context(8);
        let mut sender = HybridPqBaseOtSender::default();
        let mut receiver = HybridPqBaseOtReceiver::default();
        let mut rng = StdRng::seed_from_u64(4242);

        let msgs0: Vec<[Block; 2]> = (0..4)
            .map(|_| [Block::new(rng.random()), Block::new(rng.random())])
            .collect();
        let msgs1: Vec<[Block; 2]> = (0..4)
            .map(|_| [Block::new(rng.random()), Block::new(rng.random())])
            .collect();
        let msgs2: Vec<[Block; 2]> = (0..4)
            .map(|_| [Block::new(rng.random()), Block::new(rng.random())])
            .collect();
        let choices0 = [true, false, true, false];
        let choices1 = [false, true, false, true];
        let choices2 = [true, true, false, false];

        let ((), r_out2) = futures::join!(
            async {
                sender.alloc(12).unwrap();
                let s0 = sender.queue_send_ot(&msgs0).unwrap();
                let s1 = sender.queue_send_ot(&msgs1).unwrap();
                let s2 = sender.queue_send_ot(&msgs2).unwrap();
                sender.flush(&mut sender_ctx).await.unwrap();
                let _ = s0.await.unwrap();
                let _ = s1.await.unwrap();
                let _ = s2.await.unwrap();
            },
            async {
                receiver.alloc(12).unwrap();
                let r0 = receiver.queue_recv_ot(&choices0).unwrap();
                let r1 = receiver.queue_recv_ot(&choices1).unwrap();
                let r2 = receiver.queue_recv_ot(&choices2).unwrap();
                // Cancel batch 0 BEFORE flush delivers blocks.
                drop(r0);
                receiver.flush(&mut receiver_ctx).await.unwrap();
                // Cancel batch 1 AFTER flush delivered blocks, before consuming.
                drop(r1);
                // Consume batch 2 normally.
                r2.await.unwrap()
            }
        );

        assert_eq!(r_out2.msgs.len(), 4);
        for i in 0..4 {
            let expected = if choices2[i] { msgs2[i][1] } else { msgs2[i][0] };
            assert_eq!(r_out2.msgs[i], expected);
        }
    }

    #[test]
    fn pq_dual_keypair_deserialize_guards_decoded_pk_arrays_through_validation() {
        // [L4] Compile-time proof that `decode_hex_fixed_zeroizing` returns a heap-pinned
        // `Box<Zeroizing<[u8; N]>>` and wipes its bytes cleanly on `zeroize()`.
        fn assert_zeroizing_box_arr<const N: usize>(_v: &Box<Zeroizing<[u8; N]>>) {}

        let hex32 = "a5".repeat(32);
        let mut decoded32 = decode_hex_fixed_zeroizing::<32>(&hex32).unwrap();
        assert_zeroizing_box_arr(&decoded32);
        assert_eq!(decoded32.as_slice(), &[0xa5u8; 32]);
        decoded32.zeroize();
        assert_eq!(decoded32.as_slice(), &[0u8; 32]);

        assert!(decode_hex_fixed_zeroizing::<32>("AA").is_err());
        assert!(decode_hex_fixed_zeroizing::<32>(&"A5".repeat(32)).is_err());

        // Valid round-trip preserves exact verifying key.
        let kp = PqDualKeypair::generate().unwrap();
        let json = kp.to_pretty_json_zeroizing().unwrap();
        let parsed: PqDualKeypair = serde_json::from_slice(&json).unwrap();
        assert_eq!(parsed.verifying_key(), kp.verifying_key());

        // Mismatched ML-DSA-87 PK slot containing expected-length sentinel bytes MUST fail cleanly
        // without leaking the sentinel into the error message.
        let mut val: serde_json::Value = serde_json::from_slice(&json).unwrap();
        let fake_mldsa_pk = "de".repeat(MLDSA87_PK_LEN);
        val["mldsa87_pk_hex"] = serde_json::Value::String(fake_mldsa_pk.clone());
        let bad_mldsa_json = serde_json::to_vec(&val).unwrap();
        let err_mldsa = serde_json::from_slice::<PqDualKeypair>(&bad_mldsa_json)
            .unwrap_err()
            .to_string();
        assert!(
            err_mldsa.contains("ML-DSA-87 public key does not match"),
            "unexpected error: {err_mldsa}"
        );
        assert!(!err_mldsa.contains(&fake_mldsa_pk[..32]));

        // Mismatched SLH-DSA PK slot containing expected-length sentinel bytes MUST fail cleanly
        // without leaking the sentinel into the error message.
        let mut val2: serde_json::Value = serde_json::from_slice(&json).unwrap();
        let fake_slh_pk = "be".repeat(SLHDSA_SHA2_256F_PK_LEN);
        val2["slhdsa_sha2_256f_pk_hex"] = serde_json::Value::String(fake_slh_pk.clone());
        let bad_slh_json = serde_json::to_vec(&val2).unwrap();
        let err_slh = serde_json::from_slice::<PqDualKeypair>(&bad_slh_json)
            .unwrap_err()
            .to_string();
        assert!(
            err_slh.contains("SLH-DSA-SHA2-256f public key does not match"),
            "unexpected error: {err_slh}"
        );
        assert!(!err_slh.contains(&fake_slh_pk[..32]));
    }

    #[cfg(unix)]
    #[test]
    fn open_just_created_dir_recovers_mode_0000_without_touching_preexisting_or_symlinks() {
        use std::ffi::CString;
        use std::os::unix::fs::PermissionsExt as _;
        use std::os::unix::io::{AsRawFd as _, FromRawFd as _};

        let mut uniq = [0u8; 8];
        SystemRandom::new().fill(&mut uniq).unwrap();
        let base = std::env::temp_dir().join(format!("noldor-dir-mode000-{}", hex::encode(uniq)));
        std::fs::create_dir_all(&base).unwrap();
        std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o700)).unwrap();

        // SAFETY: `geteuid()` has no preconditions.
        let euid = unsafe { libc::geteuid() };
        let c_base = CString::new(base.as_os_str().as_encoded_bytes()).unwrap();
        let parent_fd = unsafe {
            libc::open(
                c_base.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
            )
        };
        assert!(parent_fd >= 0);
        // SAFETY: `parent_fd` was just returned by `open`.
        let parent_file = unsafe { std::fs::File::from_raw_fd(parent_fd) };

        // 1. Create a mode-0000 directory directly via `mkdirat` (simulating umask 0o777 without
        //    mutating process-wide umask).
        let child_name = c"mode000-dir";
        let child_path = base.join("mode000-dir");
        assert_eq!(
            unsafe { libc::mkdirat(parent_file.as_raw_fd(), child_name.as_ptr(), 0o000) },
            0
        );
        let orig_st = fstatat_nofollow_unix(parent_file.as_raw_fd(), child_name).unwrap();
        assert_eq!(orig_st.st_mode & 0o777, 0o000);

        // 2. Pre-existing mode-0000 directory (`created_by_us == false`) MUST NOT be chmod'd
        //    (fails with EACCES when unprivileged).
        if euid != 0 {
            let err = open_dir_after_mkdirat(
                parent_file.as_raw_fd(),
                child_name,
                &child_path,
                euid,
                false,
            )
            .unwrap_err();
            let io_err = err
                .chain()
                .find_map(|cause| cause.downcast_ref::<io::Error>());
            assert_eq!(
                io_err.and_then(|e| e.raw_os_error()),
                Some(libc::EACCES),
                "expected EACCES for pre-existing mode-0000 dir, got {err:#}"
            );
            let still_000 = fstatat_nofollow_unix(parent_file.as_raw_fd(), child_name).unwrap();
            assert_eq!(still_000.st_mode & 0o777, 0o000);
        }

        // 3. Just-created mode-0000 directory (`created_by_us == true`) recovers to mode 0o700 and
        //    returns a readable fd for the EXACT same `(st_dev, st_ino)`.
        let recovered =
            open_dir_after_mkdirat(parent_file.as_raw_fd(), child_name, &child_path, euid, true)
                .expect("just-created mode-0000 directory must recover cleanly");
        let rec_st = fstat_unix(recovered.as_raw_fd()).unwrap();
        assert_eq!((rec_st.st_dev, rec_st.st_ino), (orig_st.st_dev, orig_st.st_ino));
        assert_eq!(rec_st.st_mode & 0o777, 0o700);
        drop(recovered);

        // 4. Symlink to a mode-0000 directory MUST fail closed even with `created_by_us == true`
        //    and MUST leave the symlink target's mode untouched.
        let target_name = c"sym-target";
        assert_eq!(
            unsafe { libc::mkdirat(parent_file.as_raw_fd(), target_name.as_ptr(), 0o000) },
            0
        );
        std::os::unix::fs::symlink(base.join("sym-target"), base.join("sym-link")).unwrap();
        assert!(
            open_dir_after_mkdirat(
                parent_file.as_raw_fd(),
                c"sym-link",
                &base.join("sym-link"),
                euid,
                true,
            )
            .is_err(),
            "symlink must be rejected even when created_by_us == true"
        );
        assert!(
            bootstrap_mode_0700_on_just_created_dir(
                parent_file.as_raw_fd(),
                c"sym-link",
                &base.join("sym-link"),
                euid,
            )
            .is_err(),
            "bootstrap helper must refuse symlinks"
        );
        let target_st = fstatat_nofollow_unix(parent_file.as_raw_fd(), target_name).unwrap();
        assert_eq!(
            target_st.st_mode & 0o777,
            0o000,
            "symlink target mode must remain untouched"
        );
        // Restore mode so cleanup can remove it cleanly.
        let _ = std::fs::set_permissions(
            base.join("sym-target"),
            std::fs::Permissions::from_mode(0o700),
        );

        // 5. Mode-0000 regular file MUST fail closed even when passed to bootstrap helper.
        let reg_path = base.join("mode000-file");
        std::fs::write(&reg_path, b"x").unwrap();
        std::fs::set_permissions(&reg_path, std::fs::Permissions::from_mode(0o000)).unwrap();
        assert!(
            bootstrap_mode_0700_on_just_created_dir(
                parent_file.as_raw_fd(),
                c"mode000-file",
                &reg_path,
                euid,
            )
            .is_err(),
            "bootstrap helper must refuse regular files"
        );
        let reg_st = fstatat_nofollow_unix(parent_file.as_raw_fd(), c"mode000-file").unwrap();
        assert_eq!(
            reg_st.st_mode & 0o777,
            0o000,
            "regular file mode must remain untouched"
        );

        let _ = std::fs::set_permissions(&reg_path, std::fs::Permissions::from_mode(0o600));
        drop(parent_file);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    #[ignore = "invoked in isolated child process by pq_dual_keypair_creates_missing_parent_dirs_under_restrictive_umask"]
    fn pq_dual_keypair_missing_parent_dirs_umask_subprocess_helper() {
        use std::os::unix::fs::PermissionsExt as _;

        let Some(key_path) = std::env::var_os("NOLDOR_TEST_UMASK_NESTED_KEY_PATH") else {
            return;
        };
        let key_path = std::path::PathBuf::from(key_path);
        let parent_b = key_path.parent().unwrap();
        let parent_a = parent_b.parent().unwrap();

        // Restrictive umask `0o777` causes `mkdirat(..., 0o700)` to create mode-`0000` directories
        // when no inherited default ACL is present. `load_or_create` MUST bootstrap `0o700` on each
        // newly created directory, publish the key at `0o600`, and remain reloadable after umask
        // restoration.
        // SAFETY: isolated single-threaded child process.
        let prev_umask = unsafe { libc::umask(0o777) };
        let created = PqDualKeypair::load_or_create(&key_path)
            .expect("load_or_create must create missing nested dirs and keyfile despite umask 0o777");
        assert_eq!(
            std::fs::metadata(parent_a).unwrap().permissions().mode() & 0o777,
            0o700,
            "first newly created ancestor dir must have exact mode 0o700"
        );
        assert_eq!(
            std::fs::metadata(parent_b).unwrap().permissions().mode() & 0o777,
            0o700,
            "final newly created parent dir must have exact mode 0o700"
        );
        assert_eq!(
            std::fs::metadata(&key_path).unwrap().permissions().mode() & 0o777,
            0o600,
            "published keyfile must have exact mode 0o600"
        );
        // SAFETY: restore original umask before reload check.
        unsafe {
            libc::umask(prev_umask);
        }
        let reloaded = PqDualKeypair::load_or_create(&key_path)
            .expect("keypair in newly created dirs must remain loadable after restoring umask");
        assert_eq!(reloaded.verifying_key(), created.verifying_key());
    }

    #[cfg(unix)]
    #[test]
    fn pq_dual_keypair_creates_missing_parent_dirs_under_restrictive_umask() {
        use std::os::unix::fs::PermissionsExt as _;

        let mut uniq = [0u8; 8];
        SystemRandom::new().fill(&mut uniq).unwrap();
        let base =
            std::env::temp_dir().join(format!("noldor-umask-nested-dirs-{}", hex::encode(uniq)));
        std::fs::create_dir_all(&base).unwrap();
        std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o700)).unwrap();
        let nested_a = base.join("nested-a");
        let nested_b = nested_a.join("nested-b");
        let key_path = nested_b.join("umask-key.json");

        let exe = std::env::current_exe().expect("resolve test binary path");
        let output = std::process::Command::new(exe)
            .args([
                "--exact",
                "pq::tests::pq_dual_keypair_missing_parent_dirs_umask_subprocess_helper",
                "--ignored",
                "--test-threads=1",
                "--nocapture",
            ])
            .env("NOLDOR_TEST_UMASK_NESTED_KEY_PATH", &key_path)
            .output()
            .expect("spawn nested-dir umask helper test subprocess");
        assert!(
            output.status.success(),
            "nested-dir umask helper failed: stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            std::fs::metadata(&nested_a).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            std::fs::metadata(&nested_b).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            std::fs::metadata(&key_path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let _ = PqDualKeypair::load_or_create(&key_path).unwrap();

        let _ = std::fs::remove_dir_all(&base);
    }
}
