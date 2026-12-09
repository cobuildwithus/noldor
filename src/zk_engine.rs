//! Dual-QuickSilver + MASCOT Authenticated OLE-GHASH engine for `noldor` (Approach A),
//! upgraded to full **NSA CNSA 2.0 + Post-Quantum Base OT** (`TLS_AES_256_GCM_SHA384` +
//! `X25519MLKEM768` 64-byte `Z` + `ML-KEM-1024` hybrid base OT, with backward-compatible
//! `TLS_AES_128_GCM_SHA256` support).
//!
//! # Architecture
//! - **Persistent Post-Quantum Dual-Ferret RCOT Pool (`BorrowedRcot<T>`, `DualFerretClient`, `DualFerretServer`):**
//!   - Uses `HybridPqBaseOtSender` / `HybridPqBaseOtReceiver` (`ML-KEM-1024` FIPS 203 + Chou-Orlandi)
//!     -> `kos` -> `ferret`.
//!   - **QS-1 (`V` = ZK-Prover, `P` = ZK-Verifier):**
//!     - TLS Prover / Client (`P`) holds `qs1_sender` with `delta_p: Delta`.
//!     - TLS Verifier / Server (`V`) holds `qs1_receiver`.
//!   - **QS-2 (`P` = ZK-Prover, `V` = ZK-Verifier) & MASCOT OLE:**
//!     - TLS Verifier / Server (`V`) holds `qs2_sender` with `delta_v: Delta`.
//!     - TLS Prover / Client (`P`) holds `qs2_receiver`.
//!
//! - **Incremental Per-Connection QS-1 (`Qs1ServerState` / `Qs1ClientState`):**
//!   - `init_connection_with_suite` (or `init_connection`) runs **once per TLS 1.3 connection**
//!     (even across 1,000 turns):
//!     - **CNSA 2.0 (`HandshakeParams::Sha384`):** 22 `sha384_compress_circuit()` calls from private
//!       64-byte (`X25519MLKEM768`) or 32-byte `Z`, publicly decoding & asserting
//!       `s_hs_traffic == expected_s_hs_traffic` (48B), plus `aes256_ks_circuit()` -> `Array<U8, 240>`
//!       and `aes256_post_ks_circuit(rk, 0^16) -> H`.
//!     - **AES-128 / SHA-256 (`HandshakeParams::Sha256`):** 22 SHA-256 compressions (23 if 64-byte `Z`),
//!       publicly decoding & asserting `s_hs_traffic == expected_s_hs_traffic` (32B), plus
//!       `AES128_KS` -> `Array<U8, 176>` and `AES128_POST_KS(rk, 0^16) -> H`.
//!     - Keeps the QS-1 VM, `round_keys`, `client_iv_0_ref`, and `h_auth` alive across all turns!
//!   - `prove_record0` / `verify_record0` runs on Turn 1, Turn 2, ..., Turn N on the **same** QS-1 VM
//!     (**0 SHA-384/SHA-256 compressions and 0 AES key-schedule calls on Turns 2..N**):
//!     - Step A: QS-1 computes `nonce = client_iv_0 ^ seq_be12` (0 AND gates), `E_K(J_0)` (private),
//!       `KS_i` for `i in 0..m` (`C_pub_i = KS_i ^ M_pub_i` decoded for public blocks; `KS_i` decoded
//!       for secret blocks), commits private `H^2..H^{m+2}` + `r_mask` (0 AND gates), proves
//!       `H^2 = H*H, ..., H^{m+2} = H^{m+1}*H` via `gf128_quad_prove`/`gf128_quad_verify`, and
//!       computes authenticated `t_pub`.
//!     - Step B (if `k = secret_block_indices.len() > 0`): lightweight QS-2 proves every secret byte
//!       satisfies `0x20 <= b <= 0x7E` (no `\r`, `\n`, `\0`, control chars, `0x7F`, or `>= 0x80`),
//!       binds `C_secret_t = M_secret_t ^ KS_t` with 0 AND gates, and (optionally via
//!       `prove_record0_with_nullifier` / `verify_record0_with_nullifier`) proves a zero-leak
//!       in-ZK JWT anti-Sybil nullifier hash on the exact same committed `secret_ref` wires.
//!     - Step C (if `k > 0`): MASCOT `tau = 3` Authenticated OLE-GHASH draws `3 * 128 * k` fresh
//!       RCOTs from `qs2_sender`/`qs2_receiver` and yields the verified 16-byte GCM tag `T_0`.
//!       (If `k == 0`, `V` opens `t_pub` with its VOLE MAC directly — skipping QS-2 & OLE!)
//!   - Optional Step D (`prove_plaintext_record` / `verify_plaintext_record`) reuses the same
//!     persistent QS-1 VM to prove non-secret body records (`--strict-body-zk`).

use std::{
    array::from_fn,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use anyhow::{Context as AnyhowContext, Result, anyhow, bail};
use async_trait::async_trait;
use mpz_circuits::{AES128_KS, AES128_POST_KS, Circuit, CircuitBuilder, circuits::xor};
use mpz_common::{Context, Flush};
use mpz_core::{Block, bitvec::BitVec};
use mpz_hash::sha256::Sha256 as MpcSha256;
use mpz_memory_core::{
    Array, DecodeFutureTyped, FromRaw, MemoryExt, Slice, ToRaw, Vector, ViewExt,
    binary::{Binary, U8, U32},
    correlated::{Delta, Mac},
};
use mpz_ot::{
    ferret, kos,
    rcot::{RCOTReceiver, RCOTReceiverOutput, RCOTSender, RCOTSenderOutput},
};
use mpz_vm_core::{Call, CallableExt, Execute, Vm};
use mpz_zk::{Prover as ZkProver, Verifier as ZkVerifier};
use rand::RngExt;
use serde::{Deserialize, Serialize};
use serio::{SinkExt, stream::IoStreamExt};
use subtle::ConstantTimeEq;
use zeroize::{Zeroize, Zeroizing};

use crate::{
    cnsa2_circuits::{
        SHA384_IV_BYTES, aes256_ks_circuit, aes256_post_ks_circuit,
        precompute_derived_early_sha384_hmac_states, sha384_compress_circuit,
    },
    jwt_nullifier::{JwtNullifierSpec, queue_qs2_jwt_nullifier, validate_jwt_nullifier_spec},
    pq::{HybridPqBaseOtReceiver, HybridPqBaseOtSender},
    tls13::{
        CONTENT_APPLICATION_DATA, EMPTY_SHA256, EMPTY_SHA384, MAX_TLS_PLAINTEXT, RawRecord,
        aes128_ecb_block, aes256_ecb_block, derive_all_native_secrets_384,
        derive_all_native_secrets_z, gcm_j0, gcm_nonce, hkdf_label_msg,
        precompute_derived_early_hmac_states, tls13_gcm_len_block, tls13_record_aad_block,
    },
    types::Record0Layout,
    vole_ghash::{
        AuthElemProver, AuthElemVerifier, Gf128QuadProof, MASCOT_TAU, MascotOleCheckChallenge,
        MascotOleCheckResp, MascotOleP1Msg, MascotOleV1Msg, MascotOleV2Msg, bytes_to_ghash_block,
        compute_t_pub_prover, compute_t_pub_verifier, gf128_quad_prove, gf128_quad_verify,
        ghash_block_to_bytes, ghash_mul_bytes, keys_to_ghash_vole, macs_to_ghash_vole,
        mascot_ole_prover_finish, mascot_ole_prover_prepare_check, mascot_ole_prover_round1,
        mascot_ole_prover_verify_check, mascot_ole_verifier_check, mascot_ole_verifier_round1,
        mascot_ole_verifier_round2, zeroize_block,
    },
};

const IPAD: [u8; 64] = [0x36; 64];
const OPAD: [u8; 64] = [0x5c; 64];

const GF128_QUAD_CHALLENGE_DOMAIN: &[u8] = b"noldor/gf128-quad-challenge-v1";
const MASCOT_OLE_SID_DOMAIN: &[u8] = b"noldor/mascot-ole-sid-v1";

/// Maximum QS-1 RCOTs allowed per `prewarm` / `prewarm_sequential` call.
pub const MAX_PREWARM_QS1_COTS: usize = 20_000_000;
/// Maximum QS-2 RCOTs allowed per `prewarm` / `prewarm_sequential` call.
pub const MAX_PREWARM_QS2_COTS: usize = 5_000_000;
/// Cumulative AES-GCM blocks ceiling per persistent QS-1 VM (~130 MB RAM bound).
pub const MAX_QS1_BLOCKS_PER_CONN: usize = 65_536;
/// Conservative AES-GCM per-key record sequence limit ($2^{24}$ records).
pub const MAX_AEAD_RECORDS_PER_KEY: u64 = 1u64 << 24;

#[inline]
fn zeroize_delta(d: &mut Delta) {
    // SAFETY: `Delta` is a `Copy` POD wrapper around `Block([u8; 16])`;
    // `write_volatile` + compiler fence prevents dead-store elimination in `Drop`.
    unsafe {
        std::ptr::write_volatile(d, Delta::new(Block::ZERO));
    }
    std::sync::atomic::compiler_fence(Ordering::SeqCst);
}

struct ZeroizeAuthProver(AuthElemProver);

impl Drop for ZeroizeAuthProver {
    fn drop(&mut self) {
        zeroize_block(&mut self.0.val);
        zeroize_block(&mut self.0.mac);
    }
}

struct ZeroizeAuthVerifier(AuthElemVerifier);

impl Drop for ZeroizeAuthVerifier {
    fn drop(&mut self) {
        zeroize_block(&mut self.0.key);
    }
}

struct ZeroizeAuthProverVec(Vec<AuthElemProver>);

impl Drop for ZeroizeAuthProverVec {
    fn drop(&mut self) {
        for elem in &mut self.0 {
            zeroize_block(&mut elem.val);
            zeroize_block(&mut elem.mac);
        }
        self.0.clear();
    }
}

struct ZeroizeAuthVerifierVec(Vec<AuthElemVerifier>);

impl Drop for ZeroizeAuthVerifierVec {
    fn drop(&mut self) {
        for elem in &mut self.0 {
            zeroize_block(&mut elem.key);
        }
        self.0.clear();
    }
}

struct ZeroizeQuadProverVec(Vec<(AuthElemProver, AuthElemProver, AuthElemProver)>);

impl Drop for ZeroizeQuadProverVec {
    fn drop(&mut self) {
        for (x, y, z) in &mut self.0 {
            zeroize_block(&mut x.val);
            zeroize_block(&mut x.mac);
            zeroize_block(&mut y.val);
            zeroize_block(&mut y.mac);
            zeroize_block(&mut z.val);
            zeroize_block(&mut z.mac);
        }
        self.0.clear();
    }
}

struct ZeroizeQuadVerifierVec(Vec<(AuthElemVerifier, AuthElemVerifier, AuthElemVerifier)>);

impl Drop for ZeroizeQuadVerifierVec {
    fn drop(&mut self) {
        for (x, y, z) in &mut self.0 {
            zeroize_block(&mut x.key);
            zeroize_block(&mut y.key);
            zeroize_block(&mut z.key);
        }
        self.0.clear();
    }
}

struct ZeroizeBlockVec(Vec<Block>);

impl Drop for ZeroizeBlockVec {
    fn drop(&mut self) {
        for blk in &mut self.0 {
            zeroize_block(blk);
        }
        self.0.clear();
    }
}

/// Derives the post-commitment degree-2 QuickSilver transcript seed binding the TLS 1.3
/// handshake transcript `h_ch_sf`, session `sid`, `record_seq`, and fresh post-commitment
/// verifier challenge `quad_challenge`.
fn derive_quad_transcript_seed(
    h_ch_sf: &[u8],
    sid: &[u8; 32],
    record_seq: u64,
    quad_challenge: &[u8; 32],
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(GF128_QUAD_CHALLENGE_DOMAIN);
    hasher.update(h_ch_sf);
    hasher.update(sid);
    hasher.update(&record_seq.to_be_bytes());
    hasher.update(quad_challenge);
    *hasher.finalize().as_bytes()
}

/// Derives a connection- and turn-unique MASCOT OLE session ID by mixing `h_ch_sf` and
/// `record_seq` into `sid`.
fn derive_mascot_ole_sid(h_ch_sf: &[u8], sid: &[u8; 32], record_seq: u64) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(MASCOT_OLE_SID_DOMAIN);
    hasher.update(h_ch_sf);
    hasher.update(sid);
    hasher.update(&record_seq.to_be_bytes());
    *hasher.finalize().as_bytes()
}

/// RAII guard that permanently poisons a `DualFerret` pool if an OT/ZK phase returns an error
/// or is cancelled mid-flight, unless explicitly disarmed upon clean completion.
struct PoisonGuard {
    poisoned: Arc<AtomicBool>,
    armed: bool,
}

impl PoisonGuard {
    fn new(poisoned: &Arc<AtomicBool>) -> Self {
        Self {
            poisoned: poisoned.clone(),
            armed: true,
        }
    }

    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for PoisonGuard {
    fn drop(&mut self) {
        if self.armed {
            self.poisoned.store(true, Ordering::Release);
        }
    }
}

pub type FerretSender = ferret::Sender<kos::Sender<HybridPqBaseOtReceiver>>;
pub type FerretReceiver = ferret::Receiver<kos::Receiver<HybridPqBaseOtSender>>;

/// Negotiated TLS 1.3 cipher suite proved inside QS-1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CipherSuiteMode {
    Aes256GcmSha384,
    Aes128GcmSha256,
}

/// Handshake transcript hashes and expected `s_hs_traffic` binding `Z` inside QS-1.
#[derive(Debug, Clone)]
pub enum HandshakeParams {
    Sha384 {
        h_ch_sh: [u8; 48],
        h_ch_sf: [u8; 48],
        expected_s_hs_traffic: [u8; 48],
    },
    Sha256 {
        h_ch_sh: [u8; 32],
        h_ch_sf: [u8; 32],
        expected_s_hs_traffic: [u8; 32],
    },
}

impl HandshakeParams {
    pub fn cipher_suite(&self) -> CipherSuiteMode {
        match self {
            Self::Sha384 { .. } => CipherSuiteMode::Aes256GcmSha384,
            Self::Sha256 { .. } => CipherSuiteMode::Aes128GcmSha256,
        }
    }
}

// ============================================================================
// 1. Persistent Dual-Ferret RCOT Pool
// ============================================================================

/// Shared handle to a persistent Ferret RCOT instance so `ZkProver`, `ZkVerifier`,
/// and MASCOT OLE can draw correlations from the same long-lived pool across turns
/// and connections without re-bootstrapping KOS.
#[derive(Debug)]
pub struct BorrowedRcot<T>(pub Arc<tokio::sync::Mutex<T>>);

impl<T> Clone for BorrowedRcot<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T: RCOTSender<Block>> RCOTSender<Block> for BorrowedRcot<T> {
    type Error = T::Error;
    type Future = T::Future;

    fn alloc(&mut self, count: usize) -> std::result::Result<(), Self::Error> {
        self.0
            .try_lock()
            .expect("BorrowedRcot sender mutex contended")
            .alloc(count)
    }

    fn available(&self) -> usize {
        self.0
            .try_lock()
            .expect("BorrowedRcot sender mutex contended")
            .available()
    }

    fn delta(&self) -> Block {
        self.0
            .try_lock()
            .expect("BorrowedRcot sender mutex contended")
            .delta()
    }

    fn try_send_rcot(
        &mut self,
        count: usize,
    ) -> std::result::Result<RCOTSenderOutput<Block>, Self::Error> {
        self.0
            .try_lock()
            .expect("BorrowedRcot sender mutex contended")
            .try_send_rcot(count)
    }

    fn queue_send_rcot(&mut self, count: usize) -> std::result::Result<Self::Future, Self::Error> {
        self.0
            .try_lock()
            .expect("BorrowedRcot sender mutex contended")
            .queue_send_rcot(count)
    }
}

impl<T: RCOTReceiver<bool, Block>> RCOTReceiver<bool, Block> for BorrowedRcot<T> {
    type Error = T::Error;
    type Future = T::Future;

    fn alloc(&mut self, count: usize) -> std::result::Result<(), Self::Error> {
        self.0
            .try_lock()
            .expect("BorrowedRcot receiver mutex contended")
            .alloc(count)
    }

    fn available(&self) -> usize {
        self.0
            .try_lock()
            .expect("BorrowedRcot receiver mutex contended")
            .available()
    }

    fn try_recv_rcot(
        &mut self,
        count: usize,
    ) -> std::result::Result<RCOTReceiverOutput<bool, Block>, Self::Error> {
        self.0
            .try_lock()
            .expect("BorrowedRcot receiver mutex contended")
            .try_recv_rcot(count)
    }

    fn queue_recv_rcot(&mut self, count: usize) -> std::result::Result<Self::Future, Self::Error> {
        self.0
            .try_lock()
            .expect("BorrowedRcot receiver mutex contended")
            .queue_recv_rcot(count)
    }
}

#[async_trait]
impl<T: Flush + Send> Flush for BorrowedRcot<T> {
    type Error = T::Error;

    fn wants_flush(&self) -> bool {
        self.0
            .try_lock()
            .expect("BorrowedRcot flush mutex contended")
            .wants_flush()
    }

    async fn flush(&mut self, ctx: &mut Context) -> std::result::Result<(), Self::Error> {
        self.0.lock().await.flush(ctx).await
    }
}

/// Persistent Dual-Ferret RCOT pool for the TLS Prover / Client (`P`).
///
/// - `qs1_sender` (`delta_p`): acts as ZK-Verifier RCOT sender for QS-1 (`V -> P`).
/// - `qs2_receiver`: acts as ZK-Prover & MASCOT OLE RCOT receiver for QS-2 (`P -> V`).
pub struct DualFerretClient {
    pub delta_p: Delta,
    pub qs1_sender: BorrowedRcot<FerretSender>,
    pub qs2_receiver: BorrowedRcot<FerretReceiver>,
    poisoned: Arc<AtomicBool>,
}

impl std::fmt::Debug for DualFerretClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DualFerretClient")
            .field("poisoned", &self.is_poisoned())
            .finish_non_exhaustive()
    }
}

impl Drop for DualFerretClient {
    fn drop(&mut self) {
        zeroize_delta(&mut self.delta_p);
    }
}

impl Default for DualFerretClient {
    fn default() -> Self {
        Self::new()
    }
}

impl DualFerretClient {
    /// Creates a fresh persistent Dual-Ferret pool for Client (`P`).
    pub fn new() -> Self {
        let mut rng = rand::rng();
        let delta_p = Delta::new(Block::random(&mut rng));
        let qs1_sender = BorrowedRcot(Arc::new(tokio::sync::Mutex::new(ferret::Sender::new(
            ferret::FerretConfig::default(),
            Block::random(&mut rng),
            kos::Sender::new(
                kos::SenderConfig::default(),
                delta_p.into_inner(),
                HybridPqBaseOtReceiver::default(),
            ),
        ))));
        let qs2_receiver = BorrowedRcot(Arc::new(tokio::sync::Mutex::new(ferret::Receiver::new(
            ferret::FerretConfig::default(),
            Block::random(&mut rng),
            kos::Receiver::new(
                kos::ReceiverConfig::default(),
                HybridPqBaseOtSender::default(),
            ),
        ))));
        Self {
            delta_p,
            qs1_sender,
            qs2_receiver,
            poisoned: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Returns `true` if this RCOT pool has been poisoned by a mid-OT/ZK error.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    /// Permanently poisons this RCOT pool so a potentially desynchronized OT stream cannot be reused.
    pub fn poison(&self) {
        self.poisoned.store(true, Ordering::Release);
    }

    /// Number of immediately available QS-1 RCOTs in the buffer.
    pub fn qs1_available(&self) -> usize {
        self.qs1_sender.available()
    }

    /// Number of immediately available QS-2 / MASCOT OLE RCOTs in the buffer.
    pub fn qs2_available(&self) -> usize {
        self.qs2_receiver.available()
    }

    /// Pre-warms both Ferret instances sequentially (`qs1` on `ctx_qs1`, then `qs2` on `ctx_qs2`)
    /// so cold KOS bootstrap and initial LPN extension are amortized across turns and connections.
    pub async fn prewarm(
        &mut self,
        ctx_qs1: &mut Context,
        ctx_qs2: &mut Context,
        qs1_cots: usize,
        qs2_cots: usize,
    ) -> Result<()> {
        if self.is_poisoned() {
            bail!("DualFerretClient is poisoned and cannot be reused");
        }
        if qs1_cots > MAX_PREWARM_QS1_COTS {
            bail!("prewarm qs1_cots ({qs1_cots}) exceeds cap ({MAX_PREWARM_QS1_COTS})");
        }
        if qs2_cots > MAX_PREWARM_QS2_COTS {
            bail!("prewarm qs2_cots ({qs2_cots}) exceeds cap ({MAX_PREWARM_QS2_COTS})");
        }

        let guard = PoisonGuard::new(&self.poisoned);
        if qs1_cots > 0 && self.qs1_sender.available() < qs1_cots {
            self.qs1_sender.alloc(qs1_cots)?;
            self.qs1_sender
                .flush(ctx_qs1)
                .await
                .context("prewarm client qs1_sender")?;
        }
        if qs2_cots > 0 && self.qs2_receiver.available() < qs2_cots {
            self.qs2_receiver.alloc(qs2_cots)?;
            self.qs2_receiver
                .flush(ctx_qs2)
                .await
                .context("prewarm client qs2_receiver")?;
        }
        guard.disarm();
        Ok(())
    }

    /// Convenience wrapper to pre-warm both Ferret pools sequentially on a single `Context`.
    pub async fn prewarm_sequential(
        &mut self,
        ctx: &mut Context,
        qs1_cots: usize,
        qs2_cots: usize,
    ) -> Result<()> {
        if self.is_poisoned() {
            bail!("DualFerretClient is poisoned and cannot be reused");
        }
        if qs1_cots > MAX_PREWARM_QS1_COTS {
            bail!("prewarm qs1_cots ({qs1_cots}) exceeds cap ({MAX_PREWARM_QS1_COTS})");
        }
        if qs2_cots > MAX_PREWARM_QS2_COTS {
            bail!("prewarm qs2_cots ({qs2_cots}) exceeds cap ({MAX_PREWARM_QS2_COTS})");
        }

        let guard = PoisonGuard::new(&self.poisoned);
        if qs1_cots > 0 && self.qs1_sender.available() < qs1_cots {
            self.qs1_sender.alloc(qs1_cots)?;
            self.qs1_sender
                .flush(ctx)
                .await
                .context("prewarm client qs1_sender")?;
        }
        if qs2_cots > 0 && self.qs2_receiver.available() < qs2_cots {
            self.qs2_receiver.alloc(qs2_cots)?;
            self.qs2_receiver
                .flush(ctx)
                .await
                .context("prewarm client qs2_receiver")?;
        }
        guard.disarm();
        Ok(())
    }
}

/// Persistent Dual-Ferret RCOT pool for the TLS Verifier / Server (`V`).
///
/// - `qs1_receiver`: acts as ZK-Prover RCOT receiver for QS-1 (`V -> P`).
/// - `qs2_sender` (`delta_v`): acts as ZK-Verifier & MASCOT OLE RCOT sender for QS-2 (`P -> V`).
pub struct DualFerretServer {
    pub delta_v: Delta,
    pub qs1_receiver: BorrowedRcot<FerretReceiver>,
    pub qs2_sender: BorrowedRcot<FerretSender>,
    poisoned: Arc<AtomicBool>,
}

impl std::fmt::Debug for DualFerretServer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DualFerretServer")
            .field("poisoned", &self.is_poisoned())
            .finish_non_exhaustive()
    }
}

impl Drop for DualFerretServer {
    fn drop(&mut self) {
        zeroize_delta(&mut self.delta_v);
    }
}

impl Default for DualFerretServer {
    fn default() -> Self {
        Self::new()
    }
}

impl DualFerretServer {
    /// Creates a fresh persistent Dual-Ferret pool for Server (`V`).
    pub fn new() -> Self {
        let mut rng = rand::rng();
        let delta_v = Delta::new(Block::random(&mut rng));
        let qs1_receiver = BorrowedRcot(Arc::new(tokio::sync::Mutex::new(ferret::Receiver::new(
            ferret::FerretConfig::default(),
            Block::random(&mut rng),
            kos::Receiver::new(
                kos::ReceiverConfig::default(),
                HybridPqBaseOtSender::default(),
            ),
        ))));
        let qs2_sender = BorrowedRcot(Arc::new(tokio::sync::Mutex::new(ferret::Sender::new(
            ferret::FerretConfig::default(),
            Block::random(&mut rng),
            kos::Sender::new(
                kos::SenderConfig::default(),
                delta_v.into_inner(),
                HybridPqBaseOtReceiver::default(),
            ),
        ))));
        Self {
            delta_v,
            qs1_receiver,
            qs2_sender,
            poisoned: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Returns `true` if this RCOT pool has been poisoned by a mid-OT/ZK error.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    /// Permanently poisons this RCOT pool so a potentially desynchronized OT stream cannot be reused.
    pub fn poison(&self) {
        self.poisoned.store(true, Ordering::Release);
    }

    /// Number of immediately available QS-1 RCOTs in the buffer.
    pub fn qs1_available(&self) -> usize {
        self.qs1_receiver.available()
    }

    /// Number of immediately available QS-2 / MASCOT OLE RCOTs in the buffer.
    pub fn qs2_available(&self) -> usize {
        self.qs2_sender.available()
    }

    /// Pre-warms both Ferret instances sequentially (`qs1` on `ctx_qs1`, then `qs2` on `ctx_qs2`)
    /// matching [`DualFerretClient::prewarm`].
    pub async fn prewarm(
        &mut self,
        ctx_qs1: &mut Context,
        ctx_qs2: &mut Context,
        qs1_cots: usize,
        qs2_cots: usize,
    ) -> Result<()> {
        if self.is_poisoned() {
            bail!("DualFerretServer is poisoned and cannot be reused");
        }
        if qs1_cots > MAX_PREWARM_QS1_COTS {
            bail!("prewarm qs1_cots ({qs1_cots}) exceeds cap ({MAX_PREWARM_QS1_COTS})");
        }
        if qs2_cots > MAX_PREWARM_QS2_COTS {
            bail!("prewarm qs2_cots ({qs2_cots}) exceeds cap ({MAX_PREWARM_QS2_COTS})");
        }

        let guard = PoisonGuard::new(&self.poisoned);
        if qs1_cots > 0 && self.qs1_receiver.available() < qs1_cots {
            self.qs1_receiver.alloc(qs1_cots)?;
            self.qs1_receiver
                .flush(ctx_qs1)
                .await
                .context("prewarm server qs1_receiver")?;
        }
        if qs2_cots > 0 && self.qs2_sender.available() < qs2_cots {
            self.qs2_sender.alloc(qs2_cots)?;
            self.qs2_sender
                .flush(ctx_qs2)
                .await
                .context("prewarm server qs2_sender")?;
        }
        guard.disarm();
        Ok(())
    }

    /// Convenience wrapper to pre-warm both Ferret pools sequentially on a single `Context`.
    pub async fn prewarm_sequential(
        &mut self,
        ctx: &mut Context,
        qs1_cots: usize,
        qs2_cots: usize,
    ) -> Result<()> {
        if self.is_poisoned() {
            bail!("DualFerretServer is poisoned and cannot be reused");
        }
        if qs1_cots > MAX_PREWARM_QS1_COTS {
            bail!("prewarm qs1_cots ({qs1_cots}) exceeds cap ({MAX_PREWARM_QS1_COTS})");
        }
        if qs2_cots > MAX_PREWARM_QS2_COTS {
            bail!("prewarm qs2_cots ({qs2_cots}) exceeds cap ({MAX_PREWARM_QS2_COTS})");
        }

        let guard = PoisonGuard::new(&self.poisoned);
        if qs1_cots > 0 && self.qs1_receiver.available() < qs1_cots {
            self.qs1_receiver.alloc(qs1_cots)?;
            self.qs1_receiver
                .flush(ctx)
                .await
                .context("prewarm server qs1_receiver")?;
        }
        if qs2_cots > 0 && self.qs2_sender.available() < qs2_cots {
            self.qs2_sender.alloc(qs2_cots)?;
            self.qs2_sender
                .flush(ctx)
                .await
                .context("prewarm server qs2_sender")?;
        }
        guard.disarm();
        Ok(())
    }
}

async fn take_sender_rcots(
    ot: &mut BorrowedRcot<FerretSender>,
    ctx: &mut Context,
    count: usize,
) -> Result<RCOTSenderOutput<Block>> {
    if count == 0 {
        return Ok(ot.try_send_rcot(0)?);
    }
    if ot.available() < count {
        ot.alloc(count)?;
        ot.flush(ctx).await.context("flush sender RCOTs for OLE")?;
    }
    Ok(ot.try_send_rcot(count)?)
}

async fn take_receiver_rcots(
    ot: &mut BorrowedRcot<FerretReceiver>,
    ctx: &mut Context,
    count: usize,
) -> Result<RCOTReceiverOutput<bool, Block>> {
    if count == 0 {
        return Ok(ot.try_recv_rcot(0)?);
    }
    if ot.available() < count {
        ot.alloc(count)?;
        ot.flush(ctx)
            .await
            .context("flush receiver RCOTs for OLE")?;
    }
    Ok(ot.try_recv_rcot(count)?)
}

// ============================================================================
// 2. Boolean Circuit & VM Memory Helpers
// ============================================================================

/// Builds a boolean circuit checking that every secret byte `b` satisfies `0x20 <= b <= 0x7E`
/// (printable ASCII only: blocks `\r`, `\n`, `\0`, control chars, `0x7F` DEL, and `>= 0x80`).
///
/// Outputs `U8`: `0xFF` iff **all** bytes are valid, `0x00` otherwise.
/// Uses 9 AND gates per byte (plus `num_bytes - 1` AND gates to fold the conjunction).
pub fn gen_validate_secret_circuit(num_bytes: usize) -> Arc<Circuit> {
    assert!(num_bytes > 0, "gen_validate_secret_circuit requires num_bytes > 0");
    let mut builder = CircuitBuilder::new();
    let mut acc = None;
    for _ in 0..num_bytes {
        let b: [_; 8] = from_fn(|_| builder.add_input());
        let lt_80 = builder.add_inv_gate(b[7]);
        let not_b5 = builder.add_inv_gate(b[5]);
        let not_b6 = builder.add_inv_gate(b[6]);
        let lt_20 = builder.add_and_gate(not_b5, not_b6);
        let ge_20 = builder.add_inv_gate(lt_20);
        let a01 = builder.add_and_gate(b[0], b[1]);
        let a23 = builder.add_and_gate(b[2], b[3]);
        let a45 = builder.add_and_gate(b[4], b[5]);
        let a0123 = builder.add_and_gate(a01, a23);
        let a456 = builder.add_and_gate(a45, b[6]);
        let eq_7f = builder.add_and_gate(a0123, a456);
        let ne_7f = builder.add_inv_gate(eq_7f);

        let ok1 = builder.add_and_gate(lt_80, ge_20);
        let ok = builder.add_and_gate(ok1, ne_7f);
        acc = Some(match acc {
            None => ok,
            Some(prev) => builder.add_and_gate(prev, ok),
        });
    }
    let out = acc.expect("num_bytes > 0");
    for _ in 0..8 {
        let bit = builder.add_id_gate(out);
        builder.add_output(bit);
    }
    Arc::new(builder.build().expect("valid secret-check circuit"))
}

fn alloc_pub_bytes(vm: &mut dyn Vm<Binary>, data: &[u8]) -> Result<Vector<U8>> {
    let v = vm.alloc_vec::<U8>(data.len())?;
    vm.mark_public(v)?;
    vm.assign(v, data.to_vec())?;
    vm.commit(v)?;
    Ok(v)
}

fn alloc_pub_array<const N: usize>(vm: &mut dyn Vm<Binary>, data: [u8; N]) -> Result<Array<U8, N>> {
    let a: Array<U8, N> = vm.alloc()?;
    vm.mark_public(a)?;
    vm.assign(a, data)?;
    vm.commit(a)?;
    Ok(a)
}

fn alloc_pub_u32_state(vm: &mut dyn Vm<Binary>, state: [u32; 8]) -> Result<Array<U32, 8>> {
    let a: Array<U32, 8> = vm.alloc()?;
    vm.mark_public(a)?;
    vm.assign(a, state)?;
    vm.commit(a)?;
    Ok(a)
}

fn hmac_partial_secret(
    vm: &mut dyn Vm<Binary>,
    key: Array<U8, 32>,
    pad: [u8; 64],
) -> Result<MpcSha256> {
    let pad_zeros = alloc_pub_array(vm, [0u8; 32])?;
    let mask_ref = alloc_pub_array(vm, pad)?;
    let xor_circ = Arc::new(xor(8 * 64));
    let key_padded: Vector<U8> = vm.call(
        Call::builder(xor_circ)
            .arg(key)
            .arg(pad_zeros)
            .arg(mask_ref)
            .build()?,
    )?;
    let mut sha = MpcSha256::new_with_init(vm)?;
    sha.update(&key_padded);
    sha.compress(vm)?;
    Ok(sha)
}

fn hmac_with_partials(
    vm: &mut dyn Vm<Binary>,
    inner_partial: &MpcSha256,
    outer_partial: &MpcSha256,
    msg: &[Vector<U8>],
) -> Result<Array<U8, 32>> {
    let mut inner = inner_partial.clone();
    for m in msg {
        inner.update(m);
    }
    inner.compress(vm)?;
    let inner_hash = inner.finalize(vm)?;

    let mut outer = outer_partial.clone();
    outer.update(&Vector::<U8>::from(inner_hash));
    outer.compress(vm)?;
    Ok(outer.finalize(vm)?)
}

fn hkdf_expand_label_pub(
    vm: &mut dyn Vm<Binary>,
    inner_partial: &MpcSha256,
    outer_partial: &MpcSha256,
    length: u16,
    label: &[u8],
    context: &[u8],
) -> Result<Array<U8, 32>> {
    let info = hkdf_label_msg(length, label, context);
    let info_ref = alloc_pub_bytes(vm, &info)?;
    hmac_with_partials(vm, inner_partial, outer_partial, &[info_ref])
}

fn slice_array_prefix<const IN: usize, const OUT: usize>(full: Array<U8, IN>) -> Array<U8, OUT> {
    const { assert!(OUT <= IN) };
    let raw = full.to_raw().split_at(OUT * 8).0;
    <Array<U8, OUT> as FromRaw<Binary>>::from_raw(raw)
}

/// FIPS 180-4 SHA-384 single-block padding tail `0x80 || 0* || bitlen_u128_be` for a message
/// of `msg_len <= 111` bytes appended after `already_hashed_bytes` bytes (128 for HMAC inner/outer).
fn sha384_pad_suffix(already_hashed_bytes: usize, msg_len: usize) -> Vec<u8> {
    assert!(
        msg_len <= 111,
        "sha384_pad_suffix requires single-block msg_len <= 111, got {msg_len}"
    );
    let suffix_len = 128 - msg_len;
    let mut suffix = vec![0u8; suffix_len];
    suffix[0] = 0x80;
    let total_bits = ((already_hashed_bytes + msg_len) as u128) * 8;
    suffix[suffix_len - 16..].copy_from_slice(&total_bits.to_be_bytes());
    suffix
}

fn sha384_compress_call(
    vm: &mut dyn Vm<Binary>,
    state: Array<U8, 64>,
    block_slices: &[Slice],
) -> Result<Array<U8, 64>> {
    let mut cb = Call::builder(sha384_compress_circuit()).arg(state);
    for &s in block_slices {
        cb = cb.arg(s);
    }
    Ok(vm.call(cb.build()?)?)
}

/// Compresses the 128-byte HMAC-SHA384 key block `(key_48 || 0^80) ^ pad_byte` from `SHA384_IV_BYTES`
/// (0 AND gates for XOR + 1 `sha384_compress_circuit()` call).
fn hmac_sha384_partial_secret(
    vm: &mut dyn Vm<Binary>,
    key: Array<U8, 48>,
    pad_byte: u8,
) -> Result<Array<U8, 64>> {
    let iv_ref = alloc_pub_array(vm, SHA384_IV_BYTES)?;
    let pad_head = alloc_pub_array(vm, [pad_byte; 48])?;
    let pad_tail = alloc_pub_array(vm, [pad_byte; 80])?;
    let key_xored: Array<U8, 48> = vm.call(
        Call::builder(Arc::new(xor(48 * 8)))
            .arg(key)
            .arg(pad_head)
            .build()?,
    )?;
    sha384_compress_call(vm, iv_ref, &[key_xored.to_raw(), pad_tail.to_raw()])
}

/// Completes `HMAC-SHA384(K, msg)` given precomputed `(inner_state, outer_state)` after the
/// 128-byte key block and a secret message slice of length `msg_len <= 111` (2 compressions).
fn hmac_sha384_with_partials_secret_msg(
    vm: &mut dyn Vm<Binary>,
    inner_state: Array<U8, 64>,
    outer_state: Array<U8, 64>,
    msg_slice: Slice,
    msg_len: usize,
) -> Result<Array<U8, 48>> {
    let inner_pad = alloc_pub_bytes(vm, &sha384_pad_suffix(128, msg_len))?;
    let inner_full = sha384_compress_call(vm, inner_state, &[msg_slice, inner_pad.to_raw()])?;
    let inner_48: Array<U8, 48> = slice_array_prefix(inner_full);

    let outer_pad = alloc_pub_bytes(vm, &sha384_pad_suffix(128, 48))?;
    let outer_full =
        sha384_compress_call(vm, outer_state, &[inner_48.to_raw(), outer_pad.to_raw()])?;
    Ok(slice_array_prefix(outer_full))
}

/// Completes `HMAC-SHA384(K, msg)` given precomputed `(inner_state, outer_state)` after the
/// 128-byte key block and a public message `msg` of length `<= 111` (2 compressions).
fn hmac_sha384_with_partials_pub_msg(
    vm: &mut dyn Vm<Binary>,
    inner_state: Array<U8, 64>,
    outer_state: Array<U8, 64>,
    msg: &[u8],
) -> Result<Array<U8, 48>> {
    assert!(
        msg.len() <= 111,
        "hmac_sha384_with_partials_pub_msg requires msg.len() <= 111, got {}",
        msg.len()
    );
    let mut inner_blk = [0u8; 128];
    inner_blk[..msg.len()].copy_from_slice(msg);
    let pad = sha384_pad_suffix(128, msg.len());
    inner_blk[msg.len()..].copy_from_slice(&pad);
    let inner_blk_ref = alloc_pub_array(vm, inner_blk)?;
    let inner_full = sha384_compress_call(vm, inner_state, &[inner_blk_ref.to_raw()])?;
    let inner_48: Array<U8, 48> = slice_array_prefix(inner_full);

    let outer_pad = alloc_pub_bytes(vm, &sha384_pad_suffix(128, 48))?;
    let outer_full =
        sha384_compress_call(vm, outer_state, &[inner_48.to_raw(), outer_pad.to_raw()])?;
    Ok(slice_array_prefix(outer_full))
}

fn hkdf_sha384_expand_label_pub(
    vm: &mut dyn Vm<Binary>,
    inner_state: Array<U8, 64>,
    outer_state: Array<U8, 64>,
    length: u16,
    label: &[u8],
    context: &[u8],
) -> Result<Array<U8, 48>> {
    let info = hkdf_label_msg(length, label, context);
    hmac_sha384_with_partials_pub_msg(vm, inner_state, outer_state, &info)
}

fn macs_to_bytes_16(macs: &[Mac]) -> [u8; 16] {
    debug_assert_eq!(macs.len(), 128);
    let mut out = [0u8; 16];
    for (byte_idx, byte) in out.iter_mut().enumerate() {
        let mut b = 0u8;
        for bit_idx in 0..8 {
            if macs[byte_idx * 8 + bit_idx].pointer() {
                b |= 1u8 << bit_idx;
            }
        }
        *byte = b;
    }
    out
}

/// Wire message for opening `t_pub` directly when `k == 0` (no secret blocks) or in `--strict-body-zk`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct TpubOpenMsg {
    val: Block,
    mac: Block,
}

// ============================================================================
// 3. QS-1 Key Schedule Builders (CNSA 2.0 22-SHA384+AES256 & 22-SHA256+AES128)
// ============================================================================

#[derive(Debug, Clone, Copy)]
enum AesRoundKeys {
    Aes256(Array<U8, 240>),
    Aes128(Array<U8, 176>),
}

enum DecodedServerHsTraffic {
    Sha384(DecodeFutureTyped<BitVec, [u8; 48]>),
    Sha256(DecodeFutureTyped<BitVec, [u8; 32]>),
}

struct Qs1InitHandles {
    s_hs_fut: DecodedServerHsTraffic,
    round_keys: AesRoundKeys,
    client_iv_0_ref: Array<U8, 12>,
    h_ref: Array<U8, 16>,
}

/// Builds the NSA CNSA 2.0 (`TLS_AES_256_GCM_SHA384`) per-connection QS-1 key schedule on `vm`:
/// 1. `handshake_secret = HMAC-SHA384(derived_early_384, Z)` (2 compressions; supports 64B `X25519MLKEM768` or 32B `Z`).
/// 2. `s_hs_traffic = HKDF-SHA384-Expand-Label(handshake_secret, "s hs traffic", h_ch_sh, 48)` (4 compressions)
///    — decoded publicly to bind `Z == Z_real`.
/// 3. `derived_hs = HKDF-SHA384-Expand-Label(handshake_secret, "derived", EMPTY_SHA384, 48)` (2 compressions,
///    reusing `hs_inner`/`hs_outer`).
/// 4. `master_secret = HMAC-SHA384(derived_hs, [0u8; 48])` (4 compressions).
/// 5. `client_app_0 = HKDF-SHA384-Expand-Label(master_secret, "c ap traffic", h_ch_sf, 48)` (4 compressions).
/// 6. `client_key_0` (32B) + `client_iv_0` (12B) from `client_app_0` (6 compressions,
///    reusing `ca0_inner`/`ca0_outer`).
/// Total: **EXACTLY 22 `sha384_compress_circuit()` calls**, plus `aes256_ks_circuit()` and
/// `aes256_post_ks_circuit(rk, 0^16)`.
fn build_qs1_key_schedule_sha384(
    vm: &mut dyn Vm<Binary>,
    z_ref: Vector<U8>,
    z_len: usize,
    h_ch_sh: &[u8; 48],
    h_ch_sf: &[u8; 48],
) -> Result<Qs1InitHandles> {
    // 1. handshake_secret = HMAC-SHA384(derived_early_384, Z) -> 2 SHA-384 compressions
    let (de_inner_iv, de_outer_iv) = precompute_derived_early_sha384_hmac_states();
    let de_inner = alloc_pub_array(vm, de_inner_iv)?;
    let de_outer = alloc_pub_array(vm, de_outer_iv)?;
    let handshake_secret =
        hmac_sha384_with_partials_secret_msg(vm, de_inner, de_outer, z_ref.to_raw(), z_len)?;

    // 2. s_hs_traffic (4 compressions: hs_inner + hs_outer + 2)
    let hs_inner = hmac_sha384_partial_secret(vm, handshake_secret, 0x36)?;
    let hs_outer = hmac_sha384_partial_secret(vm, handshake_secret, 0x5c)?;
    let s_hs = hkdf_sha384_expand_label_pub(vm, hs_inner, hs_outer, 48, b"s hs traffic", h_ch_sh)?;
    let s_hs_fut = DecodedServerHsTraffic::Sha384(vm.decode(s_hs)?);

    // 3. derived_hs (2 compressions reusing hs_inner / hs_outer)
    let derived_hs =
        hkdf_sha384_expand_label_pub(vm, hs_inner, hs_outer, 48, b"derived", &EMPTY_SHA384)?;

    // 4. master_secret = HMAC-SHA384(derived_hs, 0^48) (4 compressions)
    let dhs_inner = hmac_sha384_partial_secret(vm, derived_hs, 0x36)?;
    let dhs_outer = hmac_sha384_partial_secret(vm, derived_hs, 0x5c)?;
    let master_secret = hmac_sha384_with_partials_pub_msg(vm, dhs_inner, dhs_outer, &[0u8; 48])?;

    // 5. client_app_0 (4 compressions)
    let ms_inner = hmac_sha384_partial_secret(vm, master_secret, 0x36)?;
    let ms_outer = hmac_sha384_partial_secret(vm, master_secret, 0x5c)?;
    let client_app_0 =
        hkdf_sha384_expand_label_pub(vm, ms_inner, ms_outer, 48, b"c ap traffic", h_ch_sf)?;

    // 6. client_key_0 (32B) + client_iv_0 (12B) (6 compressions reusing ca0_inner / ca0_outer)
    let ca0_inner = hmac_sha384_partial_secret(vm, client_app_0, 0x36)?;
    let ca0_outer = hmac_sha384_partial_secret(vm, client_app_0, 0x5c)?;
    let key0_full = hkdf_sha384_expand_label_pub(vm, ca0_inner, ca0_outer, 32, b"key", b"")?;
    let iv0_full = hkdf_sha384_expand_label_pub(vm, ca0_inner, ca0_outer, 12, b"iv", b"")?;

    let client_key_0: Array<U8, 32> = slice_array_prefix(key0_full);
    let client_iv_0_ref: Array<U8, 12> = slice_array_prefix(iv0_full);

    // AES-256 key schedule (240 bytes = 15 round keys) + GHASH subkey H = AES256(key, 0^16)
    let round_keys_256: Array<U8, 240> = vm.call(
        Call::builder(aes256_ks_circuit())
            .arg(client_key_0)
            .build()?,
    )?;
    let zero16 = alloc_pub_array(vm, [0u8; 16])?;
    let h_ref: Array<U8, 16> = vm.call(
        Call::builder(aes256_post_ks_circuit())
            .arg(round_keys_256)
            .arg(zero16)
            .build()?,
    )?;

    Ok(Qs1InitHandles {
        s_hs_fut,
        round_keys: AesRoundKeys::Aes256(round_keys_256),
        client_iv_0_ref,
        h_ref,
    })
}

/// Builds the `TLS_AES_128_GCM_SHA256` per-connection QS-1 key schedule circuit on `vm`:
/// 1. `handshake_secret = HMAC(derived_early, Z)` using precomputed HMAC states (2 compressions for 32B `Z`,
///    or 3 compressions if 64B `X25519MLKEM768` `Z`).
/// 2. `s_hs_traffic = HKDF-Expand-Label(handshake_secret, "s hs traffic", h_ch_sh, 32)` (4 compressions:
///    `ipad`, `opad`, inner, outer) — decoded publicly to bind `Z == Z_real`.
/// 3. `derived_hs = HKDF-Expand-Label(handshake_secret, "derived", EMPTY_SHA256, 32)` (2 compressions,
///    reusing `hs_inner`/`hs_outer`).
/// 4. `master_secret = HMAC(derived_hs, [0u8; 32])` (4 compressions).
/// 5. `client_app_0 = HKDF-Expand-Label(master_secret, "c ap traffic", h_ch_sf, 32)` (4 compressions).
/// 6. `client_key_0` (16B) + `client_iv_0` (12B) from `client_app_0` (6 compressions,
///    reusing `ca0_inner`/`ca0_outer`).
/// Total: **22 SHA-256 compressions** (for 32B `Z`), plus `AES128_KS(client_key_0)` and `AES128_POST_KS(rk, 0^16)`.
fn build_qs1_key_schedule_sha256(
    vm: &mut dyn Vm<Binary>,
    z_ref: Vector<U8>,
    h_ch_sh: &[u8; 32],
    h_ch_sf: &[u8; 32],
) -> Result<Qs1InitHandles> {
    // 1. handshake_secret = HMAC(derived_early, Z) -> 2 SHA-256 compressions (3 if 64B Z)
    let (de_inner_iv, de_outer_iv) = precompute_derived_early_hmac_states();
    let de_inner_state = alloc_pub_u32_state(vm, de_inner_iv)?;
    let de_outer_state = alloc_pub_u32_state(vm, de_outer_iv)?;
    let de_inner = MpcSha256::new_from_state(de_inner_state, 1);
    let de_outer = MpcSha256::new_from_state(de_outer_state, 1);
    let handshake_secret = hmac_with_partials(vm, &de_inner, &de_outer, &[z_ref])?;

    // 2. s_hs_traffic (4 compressions: hs_inner + hs_outer + 2)
    let hs_inner = hmac_partial_secret(vm, handshake_secret, IPAD)?;
    let hs_outer = hmac_partial_secret(vm, handshake_secret, OPAD)?;
    let s_hs = hkdf_expand_label_pub(vm, &hs_inner, &hs_outer, 32, b"s hs traffic", h_ch_sh)?;
    let s_hs_fut = DecodedServerHsTraffic::Sha256(vm.decode(s_hs)?);

    // 3. derived_hs (2 compressions reusing hs_inner / hs_outer)
    let derived_hs =
        hkdf_expand_label_pub(vm, &hs_inner, &hs_outer, 32, b"derived", &EMPTY_SHA256)?;

    // 4. master_secret = HMAC(derived_hs, 0^32) (4 compressions)
    let dhs_inner = hmac_partial_secret(vm, derived_hs, IPAD)?;
    let dhs_outer = hmac_partial_secret(vm, derived_hs, OPAD)?;
    let zeros32 = alloc_pub_bytes(vm, &[0u8; 32])?;
    let master_secret = hmac_with_partials(vm, &dhs_inner, &dhs_outer, &[zeros32])?;

    // 5. client_app_0 (4 compressions)
    let ms_inner = hmac_partial_secret(vm, master_secret, IPAD)?;
    let ms_outer = hmac_partial_secret(vm, master_secret, OPAD)?;
    let client_app_0 =
        hkdf_expand_label_pub(vm, &ms_inner, &ms_outer, 32, b"c ap traffic", h_ch_sf)?;

    // 6. client_key_0 + client_iv_0 (6 compressions reusing ca0_inner / ca0_outer)
    let ca0_inner = hmac_partial_secret(vm, client_app_0, IPAD)?;
    let ca0_outer = hmac_partial_secret(vm, client_app_0, OPAD)?;
    let key0_full = hkdf_expand_label_pub(vm, &ca0_inner, &ca0_outer, 16, b"key", b"")?;
    let iv0_full = hkdf_expand_label_pub(vm, &ca0_inner, &ca0_outer, 12, b"iv", b"")?;

    let client_key_0: Array<U8, 16> = slice_array_prefix(key0_full);
    let client_iv_0_ref: Array<U8, 12> = slice_array_prefix(iv0_full);

    // AES-128 key schedule (176 bytes = 11 round keys) + GHASH subkey H = AES(key, 0^16)
    let round_keys_128: Array<U8, 176> = vm.call(
        Call::builder(AES128_KS.clone())
            .arg(client_key_0)
            .build()?,
    )?;
    let zero16 = alloc_pub_array(vm, [0u8; 16])?;
    let h_ref: Array<U8, 16> = vm.call(
        Call::builder(AES128_POST_KS.clone())
            .arg(round_keys_128)
            .arg(zero16)
            .build()?,
    )?;

    Ok(Qs1InitHandles {
        s_hs_fut,
        round_keys: AesRoundKeys::Aes128(round_keys_128),
        client_iv_0_ref,
        h_ref,
    })
}

fn call_aes_post_ks_ctr(
    vm: &mut dyn Vm<Binary>,
    round_keys: AesRoundKeys,
    nonce_ref: Array<U8, 12>,
    ctr_ref: Array<U8, 4>,
) -> Result<Array<U8, 16>> {
    match round_keys {
        AesRoundKeys::Aes256(rk) => Ok(vm.call(
            Call::builder(aes256_post_ks_circuit())
                .arg(rk)
                .arg(nonce_ref)
                .arg(ctr_ref)
                .build()?,
        )?),
        AesRoundKeys::Aes128(rk) => Ok(vm.call(
            Call::builder(AES128_POST_KS.clone())
                .arg(rk)
                .arg(nonce_ref)
                .arg(ctr_ref)
                .build()?,
        )?),
    }
}

/// Output handles from queuing one record's AES-CTR + `E_K(J_0)` calls on the persistent QS-1 VM.
struct Qs1RecordHandles {
    e_k_j0_ref: Array<U8, 16>,
    /// Decoded public ciphertext slices `(block_idx, byte_len, future)`.
    pub_ct_futs: Vec<(usize, usize, DecodeFutureTyped<BitVec, Vec<u8>>)>,
    /// Decoded secret keystream slices `(block_idx, byte_len, future)`.
    sec_ks_futs: Vec<(usize, usize, DecodeFutureTyped<BitVec, Vec<u8>>)>,
}

/// Queues `nonce = client_iv_0 ^ seq_be12` (0 AND gates), `E_K(J_0)` (private), and all `m`
/// AES-CTR blocks (AES-256 or AES-128) for one record on the persistent QS-1 VM.
fn queue_qs1_record_aes(
    vm: &mut dyn Vm<Binary>,
    round_keys: AesRoundKeys,
    client_iv_0_ref: Array<U8, 12>,
    record_seq: u64,
    masked_inner_plaintext: &[u8],
    secret_blocks: &[usize],
) -> Result<Qs1RecordHandles> {
    let inner_len = masked_inner_plaintext.len();
    if inner_len == 0 {
        bail!("TLS 1.3 inner plaintext must be non-empty");
    }
    let m = inner_len.div_ceil(16);

    let mut is_secret_blk = vec![false; m];
    for &blk in secret_blocks {
        if blk >= m {
            bail!("secret block index {blk} out of bounds for m={m}");
        }
        if is_secret_blk[blk] {
            bail!("duplicate secret block index {blk}");
        }
        is_secret_blk[blk] = true;
    }

    // nonce_ref = client_iv_0_ref XOR (0^4 || record_seq_be8) (0 AND gates)
    let mut seq_mask = [0u8; 12];
    seq_mask[4..12].copy_from_slice(&record_seq.to_be_bytes());
    let seq_mask_ref = alloc_pub_array(vm, seq_mask)?;
    let nonce_ref: Array<U8, 12> = vm.call(
        Call::builder(Arc::new(xor(12 * 8)))
            .arg(client_iv_0_ref)
            .arg(seq_mask_ref)
            .build()?,
    )?;

    // E_K(J_0) = AES(K, nonce || 1u32) — kept PRIVATE (never decoded)
    let ctr1 = alloc_pub_array(vm, 1u32.to_be_bytes())?;
    let e_k_j0_ref = call_aes_post_ks_ctr(vm, round_keys, nonce_ref, ctr1)?;

    let mut pub_ct_futs = Vec::with_capacity(m - secret_blocks.len());
    let mut sec_ks_futs = Vec::with_capacity(secret_blocks.len());

    for blk in 0..m {
        let ctr_u32 = u32::try_from(blk + 2)
            .map_err(|_| anyhow!("record block counter overflow at blk={blk}"))?;
        let ctr_ref = alloc_pub_array(vm, ctr_u32.to_be_bytes())?;
        let ks_ref = call_aes_post_ks_ctr(vm, round_keys, nonce_ref, ctr_ref)?;

        let start = blk * 16;
        let end = ((blk + 1) * 16).min(inner_len);
        let take = end - start;
        let ks_slice = ks_ref.to_raw().split_at(take * 8).0;

        if is_secret_blk[blk] {
            let ks_vec = <Vector<U8> as FromRaw<Binary>>::from_raw(ks_slice);
            let fut = vm.decode(ks_vec)?;
            sec_ks_futs.push((blk, take, fut));
        } else {
            let m_pub_ref = alloc_pub_bytes(vm, &masked_inner_plaintext[start..end])?;
            let c_pub_ref: Vector<U8> = vm.call(
                Call::builder(Arc::new(xor(take * 8)))
                    .arg(ks_slice)
                    .arg(m_pub_ref)
                    .build()?,
            )?;
            let fut = vm.decode(c_pub_ref)?;
            pub_ct_futs.push((blk, take, fut));
        }
    }

    Ok(Qs1RecordHandles {
        e_k_j0_ref,
        pub_ct_futs,
        sec_ks_futs,
    })
}

/// Decodes a `Vec<(usize, usize, DecodeFutureTyped<BitVec, Vec<u8>>)>` into zero-padded `[u8; 16]`
/// blocks paired with their block indices.
fn collect_padded_blocks(
    futs: Vec<(usize, usize, DecodeFutureTyped<BitVec, Vec<u8>>)>,
    label: &str,
) -> Result<Vec<(usize, [u8; 16])>> {
    let mut out = Vec::with_capacity(futs.len());
    for (blk, take, mut fut) in futs {
        let bytes = fut
            .try_recv()?
            .ok_or_else(|| anyhow!("{label} block {blk} was not decoded"))?;
        if bytes.len() != take {
            bail!("{label} block {blk} decoded {} bytes, expected {take}", bytes.len());
        }
        let mut padded = [0u8; 16];
        padded[..take].copy_from_slice(&bytes);
        out.push((blk, padded));
    }
    Ok(out)
}

// ============================================================================
// 4. QS-2 Secret Validation & Secret Ciphertext Block Splicing (0 ANDs for XOR)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ByteSource {
    Public(u8),
    Secret(usize),
}

/// Maps every byte position in `0..layout.inner_len()` to either a public template byte
/// or an index into the concatenated `secret_bytes` vector.
fn build_byte_source_map(layout: &Record0Layout) -> Vec<ByteSource> {
    let mut map: Vec<ByteSource> = layout
        .masked_inner_plaintext
        .iter()
        .copied()
        .map(ByteSource::Public)
        .collect();
    let mut sec_off = 0usize;
    for span in &layout.secret_spans {
        for pos in span.start..span.end {
            map[pos] = ByteSource::Secret(sec_off);
            sec_off += 1;
        }
    }
    debug_assert_eq!(sec_off, layout.total_secret_bytes());
    map
}

struct Qs2Handles {
    valid_fut: DecodeFutureTyped<BitVec, u8>,
    c_block_refs: Vec<Array<U8, 16>>,
}

/// Builds the lightweight QS-2 circuit:
/// 1. Validates every secret byte is printable ASCII `0x20..=0x7E` via `gen_validate_secret_circuit`.
/// 2. Splices public bytes from `layout.masked_inner_plaintext` + private bytes from `secret_ref`
///    (padded with `0x00` past `inner_len`) and XORs with public `ks_secret_blocks` using `xor(128)`
///    (**0 AND gates**!) to obtain private authenticated ciphertext blocks `C_secret_t`.
fn build_qs2_circuit(
    vm: &mut dyn Vm<Binary>,
    layout: &Record0Layout,
    secret_ref: Vector<U8>,
    ks_secret_blocks: &[(usize, [u8; 16])],
) -> Result<Qs2Handles> {
    let total_secret = layout.total_secret_bytes();
    let val_circ = gen_validate_secret_circuit(total_secret);
    let valid_byte: U8 = vm.call(Call::builder(val_circ).arg(secret_ref).build()?)?;
    let valid_fut = vm.decode(valid_byte)?;

    let byte_map = build_byte_source_map(layout);
    let xor_128 = Arc::new(xor(128));
    let mut c_block_refs = Vec::with_capacity(ks_secret_blocks.len());

    for &(blk, ks_padded) in ks_secret_blocks {
        let mut m_slices: Vec<Slice> = Vec::new();
        let mut j = 0usize;
        while j < 16 {
            let pos = blk * 16 + j;
            let src = if pos < byte_map.len() {
                byte_map[pos]
            } else {
                ByteSource::Public(0u8)
            };
            match src {
                ByteSource::Public(_) => {
                    let mut pub_run = Vec::new();
                    while j < 16 {
                        let p = blk * 16 + j;
                        let s = if p < byte_map.len() {
                            byte_map[p]
                        } else {
                            ByteSource::Public(0u8)
                        };
                        if let ByteSource::Public(b) = s {
                            pub_run.push(b);
                            j += 1;
                        } else {
                            break;
                        }
                    }
                    let pub_ref = alloc_pub_bytes(vm, &pub_run)?;
                    m_slices.push(pub_ref.to_raw());
                }
                ByteSource::Secret(start_sec) => {
                    let mut end_sec = start_sec + 1;
                    j += 1;
                    while j < 16 {
                        let p = blk * 16 + j;
                        if p < byte_map.len() && byte_map[p] == ByteSource::Secret(end_sec) {
                            end_sec += 1;
                            j += 1;
                        } else {
                            break;
                        }
                    }
                    let sec_slice = secret_ref
                        .get(start_sec..end_sec)
                        .ok_or_else(|| anyhow!("secret slice {start_sec}..{end_sec} out of bounds"))?
                        .to_raw();
                    m_slices.push(sec_slice);
                }
            }
        }

        let ks_pub_ref = alloc_pub_array(vm, ks_padded)?;
        let mut cb = Call::builder(xor_128.clone());
        for s in m_slices {
            cb = cb.arg(s);
        }
        cb = cb.arg(ks_pub_ref);
        let c_blk_ref: Array<U8, 16> = vm.call(cb.build()?)?;
        c_block_refs.push(c_blk_ref);
    }

    Ok(Qs2Handles {
        valid_fut,
        c_block_refs,
    })
}

// ============================================================================
// 5. Incremental Per-Connection QS-1 + Record 0 / Body Engines
// ============================================================================

/// Server-side (`V`) summary returned after proving one Record 0 turn.
#[derive(Debug, Clone)]
pub struct ServerRecord0Out {
    /// Verified public ciphertext blocks `(block_idx, ct_block_zero_padded)`.
    pub public_ct_blocks: Vec<(usize, [u8; 16])>,
    /// Secret block indices authenticated via QS-2 + MASCOT OLE.
    pub secret_block_indices: Vec<usize>,
    /// Expected TLS 1.3 ciphertext+tag payload length (`layout.inner_len() + 16`).
    pub record_payload_len: usize,
    /// Optional 32-byte salted SHA-256 JWT user-ID nullifier hash proved in QS-2
    /// (`SHA-256(nullifier_salt || (val_len as u16).to_be_bytes() || uid)`), when requested.
    pub qs2_nullifier_hash: Option<[u8; 32]>,
}

/// Persistent per-connection QS-1 state on the TLS Verifier / Server (`V`, ZK-Prover in QS-1).
///
/// Created once per TLS 1.3 connection via [`Qs1ServerState::init_connection_with_suite`] (or
/// [`Qs1ServerState::init_connection`]) and reused across all turns on that keep-alive connection
/// with **0 SHA-384 / SHA-256 compressions** on Turns 2..N.
pub struct Qs1ServerState {
    vm: ZkProver<BorrowedRcot<FerretReceiver>>,
    cipher_suite: CipherSuiteMode,
    h_ch_sf: Vec<u8>,
    round_keys: AesRoundKeys,
    client_iv_0_ref: Array<U8, 12>,
    h_auth: AuthElemProver,
    client_key: Vec<u8>,
    client_iv_0: [u8; 12],
    h_bytes: [u8; 16],
    delta_v: Delta,
    qs2_sender: BorrowedRcot<FerretSender>,
    min_next_seq: u64,
    total_blocks_proven: usize,
    poisoned: Arc<AtomicBool>,
}

impl Drop for Qs1ServerState {
    fn drop(&mut self) {
        self.client_key.zeroize();
        self.client_iv_0.zeroize();
        self.h_bytes.zeroize();
        zeroize_block(&mut self.h_auth.val);
        zeroize_block(&mut self.h_auth.mac);
        zeroize_delta(&mut self.delta_v);
    }
}

impl Qs1ServerState {
    /// Runs Connection Init once per TLS 1.3 connection supporting BOTH NSA CNSA 2.0
    /// (`TLS_AES_256_GCM_SHA384` + 64-byte `X25519MLKEM768` or 32-byte `Z`) and
    /// `TLS_AES_128_GCM_SHA256` (32-byte or 64-byte `Z`), proving knowledge of `z`
    /// consistent with `expected_s_hs_traffic`.
    pub async fn init_connection_with_suite(
        ctx: &mut Context,
        dual: &DualFerretServer,
        z: &[u8],
        params: &HandshakeParams,
    ) -> Result<Self> {
        if dual.is_poisoned() {
            bail!("QS-1 server: DualFerretServer pool is poisoned and cannot be reused");
        }
        let z_len = z.len();
        if z_len != 32 && z_len != 64 {
            bail!(
                "QS-1 server: unsupported shared secret Z length {z_len} (expected 32 or 64 bytes)"
            );
        }

        let guard = PoisonGuard::new(&dual.poisoned);
        let mut vm = ZkProver::new(Default::default(), dual.qs1_receiver.clone());

        let z_ref: Vector<U8> = vm.alloc_vec(z_len)?;
        vm.mark_private(z_ref)?;
        vm.assign(z_ref, z.to_vec())?;
        vm.commit(z_ref)?;

        let handles = match params {
            HandshakeParams::Sha384 {
                h_ch_sh, h_ch_sf, ..
            } => build_qs1_key_schedule_sha384(&mut vm, z_ref, z_len, h_ch_sh, h_ch_sf)?,
            HandshakeParams::Sha256 {
                h_ch_sh, h_ch_sf, ..
            } => build_qs1_key_schedule_sha256(&mut vm, z_ref, h_ch_sh, h_ch_sf)?,
        };

        vm.execute_all(ctx)
            .await
            .context("QS-1 server init_connection_with_suite execute_all")?;

        let (cipher_suite, h_ch_sf_bytes, client_key, client_iv_0, h_bytes) =
            match (params, handles.s_hs_fut) {
                (
                    HandshakeParams::Sha384 {
                        h_ch_sh,
                        h_ch_sf,
                        expected_s_hs_traffic,
                    },
                    DecodedServerHsTraffic::Sha384(mut fut),
                ) => {
                    let decoded_s_hs = fut.try_recv()?.ok_or_else(|| {
                        anyhow!("QS-1 server (SHA-384): s_hs_traffic was not decoded")
                    })?;
                    if !bool::from(decoded_s_hs.ct_eq(expected_s_hs_traffic)) {
                        bail!(
                            "QS-1 server (SHA-384): derived s_hs_traffic ({}) != expected ({})",
                            hex::encode(decoded_s_hs),
                            hex::encode(expected_s_hs_traffic)
                        );
                    }
                    let native = derive_all_native_secrets_384(z, h_ch_sh, h_ch_sf);
                    let h_bytes = aes256_ecb_block(&native.client_key_0, &[0u8; 16]);
                    (
                        CipherSuiteMode::Aes256GcmSha384,
                        h_ch_sf.to_vec(),
                        native.client_key_0.to_vec(),
                        native.client_iv_0,
                        h_bytes,
                    )
                }
                (
                    HandshakeParams::Sha256 {
                        h_ch_sh,
                        h_ch_sf,
                        expected_s_hs_traffic,
                    },
                    DecodedServerHsTraffic::Sha256(mut fut),
                ) => {
                    let decoded_s_hs = fut.try_recv()?.ok_or_else(|| {
                        anyhow!("QS-1 server (SHA-256): s_hs_traffic was not decoded")
                    })?;
                    if !bool::from(decoded_s_hs.ct_eq(expected_s_hs_traffic)) {
                        bail!(
                            "QS-1 server (SHA-256): derived s_hs_traffic ({}) != expected ({})",
                            hex::encode(decoded_s_hs),
                            hex::encode(expected_s_hs_traffic)
                        );
                    }
                    let native = derive_all_native_secrets_z(z, h_ch_sh, h_ch_sf);
                    let h_bytes = aes128_ecb_block(&native.client_key_0, &[0u8; 16]);
                    (
                        CipherSuiteMode::Aes128GcmSha256,
                        h_ch_sf.to_vec(),
                        native.client_key_0.to_vec(),
                        native.client_iv_0,
                        h_bytes,
                    )
                }
                _ => unreachable!("HandshakeParams and DecodedServerHsTraffic always match"),
            };

        let h_macs = vm
            .get_macs(handles.h_ref)
            .map_err(|e| anyhow!("QS-1 server get_macs(H): {e}"))?;
        debug_assert_eq!(macs_to_bytes_16(h_macs), h_bytes);
        let h_auth = AuthElemProver {
            val: bytes_to_ghash_block(&h_bytes),
            mac: macs_to_ghash_vole(h_macs),
        };

        guard.disarm();
        Ok(Self {
            vm,
            cipher_suite,
            h_ch_sf: h_ch_sf_bytes,
            round_keys: handles.round_keys,
            client_iv_0_ref: handles.client_iv_0_ref,
            h_auth,
            client_key,
            client_iv_0,
            h_bytes,
            delta_v: dual.delta_v,
            qs2_sender: dual.qs2_sender.clone(),
            min_next_seq: 0,
            total_blocks_proven: 0,
            poisoned: dual.poisoned.clone(),
        })
    }

    /// Runs Connection Init for `TLS_AES_128_GCM_SHA256` with a 32-byte `z`
    /// (delegates to [`Qs1ServerState::init_connection_with_suite`]).
    pub async fn init_connection(
        ferret: &DualFerretServer,
        ctx: &mut Context,
        z: [u8; 32],
        h_ch_sh: [u8; 32],
        h_ch_sf: [u8; 32],
        expected_s_hs_traffic: [u8; 32],
    ) -> Result<Self> {
        Self::init_connection_with_suite(
            ctx,
            ferret,
            &z,
            &HandshakeParams::Sha256 {
                h_ch_sh,
                h_ch_sf,
                expected_s_hs_traffic,
            },
        )
        .await
    }

    /// Negotiated TLS 1.3 cipher suite mode for this connection.
    pub fn cipher_suite(&self) -> CipherSuiteMode {
        self.cipher_suite
    }

    /// Returns `true` if the backing `DualFerretServer` pool has been poisoned.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    /// Cumulative AES-GCM blocks proven on this persistent QS-1 VM.
    pub fn total_blocks_proven(&self) -> usize {
        self.total_blocks_proven
    }

    /// Native `client_key_0` slice known to Verifier (`V`): 32 bytes (AES-256) or 16 bytes (AES-128).
    pub fn client_key(&self) -> &[u8] {
        &self.client_key
    }

    /// Native 16-byte AES-128 `client_key_0` known to Verifier (`V`).
    /// Panics if called on an AES-256 connection; use [`Self::client_key`] for suite-agnostic access.
    pub fn client_key_0(&self) -> [u8; 16] {
        self.client_key
            .as_slice()
            .try_into()
            .expect("client_key_0() requires Aes128GcmSha256 (16-byte key)")
    }

    /// Native 32-byte AES-256 `client_key_0` when in `Aes256GcmSha384` mode.
    pub fn client_key_256(&self) -> Option<[u8; 32]> {
        self.client_key.as_slice().try_into().ok()
    }

    /// Native `client_iv_0` known to Verifier (`V`).
    pub fn client_iv_0(&self) -> [u8; 12] {
        self.client_iv_0
    }

    /// Native GHASH subkey `H = AES(client_key_0, 0^16)` known to Verifier (`V`).
    pub fn h_bytes(&self) -> [u8; 16] {
        self.h_bytes
    }

    fn native_aes_ecb_block(&self, input: &[u8; 16]) -> [u8; 16] {
        match self.cipher_suite {
            CipherSuiteMode::Aes256GcmSha384 => {
                let key: [u8; 32] = self
                    .client_key
                    .as_slice()
                    .try_into()
                    .expect("32-byte AES-256 key");
                aes256_ecb_block(&key, input)
            }
            CipherSuiteMode::Aes128GcmSha256 => {
                let key: [u8; 16] = self
                    .client_key
                    .as_slice()
                    .try_into()
                    .expect("16-byte AES-128 key");
                aes128_ecb_block(&key, input)
            }
        }
    }

    /// Proves Record 0 for turn `record_seq` on the persistent QS-1 VM, then runs QS-2 (as Verifier)
    /// and MASCOT Authenticated OLE-GHASH (when `layout.secret_block_indices()` is non-empty).
    pub async fn prove_record0(
        &mut self,
        ctx: &mut Context,
        record_seq: u64,
        layout: &Record0Layout,
        sid: [u8; 32],
    ) -> Result<ServerRecord0Out> {
        self.prove_record0_with_nullifier(ctx, record_seq, layout, sid, None)
            .await
    }

    /// Proves Record 0 for turn `record_seq` on the persistent QS-1 VM, then runs QS-2 (as Verifier),
    /// optionally proving a zero-leak JWT anti-Sybil nullifier hash on the exact same committed
    /// `secret_ref` wires, and finishes with MASCOT Authenticated OLE-GHASH.
    pub async fn prove_record0_with_nullifier(
        &mut self,
        ctx: &mut Context,
        record_seq: u64,
        layout: &Record0Layout,
        sid: [u8; 32],
        jwt_nullifier: Option<(&JwtNullifierSpec, [u8; 32])>,
    ) -> Result<ServerRecord0Out> {
        if self.is_poisoned() {
            bail!("QS-1 server: DualFerretServer pool is poisoned and cannot be reused");
        }
        if record_seq < self.min_next_seq {
            bail!(
                "QS-1 server: AES-GCM nonce reuse/rollback rejected (record_seq {record_seq} < min_next_seq {})",
                self.min_next_seq
            );
        }
        if record_seq >= MAX_AEAD_RECORDS_PER_KEY {
            bail!(
                "QS-1 server: AEAD record limit reached (record_seq {record_seq} >= {MAX_AEAD_RECORDS_PER_KEY})"
            );
        }
        layout.validate()?;
        if layout.header_len == 0 || layout.header_len > MAX_TLS_PLAINTEXT {
            bail!(
                "QS-1 server: Record0Layout header_len {} out of bounds (must be 1..={MAX_TLS_PLAINTEXT})",
                layout.header_len
            );
        }
        let inner_len = layout.inner_len();
        let m = layout.num_blocks();
        let new_total_blocks = self
            .total_blocks_proven
            .checked_add(m)
            .ok_or_else(|| anyhow!("QS-1 server: cumulative block count overflow"))?;
        if new_total_blocks > MAX_QS1_BLOCKS_PER_CONN {
            bail!(
                "QS-1 server: connection RAM budget exceeded ({new_total_blocks} > {MAX_QS1_BLOCKS_PER_CONN} blocks; rotate connection)"
            );
        }
        let secret_blocks = layout.secret_block_indices();
        if let Some((spec, _)) = jwt_nullifier {
            validate_jwt_nullifier_spec(layout, spec)?;
            if secret_blocks.is_empty() {
                bail!(
                    "QS-1 server: jwt_nullifier requested but Record0Layout has no secret blocks (cannot skip QS-2)"
                );
            }
        }

        // Advance monotonic sequence watermark & RAM accounting BEFORE any ZK/OT calls so a
        // failed or retried turn can NEVER reuse an AES-GCM nonce.
        self.min_next_seq = record_seq + 1;
        self.total_blocks_proven = new_total_blocks;

        let guard = PoisonGuard::new(&self.poisoned);
        let out = self
            .prove_record0_inner(
                ctx,
                record_seq,
                layout,
                sid,
                inner_len,
                m,
                secret_blocks,
                jwt_nullifier,
            )
            .await?;
        guard.disarm();
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    async fn prove_record0_inner(
        &mut self,
        ctx: &mut Context,
        record_seq: u64,
        layout: &Record0Layout,
        sid: [u8; 32],
        inner_len: usize,
        m: usize,
        secret_blocks: Vec<usize>,
        jwt_nullifier: Option<(&JwtNullifierSpec, [u8; 32])>,
    ) -> Result<ServerRecord0Out> {
        let k = secret_blocks.len();

        // --- Step A: QS-1 Record 0 blocks + H^2..H^{m+2} + Gf128QuadProof + t_pub ---
        let rec_handles = queue_qs1_record_aes(
            &mut self.vm,
            self.round_keys,
            self.client_iv_0_ref,
            record_seq,
            &layout.masked_inner_plaintext,
            &secret_blocks,
        )?;

        // Native H^1, H^2, ..., H^{m+2}
        let mut h_pow_bytes: Zeroizing<Vec<[u8; 16]>> = Zeroizing::new(Vec::with_capacity(m + 2));
        h_pow_bytes.push(self.h_bytes);
        for _ in 1..(m + 2) {
            let prev = *h_pow_bytes.last().unwrap();
            h_pow_bytes.push(ghash_mul_bytes(&prev, &self.h_bytes));
        }

        // Commit H^2..H^{m+2} (m + 1 private blocks, 0 AND gates)
        let mut h_pow_refs: Vec<Array<U8, 16>> = Vec::with_capacity(m + 1);
        for &hp in &h_pow_bytes[1..] {
            let r: Array<U8, 16> = self.vm.alloc()?;
            self.vm.mark_private(r)?;
            self.vm.assign(r, hp)?;
            self.vm.commit(r)?;
            h_pow_refs.push(r);
        }

        // Commit 1 random private mask `r_mask` for GF(2^128) QuickSilver quadratic check
        let r_mask_bytes: Zeroizing<[u8; 16]> = Zeroizing::new(rand::rng().random());
        let r_mask_ref: Array<U8, 16> = self.vm.alloc()?;
        self.vm.mark_private(r_mask_ref)?;
        self.vm.assign(r_mask_ref, *r_mask_bytes)?;
        self.vm.commit(r_mask_ref)?;

        // When k > 0, commit a fresh single-use random private mask `ole_chk_mask` for the
        // MASCOT OLE pre-eps consistency check so Prover learns zero bits about H / H^j.
        let ole_chk_mask_commit = if k > 0 {
            let bytes: Zeroizing<[u8; 16]> = Zeroizing::new(rand::rng().random());
            let r: Array<U8, 16> = self.vm.alloc()?;
            self.vm.mark_private(r)?;
            self.vm.assign(r, *bytes)?;
            self.vm.commit(r)?;
            Some((r, bytes))
        } else {
            None
        };

        self.vm
            .execute_all(ctx)
            .await
            .context("QS-1 server prove_record0 execute_all")?;

        // CRITICAL-1: Receive fresh verifier challenge AFTER all H^j and r_mask commitments
        // are locked in by `execute_all`.
        let quad_challenge: [u8; 32] = ctx
            .io_mut()
            .with_limit(128)
            .expect_next()
            .await
            .context("recv Gf128QuadProof post-commitment challenge")?;
        let quad_seed =
            derive_quad_transcript_seed(&self.h_ch_sf, &sid, record_seq, &quad_challenge);

        let pub_ct_blocks = collect_padded_blocks(rec_handles.pub_ct_futs, "QS-1 server C_pub")?;
        let sec_ks_blocks = collect_padded_blocks(rec_handles.sec_ks_futs, "QS-1 server KS_sec")?;

        // Extract AuthElemProver for E_K(J_0), H^1..H^{m+2}, and r_mask
        let nonce = gcm_nonce(&self.client_iv_0, record_seq);
        let e_k_j0_bytes = Zeroizing::new(self.native_aes_ecb_block(&gcm_j0(&nonce)));
        let e_k_j0_macs = self
            .vm
            .get_macs(rec_handles.e_k_j0_ref)
            .map_err(|e| anyhow!("QS-1 server get_macs(E_K(J_0)): {e}"))?;
        debug_assert_eq!(macs_to_bytes_16(e_k_j0_macs), *e_k_j0_bytes);
        let e_k_j0_auth = ZeroizeAuthProver(AuthElemProver {
            val: bytes_to_ghash_block(&e_k_j0_bytes),
            mac: macs_to_ghash_vole(e_k_j0_macs),
        });
        drop(e_k_j0_bytes);

        let mut h_powers = ZeroizeAuthProverVec(Vec::with_capacity(m + 2));
        h_powers.0.push(self.h_auth);
        for (&hp_ref, &hp_bytes) in h_pow_refs.iter().zip(h_pow_bytes[1..].iter()) {
            let macs = self
                .vm
                .get_macs(hp_ref)
                .map_err(|e| anyhow!("QS-1 server get_macs(H^j): {e}"))?;
            debug_assert_eq!(macs_to_bytes_16(macs), hp_bytes);
            h_powers.0.push(AuthElemProver {
                val: bytes_to_ghash_block(&hp_bytes),
                mac: macs_to_ghash_vole(macs),
            });
        }
        drop(h_pow_bytes);

        let r_mask_macs = self
            .vm
            .get_macs(r_mask_ref)
            .map_err(|e| anyhow!("QS-1 server get_macs(r_mask): {e}"))?;
        debug_assert_eq!(macs_to_bytes_16(r_mask_macs), *r_mask_bytes);
        let r_mask_auth = ZeroizeAuthProver(AuthElemProver {
            val: bytes_to_ghash_block(&r_mask_bytes),
            mac: macs_to_ghash_vole(r_mask_macs),
        });
        drop(r_mask_bytes);

        let mut ole_chk_mask = match ole_chk_mask_commit {
            Some((r_ref, bytes)) => {
                let macs = self
                    .vm
                    .get_macs(r_ref)
                    .map_err(|e| anyhow!("QS-1 server get_macs(ole_chk_mask): {e}"))?;
                debug_assert_eq!(macs_to_bytes_16(macs), *bytes);
                Some(ZeroizeAuthProver(AuthElemProver {
                    val: bytes_to_ghash_block(&bytes),
                    mac: macs_to_ghash_vole(macs),
                }))
            }
            None => None,
        };

        // Prove H^2 = H*H, H^3 = H^2*H, ..., H^{m+2} = H^{m+1}*H under post-commitment quad_seed
        let quad_triples = ZeroizeQuadProverVec(
            (0..(m + 1))
                .map(|j| (h_powers.0[j], h_powers.0[0], h_powers.0[j + 1]))
                .collect(),
        );
        let quad_proof: Gf128QuadProof =
            gf128_quad_prove(&quad_triples.0, r_mask_auth.0, &quad_seed);
        drop(quad_triples);
        drop(r_mask_auth);
        ctx.io_mut()
            .with_limit(128)
            .send(quad_proof)
            .await
            .context("send Gf128QuadProof")?;

        let aad_block = tls13_record_aad_block(inner_len + 16);
        let len_block = tls13_gcm_len_block(inner_len);
        let t_pub = ZeroizeAuthProver(compute_t_pub_prover(
            &h_powers.0,
            e_k_j0_auth.0,
            &aad_block,
            &len_block,
            &pub_ct_blocks,
            m,
        )?);
        drop(e_k_j0_auth);

        // If k == 0 (no secret blocks): skip QS-2 and MASCOT OLE; open t_pub directly!
        if k == 0 {
            if jwt_nullifier.is_some() {
                bail!("QS-1 server: cannot skip QS-2 when jwt_nullifier is requested");
            }
            ctx.io_mut()
                .with_limit(128)
                .send(TpubOpenMsg {
                    val: t_pub.0.val,
                    mac: t_pub.0.mac,
                })
                .await
                .context("send TpubOpenMsg (k=0)")?;
            return Ok(ServerRecord0Out {
                public_ct_blocks: pub_ct_blocks,
                secret_block_indices: secret_blocks,
                record_payload_len: inner_len + 16,
                qs2_nullifier_hash: None,
            });
        }

        // --- Step B: QS-2 (Verifier = V, Prover = P) ---
        let mut qs2 = ZkVerifier::new(Default::default(), self.delta_v, self.qs2_sender.clone());
        let total_secret = layout.total_secret_bytes();
        let secret_ref: Vector<U8> = qs2.alloc_vec(total_secret)?;
        qs2.mark_blind(secret_ref)?;
        qs2.commit(secret_ref)?;

        let mut qs2_handles = build_qs2_circuit(&mut qs2, layout, secret_ref, &sec_ks_blocks)?;
        let jwt_nullifier_handles = match jwt_nullifier {
            Some((spec, nullifier_salt)) => Some(queue_qs2_jwt_nullifier(
                &mut qs2,
                layout,
                secret_ref,
                spec,
                nullifier_salt,
            )?),
            None => None,
        };
        qs2.execute_all(ctx)
            .await
            .context("QS-2 server (ZK-Verifier) execute_all")?;

        let valid = qs2_handles
            .valid_fut
            .try_recv()?
            .ok_or_else(|| anyhow!("QS-2 server: valid_byte was not decoded"))?;
        if valid != 0xff {
            bail!(
                "QS-2 server rejected secret header bytes: printable ASCII check failed (got 0x{valid:02x})"
            );
        }

        let qs2_nullifier_hash = match jwt_nullifier_handles {
            Some(handles) => Some(
                handles
                    .resolve()
                    .context("QS-2 server JWT nullifier verification failed")?,
            ),
            None => None,
        };

        let mut k_c_elems = ZeroizeAuthVerifierVec(Vec::with_capacity(k));
        for c_ref in &qs2_handles.c_block_refs {
            let keys = qs2
                .get_keys(*c_ref)
                .map_err(|e| anyhow!("QS-2 server get_keys(C_sec): {e}"))?;
            k_c_elems.0.push(AuthElemVerifier {
                key: keys_to_ghash_vole(keys),
            });
        }

        // --- Step C: MASCOT tau=3 Authenticated OLE-GHASH ---
        // For secret block `blk`, its GHASH power is H^{m + 1 - blk} = h_powers[m - blk].
        let h_sec_powers = ZeroizeAuthProverVec(
            secret_blocks.iter().map(|&blk| h_powers.0[m - blk]).collect(),
        );
        drop(h_powers);

        let ole_rcot_count = MASCOT_TAU * 128 * k;
        let RCOTSenderOutput {
            keys: rcot_keys_raw,
            ..
        } = take_sender_rcots(&mut self.qs2_sender, ctx, ole_rcot_count).await?;
        let rcot_keys = ZeroizeBlockVec(rcot_keys_raw);

        let ole_sid = derive_mascot_ole_sid(&self.h_ch_sf, &sid, record_seq);
        let (mut ole_v_state, v1_msg): (_, MascotOleV1Msg) = mascot_ole_verifier_round1(
            &ole_sid,
            self.delta_v.into_inner(),
            &rcot_keys.0,
            t_pub.0,
            &h_sec_powers.0,
        )?;
        drop(rcot_keys);
        drop(h_sec_powers);
        drop(t_pub);

        let v1_frame_limit = 64usize.saturating_add(ole_rcot_count.saturating_mul(32));
        ctx.io_mut()
            .with_limit(v1_frame_limit)
            .send(v1_msg)
            .await
            .context("send MascotOleV1Msg")?;

        // Pre-eps random linear consistency check (blocks selective-failure oracle before eps).
        let check_challenge: MascotOleCheckChallenge = ctx
            .io_mut()
            .with_limit(1024)
            .expect_next()
            .await
            .context("recv MascotOleCheckChallenge")?;
        let chk_mask = ole_chk_mask
            .take()
            .ok_or_else(|| anyhow!("QS-1 server: missing ole_chk_mask for k > 0"))?;
        let check_resp: MascotOleCheckResp =
            mascot_ole_verifier_check(&mut ole_v_state, chk_mask.0, &check_challenge)?;
        drop(chk_mask);
        ctx.io_mut()
            .with_limit(1024)
            .send(check_resp)
            .await
            .context("send MascotOleCheckResp")?;

        let p1_frame_limit = 1024usize.saturating_add(k.saturating_mul(32));
        let p1_msg: MascotOleP1Msg = ctx
            .io_mut()
            .with_limit(p1_frame_limit)
            .expect_next()
            .await
            .context("recv MascotOleP1Msg")?;

        let v2_msg: MascotOleV2Msg = mascot_ole_verifier_round2(ole_v_state, &k_c_elems.0, &p1_msg)?;
        drop(k_c_elems);
        ctx.io_mut()
            .with_limit(1024)
            .send(v2_msg)
            .await
            .context("send MascotOleV2Msg")?;

        Ok(ServerRecord0Out {
            public_ct_blocks: pub_ct_blocks,
            secret_block_indices: secret_blocks,
            record_payload_len: inner_len + 16,
            qs2_nullifier_hash,
        })
    }

    /// Optional Step D (`--strict-body-zk`): proves a non-secret TLS 1.3 body record
    /// (`inner_plaintext`, which includes the trailing `0x17` inner content-type byte)
    /// using the same persistent QS-1 VM, opens `t_pub`, and returns the verified `RawRecord`.
    pub async fn prove_plaintext_record(
        &mut self,
        ctx: &mut Context,
        record_seq: u64,
        inner_plaintext: &[u8],
        sid: [u8; 32],
    ) -> Result<RawRecord> {
        if self.is_poisoned() {
            bail!("QS-1 server: DualFerretServer pool is poisoned and cannot be reused");
        }
        if record_seq < self.min_next_seq {
            bail!(
                "QS-1 server: AES-GCM nonce reuse/rollback rejected (record_seq {record_seq} < min_next_seq {})",
                self.min_next_seq
            );
        }
        if record_seq >= MAX_AEAD_RECORDS_PER_KEY {
            bail!(
                "QS-1 server: AEAD record limit reached (record_seq {record_seq} >= {MAX_AEAD_RECORDS_PER_KEY})"
            );
        }
        let inner_len = inner_plaintext.len();
        if inner_len == 0 || inner_len > MAX_TLS_PLAINTEXT + 1 {
            bail!(
                "QS-1 server: TLS 1.3 inner plaintext length {inner_len} out of bounds (must be 1..={})",
                MAX_TLS_PLAINTEXT + 1
            );
        }
        if inner_plaintext.last() != Some(&CONTENT_APPLICATION_DATA) {
            bail!(
                "QS-1 server: TLS 1.3 inner plaintext must end with application_data 0x{:02x}, got {:?}",
                CONTENT_APPLICATION_DATA,
                inner_plaintext.last()
            );
        }
        let m = inner_len.div_ceil(16);
        let new_total_blocks = self
            .total_blocks_proven
            .checked_add(m)
            .ok_or_else(|| anyhow!("QS-1 server: cumulative block count overflow"))?;
        if new_total_blocks > MAX_QS1_BLOCKS_PER_CONN {
            bail!(
                "QS-1 server: connection RAM budget exceeded ({new_total_blocks} > {MAX_QS1_BLOCKS_PER_CONN} blocks; rotate connection)"
            );
        }

        // Advance monotonic sequence watermark & RAM accounting BEFORE any ZK/OT calls.
        self.min_next_seq = record_seq + 1;
        self.total_blocks_proven = new_total_blocks;

        let guard = PoisonGuard::new(&self.poisoned);
        let rec = self
            .prove_plaintext_record_inner(ctx, record_seq, inner_plaintext, sid, inner_len, m)
            .await?;
        guard.disarm();
        Ok(rec)
    }

    async fn prove_plaintext_record_inner(
        &mut self,
        ctx: &mut Context,
        record_seq: u64,
        inner_plaintext: &[u8],
        sid: [u8; 32],
        inner_len: usize,
        m: usize,
    ) -> Result<RawRecord> {
        let rec_handles = queue_qs1_record_aes(
            &mut self.vm,
            self.round_keys,
            self.client_iv_0_ref,
            record_seq,
            inner_plaintext,
            &[],
        )?;

        let mut h_pow_bytes: Zeroizing<Vec<[u8; 16]>> = Zeroizing::new(Vec::with_capacity(m + 2));
        h_pow_bytes.push(self.h_bytes);
        for _ in 1..(m + 2) {
            let prev = *h_pow_bytes.last().unwrap();
            h_pow_bytes.push(ghash_mul_bytes(&prev, &self.h_bytes));
        }

        let mut h_pow_refs: Vec<Array<U8, 16>> = Vec::with_capacity(m + 1);
        for &hp in &h_pow_bytes[1..] {
            let r: Array<U8, 16> = self.vm.alloc()?;
            self.vm.mark_private(r)?;
            self.vm.assign(r, hp)?;
            self.vm.commit(r)?;
            h_pow_refs.push(r);
        }

        let r_mask_bytes: Zeroizing<[u8; 16]> = Zeroizing::new(rand::rng().random());
        let r_mask_ref: Array<U8, 16> = self.vm.alloc()?;
        self.vm.mark_private(r_mask_ref)?;
        self.vm.assign(r_mask_ref, *r_mask_bytes)?;
        self.vm.commit(r_mask_ref)?;

        self.vm
            .execute_all(ctx)
            .await
            .context("QS-1 server prove_plaintext_record execute_all")?;

        // CRITICAL-1: Receive fresh verifier challenge AFTER all H^j and r_mask commitments
        // are locked in by `execute_all`.
        let quad_challenge: [u8; 32] = ctx
            .io_mut()
            .with_limit(128)
            .expect_next()
            .await
            .context("recv body Gf128QuadProof post-commitment challenge")?;
        let quad_seed =
            derive_quad_transcript_seed(&self.h_ch_sf, &sid, record_seq, &quad_challenge);

        let pub_ct_blocks =
            collect_padded_blocks(rec_handles.pub_ct_futs, "QS-1 server body C_pub")?;

        let nonce = gcm_nonce(&self.client_iv_0, record_seq);
        let e_k_j0_bytes = Zeroizing::new(self.native_aes_ecb_block(&gcm_j0(&nonce)));
        let e_k_j0_macs = self
            .vm
            .get_macs(rec_handles.e_k_j0_ref)
            .map_err(|e| anyhow!("QS-1 server body get_macs(E_K(J_0)): {e}"))?;
        debug_assert_eq!(macs_to_bytes_16(e_k_j0_macs), *e_k_j0_bytes);
        let e_k_j0_auth = ZeroizeAuthProver(AuthElemProver {
            val: bytes_to_ghash_block(&e_k_j0_bytes),
            mac: macs_to_ghash_vole(e_k_j0_macs),
        });
        drop(e_k_j0_bytes);

        let mut h_powers = ZeroizeAuthProverVec(Vec::with_capacity(m + 2));
        h_powers.0.push(self.h_auth);
        for (&hp_ref, &hp_bytes) in h_pow_refs.iter().zip(h_pow_bytes[1..].iter()) {
            let macs = self
                .vm
                .get_macs(hp_ref)
                .map_err(|e| anyhow!("QS-1 server body get_macs(H^j): {e}"))?;
            debug_assert_eq!(macs_to_bytes_16(macs), hp_bytes);
            h_powers.0.push(AuthElemProver {
                val: bytes_to_ghash_block(&hp_bytes),
                mac: macs_to_ghash_vole(macs),
            });
        }
        drop(h_pow_bytes);

        let r_mask_macs = self
            .vm
            .get_macs(r_mask_ref)
            .map_err(|e| anyhow!("QS-1 server body get_macs(r_mask): {e}"))?;
        let r_mask_auth = ZeroizeAuthProver(AuthElemProver {
            val: bytes_to_ghash_block(&r_mask_bytes),
            mac: macs_to_ghash_vole(r_mask_macs),
        });
        drop(r_mask_bytes);

        let quad_triples = ZeroizeQuadProverVec(
            (0..(m + 1))
                .map(|j| (h_powers.0[j], h_powers.0[0], h_powers.0[j + 1]))
                .collect(),
        );
        let quad_proof = gf128_quad_prove(&quad_triples.0, r_mask_auth.0, &quad_seed);
        drop(quad_triples);
        drop(r_mask_auth);
        ctx.io_mut()
            .with_limit(128)
            .send(quad_proof)
            .await
            .context("send body Gf128QuadProof")?;

        let aad_block = tls13_record_aad_block(inner_len + 16);
        let len_block = tls13_gcm_len_block(inner_len);
        let t_pub = ZeroizeAuthProver(compute_t_pub_prover(
            &h_powers.0,
            e_k_j0_auth.0,
            &aad_block,
            &len_block,
            &pub_ct_blocks,
            m,
        )?);
        drop(e_k_j0_auth);
        drop(h_powers);

        ctx.io_mut()
            .with_limit(128)
            .send(TpubOpenMsg {
                val: t_pub.0.val,
                mac: t_pub.0.mac,
            })
            .await
            .context("send body TpubOpenMsg")?;

        let tag_bytes = ghash_block_to_bytes(t_pub.0.val);
        drop(t_pub);
        Ok(assemble_plaintext_record(inner_len, &pub_ct_blocks, tag_bytes))
    }
}

/// Persistent per-connection QS-1 state on the TLS Prover / Client (`P`, ZK-Verifier in QS-1).
///
/// Created once per TLS 1.3 connection via [`Qs1ClientState::init_connection_with_suite`] (or
/// [`Qs1ClientState::init_connection`]) and reused across all turns on that keep-alive connection
/// with **0 SHA-384 / SHA-256 compressions** on Turns 2..N.
pub struct Qs1ClientState {
    vm: ZkVerifier<BorrowedRcot<FerretSender>>,
    cipher_suite: CipherSuiteMode,
    h_ch_sf: Vec<u8>,
    delta_p: Delta,
    round_keys: AesRoundKeys,
    client_iv_0_ref: Array<U8, 12>,
    h_auth: AuthElemVerifier,
    qs2_receiver: BorrowedRcot<FerretReceiver>,
    min_next_seq: u64,
    total_blocks_proven: usize,
    poisoned: Arc<AtomicBool>,
}

impl Drop for Qs1ClientState {
    fn drop(&mut self) {
        zeroize_delta(&mut self.delta_p);
        zeroize_block(&mut self.h_auth.key);
    }
}

impl Qs1ClientState {
    /// Runs Connection Init once per TLS 1.3 connection supporting BOTH NSA CNSA 2.0
    /// (`TLS_AES_256_GCM_SHA384` + 64-byte `X25519MLKEM768` or 32-byte `Z`) and
    /// `TLS_AES_128_GCM_SHA256` (32-byte or 64-byte `Z`), verifying that Verifier's
    /// private `Z` produces `expected_s_hs_traffic`.
    pub async fn init_connection_with_suite(
        ctx: &mut Context,
        dual: &DualFerretClient,
        z_len: usize,
        params: &HandshakeParams,
    ) -> Result<Self> {
        if dual.is_poisoned() {
            bail!("QS-1 client: DualFerretClient pool is poisoned and cannot be reused");
        }
        if z_len != 32 && z_len != 64 {
            bail!(
                "QS-1 client: unsupported shared secret Z length {z_len} (expected 32 or 64 bytes)"
            );
        }

        let guard = PoisonGuard::new(&dual.poisoned);
        let mut vm = ZkVerifier::new(Default::default(), dual.delta_p, dual.qs1_sender.clone());

        let z_ref: Vector<U8> = vm.alloc_vec(z_len)?;
        vm.mark_blind(z_ref)?;
        vm.commit(z_ref)?;

        let handles = match params {
            HandshakeParams::Sha384 {
                h_ch_sh, h_ch_sf, ..
            } => build_qs1_key_schedule_sha384(&mut vm, z_ref, z_len, h_ch_sh, h_ch_sf)?,
            HandshakeParams::Sha256 {
                h_ch_sh, h_ch_sf, ..
            } => build_qs1_key_schedule_sha256(&mut vm, z_ref, h_ch_sh, h_ch_sf)?,
        };

        vm.execute_all(ctx)
            .await
            .context("QS-1 client init_connection_with_suite execute_all")?;

        let (cipher_suite, h_ch_sf_bytes) = match (params, handles.s_hs_fut) {
            (
                HandshakeParams::Sha384 {
                    h_ch_sf,
                    expected_s_hs_traffic,
                    ..
                },
                DecodedServerHsTraffic::Sha384(mut fut),
            ) => {
                let decoded_s_hs = fut
                    .try_recv()?
                    .ok_or_else(|| anyhow!("QS-1 client (SHA-384): s_hs_traffic was not decoded"))?;
                if !bool::from(decoded_s_hs.ct_eq(expected_s_hs_traffic)) {
                    bail!(
                        "QS-1 client (SHA-384) rejected Z: derived s_hs_traffic ({}) != expected ({})",
                        hex::encode(decoded_s_hs),
                        hex::encode(expected_s_hs_traffic)
                    );
                }
                (CipherSuiteMode::Aes256GcmSha384, h_ch_sf.to_vec())
            }
            (
                HandshakeParams::Sha256 {
                    h_ch_sf,
                    expected_s_hs_traffic,
                    ..
                },
                DecodedServerHsTraffic::Sha256(mut fut),
            ) => {
                let decoded_s_hs = fut
                    .try_recv()?
                    .ok_or_else(|| anyhow!("QS-1 client (SHA-256): s_hs_traffic was not decoded"))?;
                if !bool::from(decoded_s_hs.ct_eq(expected_s_hs_traffic)) {
                    bail!(
                        "QS-1 client (SHA-256) rejected Z: derived s_hs_traffic ({}) != expected ({})",
                        hex::encode(decoded_s_hs),
                        hex::encode(expected_s_hs_traffic)
                    );
                }
                (CipherSuiteMode::Aes128GcmSha256, h_ch_sf.to_vec())
            }
            _ => unreachable!("HandshakeParams and DecodedServerHsTraffic always match"),
        };

        let h_keys = vm
            .get_keys(handles.h_ref)
            .map_err(|e| anyhow!("QS-1 client get_keys(H): {e}"))?;
        let h_auth = AuthElemVerifier {
            key: keys_to_ghash_vole(h_keys),
        };

        guard.disarm();
        Ok(Self {
            vm,
            cipher_suite,
            h_ch_sf: h_ch_sf_bytes,
            delta_p: dual.delta_p,
            round_keys: handles.round_keys,
            client_iv_0_ref: handles.client_iv_0_ref,
            h_auth,
            qs2_receiver: dual.qs2_receiver.clone(),
            min_next_seq: 0,
            total_blocks_proven: 0,
            poisoned: dual.poisoned.clone(),
        })
    }

    /// Runs Connection Init for `TLS_AES_128_GCM_SHA256` with a 32-byte `z`
    /// (delegates to [`Qs1ClientState::init_connection_with_suite`]).
    pub async fn init_connection(
        ferret: &DualFerretClient,
        ctx: &mut Context,
        h_ch_sh: [u8; 32],
        h_ch_sf: [u8; 32],
        expected_s_hs_traffic: [u8; 32],
    ) -> Result<Self> {
        Self::init_connection_with_suite(
            ctx,
            ferret,
            32,
            &HandshakeParams::Sha256 {
                h_ch_sh,
                h_ch_sf,
                expected_s_hs_traffic,
            },
        )
        .await
    }

    /// Negotiated TLS 1.3 cipher suite mode for this connection.
    pub fn cipher_suite(&self) -> CipherSuiteMode {
        self.cipher_suite
    }

    /// Returns `true` if the backing `DualFerretClient` pool has been poisoned.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    /// Cumulative AES-GCM blocks verified on this persistent QS-1 VM.
    pub fn total_blocks_proven(&self) -> usize {
        self.total_blocks_proven
    }

    /// Verifies Record 0 for turn `record_seq` on the persistent QS-1 VM, proves secret header
    /// bytes in QS-2, runs MASCOT Authenticated OLE-GHASH, and assembles the exact TLS 1.3 `RawRecord`.
    pub async fn verify_record0(
        &mut self,
        ctx: &mut Context,
        record_seq: u64,
        layout: &Record0Layout,
        secret_bytes: &[u8],
        sid: [u8; 32],
    ) -> Result<RawRecord> {
        let (raw_record, _qs2_nullifier_hash) = self
            .verify_record0_with_nullifier(ctx, record_seq, layout, secret_bytes, sid, None)
            .await?;
        Ok(raw_record)
    }

    /// Verifies Record 0 for turn `record_seq` on the persistent QS-1 VM, proves secret header
    /// bytes in QS-2 (optionally proving a zero-leak JWT anti-Sybil nullifier hash on the exact
    /// same committed `secret_ref` wires), runs MASCOT Authenticated OLE-GHASH, and returns
    /// `(raw_record, qs2_nullifier_hash)`.
    pub async fn verify_record0_with_nullifier(
        &mut self,
        ctx: &mut Context,
        record_seq: u64,
        layout: &Record0Layout,
        secret_bytes: &[u8],
        sid: [u8; 32],
        jwt_nullifier: Option<(&JwtNullifierSpec, [u8; 32])>,
    ) -> Result<(RawRecord, Option<[u8; 32]>)> {
        if self.is_poisoned() {
            bail!("QS-1 client: DualFerretClient pool is poisoned and cannot be reused");
        }
        if record_seq < self.min_next_seq {
            bail!(
                "QS-1 client: AES-GCM nonce reuse/rollback rejected (record_seq {record_seq} < min_next_seq {})",
                self.min_next_seq
            );
        }
        if record_seq >= MAX_AEAD_RECORDS_PER_KEY {
            bail!(
                "QS-1 client: AEAD record limit reached (record_seq {record_seq} >= {MAX_AEAD_RECORDS_PER_KEY})"
            );
        }
        layout.validate()?;
        if layout.header_len == 0 || layout.header_len > MAX_TLS_PLAINTEXT {
            bail!(
                "QS-1 client: Record0Layout header_len {} out of bounds (must be 1..={MAX_TLS_PLAINTEXT})",
                layout.header_len
            );
        }
        if secret_bytes.len() != layout.total_secret_bytes() {
            bail!(
                "secret_bytes len {} != layout.total_secret_bytes() ({})",
                secret_bytes.len(),
                layout.total_secret_bytes()
            );
        }

        let inner_len = layout.inner_len();
        let m = layout.num_blocks();
        let new_total_blocks = self
            .total_blocks_proven
            .checked_add(m)
            .ok_or_else(|| anyhow!("QS-1 client: cumulative block count overflow"))?;
        if new_total_blocks > MAX_QS1_BLOCKS_PER_CONN {
            bail!(
                "QS-1 client: connection RAM budget exceeded ({new_total_blocks} > {MAX_QS1_BLOCKS_PER_CONN} blocks; rotate connection)"
            );
        }
        let secret_blocks = layout.secret_block_indices();
        if let Some((spec, _)) = jwt_nullifier {
            validate_jwt_nullifier_spec(layout, spec)?;
            if secret_blocks.is_empty() {
                bail!(
                    "QS-1 client: jwt_nullifier requested but Record0Layout has no secret blocks (cannot skip QS-2)"
                );
            }
        }

        // Advance monotonic sequence watermark & RAM accounting BEFORE any ZK/OT calls.
        self.min_next_seq = record_seq + 1;
        self.total_blocks_proven = new_total_blocks;

        let guard = PoisonGuard::new(&self.poisoned);
        let out = self
            .verify_record0_inner(
                ctx,
                record_seq,
                layout,
                secret_bytes,
                sid,
                inner_len,
                m,
                secret_blocks,
                jwt_nullifier,
            )
            .await?;
        guard.disarm();
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    async fn verify_record0_inner(
        &mut self,
        ctx: &mut Context,
        record_seq: u64,
        layout: &Record0Layout,
        secret_bytes: &[u8],
        sid: [u8; 32],
        inner_len: usize,
        m: usize,
        secret_blocks: Vec<usize>,
        jwt_nullifier: Option<(&JwtNullifierSpec, [u8; 32])>,
    ) -> Result<(RawRecord, Option<[u8; 32]>)> {
        let k = secret_blocks.len();

        // --- Step A: QS-1 Record 0 blocks + H^2..H^{m+2} + Gf128QuadProof + t_pub ---
        let rec_handles = queue_qs1_record_aes(
            &mut self.vm,
            self.round_keys,
            self.client_iv_0_ref,
            record_seq,
            &layout.masked_inner_plaintext,
            &secret_blocks,
        )?;

        let mut h_pow_refs: Vec<Array<U8, 16>> = Vec::with_capacity(m + 1);
        for _ in 0..(m + 1) {
            let r: Array<U8, 16> = self.vm.alloc()?;
            self.vm.mark_blind(r)?;
            self.vm.commit(r)?;
            h_pow_refs.push(r);
        }

        let r_mask_ref: Array<U8, 16> = self.vm.alloc()?;
        self.vm.mark_blind(r_mask_ref)?;
        self.vm.commit(r_mask_ref)?;

        let ole_chk_mask_ref = if k > 0 {
            let r: Array<U8, 16> = self.vm.alloc()?;
            self.vm.mark_blind(r)?;
            self.vm.commit(r)?;
            Some(r)
        } else {
            None
        };

        self.vm
            .execute_all(ctx)
            .await
            .context("QS-1 client verify_record0 execute_all")?;

        // CRITICAL-1: Sample fresh CSPRNG challenge AFTER all prover H^j and r_mask
        // commitments are locked in by `execute_all`.
        let quad_challenge: [u8; 32] = rand::rng().random();
        ctx.io_mut()
            .with_limit(128)
            .send(quad_challenge)
            .await
            .context("send Gf128QuadProof post-commitment challenge")?;
        let quad_seed =
            derive_quad_transcript_seed(&self.h_ch_sf, &sid, record_seq, &quad_challenge);

        let pub_ct_blocks = collect_padded_blocks(rec_handles.pub_ct_futs, "QS-1 client C_pub")?;
        let sec_ks_blocks = collect_padded_blocks(rec_handles.sec_ks_futs, "QS-1 client KS_sec")?;

        let e_k_j0_keys = self
            .vm
            .get_keys(rec_handles.e_k_j0_ref)
            .map_err(|e| anyhow!("QS-1 client get_keys(E_K(J_0)): {e}"))?;
        let e_k_j0_auth = ZeroizeAuthVerifier(AuthElemVerifier {
            key: keys_to_ghash_vole(e_k_j0_keys),
        });

        let mut k_h_powers = ZeroizeAuthVerifierVec(Vec::with_capacity(m + 2));
        k_h_powers.0.push(self.h_auth);
        for &hp_ref in &h_pow_refs {
            let keys = self
                .vm
                .get_keys(hp_ref)
                .map_err(|e| anyhow!("QS-1 client get_keys(H^j): {e}"))?;
            k_h_powers.0.push(AuthElemVerifier {
                key: keys_to_ghash_vole(keys),
            });
        }

        let r_mask_keys = self
            .vm
            .get_keys(r_mask_ref)
            .map_err(|e| anyhow!("QS-1 client get_keys(r_mask): {e}"))?;
        let r_mask_auth = ZeroizeAuthVerifier(AuthElemVerifier {
            key: keys_to_ghash_vole(r_mask_keys),
        });

        let mut k_ole_chk_mask = match ole_chk_mask_ref {
            Some(r_ref) => {
                let keys = self
                    .vm
                    .get_keys(r_ref)
                    .map_err(|e| anyhow!("QS-1 client get_keys(ole_chk_mask): {e}"))?;
                Some(ZeroizeAuthVerifier(AuthElemVerifier {
                    key: keys_to_ghash_vole(keys),
                }))
            }
            None => None,
        };

        // Verify H^2 = H*H, ..., H^{m+2} = H^{m+1}*H under post-commitment quad_seed
        let quad_proof: Gf128QuadProof = ctx
            .io_mut()
            .with_limit(128)
            .expect_next()
            .await
            .context("recv Gf128QuadProof")?;
        let quad_triples = ZeroizeQuadVerifierVec(
            (0..(m + 1))
                .map(|j| (k_h_powers.0[j], k_h_powers.0[0], k_h_powers.0[j + 1]))
                .collect(),
        );
        gf128_quad_verify(
            &quad_triples.0,
            r_mask_auth.0,
            self.delta_p.into_inner(),
            &quad_proof,
            &quad_seed,
        )
        .context("verify Gf128QuadProof for H^2..H^{m+2}")?;
        drop(quad_triples);
        drop(r_mask_auth);

        let aad_block = tls13_record_aad_block(inner_len + 16);
        let len_block = tls13_gcm_len_block(inner_len);
        let k_t_pub = ZeroizeAuthVerifier(compute_t_pub_verifier(
            &k_h_powers.0,
            e_k_j0_auth.0,
            &aad_block,
            &len_block,
            &pub_ct_blocks,
            m,
        )?);
        drop(e_k_j0_auth);

        // If k == 0 (no secret blocks): verify opened t_pub MAC directly and assemble Record 0!
        if k == 0 {
            if jwt_nullifier.is_some() {
                bail!("QS-1 client: cannot skip QS-2 when jwt_nullifier is requested");
            }
            let open_msg: TpubOpenMsg = ctx
                .io_mut()
                .with_limit(128)
                .expect_next()
                .await
                .context("recv TpubOpenMsg (k=0)")?;
            let expected_mac = k_t_pub.0.key ^ open_msg.val.gfmul(*self.delta_p.as_block());
            if !bool::from(open_msg.mac.to_bytes().ct_eq(&expected_mac.to_bytes())) {
                bail!("QS-1 client: t_pub MAC verification failed (k=0)");
            }
            let tag_bytes = ghash_block_to_bytes(open_msg.val);
            return Ok((
                assemble_plaintext_record(inner_len, &pub_ct_blocks, tag_bytes),
                None,
            ));
        }

        // --- Step B: QS-2 (Prover = P, Verifier = V) ---
        let mut qs2 = ZkProver::new(Default::default(), self.qs2_receiver.clone());
        let total_secret = layout.total_secret_bytes();
        let secret_ref: Vector<U8> = qs2.alloc_vec(total_secret)?;
        qs2.mark_private(secret_ref)?;
        qs2.assign(secret_ref, secret_bytes.to_vec())?;
        qs2.commit(secret_ref)?;

        let mut qs2_handles = build_qs2_circuit(&mut qs2, layout, secret_ref, &sec_ks_blocks)?;
        let jwt_nullifier_handles = match jwt_nullifier {
            Some((spec, nullifier_salt)) => Some(queue_qs2_jwt_nullifier(
                &mut qs2,
                layout,
                secret_ref,
                spec,
                nullifier_salt,
            )?),
            None => None,
        };
        qs2.execute_all(ctx)
            .await
            .context("QS-2 client (ZK-Prover) execute_all")?;

        let valid = qs2_handles
            .valid_fut
            .try_recv()?
            .ok_or_else(|| anyhow!("QS-2 client: valid_byte was not decoded"))?;
        if valid != 0xff {
            bail!(
                "QS-2 client: secret header bytes failed printable ASCII validation (got 0x{valid:02x})"
            );
        }

        let qs2_nullifier_hash = match jwt_nullifier_handles {
            Some(handles) => Some(
                handles
                    .resolve()
                    .context("QS-2 client JWT nullifier verification failed")?,
            ),
            None => None,
        };

        // Compute native secret ciphertext blocks `C_secret_t = M_secret_t ^ KS_t` (zeroed past inner_len)
        let plain_sec_blocks = Zeroizing::new(layout.build_secret_plaintext_blocks(secret_bytes)?);
        let mut c_secret_bytes: Vec<(usize, [u8; 16])> = Vec::with_capacity(k);
        let mut c_elems = ZeroizeAuthProverVec(Vec::with_capacity(k));
        for ((&(blk, ks_padded), pt_blk), &c_ref) in sec_ks_blocks
            .iter()
            .zip(plain_sec_blocks.iter())
            .zip(qs2_handles.c_block_refs.iter())
        {
            let mut ct_blk = [0u8; 16];
            for i in 0..16 {
                ct_blk[i] = pt_blk[i] ^ ks_padded[i];
            }
            let macs = qs2
                .get_macs(c_ref)
                .map_err(|e| anyhow!("QS-2 client get_macs(C_sec): {e}"))?;
            debug_assert_eq!(macs_to_bytes_16(macs), ct_blk);
            c_elems.0.push(AuthElemProver {
                val: bytes_to_ghash_block(&ct_blk),
                mac: macs_to_ghash_vole(macs),
            });
            c_secret_bytes.push((blk, ct_blk));
        }
        drop(plain_sec_blocks);

        // --- Step C: MASCOT tau=3 Authenticated OLE-GHASH ---
        let k_h_sec_powers = ZeroizeAuthVerifierVec(
            secret_blocks.iter().map(|&blk| k_h_powers.0[m - blk]).collect(),
        );
        drop(k_h_powers);

        let ole_rcot_count = MASCOT_TAU * 128 * k;
        let RCOTReceiverOutput {
            choices: rcot_choices_raw,
            msgs: rcot_macs_raw,
            ..
        } = take_receiver_rcots(&mut self.qs2_receiver, ctx, ole_rcot_count).await?;
        let rcot_choices = Zeroizing::new(rcot_choices_raw);
        let rcot_macs = ZeroizeBlockVec(rcot_macs_raw);

        let v1_frame_limit = 64usize.saturating_add(ole_rcot_count.saturating_mul(32));
        let v1_msg: MascotOleV1Msg = ctx
            .io_mut()
            .with_limit(v1_frame_limit)
            .expect_next()
            .await
            .context("recv MascotOleV1Msg")?;

        // Pre-eps random linear consistency check (blocks selective-failure oracle before eps).
        let s_seed: [u8; 32] = rand::rng().random();
        let ole_sid = derive_mascot_ole_sid(&self.h_ch_sf, &sid, record_seq);
        let (ole_pre_state, check_challenge): (_, MascotOleCheckChallenge) =
            mascot_ole_prover_prepare_check(
                &ole_sid,
                k,
                &rcot_choices,
                &rcot_macs.0,
                &v1_msg,
                s_seed,
            )?;
        drop(rcot_choices);
        drop(rcot_macs);
        ctx.io_mut()
            .with_limit(1024)
            .send(check_challenge)
            .await
            .context("send MascotOleCheckChallenge")?;

        let check_resp: MascotOleCheckResp = ctx
            .io_mut()
            .with_limit(1024)
            .expect_next()
            .await
            .context("recv MascotOleCheckResp")?;
        let k_chk_mask = k_ole_chk_mask
            .take()
            .ok_or_else(|| anyhow!("QS-1 client: missing k_ole_chk_mask for k > 0"))?;
        let ole_checked_state = mascot_ole_prover_verify_check(
            ole_pre_state,
            k_chk_mask.0,
            &k_h_sec_powers.0,
            self.delta_p.into_inner(),
            &check_resp,
        )
        .context("mascot_ole_prover_verify_check pre-eps consistency check")?;
        drop(k_chk_mask);

        // Draw fresh combination seed r_seed ONLY AFTER the pre-eps consistency check succeeds.
        let r_seed: [u8; 32] = rand::rng().random();
        let (ole_p_state, p1_msg): (_, MascotOleP1Msg) =
            mascot_ole_prover_round1(ole_checked_state, &c_elems.0, r_seed)?;
        drop(c_elems);
        let p1_frame_limit = 1024usize.saturating_add(k.saturating_mul(32));
        ctx.io_mut()
            .with_limit(p1_frame_limit)
            .send(p1_msg)
            .await
            .context("send MascotOleP1Msg")?;

        let v2_msg: MascotOleV2Msg = ctx
            .io_mut()
            .with_limit(1024)
            .expect_next()
            .await
            .context("recv MascotOleV2Msg")?;

        let tag_bytes: [u8; 16] = mascot_ole_prover_finish(
            ole_p_state,
            k_t_pub.0,
            &k_h_sec_powers.0,
            self.delta_p.into_inner(),
            &v2_msg,
        )
        .context("mascot_ole_prover_finish tag verification")?;
        drop(k_t_pub);
        drop(k_h_sec_powers);

        Ok((
            assemble_record0(
                inner_len,
                m,
                &pub_ct_blocks,
                &c_secret_bytes,
                tag_bytes,
            ),
            qs2_nullifier_hash,
        ))
    }

    /// Optional Step D (`--strict-body-zk`): verifies a non-secret TLS 1.3 body record
    /// (`inner_plaintext`, including the trailing `0x17` inner content-type byte) on the same
    /// persistent QS-1 VM and returns the verified `RawRecord`.
    pub async fn verify_plaintext_record(
        &mut self,
        ctx: &mut Context,
        record_seq: u64,
        inner_plaintext: &[u8],
        sid: [u8; 32],
    ) -> Result<RawRecord> {
        if self.is_poisoned() {
            bail!("QS-1 client: DualFerretClient pool is poisoned and cannot be reused");
        }
        if record_seq < self.min_next_seq {
            bail!(
                "QS-1 client: AES-GCM nonce reuse/rollback rejected (record_seq {record_seq} < min_next_seq {})",
                self.min_next_seq
            );
        }
        if record_seq >= MAX_AEAD_RECORDS_PER_KEY {
            bail!(
                "QS-1 client: AEAD record limit reached (record_seq {record_seq} >= {MAX_AEAD_RECORDS_PER_KEY})"
            );
        }
        let inner_len = inner_plaintext.len();
        if inner_len == 0 || inner_len > MAX_TLS_PLAINTEXT + 1 {
            bail!(
                "QS-1 client: TLS 1.3 inner plaintext length {inner_len} out of bounds (must be 1..={})",
                MAX_TLS_PLAINTEXT + 1
            );
        }
        if inner_plaintext.last() != Some(&CONTENT_APPLICATION_DATA) {
            bail!(
                "QS-1 client: TLS 1.3 inner plaintext must end with application_data 0x{:02x}, got {:?}",
                CONTENT_APPLICATION_DATA,
                inner_plaintext.last()
            );
        }
        let m = inner_len.div_ceil(16);
        let new_total_blocks = self
            .total_blocks_proven
            .checked_add(m)
            .ok_or_else(|| anyhow!("QS-1 client: cumulative block count overflow"))?;
        if new_total_blocks > MAX_QS1_BLOCKS_PER_CONN {
            bail!(
                "QS-1 client: connection RAM budget exceeded ({new_total_blocks} > {MAX_QS1_BLOCKS_PER_CONN} blocks; rotate connection)"
            );
        }

        // Advance monotonic sequence watermark & RAM accounting BEFORE any ZK/OT calls.
        self.min_next_seq = record_seq + 1;
        self.total_blocks_proven = new_total_blocks;

        let guard = PoisonGuard::new(&self.poisoned);
        let rec = self
            .verify_plaintext_record_inner(ctx, record_seq, inner_plaintext, sid, inner_len, m)
            .await?;
        guard.disarm();
        Ok(rec)
    }

    async fn verify_plaintext_record_inner(
        &mut self,
        ctx: &mut Context,
        record_seq: u64,
        inner_plaintext: &[u8],
        sid: [u8; 32],
        inner_len: usize,
        m: usize,
    ) -> Result<RawRecord> {
        let rec_handles = queue_qs1_record_aes(
            &mut self.vm,
            self.round_keys,
            self.client_iv_0_ref,
            record_seq,
            inner_plaintext,
            &[],
        )?;

        let mut h_pow_refs: Vec<Array<U8, 16>> = Vec::with_capacity(m + 1);
        for _ in 0..(m + 1) {
            let r: Array<U8, 16> = self.vm.alloc()?;
            self.vm.mark_blind(r)?;
            self.vm.commit(r)?;
            h_pow_refs.push(r);
        }

        let r_mask_ref: Array<U8, 16> = self.vm.alloc()?;
        self.vm.mark_blind(r_mask_ref)?;
        self.vm.commit(r_mask_ref)?;

        self.vm
            .execute_all(ctx)
            .await
            .context("QS-1 client verify_plaintext_record execute_all")?;

        // CRITICAL-1: Sample fresh CSPRNG challenge AFTER all prover H^j and r_mask
        // commitments are locked in by `execute_all`.
        let quad_challenge: [u8; 32] = rand::rng().random();
        ctx.io_mut()
            .with_limit(128)
            .send(quad_challenge)
            .await
            .context("send body Gf128QuadProof post-commitment challenge")?;
        let quad_seed =
            derive_quad_transcript_seed(&self.h_ch_sf, &sid, record_seq, &quad_challenge);

        let pub_ct_blocks =
            collect_padded_blocks(rec_handles.pub_ct_futs, "QS-1 client body C_pub")?;

        let e_k_j0_keys = self
            .vm
            .get_keys(rec_handles.e_k_j0_ref)
            .map_err(|e| anyhow!("QS-1 client body get_keys(E_K(J_0)): {e}"))?;
        let e_k_j0_auth = ZeroizeAuthVerifier(AuthElemVerifier {
            key: keys_to_ghash_vole(e_k_j0_keys),
        });

        let mut k_h_powers = ZeroizeAuthVerifierVec(Vec::with_capacity(m + 2));
        k_h_powers.0.push(self.h_auth);
        for &hp_ref in &h_pow_refs {
            let keys = self
                .vm
                .get_keys(hp_ref)
                .map_err(|e| anyhow!("QS-1 client body get_keys(H^j): {e}"))?;
            k_h_powers.0.push(AuthElemVerifier {
                key: keys_to_ghash_vole(keys),
            });
        }

        let r_mask_keys = self
            .vm
            .get_keys(r_mask_ref)
            .map_err(|e| anyhow!("QS-1 client body get_keys(r_mask): {e}"))?;
        let r_mask_auth = ZeroizeAuthVerifier(AuthElemVerifier {
            key: keys_to_ghash_vole(r_mask_keys),
        });

        let quad_proof: Gf128QuadProof = ctx
            .io_mut()
            .with_limit(128)
            .expect_next()
            .await
            .context("recv body Gf128QuadProof")?;
        let quad_triples = ZeroizeQuadVerifierVec(
            (0..(m + 1))
                .map(|j| (k_h_powers.0[j], k_h_powers.0[0], k_h_powers.0[j + 1]))
                .collect(),
        );
        gf128_quad_verify(
            &quad_triples.0,
            r_mask_auth.0,
            self.delta_p.into_inner(),
            &quad_proof,
            &quad_seed,
        )
        .context("verify body Gf128QuadProof")?;
        drop(quad_triples);
        drop(r_mask_auth);

        let aad_block = tls13_record_aad_block(inner_len + 16);
        let len_block = tls13_gcm_len_block(inner_len);
        let k_t_pub = ZeroizeAuthVerifier(compute_t_pub_verifier(
            &k_h_powers.0,
            e_k_j0_auth.0,
            &aad_block,
            &len_block,
            &pub_ct_blocks,
            m,
        )?);
        drop(e_k_j0_auth);
        drop(k_h_powers);

        let open_msg: TpubOpenMsg = ctx
            .io_mut()
            .with_limit(128)
            .expect_next()
            .await
            .context("recv body TpubOpenMsg")?;
        let expected_mac = k_t_pub.0.key ^ open_msg.val.gfmul(*self.delta_p.as_block());
        drop(k_t_pub);
        if !bool::from(open_msg.mac.to_bytes().ct_eq(&expected_mac.to_bytes())) {
            bail!("QS-1 client: body t_pub MAC verification failed");
        }
        let tag_bytes = ghash_block_to_bytes(open_msg.val);
        Ok(assemble_plaintext_record(inner_len, &pub_ct_blocks, tag_bytes))
    }
}

fn assemble_plaintext_record(
    inner_len: usize,
    pub_ct_blocks: &[(usize, [u8; 16])],
    tag_bytes: [u8; 16],
) -> RawRecord {
    let m = inner_len.div_ceil(16);
    assemble_record0(inner_len, m, pub_ct_blocks, &[], tag_bytes)
}

fn assemble_record0(
    inner_len: usize,
    m: usize,
    pub_ct_blocks: &[(usize, [u8; 16])],
    sec_ct_blocks: &[(usize, [u8; 16])],
    tag_bytes: [u8; 16],
) -> RawRecord {
    let mut blocks: Vec<Option<[u8; 16]>> = vec![None; m];
    for &(blk, data) in pub_ct_blocks {
        blocks[blk] = Some(data);
    }
    for &(blk, data) in sec_ct_blocks {
        blocks[blk] = Some(data);
    }

    let mut payload = Vec::with_capacity(inner_len + 16);
    for (blk, maybe_data) in blocks.into_iter().enumerate() {
        let data = maybe_data.expect("every block 0..m must be either public or secret");
        let start = blk * 16;
        let take = ((blk + 1) * 16).min(inner_len) - start;
        payload.extend_from_slice(&data[..take]);
    }
    debug_assert_eq!(payload.len(), inner_len);
    payload.extend_from_slice(&tag_bytes);

    RawRecord {
        typ: CONTENT_APPLICATION_DATA,
        version: [0x03, 0x03],
        payload,
    }
}

// ============================================================================
// Top-level convenience wrappers
// ============================================================================

pub async fn prove_record0_server(
    state: &mut Qs1ServerState,
    ctx: &mut Context,
    record_seq: u64,
    layout: &Record0Layout,
    sid: [u8; 32],
) -> Result<ServerRecord0Out> {
    state.prove_record0(ctx, record_seq, layout, sid).await
}

pub async fn verify_record0_client(
    state: &mut Qs1ClientState,
    ctx: &mut Context,
    record_seq: u64,
    layout: &Record0Layout,
    secret_bytes: &[u8],
    sid: [u8; 32],
) -> Result<RawRecord> {
    state
        .verify_record0(ctx, record_seq, layout, secret_bytes, sid)
        .await
}

pub async fn prove_plaintext_record_server(
    state: &mut Qs1ServerState,
    ctx: &mut Context,
    record_seq: u64,
    inner_plaintext: &[u8],
    sid: [u8; 32],
) -> Result<RawRecord> {
    state
        .prove_plaintext_record(ctx, record_seq, inner_plaintext, sid)
        .await
}

pub async fn verify_plaintext_record_client(
    state: &mut Qs1ClientState,
    ctx: &mut Context,
    record_seq: u64,
    inner_plaintext: &[u8],
    sid: [u8; 32],
) -> Result<RawRecord> {
    state
        .verify_plaintext_record(ctx, record_seq, inner_plaintext, sid)
        .await
}

// ============================================================================
// 6. Comprehensive 2-Party Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        pin::Pin,
        sync::{Mutex, atomic::AtomicUsize},
        task::{Context as TaskContext, Poll, Waker},
    };

    use mpz_common::{
        Session as MpzSession, ThreadPool, ThreadPoolBuildError, io::Io, mux::Mux,
    };
    use pin_project_lite::pin_project;
    use tlsn_mux::{Connection as MuxConnection, Handle as MuxHandleInner};
    use tokio::io::{AsyncRead, AsyncWrite, DuplexStream, ReadBuf};
    use tokio_util::compat::TokioAsyncReadCompatExt;

    use crate::{
        jwt_nullifier::{
            JwtClaimKey, compute_native_qs2_nullifier_hash, locate_jwt_nullifier_spec,
        },
        pq::{EphemeralX25519MlKem768, encapsulate_x25519_mlkem768_for_test},
        tls13::{decrypt_tls13_record, decrypt_tls13_record_256, derive_all_native_secrets},
        types::SecretSpan,
        ws::parse_and_split_ws_upgrade,
    };

    pin_project! {
        struct CountingStream<S> {
            #[pin]
            inner: S,
            bytes_written: Arc<AtomicUsize>,
            bytes_read: Arc<AtomicUsize>,
        }
    }

    impl<S: AsyncRead> AsyncRead for CountingStream<S> {
        fn poll_read(
            self: Pin<&mut Self>,
            cx: &mut TaskContext<'_>,
            buf: &mut ReadBuf<'_>,
        ) -> Poll<std::io::Result<()>> {
            let before = buf.filled().len();
            let this = self.project();
            let res = this.inner.poll_read(cx, buf);
            if let Poll::Ready(Ok(())) = &res {
                let n = buf.filled().len() - before;
                this.bytes_read.fetch_add(n, Ordering::Relaxed);
            }
            res
        }
    }

    impl<S: AsyncWrite> AsyncWrite for CountingStream<S> {
        fn poll_write(
            self: Pin<&mut Self>,
            cx: &mut TaskContext<'_>,
            buf: &[u8],
        ) -> Poll<std::io::Result<usize>> {
            let this = self.project();
            let res = this.inner.poll_write(cx, buf);
            if let Poll::Ready(Ok(n)) = &res {
                this.bytes_written.fetch_add(*n, Ordering::Relaxed);
            }
            res
        }

        fn poll_flush(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<std::io::Result<()>> {
            self.project().inner.poll_flush(cx)
        }

        fn poll_shutdown(
            self: Pin<&mut Self>,
            cx: &mut TaskContext<'_>,
        ) -> Poll<std::io::Result<()>> {
            self.project().inner.poll_shutdown(cx)
        }
    }

    struct MuxWrapper {
        handle: MuxHandleInner,
    }

    impl std::fmt::Debug for MuxWrapper {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("MuxWrapper").finish_non_exhaustive()
        }
    }

    impl Mux for MuxWrapper {
        fn open(&self, id: &[u8]) -> std::result::Result<Io, std::io::Error> {
            let stream = self.handle.new_stream(id).map_err(std::io::Error::other)?;
            Ok(Io::from_io(stream))
        }
    }

    struct WirePair {
        p_session: MpzSession,
        v_session: MpzSession,
        p_tx: Arc<AtomicUsize>,
        v_tx: Arc<AtomicUsize>,
        close_p: Arc<AtomicBool>,
        waker_p: Arc<Mutex<Option<Waker>>>,
        close_v: Arc<AtomicBool>,
        waker_v: Arc<Mutex<Option<Waker>>>,
        tasks: Vec<tokio::task::JoinHandle<()>>,
    }

    impl WirePair {
        fn new() -> Result<Self> {
            let cores = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4);
            match ThreadPool::builder().num_threads(cores).build_global() {
                Ok(()) | Err(ThreadPoolBuildError::AlreadyInitialized) => {}
                Err(e) => panic!("failed to init mpz ThreadPool: {e}"),
            }

            let (a, b): (DuplexStream, DuplexStream) = tokio::io::duplex(4 << 20);
            let p_tx = Arc::new(AtomicUsize::new(0));
            let p_rx = Arc::new(AtomicUsize::new(0));
            let v_tx = Arc::new(AtomicUsize::new(0));
            let v_rx = Arc::new(AtomicUsize::new(0));

            let ca = CountingStream {
                inner: a,
                bytes_written: p_tx.clone(),
                bytes_read: p_rx,
            };
            let cb = CountingStream {
                inner: b,
                bytes_written: v_tx.clone(),
                bytes_read: v_rx,
            };

            fn spawn_mux<S: AsyncRead + AsyncWrite + Send + Unpin + 'static>(
                s: S,
            ) -> Result<(
                MuxHandleInner,
                Arc<AtomicBool>,
                Arc<Mutex<Option<Waker>>>,
                tokio::task::JoinHandle<()>,
            )> {
                let mut conn = MuxConnection::new(s.compat(), Default::default());
                let handle = conn.handle()?;
                let should_close = Arc::new(AtomicBool::new(false));
                let waker: Arc<Mutex<Option<Waker>>> = Arc::new(Mutex::new(None));
                let sc = should_close.clone();
                let wk = waker.clone();
                let task = tokio::spawn(async move {
                    let _ = futures::future::poll_fn(|cx: &mut TaskContext<'_>| {
                        *wk.lock().unwrap() = Some(cx.waker().clone());
                        if sc.load(Ordering::Acquire) {
                            conn.close();
                        }
                        conn.poll(cx)
                    })
                    .await;
                });
                Ok((handle, should_close, waker, task))
            }

            let (hp, cp, wp, tp) = spawn_mux(ca)?;
            let (hv, cv, wv, tv) = spawn_mux(cb)?;
            let p_session = MpzSession::builder()
                .pool(ThreadPool::global())
                .build(MuxWrapper { handle: hp })?;
            let v_session = MpzSession::builder()
                .pool(ThreadPool::global())
                .build(MuxWrapper { handle: hv })?;

            Ok(Self {
                p_session,
                v_session,
                p_tx,
                v_tx,
                close_p: cp,
                waker_p: wp,
                close_v: cv,
                waker_v: wv,
                tasks: vec![tp, tv],
            })
        }

        fn snapshot(&self) -> (usize, usize) {
            (
                self.p_tx.load(Ordering::Relaxed),
                self.v_tx.load(Ordering::Relaxed),
            )
        }

        async fn close(self) {
            self.close_p.store(true, Ordering::Release);
            if let Some(w) = self.waker_p.lock().unwrap().take() {
                w.wake();
            }
            self.close_v.store(true, Ordering::Release);
            if let Some(w) = self.waker_v.lock().unwrap().take() {
                w.wake();
            }
            for t in self.tasks {
                let _ = t.await;
            }
        }
    }

    /// Helper that builds a `Record0Layout` + true `secret_bytes` + full true HTTP headers
    /// from `(header_name, secret_value)` templates inserted into an HTTP/1.1 header block.
    fn make_http_record0(
        prefix: &[u8],
        secrets: &[(&str, &[u8], &[u8])], // (header_name, public_prefix_e.g._"Authorization: Bearer ", secret_val)
        suffix: &[u8],
    ) -> (Record0Layout, Vec<u8>, Vec<u8>) {
        let mut true_headers = Vec::new();
        let mut masked = Vec::new();
        let mut spans = Vec::new();
        let mut secret_bytes = Vec::new();

        true_headers.extend_from_slice(prefix);
        masked.extend_from_slice(prefix);

        for &(name, hdr_prefix, val) in secrets {
            true_headers.extend_from_slice(hdr_prefix);
            masked.extend_from_slice(hdr_prefix);

            let start = masked.len();
            true_headers.extend_from_slice(val);
            masked.extend(std::iter::repeat_n(0u8, val.len()));
            let end = masked.len();

            spans.push(SecretSpan {
                header_name: name.to_string(),
                start,
                end,
            });
            secret_bytes.extend_from_slice(val);

            true_headers.extend_from_slice(b"\r\n");
            masked.extend_from_slice(b"\r\n");
        }

        true_headers.extend_from_slice(suffix);
        masked.extend_from_slice(suffix);

        let header_len = masked.len();
        masked.push(CONTENT_APPLICATION_DATA);

        let layout = Record0Layout {
            header_len,
            secret_spans: spans,
            masked_inner_plaintext: masked,
        };
        layout.validate().expect("test layout must be valid");
        (layout, secret_bytes, true_headers)
    }

    #[tokio::test]
    async fn full_two_turn_persistent_qs1_and_mascot_ole() -> Result<()> {
        let wire = WirePair::new()?;
        let mut ctx_p = wire.p_session.new_context()?;
        let mut ctx_v = wire.v_session.new_context()?;

        let mut ferret_p = DualFerretClient::new();
        let mut ferret_v = DualFerretServer::new();

        // Pre-warm Dual-Ferret pool so Turn 1 / Turn 2 wire counts show pure online cost
        let before_prewarm = wire.snapshot();
        tokio::try_join!(
            ferret_p.prewarm_sequential(&mut ctx_p, 600_000, 100_000),
            ferret_v.prewarm_sequential(&mut ctx_v, 600_000, 100_000),
        )?;
        let after_prewarm = wire.snapshot();
        println!(
            "[prewarm] P->V={} B | V->P={} B | TOTAL={} B",
            after_prewarm.0 - before_prewarm.0,
            after_prewarm.1 - before_prewarm.1,
            (after_prewarm.0 - before_prewarm.0) + (after_prewarm.1 - before_prewarm.1),
        );

        let z = [0x42u8; 32];
        let h_ch_sh = [0x11u8; 32];
        let h_ch_sf = [0x22u8; 32];
        let secrets = derive_all_native_secrets(&z, &h_ch_sh, &h_ch_sf);

        // Connection Init (ONCE per TLS 1.3 connection: 22 SHA-256 + AES_KS + H)
        let before_init = wire.snapshot();
        let (mut qs1_p, mut qs1_v) = tokio::try_join!(
            Qs1ClientState::init_connection(
                &ferret_p,
                &mut ctx_p,
                h_ch_sh,
                h_ch_sf,
                secrets.s_hs_traffic,
            ),
            Qs1ServerState::init_connection(
                &ferret_v,
                &mut ctx_v,
                z,
                h_ch_sh,
                h_ch_sf,
                secrets.s_hs_traffic,
            ),
        )?;
        let after_init = wire.snapshot();
        println!(
            "[init_connection] P->V={} B | V->P={} B | TOTAL={} B",
            after_init.0 - before_init.0,
            after_init.1 - before_init.1,
            (after_init.0 - before_init.0) + (after_init.1 - before_init.1),
        );

        // --- Turn 1 (seq = 0): real OAuth Bearer token + Cookie across multiple blocks ---
        let oauth_token = b"sk-ant-oat01-REAL-SECRET-OAUTH-TOKEN-9876543210-abcdefghij";
        let cookie_val = b"session_id=secret-cookie-value-XYZ-0011223344";
        let (layout1, secret_bytes1, expected_headers1) = make_http_record0(
            b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nContent-Type: application/json\r\n",
            &[
                ("authorization", b"Authorization: Bearer ", oauth_token),
                ("cookie", b"Cookie: ", cookie_val),
            ],
            b"Connection: keep-alive\r\nContent-Length: 42\r\n\r\n",
        );
        let sid1 = [0xA1u8; 32];

        let before_t1 = wire.snapshot();
        let (rec0, srv_out1) = tokio::try_join!(
            verify_record0_client(&mut qs1_p, &mut ctx_p, 0, &layout1, &secret_bytes1, sid1),
            prove_record0_server(&mut qs1_v, &mut ctx_v, 0, &layout1, sid1),
        )?;
        let after_t1 = wire.snapshot();
        println!(
            "[Turn 1 seq=0] P->V={} B | V->P={} B | TOTAL={} B (m={}, k={})",
            after_t1.0 - before_t1.0,
            after_t1.1 - before_t1.1,
            (after_t1.0 - before_t1.0) + (after_t1.1 - before_t1.1),
            layout1.num_blocks(),
            srv_out1.secret_block_indices.len(),
        );

        assert_eq!(rec0.payload.len(), srv_out1.record_payload_len);
        let (inner_ty1, dec_pt1) =
            decrypt_tls13_record(&secrets.client_key_0, &secrets.client_iv_0, 0, &rec0)?;
        assert_eq!(inner_ty1, CONTENT_APPLICATION_DATA);
        assert_eq!(dec_pt1, expected_headers1);

        // --- Turn 2 (seq = 1): REUSE exact same persistent Qs1ServerState / Qs1ClientState! ---
        let oauth_token2 = b"sk-ant-oat01-TURN2-SECRET-TOKEN-112233445566778899";
        let (layout2, secret_bytes2, expected_headers2) = make_http_record0(
            b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nX-Turn: 2\r\n",
            &[("authorization", b"Authorization: Bearer ", oauth_token2)],
            b"Connection: keep-alive\r\nContent-Length: 108\r\n\r\n",
        );
        let sid2 = [0xB2u8; 32];

        let before_t2 = wire.snapshot();
        let (rec1, srv_out2) = tokio::try_join!(
            verify_record0_client(&mut qs1_p, &mut ctx_p, 1, &layout2, &secret_bytes2, sid2),
            prove_record0_server(&mut qs1_v, &mut ctx_v, 1, &layout2, sid2),
        )?;
        let after_t2 = wire.snapshot();
        println!(
            "[Turn 2 seq=1] P->V={} B | V->P={} B | TOTAL={} B (m={}, k={})",
            after_t2.0 - before_t2.0,
            after_t2.1 - before_t2.1,
            (after_t2.0 - before_t2.0) + (after_t2.1 - before_t2.1),
            layout2.num_blocks(),
            srv_out2.secret_block_indices.len(),
        );

        assert_eq!(rec1.payload.len(), srv_out2.record_payload_len);
        let (inner_ty2, dec_pt2) =
            decrypt_tls13_record(&secrets.client_key_0, &secrets.client_iv_0, 1, &rec1)?;
        assert_eq!(inner_ty2, CONTENT_APPLICATION_DATA);
        assert_eq!(dec_pt2, expected_headers2);

        // --- Step D (--strict-body-zk, seq = 2): prove a non-secret body record on same QS-1 ---
        let body_bytes = br#"{"model":"claude-opus","messages":[{"role":"user","content":"hi"}]}"#;
        let mut body_inner = body_bytes.to_vec();
        body_inner.push(CONTENT_APPLICATION_DATA);
        let sid3 = [0xC3u8; 32];

        let (body_rec_p, body_rec_v) = tokio::try_join!(
            verify_plaintext_record_client(&mut qs1_p, &mut ctx_p, 2, &body_inner, sid3),
            prove_plaintext_record_server(&mut qs1_v, &mut ctx_v, 2, &body_inner, sid3),
        )?;
        assert_eq!(body_rec_p.payload, body_rec_v.payload);
        let (inner_ty3, dec_body) =
            decrypt_tls13_record(&secrets.client_key_0, &secrets.client_iv_0, 2, &body_rec_p)?;
        assert_eq!(inner_ty3, CONTENT_APPLICATION_DATA);
        assert_eq!(dec_body, body_bytes);

        wire.close().await;
        Ok(())
    }

    #[tokio::test]
    async fn record0_no_secrets_skips_qs2_and_ole() -> Result<()> {
        let wire = WirePair::new()?;
        let mut ctx_p = wire.p_session.new_context()?;
        let mut ctx_v = wire.v_session.new_context()?;

        let ferret_p = DualFerretClient::new();
        let ferret_v = DualFerretServer::new();

        let z = [0x77u8; 32];
        let h_ch_sh = [0x33u8; 32];
        let h_ch_sf = [0x44u8; 32];
        let secrets = derive_all_native_secrets(&z, &h_ch_sh, &h_ch_sf);

        let (mut qs1_p, mut qs1_v) = tokio::try_join!(
            Qs1ClientState::init_connection(
                &ferret_p,
                &mut ctx_p,
                h_ch_sh,
                h_ch_sf,
                secrets.s_hs_traffic,
            ),
            Qs1ServerState::init_connection(
                &ferret_v,
                &mut ctx_v,
                z,
                h_ch_sh,
                h_ch_sf,
                secrets.s_hs_traffic,
            ),
        )?;

        let (layout, secret_bytes, expected_headers) = make_http_record0(
            b"GET /health HTTP/1.1\r\nHost: example.com\r\n\r\n",
            &[],
            b"",
        );
        assert!(secret_bytes.is_empty());
        let sid = [0x55u8; 32];

        let (rec, srv_out) = tokio::try_join!(
            qs1_p.verify_record0(&mut ctx_p, 0, &layout, &secret_bytes, sid),
            qs1_v.prove_record0(&mut ctx_v, 0, &layout, sid),
        )?;
        assert_eq!(srv_out.qs2_nullifier_hash, None);
        let (inner_ty, dec_pt) =
            decrypt_tls13_record(&secrets.client_key_0, &secrets.client_iv_0, 0, &rec)?;
        assert_eq!(inner_ty, CONTENT_APPLICATION_DATA);
        assert_eq!(dec_pt, expected_headers);

        wire.close().await;
        Ok(())
    }

    #[tokio::test]
    async fn adversarial_crlf_secret_rejected_by_qs2() -> Result<()> {
        let wire = WirePair::new()?;
        let mut ctx_p = wire.p_session.new_context()?;
        let mut ctx_v = wire.v_session.new_context()?;

        let ferret_p = DualFerretClient::new();
        let ferret_v = DualFerretServer::new();

        let z = [0x5Au8; 32];
        let h_ch_sh = [0x12u8; 32];
        let h_ch_sf = [0x34u8; 32];
        let secrets = derive_all_native_secrets(&z, &h_ch_sh, &h_ch_sf);

        let (mut qs1_p, mut qs1_v) = tokio::try_join!(
            Qs1ClientState::init_connection(
                &ferret_p,
                &mut ctx_p,
                h_ch_sh,
                h_ch_sf,
                secrets.s_hs_traffic,
            ),
            Qs1ServerState::init_connection(
                &ferret_v,
                &mut ctx_v,
                z,
                h_ch_sh,
                h_ch_sf,
                secrets.s_hs_traffic,
            ),
        )?;

        // Malicious Prover injects CRLF smuggling into the secret header value!
        let evil_secret = b"valid-prefix\r\nEvil: 1";
        let (layout, secret_bytes, _) = make_http_record0(
            b"POST /v1/chat HTTP/1.1\r\nHost: api.openai.com\r\n",
            &[("authorization", b"Authorization: Bearer ", evil_secret)],
            b"Content-Length: 2\r\n\r\n",
        );
        let sid = [0xE1u8; 32];

        let (res_p, res_v) = tokio::join!(
            qs1_p.verify_record0(&mut ctx_p, 0, &layout, &secret_bytes, sid),
            qs1_v.prove_record0(&mut ctx_v, 0, &layout, sid),
        );

        assert!(
            res_v.is_err(),
            "QS-2 server MUST reject secret containing \\r\\nEvil: 1"
        );
        assert!(
            res_p.is_err(),
            "QS-2 client MUST also detect validation failure on \\r\\nEvil: 1"
        );

        wire.close().await;
        Ok(())
    }

    #[tokio::test]
    async fn adversarial_wrong_z_rejected_by_qs1() -> Result<()> {
        let wire = WirePair::new()?;
        let mut ctx_p = wire.p_session.new_context()?;
        let mut ctx_v = wire.v_session.new_context()?;

        let ferret_p = DualFerretClient::new();
        let ferret_v = DualFerretServer::new();

        let true_z = [0x99u8; 32];
        let mut wrong_z = true_z;
        wrong_z[0] ^= 0x01;

        let h_ch_sh = [0xABu8; 32];
        let h_ch_sf = [0xCDu8; 32];
        let true_secrets = derive_all_native_secrets(&true_z, &h_ch_sh, &h_ch_sf);
        let wrong_secrets = derive_all_native_secrets(&wrong_z, &h_ch_sh, &h_ch_sf);

        // Cheating Server passes `wrong_z` AND its own fake `wrong_secrets.s_hs_traffic` locally
        // so Server does not self-abort; Client checks against authentic `true_secrets.s_hs_traffic`.
        let (res_p, res_v) = tokio::join!(
            Qs1ClientState::init_connection(
                &ferret_p,
                &mut ctx_p,
                h_ch_sh,
                h_ch_sf,
                true_secrets.s_hs_traffic,
            ),
            Qs1ServerState::init_connection(
                &ferret_v,
                &mut ctx_v,
                wrong_z,
                h_ch_sh,
                h_ch_sf,
                wrong_secrets.s_hs_traffic,
            ),
        );

        assert!(
            res_p.is_err(),
            "QS-1 client MUST reject wrong Z that does not match expected_s_hs_traffic"
        );
        // Server's own local check matched `wrong_secrets.s_hs_traffic`, proving Client caught the fraud.
        assert!(res_v.is_ok());

        wire.close().await;
        Ok(())
    }

    #[tokio::test]
    async fn full_two_turn_cnsa2_aes256_sha384_x25519mlkem768() -> Result<()> {
        let wire = WirePair::new()?;
        let mut ctx_p = wire.p_session.new_context()?;
        let mut ctx_v = wire.v_session.new_context()?;

        let mut ferret_p = DualFerretClient::new();
        let mut ferret_v = DualFerretServer::new();

        // Pre-warm PQ Dual-Ferret pool (ML-KEM-1024 + CO base OT -> KOS -> Ferret)
        // 1.7M QS-1 COTs covers 22-SHA384 init (~1.29M) + Turn 1 + Turn 2 + Step D AES-256 blocks.
        let before_prewarm = wire.snapshot();
        tokio::try_join!(
            ferret_p.prewarm_sequential(&mut ctx_p, 1_700_000, 100_000),
            ferret_v.prewarm_sequential(&mut ctx_v, 1_700_000, 100_000),
        )?;
        let after_prewarm = wire.snapshot();
        println!(
            "[CNSA2 prewarm PQ] P->V={} B | V->P={} B | TOTAL={} B",
            after_prewarm.0 - before_prewarm.0,
            after_prewarm.1 - before_prewarm.1,
            (after_prewarm.0 - before_prewarm.0) + (after_prewarm.1 - before_prewarm.1),
        );

        // Real 64-byte X25519MLKEM768 hybrid post-quantum TLS 1.3 shared secret Z
        let (ephem, client_share) = EphemeralX25519MlKem768::generate()?;
        let (server_share, expected_z) = encapsulate_x25519_mlkem768_for_test(&client_share)?;
        let z = ephem.decapsulate(&server_share)?;
        assert_eq!(z, expected_z);

        let h_ch_sh = [0x38u8; 48];
        let h_ch_sf = [0x48u8; 48];
        let secrets = derive_all_native_secrets_384(&z, &h_ch_sh, &h_ch_sf);
        let params = HandshakeParams::Sha384 {
            h_ch_sh,
            h_ch_sf,
            expected_s_hs_traffic: secrets.s_hs_traffic,
        };

        // Connection Init (ONCE per TLS 1.3 connection: 22 SHA-384 + AES256_KS + H)
        let before_init = wire.snapshot();
        let (mut qs1_p, mut qs1_v) = tokio::try_join!(
            Qs1ClientState::init_connection_with_suite(&mut ctx_p, &ferret_p, z.len(), &params),
            Qs1ServerState::init_connection_with_suite(&mut ctx_v, &ferret_v, &z, &params),
        )?;
        let after_init = wire.snapshot();
        println!(
            "[CNSA2 init_connection 22-SHA384+AES256] P->V={} B | V->P={} B | TOTAL={} B",
            after_init.0 - before_init.0,
            after_init.1 - before_init.1,
            (after_init.0 - before_init.0) + (after_init.1 - before_init.1),
        );

        assert_eq!(qs1_p.cipher_suite(), CipherSuiteMode::Aes256GcmSha384);
        assert_eq!(qs1_v.cipher_suite(), CipherSuiteMode::Aes256GcmSha384);
        assert_eq!(qs1_v.client_key(), &secrets.client_key_0);

        // --- Turn 1 (seq = 0): real secret OAuth token + Cookie ---
        let oauth_token = b"sk-ant-oat01-CNSA2-POST-QUANTUM-SECRET-TOKEN-0123456789xyz";
        let cookie_val = b"session_id=cnsa2-pq-cookie-secret-9876543210";
        let (layout1, secret_bytes1, expected_headers1) = make_http_record0(
            b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nContent-Type: application/json\r\n",
            &[
                ("authorization", b"Authorization: Bearer ", oauth_token),
                ("cookie", b"Cookie: ", cookie_val),
            ],
            b"Connection: keep-alive\r\nContent-Length: 42\r\n\r\n",
        );
        let sid1 = [0xD1u8; 32];

        let before_t1 = wire.snapshot();
        let (rec0, srv_out1) = tokio::try_join!(
            verify_record0_client(&mut qs1_p, &mut ctx_p, 0, &layout1, &secret_bytes1, sid1),
            prove_record0_server(&mut qs1_v, &mut ctx_v, 0, &layout1, sid1),
        )?;
        let after_t1 = wire.snapshot();
        println!(
            "[CNSA2 Turn 1 seq=0 AES256] P->V={} B | V->P={} B | TOTAL={} B (m={}, k={})",
            after_t1.0 - before_t1.0,
            after_t1.1 - before_t1.1,
            (after_t1.0 - before_t1.0) + (after_t1.1 - before_t1.1),
            layout1.num_blocks(),
            srv_out1.secret_block_indices.len(),
        );

        assert_eq!(rec0.payload.len(), srv_out1.record_payload_len);
        assert_eq!(srv_out1.qs2_nullifier_hash, None);
        let (inner_ty1, dec_pt1) =
            decrypt_tls13_record_256(&secrets.client_key_0, &secrets.client_iv_0, 0, &rec0)?;
        assert_eq!(inner_ty1, CONTENT_APPLICATION_DATA);
        assert_eq!(dec_pt1, expected_headers1);

        // --- Turn 2 (seq = 1): persistent VM (0 SHA-384s, 0 AES-256 KS!) ---
        let oauth_token2 = b"sk-ant-oat01-CNSA2-TURN2-SECRET-TOKEN-aabbccddeeff001122";
        let (layout2, secret_bytes2, expected_headers2) = make_http_record0(
            b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nX-Turn: 2\r\n",
            &[("authorization", b"Authorization: Bearer ", oauth_token2)],
            b"Connection: keep-alive\r\nContent-Length: 108\r\n\r\n",
        );
        let sid2 = [0xD2u8; 32];

        let before_t2 = wire.snapshot();
        let (rec1, srv_out2) = tokio::try_join!(
            verify_record0_client(&mut qs1_p, &mut ctx_p, 1, &layout2, &secret_bytes2, sid2),
            prove_record0_server(&mut qs1_v, &mut ctx_v, 1, &layout2, sid2),
        )?;
        let after_t2 = wire.snapshot();
        println!(
            "[CNSA2 Turn 2 seq=1 AES256] P->V={} B | V->P={} B | TOTAL={} B (m={}, k={})",
            after_t2.0 - before_t2.0,
            after_t2.1 - before_t2.1,
            (after_t2.0 - before_t2.0) + (after_t2.1 - before_t2.1),
            layout2.num_blocks(),
            srv_out2.secret_block_indices.len(),
        );

        assert_eq!(rec1.payload.len(), srv_out2.record_payload_len);
        let (inner_ty2, dec_pt2) =
            decrypt_tls13_record_256(&secrets.client_key_0, &secrets.client_iv_0, 1, &rec1)?;
        assert_eq!(inner_ty2, CONTENT_APPLICATION_DATA);
        assert_eq!(dec_pt2, expected_headers2);

        // --- Step D (--strict-body-zk, seq = 2): prove non-secret body record under AES-256-GCM ---
        let body_bytes = br#"{"model":"claude-opus","cnsa2":true,"messages":[{"role":"user","content":"pq"}]}"#;
        let mut body_inner = body_bytes.to_vec();
        body_inner.push(CONTENT_APPLICATION_DATA);
        let sid3 = [0xD3u8; 32];

        let (body_rec_p, body_rec_v) = tokio::try_join!(
            verify_plaintext_record_client(&mut qs1_p, &mut ctx_p, 2, &body_inner, sid3),
            prove_plaintext_record_server(&mut qs1_v, &mut ctx_v, 2, &body_inner, sid3),
        )?;
        assert_eq!(body_rec_p.payload, body_rec_v.payload);
        let (inner_ty3, dec_body) =
            decrypt_tls13_record_256(&secrets.client_key_0, &secrets.client_iv_0, 2, &body_rec_p)?;
        assert_eq!(inner_ty3, CONTENT_APPLICATION_DATA);
        assert_eq!(dec_body, body_bytes);

        wire.close().await;
        Ok(())
    }

    #[tokio::test]
    async fn adversarial_cnsa2_wrong_z_rejected_by_qs1() -> Result<()> {
        let wire = WirePair::new()?;
        let mut ctx_p = wire.p_session.new_context()?;
        let mut ctx_v = wire.v_session.new_context()?;

        let ferret_p = DualFerretClient::new();
        let ferret_v = DualFerretServer::new();

        let true_z = [0xC5u8; 64];
        let mut wrong_z = true_z;
        wrong_z[63] ^= 0x01;

        let h_ch_sh = [0x51u8; 48];
        let h_ch_sf = [0x52u8; 48];
        let true_secrets = derive_all_native_secrets_384(&true_z, &h_ch_sh, &h_ch_sf);
        let wrong_secrets = derive_all_native_secrets_384(&wrong_z, &h_ch_sh, &h_ch_sf);

        let true_params = HandshakeParams::Sha384 {
            h_ch_sh,
            h_ch_sf,
            expected_s_hs_traffic: true_secrets.s_hs_traffic,
        };
        let wrong_params = HandshakeParams::Sha384 {
            h_ch_sh,
            h_ch_sf,
            expected_s_hs_traffic: wrong_secrets.s_hs_traffic,
        };

        let (res_p, res_v) = tokio::join!(
            Qs1ClientState::init_connection_with_suite(
                &mut ctx_p,
                &ferret_p,
                true_z.len(),
                &true_params,
            ),
            Qs1ServerState::init_connection_with_suite(
                &mut ctx_v,
                &ferret_v,
                &wrong_z,
                &wrong_params,
            ),
        );

        assert!(
            res_p.is_err(),
            "QS-1 client (SHA-384) MUST reject wrong 64-byte Z that does not match expected_s_hs_traffic"
        );
        assert!(res_v.is_ok());

        wire.close().await;
        Ok(())
    }

    fn gf128_inv(x: Block) -> Block {
        assert_ne!(x, Block::ZERO);
        let mut sq = x.gfmul(x); // x^(2^1)
        let mut acc = sq;
        for _ in 2..128 {
            sq = sq.gfmul(sq); // x^(2^k)
            acc = acc.gfmul(sq);
        }
        assert_eq!(x.gfmul(acc), Block::ONE);
        acc
    }

    #[test]
    fn adversarial_gf128_forged_h_powers_rejected_after_post_commitment_challenge() {
        use rand::{SeedableRng, rngs::StdRng};

        let mut rng = StdRng::seed_from_u64(0xC0DE_0001);
        let delta = Delta::random(&mut rng).into_inner();
        let h_ch_sf = [0x48u8; 48];
        let sid: [u8; 32] = rng.random();
        let record_seq: u64 = 0;

        let make_auth = |rng: &mut StdRng, val: Block| -> (AuthElemProver, AuthElemVerifier) {
            let key = Block::new(rng.random());
            let mac = key ^ val.gfmul(delta);
            (AuthElemProver { val, mac }, AuthElemVerifier { key })
        };

        let h_bytes: [u8; 16] = rng.random();
        let h = bytes_to_ghash_block(&h_bytes);
        let m = 4usize; // H^1 .. H^{m+2} = H^1 .. H^6 -> m + 1 = 5 triples (indices 0..=4)

        // Compute honest H^1 .. H^{m+2}.
        let mut honest_vals = Vec::with_capacity(m + 2);
        let mut cur = h;
        for _ in 0..(m + 2) {
            honest_vals.push(cur);
            cur = cur.gfmul(h);
        }

        // CRITICAL-1 pre-fix attack simulation:
        // Knowing `sid` BEFORE committing to H^2..H^{m+2}, a cheating Prover predicts every
        // `chi_j = derive_quad_chi(&sid, j)`, corrupts H^2 -> H^2 ^ eps, and solves for a
        // forged H^{m+2} that cancels the weighted quadratic error sum identically to zero.
        let mut forged_vals = honest_vals.clone();
        let eps = Block::new([0xAA; 16]);
        forged_vals[1] ^= eps; // Corrupt H^2 (index 1)

        let mut partial_err = Block::ZERO;
        for j in 0..m {
            let chi_j = crate::vole_ghash::derive_quad_chi(&sid, j);
            let err_j = forged_vals[j].gfmul(forged_vals[0]) ^ forged_vals[j + 1];
            partial_err ^= chi_j.gfmul(err_j);
        }
        assert_ne!(partial_err, Block::ZERO);

        let chi_last = crate::vole_ghash::derive_quad_chi(&sid, m);
        assert_ne!(chi_last, Block::ZERO);
        forged_vals[m + 1] =
            forged_vals[m].gfmul(forged_vals[0]) ^ gf128_inv(chi_last).gfmul(partial_err);
        assert_ne!(forged_vals[m + 1], honest_vals[m + 1]);

        // Commit to the forged powers with valid VOLE MACs under `delta`.
        let mut forged_p = Vec::with_capacity(m + 2);
        let mut forged_v = Vec::with_capacity(m + 2);
        for &val in &forged_vals {
            let (ep, ev) = make_auth(&mut rng, val);
            forged_p.push(ep);
            forged_v.push(ev);
        }
        let forged_triples_p: Vec<_> = (0..(m + 1))
            .map(|j| (forged_p[j], forged_p[0], forged_p[j + 1]))
            .collect();
        let forged_triples_v: Vec<_> = (0..(m + 1))
            .map(|j| (forged_v[j], forged_v[0], forged_v[j + 1]))
            .collect();
        let mask_val = Block::new(rng.random());
        let (mask_p, mask_v) = make_auth(&mut rng, mask_val);

        // Sanity check: pre-fix `&sid`-only verification would accept the forged H^{m+2} with prob 1!
        let pre_fix_proof = gf128_quad_prove(&forged_triples_p, mask_p, &sid);
        assert!(
            gf128_quad_verify(&forged_triples_v, mask_v, delta, &pre_fix_proof, &sid).is_ok(),
            "sanity check: pre-commitment forgery cancels error under predictable `sid` alone"
        );

        // Post-fix defense: Verifier samples fresh `quad_challenge` AFTER commitments are locked
        // and derives `quad_seed = derive_quad_transcript_seed(h_ch_sf, sid, record_seq, quad_challenge)`.
        let quad_challenge: [u8; 32] = rng.random();
        let quad_seed =
            derive_quad_transcript_seed(&h_ch_sf, &sid, record_seq, &quad_challenge);

        // Even if the cheating Prover recomputes `gf128_quad_prove` using `quad_seed` over the
        // already-committed forged powers, verification MUST reject!
        let post_fix_forged_proof = gf128_quad_prove(&forged_triples_p, mask_p, &quad_seed);
        assert!(
            gf128_quad_verify(
                &forged_triples_v,
                mask_v,
                delta,
                &post_fix_forged_proof,
                &quad_seed
            )
            .is_err(),
            "CRITICAL-1: forged H^{{m+2}} MUST be rejected once post-commitment quad_challenge is mixed in"
        );
        assert!(
            gf128_quad_verify(&forged_triples_v, mask_v, delta, &pre_fix_proof, &quad_seed)
                .is_err(),
            "replayed pre-fix proof MUST be rejected under post-commitment quad_seed"
        );

        // Honest H^1..H^{m+2} MUST still pass under post-commitment `quad_seed`.
        let mut honest_p = Vec::with_capacity(m + 2);
        let mut honest_v = Vec::with_capacity(m + 2);
        for &val in &honest_vals {
            let (ep, ev) = make_auth(&mut rng, val);
            honest_p.push(ep);
            honest_v.push(ev);
        }
        let honest_triples_p: Vec<_> = (0..(m + 1))
            .map(|j| (honest_p[j], honest_p[0], honest_p[j + 1]))
            .collect();
        let honest_triples_v: Vec<_> = (0..(m + 1))
            .map(|j| (honest_v[j], honest_v[0], honest_v[j + 1]))
            .collect();
        let honest_proof = gf128_quad_prove(&honest_triples_p, mask_p, &quad_seed);
        gf128_quad_verify(&honest_triples_v, mask_v, delta, &honest_proof, &quad_seed)
            .expect("honest H powers must verify under post-commitment quad_seed");
    }

    #[tokio::test]
    async fn adversarial_record_seq_replay_rejected() -> Result<()> {
        let wire = WirePair::new()?;
        let mut ctx_p = wire.p_session.new_context()?;
        let mut ctx_v = wire.v_session.new_context()?;

        let ferret_p = DualFerretClient::new();
        let ferret_v = DualFerretServer::new();

        let z = [0x61u8; 32];
        let h_ch_sh = [0x62u8; 32];
        let h_ch_sf = [0x63u8; 32];
        let secrets = derive_all_native_secrets(&z, &h_ch_sh, &h_ch_sf);

        let (mut qs1_p, mut qs1_v) = tokio::try_join!(
            Qs1ClientState::init_connection(
                &ferret_p,
                &mut ctx_p,
                h_ch_sh,
                h_ch_sf,
                secrets.s_hs_traffic,
            ),
            Qs1ServerState::init_connection(
                &ferret_v,
                &mut ctx_v,
                z,
                h_ch_sh,
                h_ch_sf,
                secrets.s_hs_traffic,
            ),
        )?;

        let (layout, secret_bytes, _) = make_http_record0(
            b"GET /seq-test HTTP/1.1\r\nHost: example.com\r\n\r\n",
            &[],
            b"",
        );
        let sid0 = [0x10u8; 32];

        // Turn 1 at record_seq = 0 succeeds and advances min_next_seq to 1.
        tokio::try_join!(
            qs1_p.verify_record0(&mut ctx_p, 0, &layout, &secret_bytes, sid0),
            qs1_v.prove_record0(&mut ctx_v, 0, &layout, sid0),
        )?;

        // Replaying record_seq = 0 must be immediately rejected before any ZK/OT work.
        let sid_replay = [0x11u8; 32];
        assert!(
            qs1_v
                .prove_record0(&mut ctx_v, 0, &layout, sid_replay)
                .await
                .is_err(),
            "HIGH-1: server prove_record0 MUST reject repeated record_seq = 0"
        );
        assert!(
            qs1_p
                .verify_record0(&mut ctx_p, 0, &layout, &secret_bytes, sid_replay)
                .await
                .is_err(),
            "HIGH-1: client verify_record0 MUST reject repeated record_seq = 0"
        );
        assert!(!qs1_v.is_poisoned() && !qs1_p.is_poisoned());

        // Forward jump (e.g., seq = 4 after fast-body records 1..=3) MUST succeed.
        let sid4 = [0x14u8; 32];
        tokio::try_join!(
            qs1_p.verify_record0(&mut ctx_p, 4, &layout, &secret_bytes, sid4),
            qs1_v.prove_record0(&mut ctx_v, 4, &layout, sid4),
        )?;

        // Rollback (seq = 3) or replay (seq = 4) must be rejected on both record0 and plaintext.
        let body_inner = b"hello\x17";
        assert!(
            qs1_v
                .prove_record0(&mut ctx_v, 3, &layout, sid_replay)
                .await
                .is_err(),
            "HIGH-1: server prove_record0 MUST reject rolled-back record_seq = 3"
        );
        assert!(
            qs1_p
                .verify_record0(&mut ctx_p, 3, &layout, &secret_bytes, sid_replay)
                .await
                .is_err(),
            "HIGH-1: client verify_record0 MUST reject rolled-back record_seq = 3"
        );
        assert!(
            qs1_v
                .prove_plaintext_record(&mut ctx_v, 4, body_inner, sid_replay)
                .await
                .is_err(),
            "HIGH-1: server prove_plaintext_record MUST reject replayed record_seq = 4"
        );
        assert!(
            qs1_p
                .verify_plaintext_record(&mut ctx_p, 4, body_inner, sid_replay)
                .await
                .is_err(),
            "HIGH-1: client verify_plaintext_record MUST reject replayed record_seq = 4"
        );

        // Exceeding AEAD record limit (1 << 24) must also be rejected.
        assert!(
            qs1_v
                .prove_record0(&mut ctx_v, MAX_AEAD_RECORDS_PER_KEY, &layout, sid_replay)
                .await
                .is_err(),
            "HIGH-1: server prove_record0 MUST reject record_seq >= 1 << 24"
        );
        assert!(
            qs1_p
                .verify_record0(
                    &mut ctx_p,
                    MAX_AEAD_RECORDS_PER_KEY,
                    &layout,
                    &secret_bytes,
                    sid_replay
                )
                .await
                .is_err(),
            "HIGH-1: client verify_record0 MUST reject record_seq >= 1 << 24"
        );

        wire.close().await;
        Ok(())
    }

    #[tokio::test]
    async fn adversarial_plaintext_record_non_app_data_and_oversized_rejected() -> Result<()> {
        let wire = WirePair::new()?;
        let mut ctx_p = wire.p_session.new_context()?;
        let mut ctx_v = wire.v_session.new_context()?;

        let ferret_p = DualFerretClient::new();
        let ferret_v = DualFerretServer::new();

        let z = [0x71u8; 32];
        let h_ch_sh = [0x72u8; 32];
        let h_ch_sf = [0x73u8; 32];
        let secrets = derive_all_native_secrets(&z, &h_ch_sh, &h_ch_sf);

        let (mut qs1_p, mut qs1_v) = tokio::try_join!(
            Qs1ClientState::init_connection(
                &ferret_p,
                &mut ctx_p,
                h_ch_sh,
                h_ch_sf,
                secrets.s_hs_traffic,
            ),
            Qs1ServerState::init_connection(
                &ferret_v,
                &mut ctx_v,
                z,
                h_ch_sh,
                h_ch_sf,
                secrets.s_hs_traffic,
            ),
        )?;

        let sid = [0x74u8; 32];

        // 1. Trailing 0x16 (Handshake, e.g. KeyUpdate smuggling) must be rejected.
        let handshake_inner = b"fake-key-update\x16";
        assert!(
            qs1_v
                .prove_plaintext_record(&mut ctx_v, 0, handshake_inner, sid)
                .await
                .is_err(),
            "HIGH-2: prove_plaintext_record MUST reject trailing 0x16 (Handshake)"
        );
        assert!(
            qs1_p
                .verify_plaintext_record(&mut ctx_p, 0, handshake_inner, sid)
                .await
                .is_err(),
            "HIGH-2: verify_plaintext_record MUST reject trailing 0x16 (Handshake)"
        );

        // 2. Trailing 0x00 (zero padding / non-AppData) must be rejected.
        let zero_tail_inner = b"body-with-zero-pad\x17\x00";
        assert!(
            qs1_v
                .prove_plaintext_record(&mut ctx_v, 0, zero_tail_inner, sid)
                .await
                .is_err(),
            "HIGH-2: prove_plaintext_record MUST reject trailing 0x00"
        );
        assert!(
            qs1_p
                .verify_plaintext_record(&mut ctx_p, 0, zero_tail_inner, sid)
                .await
                .is_err(),
            "HIGH-2: verify_plaintext_record MUST reject trailing 0x00"
        );

        // 3. Empty inner_plaintext must be rejected.
        assert!(
            qs1_v
                .prove_plaintext_record(&mut ctx_v, 0, &[], sid)
                .await
                .is_err(),
            "HIGH-2: prove_plaintext_record MUST reject empty inner_plaintext"
        );
        assert!(
            qs1_p
                .verify_plaintext_record(&mut ctx_p, 0, &[], sid)
                .await
                .is_err(),
            "HIGH-2: verify_plaintext_record MUST reject empty inner_plaintext"
        );

        // 4. Oversized inner_plaintext (> MAX_TLS_PLAINTEXT + 1) must be rejected.
        let mut oversized = vec![b'A'; MAX_TLS_PLAINTEXT + 1];
        oversized.push(CONTENT_APPLICATION_DATA); // len = MAX_TLS_PLAINTEXT + 2
        assert!(
            qs1_v
                .prove_plaintext_record(&mut ctx_v, 0, &oversized, sid)
                .await
                .is_err(),
            "HIGH-2: prove_plaintext_record MUST reject len > MAX_TLS_PLAINTEXT + 1"
        );
        assert!(
            qs1_p
                .verify_plaintext_record(&mut ctx_p, 0, &oversized, sid)
                .await
                .is_err(),
            "HIGH-2: verify_plaintext_record MUST reject len > MAX_TLS_PLAINTEXT + 1"
        );

        // 5. Defensive Record0Layout bounds: header_len == 0 or > MAX_TLS_PLAINTEXT must be rejected.
        let empty_hdr_layout = Record0Layout {
            header_len: 0,
            secret_spans: vec![],
            masked_inner_plaintext: vec![CONTENT_APPLICATION_DATA],
        };
        assert!(
            qs1_v
                .prove_record0(&mut ctx_v, 0, &empty_hdr_layout, sid)
                .await
                .is_err(),
            "HIGH-2: prove_record0 MUST reject header_len == 0"
        );
        assert!(
            qs1_p
                .verify_record0(&mut ctx_p, 0, &empty_hdr_layout, &[], sid)
                .await
                .is_err(),
            "HIGH-2: verify_record0 MUST reject header_len == 0"
        );

        let mut oversized_hdr = vec![b'H'; MAX_TLS_PLAINTEXT + 1];
        oversized_hdr.push(CONTENT_APPLICATION_DATA);
        let oversized_hdr_layout = Record0Layout {
            header_len: MAX_TLS_PLAINTEXT + 1,
            secret_spans: vec![],
            masked_inner_plaintext: oversized_hdr,
        };
        assert!(
            qs1_v
                .prove_record0(&mut ctx_v, 0, &oversized_hdr_layout, sid)
                .await
                .is_err(),
            "HIGH-2: prove_record0 MUST reject header_len > MAX_TLS_PLAINTEXT"
        );
        assert!(
            qs1_p
                .verify_record0(&mut ctx_p, 0, &oversized_hdr_layout, &[], sid)
                .await
                .is_err(),
            "HIGH-2: verify_record0 MUST reject header_len > MAX_TLS_PLAINTEXT"
        );

        wire.close().await;
        Ok(())
    }

    #[tokio::test]
    async fn adversarial_prewarm_cap_and_poisoning_rejected() -> Result<()> {
        let wire = WirePair::new()?;
        let mut ctx_p = wire.p_session.new_context()?;
        let mut ctx_v = wire.v_session.new_context()?;

        let mut ferret_p = DualFerretClient::new();
        let mut ferret_v = DualFerretServer::new();

        // L-12: Redacted Debug formatting must never print delta_p / delta_v or RCOT internals.
        let fp_dbg = format!("{ferret_p:?}");
        let fv_dbg = format!("{ferret_v:?}");
        assert!(fp_dbg.contains("DualFerretClient") && fp_dbg.contains(".."));
        assert!(!fp_dbg.contains("delta_p") && !fp_dbg.contains("qs1_sender"));
        assert!(fv_dbg.contains("DualFerretServer") && fv_dbg.contains(".."));
        assert!(!fv_dbg.contains("delta_v") && !fv_dbg.contains("qs2_sender"));

        // MEDIUM-2: Prewarm caps reject excessive COT counts before touching OT.
        assert!(
            ferret_p
                .prewarm_sequential(&mut ctx_p, MAX_PREWARM_QS1_COTS + 1, 0)
                .await
                .is_err()
        );
        assert!(
            ferret_p
                .prewarm_sequential(&mut ctx_p, 0, MAX_PREWARM_QS2_COTS + 1)
                .await
                .is_err()
        );
        assert!(
            ferret_v
                .prewarm_sequential(&mut ctx_v, MAX_PREWARM_QS1_COTS + 1, 0)
                .await
                .is_err()
        );
        assert!(
            ferret_v
                .prewarm_sequential(&mut ctx_v, 0, MAX_PREWARM_QS2_COTS + 1)
                .await
                .is_err()
        );
        assert!(!ferret_p.is_poisoned() && !ferret_v.is_poisoned());

        // MEDIUM-1: Poisoned pools refuse prewarm and init_connection_with_suite.
        ferret_p.poison();
        ferret_v.poison();
        assert!(ferret_p.is_poisoned() && ferret_v.is_poisoned());

        assert!(ferret_p.prewarm_sequential(&mut ctx_p, 0, 0).await.is_err());
        assert!(ferret_v.prewarm_sequential(&mut ctx_v, 0, 0).await.is_err());

        let params = HandshakeParams::Sha256 {
            h_ch_sh: [0u8; 32],
            h_ch_sf: [0u8; 32],
            expected_s_hs_traffic: [0u8; 32],
        };
        assert!(
            Qs1ClientState::init_connection_with_suite(&mut ctx_p, &ferret_p, 32, &params)
                .await
                .is_err()
        );
        assert!(
            Qs1ServerState::init_connection_with_suite(&mut ctx_v, &ferret_v, &[0u8; 32], &params)
                .await
                .is_err()
        );

        wire.close().await;
        Ok(())
    }

    fn encode_b64url_no_pad_test(data: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
        let mut out = String::with_capacity((data.len() * 4).div_ceil(3));
        for chunk in data.chunks(3) {
            let b0 = chunk[0];
            let b1 = if chunk.len() > 1 { chunk[1] } else { 0 };
            let b2 = if chunk.len() > 2 { chunk[2] } else { 0 };
            out.push(TABLE[(b0 >> 2) as usize] as char);
            out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
            if chunk.len() > 1 {
                out.push(TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
            }
            if chunk.len() > 2 {
                out.push(TABLE[(b2 & 0x3f) as usize] as char);
            }
        }
        out
    }

    #[tokio::test]
    async fn full_cnsa2_record0_with_qs2_jwt_nullifier() -> Result<()> {
        let uid = "user-LiveTestSybilProof0001";

        // 1. Construct a realistic ~1,790-byte 3-segment Base64URL OpenAI RS256 JWT.
        let header_b64 = encode_b64url_no_pad_test(
            br#"{"alg":"RS256","kid":"openai-prod-2026-01","typ":"JWT"}"#,
        );
        let base_payload = format!(
            concat!(
                r#"{{"https://api.openai.com/auth":{{"#,
                r#""chatgpt_account_id":"acct-01234567-89ab-cdef-0123-456789abcdef","#,
                r#""chatgpt_plan_type":"pro","#,
                r#""chatgpt_user_id":"{uid}","#,
                r#""chatgpt_subscription_active_start":"2026-01-01T00:00:00Z","#,
                r#""chatgpt_subscription_active_until":"2027-01-01T00:00:00Z","#,
                r#""groups":[],"#,
                r#""organizations":[{{"id":"org-0123456789abcdef01234567","is_default":true,"role":"owner","title":"Personal"}}],"#,
                r#""user_id":"{uid}""#,
                r#"}},"https://api.openai.com/profile":{{"email":"builder@example.com","email_verified":true}},"#,
                r#""aud":["https://api.openai.com/v1"],"auth_provider":"google-oauth2","#,
                r#""auth_time":1770000000,"exp":1770864000,"iat":1770000000,"iss":"https://auth.openai.com/","#,
                r#""jti":"jti-live-test-sybil-0001","#,
                r#""scp":["openid","profile","email","offline_access","model.request","model.read"],"#,
                r#""sub":"auth0|{uid}","#,
                r#""session_padding":""#,
            ),
            uid = uid,
        );
        let target_payload_bytes = 1028usize;
        let pad_len = target_payload_bytes.saturating_sub(base_payload.len() + 2);
        let mut payload_json = base_payload;
        for i in 0..pad_len {
            payload_json.push(b"abcdef0123456789"[i % 16] as char);
        }
        payload_json.push_str(r#""}"#);
        let payload_b64 = encode_b64url_no_pad_test(payload_json.as_bytes());

        let sig_bytes: Vec<u8> = (0u16..256)
            .map(|i| 0x5Au8.wrapping_add((i.wrapping_mul(37)) as u8))
            .collect();
        let sig_b64 = encode_b64url_no_pad_test(&sig_bytes);
        let jwt = format!("{header_b64}.{payload_b64}.{sig_b64}");
        assert!(
            (1770..=1810).contains(&jwt.len()),
            "realistic 3-segment JWT should be ~1,790 B, got {}",
            jwt.len()
        );

        // 2. Construct realistic Codex WebSocket upgrade request and split via ws::parse_and_split_ws_upgrade.
        let raw_ws_upgrade = format!(
            concat!(
                "GET /backend-api/codex/responses HTTP/1.1\r\n",
                "Host: chatgpt.com\r\n",
                "Upgrade: websocket\r\n",
                "Connection: Upgrade\r\n",
                "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n",
                "Sec-WebSocket-Version: 13\r\n",
                "chatgpt-account-id: acct-spoofable-header-0001\r\n",
                "Authorization: Bearer {jwt}\r\n",
                "\r\n",
            ),
            jwt = jwt,
        );
        let split = parse_and_split_ws_upgrade(raw_ws_upgrade.as_bytes(), "chatgpt.com")?;

        // 3. Locate JwtNullifierSpec via locate_jwt_nullifier_spec.
        let spec = locate_jwt_nullifier_spec(&split.record0_layout, &split.secret_bytes)?
            .expect("locate_jwt_nullifier_spec must find chatgpt_user_id in WS Authorization JWT");
        assert_eq!(spec.claim_key, JwtClaimKey::ChatgptUserId);
        assert_eq!(spec.val_len, uid.len());
        assert_eq!(spec.auth_span_index, 1);

        // 4. Real CNSA 2.0 (X25519MLKEM768 64-byte Z + TLS_AES_256_GCM_SHA384) setup.
        let wire = WirePair::new()?;
        let mut ctx_p = wire.p_session.new_context()?;
        let mut ctx_v = wire.v_session.new_context()?;

        let mut ferret_p = DualFerretClient::new();
        let mut ferret_v = DualFerretServer::new();

        // Prewarm QS-1 and a modest QS-2 pool (Ferret auto-extends QS-2 on demand for
        // the ~60K JWT nullifier AND gates + ASCII check + MASCOT OLE RCOTs).
        tokio::try_join!(
            ferret_p.prewarm_sequential(&mut ctx_p, 2_500_000, 100_000),
            ferret_v.prewarm_sequential(&mut ctx_v, 2_500_000, 100_000),
        )?;

        let (ephem, client_share) = EphemeralX25519MlKem768::generate()?;
        let (server_share, expected_z) = encapsulate_x25519_mlkem768_for_test(&client_share)?;
        let z = ephem.decapsulate(&server_share)?;
        assert_eq!(z, expected_z);
        assert_eq!(z.len(), 64);

        let h_ch_sh = [0x61u8; 48];
        let h_ch_sf = [0x62u8; 48];
        let secrets = derive_all_native_secrets_384(&z, &h_ch_sh, &h_ch_sf);
        let params = HandshakeParams::Sha384 {
            h_ch_sh,
            h_ch_sf,
            expected_s_hs_traffic: secrets.s_hs_traffic,
        };

        let (mut qs1_p, mut qs1_v) = tokio::try_join!(
            Qs1ClientState::init_connection_with_suite(&mut ctx_p, &ferret_p, z.len(), &params),
            Qs1ServerState::init_connection_with_suite(&mut ctx_v, &ferret_v, &z, &params),
        )?;

        let salt = [0x7Bu8; 32];
        let sid0 = [0x91u8; 32];

        // Pre-execution validation invariant: invalid spec or k == 0 layout MUST reject BEFORE
        // advancing min_next_seq / total_blocks_proven or poisoning the DualFerret pool.
        let mut bad_align_spec = spec.clone();
        bad_align_spec.claim_b64_rel += 1;
        assert!(
            qs1_v
                .prove_record0_with_nullifier(
                    &mut ctx_v,
                    0,
                    &split.record0_layout,
                    sid0,
                    Some((&bad_align_spec, salt)),
                )
                .await
                .is_err(),
            "structurally invalid JwtNullifierSpec must fail before ZK execution on server"
        );
        assert!(
            qs1_p
                .verify_record0_with_nullifier(
                    &mut ctx_p,
                    0,
                    &split.record0_layout,
                    &split.secret_bytes,
                    sid0,
                    Some((&bad_align_spec, salt)),
                )
                .await
                .is_err(),
            "structurally invalid JwtNullifierSpec must fail before ZK execution on client"
        );
        let (no_secret_layout, no_secret_bytes, _) = make_http_record0(
            b"GET /health HTTP/1.1\r\nHost: chatgpt.com\r\n\r\n",
            &[],
            b"",
        );
        assert!(
            qs1_v
                .prove_record0_with_nullifier(
                    &mut ctx_v,
                    0,
                    &no_secret_layout,
                    sid0,
                    Some((&spec, salt)),
                )
                .await
                .is_err(),
            "jwt_nullifier on k == 0 layout must fail before ZK execution on server"
        );
        assert!(
            qs1_p
                .verify_record0_with_nullifier(
                    &mut ctx_p,
                    0,
                    &no_secret_layout,
                    &no_secret_bytes,
                    sid0,
                    Some((&spec, salt)),
                )
                .await
                .is_err(),
            "jwt_nullifier on k == 0 layout must fail before ZK execution on client"
        );
        assert!(
            !qs1_v.is_poisoned() && !qs1_p.is_poisoned(),
            "pre-execution spec validation failures must NOT poison the DualFerret pool"
        );
        assert_eq!(qs1_v.total_blocks_proven(), 0);
        assert_eq!(qs1_p.total_blocks_proven(), 0);

        // 5. Honest CNSA 2.0 Record 0 + QS-2 JWT nullifier proof at record_seq = 0.
        let ((rec0, client_hash), srv_out) = tokio::try_join!(
            qs1_p.verify_record0_with_nullifier(
                &mut ctx_p,
                0,
                &split.record0_layout,
                &split.secret_bytes,
                sid0,
                Some((&spec, salt)),
            ),
            qs1_v.prove_record0_with_nullifier(
                &mut ctx_v,
                0,
                &split.record0_layout,
                sid0,
                Some((&spec, salt)),
            ),
        )?;

        // (a) Both sides return the exact same Some(qs2_hash) matching native reference SHA-256.
        let expected_hash = compute_native_qs2_nullifier_hash(&salt, uid.as_bytes());
        assert_eq!(client_hash, Some(expected_hash));
        assert_eq!(srv_out.qs2_nullifier_hash, Some(expected_hash));

        // (b) decrypt_tls13_record_256 decrypts RawRecord to exact original WS upgrade plaintext + 0x17.
        assert_eq!(rec0.payload.len(), srv_out.record_payload_len);
        let (inner_ty, dec_pt) =
            decrypt_tls13_record_256(&secrets.client_key_0, &secrets.client_iv_0, 0, &rec0)?;
        assert_eq!(inner_ty, CONTENT_APPLICATION_DATA);
        assert_eq!(dec_pt, raw_ws_upgrade.as_bytes());

        // (c) Tampered JwtNullifierSpec pointing at wrong (shifted) offsets inside payload_b64
        // passes structural validation, runs QS-2, and MUST fail cleanly on BOTH sides.
        let mut tampered_spec = spec.clone();
        tampered_spec.claim_b64_rel += 4;
        validate_jwt_nullifier_spec(&split.record0_layout, &tampered_spec)
            .expect("shifted tampered_spec should be structurally valid to exercise in-ZK rejection");

        let sid1 = [0x92u8; 32];
        let (res_p, res_v) = tokio::join!(
            qs1_p.verify_record0_with_nullifier(
                &mut ctx_p,
                1,
                &split.record0_layout,
                &split.secret_bytes,
                sid1,
                Some((&tampered_spec, salt)),
            ),
            qs1_v.prove_record0_with_nullifier(
                &mut ctx_v,
                1,
                &split.record0_layout,
                sid1,
                Some((&tampered_spec, salt)),
            ),
        );
        assert!(
            res_p.is_err(),
            "QS-2 client MUST reject tampered JwtNullifierSpec pointing at wrong offsets"
        );
        assert!(
            res_v.is_err(),
            "QS-2 server MUST reject tampered JwtNullifierSpec pointing at wrong offsets"
        );

        wire.close().await;
        Ok(())
    }
}
