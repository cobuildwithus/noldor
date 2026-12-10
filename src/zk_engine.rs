//! Dual-QuickSilver + MASCOT Authenticated OLE-GHASH engine for `noldor` (Approach A),
//! upgraded to full **NSA CNSA 2.0 + Post-Quantum Base OT** (`TLS_AES_256_GCM_SHA384` +
//! `X25519MLKEM768` 64-byte `Z` + `ML-KEM-1024` hybrid base OT, with backward-compatible
//! `TLS_AES_128_GCM_SHA256` support).
//!
//! # Architecture
//! - **Persistent Post-Quantum Dual-Ferret RCOT Pool (`BorrowedRcotSender<T>`, `BorrowedRcotReceiver<T>`, `DualFerretClient`, `DualFerretServer`):**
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
    collections::HashMap,
    future::Future,
    marker::PhantomData,
    pin::Pin,
    sync::{
        Arc, Mutex as StdMutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    task::{Context as TaskContext, Poll, Waker},
};

use anyhow::{Context as AnyhowContext, Result, anyhow, bail};
use async_trait::async_trait;
use mpz_circuits::{AES128_KS, AES128_POST_KS, Circuit, CircuitBuilder, circuits::xor};
use mpz_common::{
    Context, Flush,
    future::{Canceled as OutputCanceled, Output as MpzOutput, new_output},
};
use mpz_core::{Block, bitvec::BitVec};
use mpz_hash::sha256::Sha256 as MpcSha256;
use mpz_memory_core::{
    Array, DecodeError, DecodeFuture, DecodeFutureTyped, FromRaw, MemoryExt, Slice, ToRaw, Vector,
    ViewExt,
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
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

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
/// Cumulative 16-byte (128-bit) persistent QS-1 VM allocation-unit ceiling per connection
/// (`32,768` units = `524,288` VM bytes = `4,194,304` VM bits).
///
/// Sized for Rust `Vec` doubling (`RawVec::grow_amortized` reserves `< 2 * len` elements even
/// under non-power-of-two growth trajectories such as SHA-384 with 32-byte `Z`):
/// - `ProverStore::mac_store` (`Vec<Mac>`, 16 B/bit): `< 2^23 * 16` = `<= 128 MiB`
/// - `ProverStore::mask_store` + `data_store` (`BitVec<u32>`): `<= 1 MiB + 1 MiB`
/// - Total persistent MPZ store reserved capacity strictly `<= 130 MiB` (`136,314,880` bytes).
pub const MAX_QS1_BLOCKS_PER_CONN: usize = 32_768;
/// Conservative AES-GCM per-key record sequence limit ($2^{24}$ records).
pub const MAX_AEAD_RECORDS_PER_KEY: u64 = 1u64 << 24;

/// Persistent QS-1 VM byte allocations during `init_connection_with_suite` for
/// `TLS_AES_256_GCM_SHA384` (both 32-byte and 64-byte `Z`):
/// `464` (`Z` + `handshake_secret`) + `8 * 304` (partial HMAC states)
/// + `6 * 336` (HKDF/HMAC expansions) + `272` (AES-256 key schedule + `H`) = `5,184` B (`324` units).
const QS1_INIT_SHA384_VM_BYTES: usize = 5_184;
/// Persistent QS-1 VM byte allocations during `init_connection_with_suite` for
/// `TLS_AES_128_GCM_SHA256` with 32-byte `Z`: exact measured VM allocation `3,888` B (`243` units).
const QS1_INIT_SHA256_Z32_VM_BYTES: usize = 3_888;
/// Persistent QS-1 VM byte allocations during `init_connection_with_suite` for
/// `TLS_AES_128_GCM_SHA256` with 64-byte `Z` (adds 1 extra SHA-256 compression + 32B extra `Z`/pad):
/// `3,984` B (`249` units).
const QS1_INIT_SHA256_Z64_VM_BYTES: usize = 3_984;

/// Computes the persistent QS-1 VM memory charge in 16-byte (128-bit) block-equivalents
/// for one connection initialization (`init_connection_with_suite`).
fn qs1_init_vm_block_units(cipher_suite: CipherSuiteMode, z_len: usize) -> usize {
    let init_bytes = match (cipher_suite, z_len) {
        (CipherSuiteMode::Aes256GcmSha384, 32 | 64) => QS1_INIT_SHA384_VM_BYTES,
        (CipherSuiteMode::Aes128GcmSha256, 32) => QS1_INIT_SHA256_Z32_VM_BYTES,
        (CipherSuiteMode::Aes128GcmSha256, 64) => QS1_INIT_SHA256_Z64_VM_BYTES,
        _ => unreachable!("QS-1 init_connection_with_suite validates z_len is 32 or 64"),
    };
    init_bytes.div_ceil(16)
}

/// Fixed persistent QS-1 VM byte allocations per record before per-block allocations:
/// - `seq_mask` (12 B) + `nonce_ref` (12 B) + `ctr1` (4 B) + `E_K(J_0)` (16 B) = 44 B
/// - Extra GHASH power `H^{m+2}` (16 B) + QuickSilver quadratic mask `r_mask` (16 B) = 32 B
const QS1_RECORD_FIXED_VM_BYTES: usize = 12 + 12 + 4 + 16 + 16 + 16;
/// Optional per-record persistent QS-1 VM byte allocation for `ole_chk_mask` when `k > 0`.
const QS1_RECORD_OLE_MASK_VM_BYTES: usize = 16;
/// Per-block persistent QS-1 VM byte allocations present for every ciphertext block `0..m`:
/// - `ctr_ref` (4 B) + `ks_ref` (16 B) + GHASH power `H^{blk+2}` (16 B) = 36 B
const QS1_PER_BLOCK_BASE_VM_BYTES: usize = 4 + 16 + 16;

/// Computes the persistent QS-1 VM memory charge in 16-byte (128-bit) block-equivalents
/// for one record (`inner_len` bytes, `m = inner_len.div_ceil(16)` blocks, `secret_blocks` indices).
///
/// Accounts for BOTH fixed per-record allocations (`seq_mask`, `nonce_ref`, `ctr1`, `E_K(J_0)`,
/// extra GHASH power `H^{m+2}`, `r_mask`, and `ole_chk_mask` when `!secret_blocks.is_empty()`)
/// AND per-block allocations (`ctr_ref`, `ks_ref`, `H^2..H^{m+1}`, plus `m_pub_ref` and `c_pub_ref`
/// for every non-secret block) so cumulative persistent MPZ MAC/mask/data memory strictly stays
/// within the ~130 MiB bound at [`MAX_QS1_BLOCKS_PER_CONN`], even for many 1-block records.
fn qs1_record_vm_block_units(
    inner_len: usize,
    m: usize,
    secret_blocks: &[usize],
) -> Result<usize> {
    let mut secret_block_bytes = 0usize;
    for &blk in secret_blocks {
        let start = blk
            .checked_mul(16)
            .ok_or_else(|| anyhow!("QS-1 VM accounting: secret block offset overflow"))?;
        let end = blk
            .checked_add(1)
            .and_then(|n| n.checked_mul(16))
            .ok_or_else(|| anyhow!("QS-1 VM accounting: secret block end overflow"))?
            .min(inner_len);
        secret_block_bytes = secret_block_bytes
            .checked_add(end.saturating_sub(start))
            .ok_or_else(|| anyhow!("QS-1 VM accounting: secret byte sum overflow"))?;
    }
    let pub_bytes = inner_len.saturating_sub(secret_block_bytes);
    let fixed_bytes = if secret_blocks.is_empty() {
        QS1_RECORD_FIXED_VM_BYTES
    } else {
        QS1_RECORD_FIXED_VM_BYTES + QS1_RECORD_OLE_MASK_VM_BYTES
    };
    let per_block_bytes = m
        .checked_mul(QS1_PER_BLOCK_BASE_VM_BYTES)
        .ok_or_else(|| anyhow!("QS-1 VM accounting: per-block byte count overflow"))?;
    let pub_splice_bytes = pub_bytes
        .checked_mul(2)
        .ok_or_else(|| anyhow!("QS-1 VM accounting: public splice byte count overflow"))?;
    let total_vm_bytes = fixed_bytes
        .checked_add(per_block_bytes)
        .and_then(|n| n.checked_add(pub_splice_bytes))
        .ok_or_else(|| anyhow!("QS-1 VM accounting: total byte count overflow"))?;
    Ok(total_vm_bytes.div_ceil(16))
}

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

/// Drop-zeroized container for secret `(block_idx, [u8; 16])` AES-CTR keystream blocks,
/// wiping every accumulated block on both normal drop and partial-error unwind paths.
struct ZeroizeIndexedBlocks(Vec<(usize, [u8; 16])>);

impl ZeroizeIndexedBlocks {
    fn with_capacity(cap: usize) -> Self {
        Self(Vec::with_capacity(cap))
    }
}

impl std::ops::Deref for ZeroizeIndexedBlocks {
    type Target = [(usize, [u8; 16])];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Zeroize for ZeroizeIndexedBlocks {
    fn zeroize(&mut self) {
        for (idx, blk) in &mut self.0 {
            idx.zeroize();
            blk.zeroize();
        }
    }
}

impl Drop for ZeroizeIndexedBlocks {
    fn drop(&mut self) {
        self.zeroize();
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

/// Outcome of polling an abandoned RCOT output receiver retained for late-delivery scrubbing.
enum AbandonedPoll {
    Pending,
    Drained,
}

/// Type-erased abandoned RCOT output receiver held inside [`RcotPoisonState`] so a later
/// `flush()` delivering correlation blocks into an abandoned/canceled channel cannot drop
/// unwiped vectors on the sender side.
trait AbandonedRcotEntry: Send {
    fn poll_and_scrub(&mut self) -> AbandonedPoll;
}

struct PendingAbandonedRcot<F, O>
where
    F: MpzOutput<O> + Unpin,
{
    inner: Option<F>,
    scrub: fn(&mut O),
    _marker: PhantomData<fn() -> O>,
}

impl<F, O> AbandonedRcotEntry for PendingAbandonedRcot<F, O>
where
    F: MpzOutput<O> + Unpin,
{
    fn poll_and_scrub(&mut self) -> AbandonedPoll {
        let Some(inner) = self.inner.as_mut() else {
            return AbandonedPoll::Drained;
        };
        let mut noop_cx = TaskContext::from_waker(Waker::noop());
        match Pin::new(inner).poll(&mut noop_cx) {
            Poll::Ready(Ok(mut output)) => {
                self.inner = None;
                (self.scrub)(&mut output);
                AbandonedPoll::Drained
            }
            Poll::Ready(Err(_canceled)) => {
                self.inner = None;
                AbandonedPoll::Drained
            }
            Poll::Pending => AbandonedPoll::Pending,
        }
    }
}

impl<F, O> Drop for PendingAbandonedRcot<F, O>
where
    F: MpzOutput<O> + Unpin,
{
    fn drop(&mut self) {
        let _ = self.poll_and_scrub();
    }
}

/// Shared poison state for a persistent `DualFerret` RCOT pool and all handles/queued output
/// futures derived from it.
///
/// Tracks the atomic `poisoned` flag, a registry of pending [`PoisonAwareRcotFuture`] wakers
/// (so poisoning immediately wakes and cancels every pending consumer without leaking wakers),
/// and a registry of still-pending abandoned RCOT output receivers so late `flush()` deliveries
/// after cancellation/poisoning are explicitly drained and zeroized before heap release.
struct RcotPoisonState {
    poisoned: AtomicBool,
    next_waiter_id: AtomicU64,
    wakers: StdMutex<HashMap<u64, Waker>>,
    abandoned: StdMutex<Vec<Box<dyn AbandonedRcotEntry>>>,
}

impl RcotPoisonState {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            poisoned: AtomicBool::new(false),
            next_waiter_id: AtomicU64::new(1),
            wakers: StdMutex::new(HashMap::new()),
            abandoned: StdMutex::new(Vec::new()),
        })
    }

    #[inline]
    fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    /// Permanently transitions the pool to poisoned, wakes all registered pending consumers,
    /// and drains/scrubs any ready abandoned RCOT outputs.
    fn poison(&self) {
        let drained = {
            let mut guard = self.wakers.lock().unwrap_or_else(|e| e.into_inner());
            self.poisoned.store(true, Ordering::Release);
            std::mem::take(&mut *guard)
        };
        for (_, waker) in drained {
            waker.wake();
        }
        self.drain_abandoned_outputs();
    }

    /// Retains a still-pending abandoned RCOT output receiver so a late `flush()` delivery
    /// lands in a live channel and is explicitly scrubbed rather than dropped unwiped by
    /// `oneshot::Sender::send`.
    ///
    /// Performs O(1) work per registration by polling ONLY `entry` (re-checking under the
    /// `abandoned` mutex to linearize with any concurrent `flush()` + `drain_abandoned_outputs()`),
    /// reserving full registry sweeps for delivery, poison, or teardown.
    fn park_abandoned_output(&self, mut entry: Box<dyn AbandonedRcotEntry>) {
        // Fast path outside lock: already ready or sender already dropped.
        if matches!(entry.poll_and_scrub(), AbandonedPoll::Drained) {
            return;
        }
        let mut guard = self.abandoned.lock().unwrap_or_else(|e| e.into_inner());
        // Synchronize with any concurrent `flush()` that delivered and called
        // `drain_abandoned_outputs()` just before we acquired the lock by polling ONLY this
        // single entry under the mutex (never rescanning previously parked entries).
        if matches!(entry.poll_and_scrub(), AbandonedPoll::Drained) {
            return;
        }
        guard.push(entry);
    }

    /// Serializes the full poll-and-scrub sweep across concurrent callers under the `abandoned`
    /// mutex so a concurrent `flush()` drain can never observe an empty registry while still-
    /// pending entries are temporarily removed.
    fn drain_abandoned_outputs(&self) {
        let mut guard = self.abandoned.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain_mut(|entry| matches!(entry.poll_and_scrub(), AbandonedPoll::Pending));
    }
}

/// RAII waker slot registration tied to one [`PoisonAwareRcotFuture`].
struct PoisonWaiter {
    state: Arc<RcotPoisonState>,
    id: Option<u64>,
}

impl PoisonWaiter {
    fn new(state: Arc<RcotPoisonState>) -> Self {
        Self { state, id: None }
    }

    #[inline]
    fn is_poisoned(&self) -> bool {
        self.state.is_poisoned()
    }

    /// Registers `waker` to be woken if/when the pool is poisoned.
    ///
    /// Returns `true` if the pool is already poisoned (synchronizing with [`RcotPoisonState::poison`]
    /// under the waker mutex so no wakeup can be missed), or `false` if registered while unpoisoned.
    fn register(&mut self, waker: &Waker) -> bool {
        if self.state.is_poisoned() {
            self.clear();
            return true;
        }
        let mut guard = self.state.wakers.lock().unwrap_or_else(|e| e.into_inner());
        if self.state.is_poisoned() {
            if let Some(id) = self.id.take() {
                guard.remove(&id);
            }
            return true;
        }
        let id = *self
            .id
            .get_or_insert_with(|| self.state.next_waiter_id.fetch_add(1, Ordering::Relaxed));
        match guard.get_mut(&id) {
            Some(existing) => {
                if !existing.will_wake(waker) {
                    *existing = waker.clone();
                }
            }
            None => {
                guard.insert(id, waker.clone());
            }
        }
        false
    }

    fn clear(&mut self) {
        if let Some(id) = self.id.take() {
            let mut guard = self.state.wakers.lock().unwrap_or_else(|e| e.into_inner());
            guard.remove(&id);
        }
    }
}

impl Drop for PoisonWaiter {
    fn drop(&mut self) {
        self.clear();
    }
}

#[inline]
fn canceled_rcot_output() -> OutputCanceled {
    let (tx, mut rx) = new_output::<()>();
    drop(tx);
    rx.try_recv()
        .expect_err("dropped mpz_common output sender always yields Canceled")
}

#[inline]
fn scrub_rcot_sender_output(out: &mut RCOTSenderOutput<Block>) {
    for key in &mut out.keys {
        zeroize_block(key);
    }
    out.keys.clear();
}

#[inline]
fn scrub_rcot_receiver_output(out: &mut RCOTReceiverOutput<bool, Block>) {
    out.choices.zeroize();
    out.choices.clear();
    for msg in &mut out.msgs {
        zeroize_block(msg);
    }
    out.msgs.clear();
}

/// Poison-aware wrapper around a queued RCOT output future (`RCOTSender::Future` or
/// `RCOTReceiver::Future`).
///
/// Gates BOTH [`Future::poll`] and [`mpz_common::future::Output::try_recv`] against the
/// parent RCOT pool's shared poison state so an in-flight flush completing after a sibling
/// poisons the pool can never deliver RCOT correlations, drains and scrubs any ready output
/// before clearing or dropping the inner future, parks still-pending abandoned receivers inside
/// [`RcotPoisonState`] so late `flush()` deliveries are zeroized before heap release, and wakes
/// pending consumers immediately upon pool poisoning.
pub struct PoisonAwareRcotFuture<F, O>
where
    F: MpzOutput<O> + Unpin + 'static,
    O: 'static,
{
    inner: Option<F>,
    waiter: PoisonWaiter,
    scrub: fn(&mut O),
    _marker: PhantomData<fn() -> O>,
}

impl<F, O> PoisonAwareRcotFuture<F, O>
where
    F: MpzOutput<O> + Unpin + 'static,
    O: 'static,
{
    fn new(inner: F, poison: Arc<RcotPoisonState>, scrub: fn(&mut O)) -> Self {
        Self {
            inner: Some(inner),
            waiter: PoisonWaiter::new(poison),
            scrub,
            _marker: PhantomData,
        }
    }

    /// Drains and scrubs `self.inner` if an output is already ready; if the inner future is still
    /// pending (its sender inside Ferret is still alive), parks it inside [`RcotPoisonState`] so
    /// any late `flush()` delivery is zeroized instead of dropped unwiped in a closed channel.
    fn drain_or_park_inner(&mut self) {
        let Some(mut inner) = self.inner.take() else {
            return;
        };
        let mut noop_cx = TaskContext::from_waker(Waker::noop());
        match Pin::new(&mut inner).poll(&mut noop_cx) {
            Poll::Ready(Ok(mut output)) => {
                (self.scrub)(&mut output);
            }
            Poll::Ready(Err(_canceled)) => {}
            Poll::Pending => {
                self.waiter
                    .state
                    .park_abandoned_output(Box::new(PendingAbandonedRcot {
                        inner: Some(inner),
                        scrub: self.scrub,
                        _marker: PhantomData,
                    }));
            }
        }
    }
}

impl<F, O> Drop for PoisonAwareRcotFuture<F, O>
where
    F: MpzOutput<O> + Unpin + 'static,
    O: 'static,
{
    fn drop(&mut self) {
        self.drain_or_park_inner();
        self.waiter.clear();
    }
}

impl<F, O> std::fmt::Debug for PoisonAwareRcotFuture<F, O>
where
    F: MpzOutput<O> + Unpin + 'static,
    O: 'static,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoisonAwareRcotFuture")
            .field("active", &self.inner.is_some())
            .field("poisoned", &self.waiter.is_poisoned())
            .finish()
    }
}

impl<F, O> Future for PoisonAwareRcotFuture<F, O>
where
    F: MpzOutput<O> + Unpin + 'static,
    O: 'static,
{
    type Output = std::result::Result<O, OutputCanceled>;

    fn poll(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        if this.waiter.is_poisoned() {
            this.drain_or_park_inner();
            this.waiter.clear();
            return Poll::Ready(Err(canceled_rcot_output()));
        }
        let poll_res = match this.inner.as_mut() {
            Some(inner) => Pin::new(inner).poll(cx),
            None => {
                this.waiter.clear();
                return Poll::Ready(Err(canceled_rcot_output()));
            }
        };
        match poll_res {
            Poll::Ready(Ok(mut output)) => {
                this.inner = None;
                this.waiter.clear();
                if this.waiter.is_poisoned() {
                    (this.scrub)(&mut output);
                    return Poll::Ready(Err(canceled_rcot_output()));
                }
                Poll::Ready(Ok(output))
            }
            Poll::Ready(Err(canceled)) => {
                this.inner = None;
                this.waiter.clear();
                Poll::Ready(Err(canceled))
            }
            Poll::Pending => {
                if this.waiter.register(cx.waker()) {
                    this.drain_or_park_inner();
                    this.waiter.clear();
                    return Poll::Ready(Err(canceled_rcot_output()));
                }
                Poll::Pending
            }
        }
    }
}

impl<F, O> MpzOutput<O> for PoisonAwareRcotFuture<F, O>
where
    F: MpzOutput<O> + Unpin + 'static,
    O: 'static,
{
    fn try_recv(&mut self) -> std::result::Result<Option<O>, OutputCanceled> {
        if self.waiter.is_poisoned() {
            self.drain_or_park_inner();
            self.waiter.clear();
            return Err(canceled_rcot_output());
        }
        let Some(inner) = self.inner.as_mut() else {
            self.waiter.clear();
            return Err(canceled_rcot_output());
        };
        match inner.try_recv() {
            Ok(Some(mut output)) => {
                self.inner = None;
                self.waiter.clear();
                if self.waiter.is_poisoned() {
                    (self.scrub)(&mut output);
                    return Err(canceled_rcot_output());
                }
                Ok(Some(output))
            }
            Ok(None) => {
                if self.waiter.is_poisoned() {
                    self.drain_or_park_inner();
                    self.waiter.clear();
                    return Err(canceled_rcot_output());
                }
                Ok(None)
            }
            Err(canceled) => {
                self.inner = None;
                self.waiter.clear();
                Err(canceled)
            }
        }
    }
}

/// RAII guard that permanently poisons a `DualFerret` pool if an OT/ZK phase returns an error
/// or is cancelled mid-flight, unless explicitly disarmed upon clean completion, and drains/scrubs
/// any abandoned RCOT outputs delivered during the guarded flush/phase on both normal and error
/// exits.
struct PoisonGuard {
    poisoned: Arc<RcotPoisonState>,
    armed: bool,
}

impl PoisonGuard {
    fn new(poisoned: &Arc<RcotPoisonState>) -> Self {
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
            self.poisoned.poison();
        } else {
            self.poisoned.drain_abandoned_outputs();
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
#[derive(Clone, Zeroize, ZeroizeOnDrop)]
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

impl std::fmt::Debug for HandshakeParams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Sha384 {
                h_ch_sh, h_ch_sf, ..
            } => f
                .debug_struct("HandshakeParams::Sha384")
                .field("h_ch_sh", &hex::encode(h_ch_sh))
                .field("h_ch_sf", &hex::encode(h_ch_sf))
                .field("expected_s_hs_traffic", &"<redacted>")
                .finish(),
            Self::Sha256 {
                h_ch_sh, h_ch_sf, ..
            } => f
                .debug_struct("HandshakeParams::Sha256")
                .field("h_ch_sh", &hex::encode(h_ch_sh))
                .field("h_ch_sf", &hex::encode(h_ch_sf))
                .field("expected_s_hs_traffic", &"<redacted>")
                .finish(),
        }
    }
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

/// Error returned by [`BorrowedRcotSender`] and [`BorrowedRcotReceiver`] operations,
/// distinguishing mutex contention (pool busy across concurrent handles) and pool poisoning
/// (desynchronized OT stream after error/cancellation) from underlying RCOT or flush errors.
#[derive(Debug)]
pub enum BorrowedRcotError<E> {
    /// Another handle currently holds exclusive access to the underlying RCOT pool.
    Contended,
    /// The underlying RCOT pool has been poisoned and cannot be reused.
    Poisoned,
    /// Underlying RCOT or flush error.
    Inner(E),
}

impl<E: std::fmt::Display> std::fmt::Display for BorrowedRcotError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Contended => write!(f, "BorrowedRcot pool is busy (mutex contended)"),
            Self::Poisoned => write!(f, "BorrowedRcot pool is poisoned and cannot be reused"),
            Self::Inner(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for BorrowedRcotError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Contended | Self::Poisoned => None,
            Self::Inner(e) => Some(e),
        }
    }
}

/// Shared sender-role handle to a persistent Ferret RCOT instance so `ZkVerifier`
/// and MASCOT OLE can draw sender correlations from the same long-lived pool across turns
/// and connections without re-bootstrapping KOS.
///
/// The sender role is encoded directly in this type so every sender-capable wrapper
/// unconditionally caches its immutable correlation `delta: Block` at construction time,
/// making [`RCOTSender::delta`] infallible even under mutex contention.
///
/// Shares the parent pool's atomic `poisoned` flag and checks it under the pool mutex before
/// allocating, consuming, or flushing correlations so a poisoned pool can never be reused via
/// previously cloned handles.
pub struct BorrowedRcotSender<T> {
    inner: Arc<tokio::sync::Mutex<T>>,
    cached_delta: Block,
    poisoned: Arc<RcotPoisonState>,
}

impl<T> BorrowedRcotSender<T> {
    /// Creates a shared sender-role RCOT handle, caching its immutable correlation `delta`
    /// so [`RCOTSender::delta`] never blocks or panics under mutex contention.
    pub fn new(inner: T) -> Self
    where
        T: RCOTSender<Block>,
    {
        Self::new_with_poison(inner, RcotPoisonState::new())
    }

    fn new_with_poison(inner: T, poisoned: Arc<RcotPoisonState>) -> Self
    where
        T: RCOTSender<Block>,
    {
        let cached_delta = inner.delta();
        Self {
            inner: Arc::new(tokio::sync::Mutex::new(inner)),
            cached_delta,
            poisoned,
        }
    }

    /// Alias for [`Self::new`].
    pub fn new_sender(inner: T) -> Self
    where
        T: RCOTSender<Block>,
    {
        Self::new(inner)
    }

    /// Returns `true` if the backing RCOT pool has been poisoned.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.is_poisoned()
    }
}

impl<T> Drop for BorrowedRcotSender<T> {
    fn drop(&mut self) {
        zeroize_block(&mut self.cached_delta);
        self.poisoned.drain_abandoned_outputs();
    }
}

impl<T> std::fmt::Debug for BorrowedRcotSender<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BorrowedRcotSender")
            .field("inner", &"<redacted>")
            .field("poisoned", &self.is_poisoned())
            .finish()
    }
}

impl<T> Clone for BorrowedRcotSender<T> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            cached_delta: self.cached_delta,
            poisoned: self.poisoned.clone(),
        }
    }
}

impl<T: RCOTSender<Block>> RCOTSender<Block> for BorrowedRcotSender<T>
where
    T::Future: Unpin + 'static,
{
    type Error = BorrowedRcotError<T::Error>;
    type Future = PoisonAwareRcotFuture<T::Future, RCOTSenderOutput<Block>>;

    fn alloc(&mut self, count: usize) -> std::result::Result<(), Self::Error> {
        let mut guard = self
            .inner
            .try_lock()
            .map_err(|_| BorrowedRcotError::Contended)?;
        if self.poisoned.is_poisoned() {
            return Err(BorrowedRcotError::Poisoned);
        }
        guard.alloc(count).map_err(BorrowedRcotError::Inner)
    }

    fn available(&self) -> usize {
        self.inner
            .try_lock()
            .ok()
            .filter(|_| !self.poisoned.is_poisoned())
            .map(|guard| guard.available())
            .unwrap_or(0)
    }

    fn delta(&self) -> Block {
        self.cached_delta
    }

    fn try_send_rcot(
        &mut self,
        count: usize,
    ) -> std::result::Result<RCOTSenderOutput<Block>, Self::Error> {
        let mut guard = self
            .inner
            .try_lock()
            .map_err(|_| BorrowedRcotError::Contended)?;
        if self.poisoned.is_poisoned() {
            return Err(BorrowedRcotError::Poisoned);
        }
        guard.try_send_rcot(count).map_err(BorrowedRcotError::Inner)
    }

    fn queue_send_rcot(&mut self, count: usize) -> std::result::Result<Self::Future, Self::Error> {
        let mut guard = self
            .inner
            .try_lock()
            .map_err(|_| BorrowedRcotError::Contended)?;
        if self.poisoned.is_poisoned() {
            return Err(BorrowedRcotError::Poisoned);
        }
        let inner_fut = guard
            .queue_send_rcot(count)
            .map_err(BorrowedRcotError::Inner)?;
        Ok(PoisonAwareRcotFuture::new(
            inner_fut,
            self.poisoned.clone(),
            scrub_rcot_sender_output,
        ))
    }
}

#[async_trait]
impl<T: Flush + Send> Flush for BorrowedRcotSender<T> {
    type Error = BorrowedRcotError<T::Error>;

    fn wants_flush(&self) -> bool {
        // Return `true` on contention or poisoning so callers invoke the fallible `flush()`,
        // which reports `Contended` / `Poisoned` cleanly rather than skipping pending work.
        self.inner
            .try_lock()
            .map(|guard| self.poisoned.is_poisoned() || guard.wants_flush())
            .unwrap_or(true)
    }

    async fn flush(&mut self, ctx: &mut Context) -> std::result::Result<(), Self::Error> {
        let mut guard = self
            .inner
            .try_lock()
            .map_err(|_| BorrowedRcotError::Contended)?;
        if self.poisoned.is_poisoned() {
            self.poisoned.drain_abandoned_outputs();
            return Err(BorrowedRcotError::Poisoned);
        }
        let poison_guard = PoisonGuard::new(&self.poisoned);
        let res = guard.flush(ctx).await.map_err(BorrowedRcotError::Inner);
        if res.is_ok() {
            if self.poisoned.is_poisoned() {
                return Err(BorrowedRcotError::Poisoned);
            }
            poison_guard.disarm();
        }
        res
    }
}

/// Shared receiver-role handle to a persistent Ferret RCOT instance so `ZkProver`
/// and MASCOT OLE can draw receiver correlations from the same long-lived pool across turns
/// and connections without re-bootstrapping KOS.
///
/// The receiver role is encoded directly in this type so it never implements [`RCOTSender`],
/// even if the underlying backend implements both RCOT traits.
///
/// Shares the parent pool's atomic `poisoned` flag and checks it under the pool mutex before
/// allocating, consuming, or flushing correlations so a poisoned pool can never be reused via
/// previously cloned handles.
pub struct BorrowedRcotReceiver<T> {
    inner: Arc<tokio::sync::Mutex<T>>,
    poisoned: Arc<RcotPoisonState>,
}

impl<T> BorrowedRcotReceiver<T> {
    /// Creates a shared receiver-role RCOT handle (never implements [`RCOTSender`]).
    pub fn new(inner: T) -> Self
    where
        T: RCOTReceiver<bool, Block>,
    {
        Self::new_with_poison(inner, RcotPoisonState::new())
    }

    fn new_with_poison(inner: T, poisoned: Arc<RcotPoisonState>) -> Self
    where
        T: RCOTReceiver<bool, Block>,
    {
        Self {
            inner: Arc::new(tokio::sync::Mutex::new(inner)),
            poisoned,
        }
    }

    /// Alias for [`Self::new`].
    pub fn new_receiver(inner: T) -> Self
    where
        T: RCOTReceiver<bool, Block>,
    {
        Self::new(inner)
    }

    /// Returns `true` if the backing RCOT pool has been poisoned.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.is_poisoned()
    }
}

impl<T> Drop for BorrowedRcotReceiver<T> {
    fn drop(&mut self) {
        self.poisoned.drain_abandoned_outputs();
    }
}

impl<T> std::fmt::Debug for BorrowedRcotReceiver<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BorrowedRcotReceiver")
            .field("inner", &"<redacted>")
            .field("poisoned", &self.is_poisoned())
            .finish()
    }
}

impl<T> Clone for BorrowedRcotReceiver<T> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            poisoned: self.poisoned.clone(),
        }
    }
}

impl<T: RCOTReceiver<bool, Block>> RCOTReceiver<bool, Block> for BorrowedRcotReceiver<T>
where
    T::Future: Unpin + 'static,
{
    type Error = BorrowedRcotError<T::Error>;
    type Future = PoisonAwareRcotFuture<T::Future, RCOTReceiverOutput<bool, Block>>;

    fn alloc(&mut self, count: usize) -> std::result::Result<(), Self::Error> {
        let mut guard = self
            .inner
            .try_lock()
            .map_err(|_| BorrowedRcotError::Contended)?;
        if self.poisoned.is_poisoned() {
            return Err(BorrowedRcotError::Poisoned);
        }
        guard.alloc(count).map_err(BorrowedRcotError::Inner)
    }

    fn available(&self) -> usize {
        self.inner
            .try_lock()
            .ok()
            .filter(|_| !self.poisoned.is_poisoned())
            .map(|guard| guard.available())
            .unwrap_or(0)
    }

    fn try_recv_rcot(
        &mut self,
        count: usize,
    ) -> std::result::Result<RCOTReceiverOutput<bool, Block>, Self::Error> {
        let mut guard = self
            .inner
            .try_lock()
            .map_err(|_| BorrowedRcotError::Contended)?;
        if self.poisoned.is_poisoned() {
            return Err(BorrowedRcotError::Poisoned);
        }
        guard.try_recv_rcot(count).map_err(BorrowedRcotError::Inner)
    }

    fn queue_recv_rcot(&mut self, count: usize) -> std::result::Result<Self::Future, Self::Error> {
        let mut guard = self
            .inner
            .try_lock()
            .map_err(|_| BorrowedRcotError::Contended)?;
        if self.poisoned.is_poisoned() {
            return Err(BorrowedRcotError::Poisoned);
        }
        let inner_fut = guard
            .queue_recv_rcot(count)
            .map_err(BorrowedRcotError::Inner)?;
        Ok(PoisonAwareRcotFuture::new(
            inner_fut,
            self.poisoned.clone(),
            scrub_rcot_receiver_output,
        ))
    }
}

#[async_trait]
impl<T: Flush + Send> Flush for BorrowedRcotReceiver<T> {
    type Error = BorrowedRcotError<T::Error>;

    fn wants_flush(&self) -> bool {
        // Return `true` on contention or poisoning so callers invoke the fallible `flush()`,
        // which reports `Contended` / `Poisoned` cleanly rather than skipping pending work.
        self.inner
            .try_lock()
            .map(|guard| self.poisoned.is_poisoned() || guard.wants_flush())
            .unwrap_or(true)
    }

    async fn flush(&mut self, ctx: &mut Context) -> std::result::Result<(), Self::Error> {
        let mut guard = self
            .inner
            .try_lock()
            .map_err(|_| BorrowedRcotError::Contended)?;
        if self.poisoned.is_poisoned() {
            self.poisoned.drain_abandoned_outputs();
            return Err(BorrowedRcotError::Poisoned);
        }
        let poison_guard = PoisonGuard::new(&self.poisoned);
        let res = guard.flush(ctx).await.map_err(BorrowedRcotError::Inner);
        if res.is_ok() {
            if self.poisoned.is_poisoned() {
                return Err(BorrowedRcotError::Poisoned);
            }
            poison_guard.disarm();
        }
        res
    }
}

/// Persistent Dual-Ferret RCOT pool for the TLS Prover / Client (`P`).
///
/// - `qs1_sender` (`delta_p`): acts as ZK-Verifier RCOT sender for QS-1 (`V -> P`).
/// - `qs2_receiver`: acts as ZK-Prover & MASCOT OLE RCOT receiver for QS-2 (`P -> V`).
///
/// All handle and correlation `Delta` fields are private so external callers cannot replace a
/// handle with one bound to another pool's poison flag or mismatched `Delta`.
pub struct DualFerretClient {
    delta_p: Delta,
    qs1_sender: BorrowedRcotSender<FerretSender>,
    qs2_receiver: BorrowedRcotReceiver<FerretReceiver>,
    poisoned: Arc<RcotPoisonState>,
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
        self.poisoned.drain_abandoned_outputs();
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
        let poisoned = RcotPoisonState::new();
        let qs1_sender = BorrowedRcotSender::new_with_poison(
            ferret::Sender::new(
                ferret::FerretConfig::default(),
                Block::random(&mut rng),
                kos::Sender::new(
                    kos::SenderConfig::default(),
                    delta_p.into_inner(),
                    HybridPqBaseOtReceiver::default(),
                ),
            ),
            poisoned.clone(),
        );
        let qs2_receiver = BorrowedRcotReceiver::new_with_poison(
            ferret::Receiver::new(
                ferret::FerretConfig::default(),
                Block::random(&mut rng),
                kos::Receiver::new(
                    kos::ReceiverConfig::default(),
                    HybridPqBaseOtSender::default(),
                ),
            ),
            poisoned.clone(),
        );
        Self {
            delta_p,
            qs1_sender,
            qs2_receiver,
            poisoned,
        }
    }

    /// Returns `true` if this RCOT pool has been poisoned by a mid-OT/ZK error.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.is_poisoned()
    }

    pub(crate) fn has_qs1_borrowers(&self) -> bool {
        Arc::strong_count(&self.qs1_sender.inner) > 1
    }

    /// Permanently poisons this RCOT pool so a potentially desynchronized OT stream cannot be reused.
    pub fn poison(&self) {
        self.poisoned.poison();
    }

    /// Returns this pool's immutable QS-1 correlation `Delta`.
    pub fn delta_p(&self) -> Delta {
        self.delta_p
    }

    /// Returns a read-only reference to this pool's QS-1 RCOT sender handle (bound to this pool's
    /// poison flag and [`Self::delta_p`]); callers needing an owned handle may `.clone()` it.
    pub fn qs1_sender(&self) -> &BorrowedRcotSender<FerretSender> {
        &self.qs1_sender
    }

    /// Returns a read-only reference to this pool's QS-2 / MASCOT OLE RCOT receiver handle (bound
    /// to this pool's poison flag); callers needing an owned handle may `.clone()` it.
    pub fn qs2_receiver(&self) -> &BorrowedRcotReceiver<FerretReceiver> {
        &self.qs2_receiver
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

        if qs1_cots > 0 {
            let mut qs1 = self
                .qs1_sender
                .inner
                .try_lock()
                .map_err(|_| anyhow!("client qs1_sender RCOT pool is busy (mutex contended)"))?;
            if self.is_poisoned() {
                bail!("DualFerretClient is poisoned and cannot be reused");
            }
            if qs1.available() < qs1_cots {
                let guard = PoisonGuard::new(&self.poisoned);
                qs1.alloc(qs1_cots)?;
                qs1.flush(ctx_qs1)
                    .await
                    .context("prewarm client qs1_sender")?;
                if self.is_poisoned() {
                    bail!("DualFerretClient is poisoned and cannot be reused");
                }
                guard.disarm();
            }
        }
        if qs2_cots > 0 {
            let mut qs2 = self
                .qs2_receiver
                .inner
                .try_lock()
                .map_err(|_| anyhow!("client qs2_receiver RCOT pool is busy (mutex contended)"))?;
            if self.is_poisoned() {
                bail!("DualFerretClient is poisoned and cannot be reused");
            }
            if qs2.available() < qs2_cots {
                let guard = PoisonGuard::new(&self.poisoned);
                qs2.alloc(qs2_cots)?;
                qs2.flush(ctx_qs2)
                    .await
                    .context("prewarm client qs2_receiver")?;
                if self.is_poisoned() {
                    bail!("DualFerretClient is poisoned and cannot be reused");
                }
                guard.disarm();
            }
        }
        if self.is_poisoned() {
            bail!("DualFerretClient is poisoned and cannot be reused");
        }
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

        if qs1_cots > 0 {
            let mut qs1 = self
                .qs1_sender
                .inner
                .try_lock()
                .map_err(|_| anyhow!("client qs1_sender RCOT pool is busy (mutex contended)"))?;
            if self.is_poisoned() {
                bail!("DualFerretClient is poisoned and cannot be reused");
            }
            if qs1.available() < qs1_cots {
                let guard = PoisonGuard::new(&self.poisoned);
                qs1.alloc(qs1_cots)?;
                qs1.flush(ctx)
                    .await
                    .context("prewarm client qs1_sender")?;
                if self.is_poisoned() {
                    bail!("DualFerretClient is poisoned and cannot be reused");
                }
                guard.disarm();
            }
        }
        if qs2_cots > 0 {
            let mut qs2 = self
                .qs2_receiver
                .inner
                .try_lock()
                .map_err(|_| anyhow!("client qs2_receiver RCOT pool is busy (mutex contended)"))?;
            if self.is_poisoned() {
                bail!("DualFerretClient is poisoned and cannot be reused");
            }
            if qs2.available() < qs2_cots {
                let guard = PoisonGuard::new(&self.poisoned);
                qs2.alloc(qs2_cots)?;
                qs2.flush(ctx)
                    .await
                    .context("prewarm client qs2_receiver")?;
                if self.is_poisoned() {
                    bail!("DualFerretClient is poisoned and cannot be reused");
                }
                guard.disarm();
            }
        }
        if self.is_poisoned() {
            bail!("DualFerretClient is poisoned and cannot be reused");
        }
        Ok(())
    }
}

/// Persistent Dual-Ferret RCOT pool for the TLS Verifier / Server (`V`).
///
/// - `qs1_receiver`: acts as ZK-Prover RCOT receiver for QS-1 (`V -> P`).
/// - `qs2_sender` (`delta_v`): acts as ZK-Verifier & MASCOT OLE RCOT sender for QS-2 (`P -> V`).
///
/// All handle and correlation `Delta` fields are private so external callers cannot replace a
/// handle with one bound to another pool's poison flag or mismatched `Delta`.
pub struct DualFerretServer {
    delta_v: Delta,
    qs1_receiver: BorrowedRcotReceiver<FerretReceiver>,
    qs2_sender: BorrowedRcotSender<FerretSender>,
    poisoned: Arc<RcotPoisonState>,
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
        self.poisoned.drain_abandoned_outputs();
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
        let poisoned = RcotPoisonState::new();
        let qs1_receiver = BorrowedRcotReceiver::new_with_poison(
            ferret::Receiver::new(
                ferret::FerretConfig::default(),
                Block::random(&mut rng),
                kos::Receiver::new(
                    kos::ReceiverConfig::default(),
                    HybridPqBaseOtSender::default(),
                ),
            ),
            poisoned.clone(),
        );
        let qs2_sender = BorrowedRcotSender::new_with_poison(
            ferret::Sender::new(
                ferret::FerretConfig::default(),
                Block::random(&mut rng),
                kos::Sender::new(
                    kos::SenderConfig::default(),
                    delta_v.into_inner(),
                    HybridPqBaseOtReceiver::default(),
                ),
            ),
            poisoned.clone(),
        );
        Self {
            delta_v,
            qs1_receiver,
            qs2_sender,
            poisoned,
        }
    }

    /// Returns `true` if this RCOT pool has been poisoned by a mid-OT/ZK error.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.is_poisoned()
    }

    /// Permanently poisons this RCOT pool so a potentially desynchronized OT stream cannot be reused.
    pub fn poison(&self) {
        self.poisoned.poison();
    }

    /// Returns this pool's immutable QS-2 / MASCOT OLE correlation `Delta`.
    pub fn delta_v(&self) -> Delta {
        self.delta_v
    }

    /// Returns a read-only reference to this pool's QS-1 RCOT receiver handle (bound to this pool's
    /// poison flag); callers needing an owned handle may `.clone()` it.
    pub fn qs1_receiver(&self) -> &BorrowedRcotReceiver<FerretReceiver> {
        &self.qs1_receiver
    }

    /// Returns a read-only reference to this pool's QS-2 / MASCOT OLE RCOT sender handle (bound
    /// to this pool's poison flag and [`Self::delta_v`]); callers needing an owned handle may
    /// `.clone()` it.
    pub fn qs2_sender(&self) -> &BorrowedRcotSender<FerretSender> {
        &self.qs2_sender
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

        if qs1_cots > 0 {
            let mut qs1 = self
                .qs1_receiver
                .inner
                .try_lock()
                .map_err(|_| anyhow!("server qs1_receiver RCOT pool is busy (mutex contended)"))?;
            if self.is_poisoned() {
                bail!("DualFerretServer is poisoned and cannot be reused");
            }
            if qs1.available() < qs1_cots {
                let guard = PoisonGuard::new(&self.poisoned);
                qs1.alloc(qs1_cots)?;
                qs1.flush(ctx_qs1)
                    .await
                    .context("prewarm server qs1_receiver")?;
                if self.is_poisoned() {
                    bail!("DualFerretServer is poisoned and cannot be reused");
                }
                guard.disarm();
            }
        }
        if qs2_cots > 0 {
            let mut qs2 = self
                .qs2_sender
                .inner
                .try_lock()
                .map_err(|_| anyhow!("server qs2_sender RCOT pool is busy (mutex contended)"))?;
            if self.is_poisoned() {
                bail!("DualFerretServer is poisoned and cannot be reused");
            }
            if qs2.available() < qs2_cots {
                let guard = PoisonGuard::new(&self.poisoned);
                qs2.alloc(qs2_cots)?;
                qs2.flush(ctx_qs2)
                    .await
                    .context("prewarm server qs2_sender")?;
                if self.is_poisoned() {
                    bail!("DualFerretServer is poisoned and cannot be reused");
                }
                guard.disarm();
            }
        }
        if self.is_poisoned() {
            bail!("DualFerretServer is poisoned and cannot be reused");
        }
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

        if qs1_cots > 0 {
            let mut qs1 = self
                .qs1_receiver
                .inner
                .try_lock()
                .map_err(|_| anyhow!("server qs1_receiver RCOT pool is busy (mutex contended)"))?;
            if self.is_poisoned() {
                bail!("DualFerretServer is poisoned and cannot be reused");
            }
            if qs1.available() < qs1_cots {
                let guard = PoisonGuard::new(&self.poisoned);
                qs1.alloc(qs1_cots)?;
                qs1.flush(ctx)
                    .await
                    .context("prewarm server qs1_receiver")?;
                if self.is_poisoned() {
                    bail!("DualFerretServer is poisoned and cannot be reused");
                }
                guard.disarm();
            }
        }
        if qs2_cots > 0 {
            let mut qs2 = self
                .qs2_sender
                .inner
                .try_lock()
                .map_err(|_| anyhow!("server qs2_sender RCOT pool is busy (mutex contended)"))?;
            if self.is_poisoned() {
                bail!("DualFerretServer is poisoned and cannot be reused");
            }
            if qs2.available() < qs2_cots {
                let guard = PoisonGuard::new(&self.poisoned);
                qs2.alloc(qs2_cots)?;
                qs2.flush(ctx)
                    .await
                    .context("prewarm server qs2_sender")?;
                if self.is_poisoned() {
                    bail!("DualFerretServer is poisoned and cannot be reused");
                }
                guard.disarm();
            }
        }
        if self.is_poisoned() {
            bail!("DualFerretServer is poisoned and cannot be reused");
        }
        Ok(())
    }
}

async fn take_sender_rcots<T>(
    ot: &mut BorrowedRcotSender<T>,
    ctx: &mut Context,
    count: usize,
) -> Result<RCOTSenderOutput<Block>>
where
    T: RCOTSender<Block> + Flush + Send,
    <T as RCOTSender<Block>>::Error: std::error::Error + Send + Sync + 'static,
    <T as Flush>::Error: std::error::Error + Send + Sync + 'static,
{
    let mut guard = ot
        .inner
        .try_lock()
        .map_err(|_| anyhow!("sender RCOT pool is busy (mutex contended)"))?;
    if ot.poisoned.is_poisoned() {
        bail!("sender RCOT pool is poisoned and cannot be reused");
    }
    if count == 0 {
        return Ok(guard.try_send_rcot(0)?);
    }
    if guard.available() < count {
        let poison_guard = PoisonGuard::new(&ot.poisoned);
        guard.alloc(count)?;
        guard
            .flush(ctx)
            .await
            .context("flush sender RCOTs for OLE")?;
        if ot.poisoned.is_poisoned() {
            bail!("sender RCOT pool is poisoned and cannot be reused");
        }
        poison_guard.disarm();
    }
    // [R10-C-M1] Recheck the shared pool poison flag under the held mutex immediately before
    // consuming correlations so a concurrent poison during `flush(ctx).await` can never yield
    // RCOTs to OLE.
    if ot.poisoned.is_poisoned() {
        bail!("sender RCOT pool is poisoned and cannot be reused");
    }
    Ok(guard.try_send_rcot(count)?)
}

async fn take_receiver_rcots<T>(
    ot: &mut BorrowedRcotReceiver<T>,
    ctx: &mut Context,
    count: usize,
) -> Result<RCOTReceiverOutput<bool, Block>>
where
    T: RCOTReceiver<bool, Block> + Flush + Send,
    <T as RCOTReceiver<bool, Block>>::Error: std::error::Error + Send + Sync + 'static,
    <T as Flush>::Error: std::error::Error + Send + Sync + 'static,
{
    let mut guard = ot
        .inner
        .try_lock()
        .map_err(|_| anyhow!("receiver RCOT pool is busy (mutex contended)"))?;
    if ot.poisoned.is_poisoned() {
        bail!("receiver RCOT pool is poisoned and cannot be reused");
    }
    if count == 0 {
        return Ok(guard.try_recv_rcot(0)?);
    }
    if guard.available() < count {
        let poison_guard = PoisonGuard::new(&ot.poisoned);
        guard.alloc(count)?;
        guard
            .flush(ctx)
            .await
            .context("flush receiver RCOTs for OLE")?;
        if ot.poisoned.is_poisoned() {
            bail!("receiver RCOT pool is poisoned and cannot be reused");
        }
        poison_guard.disarm();
    }
    // [R10-C-M1] Recheck the shared pool poison flag under the held mutex immediately before
    // consuming correlations so a concurrent poison during `flush(ctx).await` can never yield
    // RCOTs to OLE.
    if ot.poisoned.is_poisoned() {
        bail!("receiver RCOT pool is poisoned and cannot be reused");
    }
    Ok(guard.try_recv_rcot(count)?)
}

/// Drop-zeroized wrapper around a Noldor-owned `BitVec` that scrubs every backing `u32`
/// word via `zeroize` before release so temporary bit buffers never drop unzeroized.
struct ZeroizingBitVec(BitVec);

impl ZeroizingBitVec {
    #[inline]
    fn from_single_bit(bit: bool) -> Self {
        let mut bv = BitVec::with_capacity(1);
        bv.push(bit);
        Self(bv)
    }

    /// Transfers ownership of the inner `BitVec` across the upstream `Memory::assign_raw`
    /// boundary, leaving an empty `BitVec` inside `self`.
    #[inline]
    fn into_inner(mut self) -> BitVec {
        std::mem::take(&mut self.0)
    }

    /// Converts an exact `N`-byte LSB0-packed `BitVec` directly into a `Zeroizing<[u8; N]>`
    /// without allocating an intermediate `Vec<u8>`.
    fn to_zeroizing_array<const N: usize>(&self, label: &str) -> Result<Zeroizing<[u8; N]>> {
        let expected_bits = N * 8;
        if self.0.len() != expected_bits {
            bail!(
                "{label} decoded {} bits, expected {expected_bits}",
                self.0.len()
            );
        }
        let mut out = Zeroizing::new([0u8; N]);
        for (i, bit) in self.0.iter().by_vals().enumerate() {
            out[i / 8] |= u8::from(bit) << (i % 8);
        }
        Ok(out)
    }

    /// Converts a `take`-byte (`<= 16`) LSB0-packed `BitVec` directly into a zero-padded
    /// `Zeroizing<[u8; 16]>` without allocating an intermediate `Vec<u8>`.
    fn to_zeroizing_padded_block(&self, take: usize, label: &str) -> Result<Zeroizing<[u8; 16]>> {
        if take > 16 {
            bail!("{label} requested {take} bytes (> 16)");
        }
        if !self.0.len().is_multiple_of(8) {
            bail!(
                "{label} decoded non-byte-aligned {} bits (expected {} bits)",
                self.0.len(),
                take * 8
            );
        }
        let byte_len = self.0.len() / 8;
        if byte_len != take {
            bail!("{label} decoded {byte_len} bytes, expected {take}");
        }
        let mut out = Zeroizing::new([0u8; 16]);
        for (i, bit) in self.0.iter().by_vals().enumerate() {
            out[i / 8] |= u8::from(bit) << (i % 8);
        }
        Ok(out)
    }
}

impl Zeroize for ZeroizingBitVec {
    fn zeroize(&mut self) {
        self.0.as_raw_mut_slice().zeroize();
        self.0.clear();
    }
}

impl Drop for ZeroizingBitVec {
    fn drop(&mut self) {
        self.zeroize();
    }
}

/// Drop-zeroizing owner around a raw [`DecodeFuture<BitVec>`] for decoded TLS secrets
/// (`s_hs_traffic` and secret-block AES-CTR keystreams).
///
/// Wraps received `BitVec` words in [`ZeroizingBitVec`] so packed backing words are always wiped
/// after byte conversion (or on validation failure), and drains/scrubs any already-delivered
/// `BitVec` inside [`Drop`] if the future is canceled or abandoned before consumption.
struct ZeroizeDecodeFuture {
    inner: Option<DecodeFuture<BitVec>>,
}

impl ZeroizeDecodeFuture {
    #[inline]
    fn new(inner: DecodeFuture<BitVec>) -> Self {
        Self { inner: Some(inner) }
    }

    fn try_recv_raw(&mut self) -> std::result::Result<Option<ZeroizingBitVec>, DecodeError> {
        let Some(inner) = self.inner.as_mut() else {
            return Err(DecodeError);
        };
        match inner.try_recv()? {
            Some(bits) => {
                self.inner = None;
                Ok(Some(ZeroizingBitVec(bits)))
            }
            None => Ok(None),
        }
    }

    fn try_recv_array<const N: usize>(&mut self, label: &str) -> Result<Zeroizing<[u8; N]>> {
        let bits = self
            .try_recv_raw()
            .map_err(|e| anyhow!("{label}: {e}"))?
            .ok_or_else(|| anyhow!("{label} was not decoded"))?;
        bits.to_zeroizing_array::<N>(label)
    }

    fn try_recv_padded_block(&mut self, take: usize, label: &str) -> Result<Zeroizing<[u8; 16]>> {
        let bits = self
            .try_recv_raw()
            .map_err(|e| anyhow!("{label}: {e}"))?
            .ok_or_else(|| anyhow!("{label} was not decoded"))?;
        bits.to_zeroizing_padded_block(take, label)
    }
}

impl Drop for ZeroizeDecodeFuture {
    fn drop(&mut self) {
        if let Some(mut inner) = self.inner.take()
            && let Ok(Some(bits)) = inner.try_recv()
        {
            let _scrub = ZeroizingBitVec(bits);
        }
    }
}

/// Assigns `secret` into `raw` one bit at a time via `Slice::split_at(1)`.
///
/// Every Noldor-owned temporary byte/bit buffer (`Zeroizing<u8>`, `Zeroizing<bool>`, and
/// [`ZeroizingBitVec`]) is zeroized on drop and no multi-bit packed witness `BitVec` is ever
/// constructed in Noldor.
///
/// # Upstream MPZ Storage Boundary
/// Pinned `mpz_zk::Prover` / `mpz_zk_core::store::ProverStore` (exposed via `mpz_vm_core::Memory`)
/// takes each 1-bit `BitVec` by value in `assign_raw` and copies assigned bits into its private
/// internal `BitStore`, retaining internal witness storage (without wiping on internal growth or
/// drop) until the VM itself is dropped.
fn assign_secret_raw<M>(vm: &mut M, raw: Slice, secret: &[u8]) -> Result<()>
where
    M: mpz_memory_core::Memory<Binary> + ?Sized,
    M::Error: std::error::Error + Send + Sync + 'static,
{
    let expected_bits = secret
        .len()
        .checked_mul(8)
        .ok_or_else(|| anyhow!("assign secret witness bytes: bit length overflow"))?;
    if raw.len() != expected_bits {
        bail!(
            "assign secret witness bytes: raw slice bit length {} != {} bits",
            raw.len(),
            expected_bits
        );
    }
    if secret.is_empty() {
        let empty = ZeroizingBitVec(BitVec::new());
        vm.assign_raw(raw, empty.into_inner())
            .map_err(|e| anyhow!("assign secret witness bytes: {e}"))?;
        return Ok(());
    }
    let mut rest = raw;
    for &raw_byte in secret {
        let mut byte = Zeroizing::new(raw_byte);
        for _ in 0..8 {
            let (bit_slice, tail) = rest.split_at(1);
            rest = tail;
            let bit = Zeroizing::new((*byte & 1) != 0);
            *byte >>= 1;
            let single_bit = ZeroizingBitVec::from_single_bit(*bit);
            vm.assign_raw(bit_slice, single_bit.into_inner())
                .map_err(|e| anyhow!("assign secret witness bytes: {e}"))?;
        }
    }
    Ok(())
}

/// Assigns a secret byte witness into a `Vector<U8>` via [`assign_secret_raw`].
fn assign_secret_bytes<M>(vm: &mut M, target: Vector<U8>, secret: &[u8]) -> Result<()>
where
    M: mpz_memory_core::Memory<Binary> + ?Sized,
    M::Error: std::error::Error + Send + Sync + 'static,
{
    if secret.len() != target.len() {
        bail!(
            "assign secret witness bytes: length mismatch ({} bytes vs target {} bytes)",
            secret.len(),
            target.len()
        );
    }
    assign_secret_raw(vm, target.to_raw(), secret)
}

/// Assigns a fixed-size secret array witness into an `Array<U8, N>` via [`assign_secret_raw`],
/// avoiding multi-bit packed `BitVec` witness buffers for GHASH powers, keystreams, and QuickSilver
/// masks.
fn assign_secret_array<const N: usize, M>(
    vm: &mut M,
    target: Array<U8, N>,
    secret: &[u8; N],
) -> Result<()>
where
    M: mpz_memory_core::Memory<Binary> + ?Sized,
    M::Error: std::error::Error + Send + Sync + 'static,
{
    assign_secret_raw(vm, target.to_raw(), secret)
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

/// Allocates a public `Array<U8, N>` circuit input in `vm` and assigns its bytes by reference
/// through [`assign_secret_array`] (one zeroized single-bit `BitVec` at a time), avoiding both a
/// by-value stack copy and an unwiped packed `BitVec` heap allocation.
fn alloc_pub_secret_array<const N: usize>(
    vm: &mut dyn Vm<Binary>,
    data: &[u8; N],
) -> Result<Array<U8, N>> {
    let a: Array<U8, N> = vm.alloc()?;
    vm.mark_public(a)?;
    assign_secret_array(vm, a, data)?;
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

/// Constant-time equality check between the 128 pointer bits of `macs` and an expected 16-byte
/// secret value, zeroizing the temporary unpacked buffer on drop so debug assertions never format
/// secret authentication bytes in panic diagnostics.
fn secret_macs_eq_16(macs: &[Mac], expected: &[u8; 16]) -> bool {
    let observed = Zeroizing::new(macs_to_bytes_16(macs));
    bool::from(observed.as_slice().ct_eq(expected.as_slice()))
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
    Sha384(ZeroizeDecodeFuture),
    Sha256(ZeroizeDecodeFuture),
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
    let s_hs_fut = DecodedServerHsTraffic::Sha384(ZeroizeDecodeFuture::new(
        vm.decode_raw(s_hs.to_raw())?,
    ));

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
    let s_hs_fut = DecodedServerHsTraffic::Sha256(ZeroizeDecodeFuture::new(
        vm.decode_raw(s_hs.to_raw())?,
    ));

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
    /// Decoded secret keystream slices `(block_idx, byte_len, raw drop-zeroized future)`.
    sec_ks_futs: Vec<(usize, usize, ZeroizeDecodeFuture)>,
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
            let fut = ZeroizeDecodeFuture::new(vm.decode_raw(ks_slice)?);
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
        let bytes = Zeroizing::new(
            fut.try_recv()?
                .ok_or_else(|| anyhow!("{label} block {blk} was not decoded"))?,
        );
        if take > 16 {
            bail!("{label} block {blk} requested {take} bytes (> 16)");
        }
        if bytes.len() != take {
            bail!("{label} block {blk} decoded {} bytes, expected {take}", bytes.len());
        }
        let mut padded = [0u8; 16];
        padded[..take].copy_from_slice(&bytes);
        out.push((blk, padded));
    }
    Ok(out)
}

/// Decodes secret AES-CTR keystream blocks from raw drop-zeroized [`ZeroizeDecodeFuture`]s
/// into a drop-zeroized [`ZeroizeIndexedBlocks`], guarding packed `BitVec` words, converted
/// blocks, and any unconsumed remaining futures on partial error.
fn collect_secret_padded_blocks(
    futs: Vec<(usize, usize, ZeroizeDecodeFuture)>,
    label: &str,
) -> Result<ZeroizeIndexedBlocks> {
    let mut out = ZeroizeIndexedBlocks::with_capacity(futs.len());
    for (blk, take, mut fut) in futs {
        let padded = fut.try_recv_padded_block(take, &format!("{label} block {blk}"))?;
        out.0.push((blk, *padded));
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

    for &(blk, ref ks_padded) in ks_secret_blocks {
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

        let ks_pub_ref = alloc_pub_secret_array(vm, ks_padded)?;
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
    vm: ZkProver<BorrowedRcotReceiver<FerretReceiver>>,
    cipher_suite: CipherSuiteMode,
    h_ch_sf: Vec<u8>,
    round_keys: AesRoundKeys,
    client_iv_0_ref: Array<U8, 12>,
    h_auth: AuthElemProver,
    client_key: Zeroizing<Vec<u8>>,
    client_iv_0: [u8; 12],
    h_bytes: [u8; 16],
    delta_v: Delta,
    qs2_sender: BorrowedRcotSender<FerretSender>,
    min_next_seq: u64,
    total_blocks_proven: usize,
    poisoned: Arc<RcotPoisonState>,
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
        // Note: Noldor-owned temporary witness buffers are zeroized inside `assign_secret_bytes`,
        // while upstream pinned `mpz_zk_core::store::ProverStore` retains internal witness storage
        // until `Qs1ServerState::vm` is dropped when this TLS connection closes.
        assign_secret_bytes(&mut vm, z_ref, z)?;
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
                    let decoded_s_hs =
                        fut.try_recv_array::<48>("QS-1 server (SHA-384): s_hs_traffic")?;
                    if !bool::from(decoded_s_hs.ct_eq(expected_s_hs_traffic)) {
                        bail!("QS-1 server (SHA-384): derived s_hs_traffic mismatch");
                    }
                    let native = derive_all_native_secrets_384(z, h_ch_sh, h_ch_sf);
                    let h_bytes = Zeroizing::new(aes256_ecb_block(&native.client_key_0, &[0u8; 16]));
                    (
                        CipherSuiteMode::Aes256GcmSha384,
                        h_ch_sf.to_vec(),
                        Zeroizing::new(native.client_key_0.to_vec()),
                        Zeroizing::new(native.client_iv_0),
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
                    let decoded_s_hs =
                        fut.try_recv_array::<32>("QS-1 server (SHA-256): s_hs_traffic")?;
                    if !bool::from(decoded_s_hs.ct_eq(expected_s_hs_traffic)) {
                        bail!("QS-1 server (SHA-256): derived s_hs_traffic mismatch");
                    }
                    let native = derive_all_native_secrets_z(z, h_ch_sh, h_ch_sf);
                    let h_bytes = Zeroizing::new(aes128_ecb_block(&native.client_key_0, &[0u8; 16]));
                    (
                        CipherSuiteMode::Aes128GcmSha256,
                        h_ch_sf.to_vec(),
                        Zeroizing::new(native.client_key_0.to_vec()),
                        Zeroizing::new(native.client_iv_0),
                        h_bytes,
                    )
                }
                _ => unreachable!("HandshakeParams and DecodedServerHsTraffic always match"),
            };

        let h_macs = vm
            .get_macs(handles.h_ref)
            .map_err(|e| anyhow!("QS-1 server get_macs(H): {e}"))?;
        debug_assert!(
            secret_macs_eq_16(h_macs, &h_bytes),
            "QS-1 server MAC pointer bits mismatch (H)"
        );
        let h_auth = ZeroizeAuthProver(AuthElemProver {
            val: bytes_to_ghash_block(&h_bytes),
            mac: macs_to_ghash_vole(h_macs),
        });

        let init_vm_bits = handles.h_ref.to_raw().to_range().end;
        let expected_init_blocks = qs1_init_vm_block_units(cipher_suite, z_len);
        debug_assert_eq!(init_vm_bits, expected_init_blocks * 128);
        let init_blocks = init_vm_bits.div_ceil(128).max(expected_init_blocks);

        if dual.is_poisoned() {
            bail!("QS-1 server: DualFerretServer pool is poisoned and cannot be reused");
        }
        guard.disarm();
        Ok(Self {
            vm,
            cipher_suite,
            h_ch_sf: h_ch_sf_bytes,
            round_keys: handles.round_keys,
            client_iv_0_ref: handles.client_iv_0_ref,
            h_auth: h_auth.0,
            client_key,
            client_iv_0: *client_iv_0,
            h_bytes: *h_bytes,
            delta_v: dual.delta_v,
            qs2_sender: dual.qs2_sender.clone(),
            min_next_seq: 0,
            total_blocks_proven: init_blocks,
            poisoned: dual.poisoned.clone(),
        })
    }

    /// Runs Connection Init for `TLS_AES_128_GCM_SHA256` with a 32-byte `z`
    /// (delegates to [`Qs1ServerState::init_connection_with_suite`]).
    ///
    /// Wraps `z` in [`Zeroizing`] (and `expected_s_hs_traffic` in [`HandshakeParams`], which is
    /// `ZeroizeOnDrop`) synchronously BEFORE constructing the returned future so even dropping
    /// the future before its first poll or while suspended across `.await` wipes `z`.
    pub fn init_connection(
        ferret: &DualFerretServer,
        ctx: &mut Context,
        z: [u8; 32],
        h_ch_sh: [u8; 32],
        h_ch_sf: [u8; 32],
        expected_s_hs_traffic: [u8; 32],
    ) -> impl Future<Output = Result<Self>> {
        let z = Zeroizing::new(z);
        let params = HandshakeParams::Sha256 {
            h_ch_sh,
            h_ch_sf,
            expected_s_hs_traffic,
        };
        async move { Self::init_connection_with_suite(ctx, ferret, z.as_slice(), &params).await }
    }

    /// Negotiated TLS 1.3 cipher suite mode for this connection.
    pub fn cipher_suite(&self) -> CipherSuiteMode {
        self.cipher_suite
    }

    /// Returns `true` if the backing `DualFerretServer` pool has been poisoned.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.is_poisoned()
    }

    /// Cumulative 16-byte persistent QS-1 VM allocation units charged on this connection
    /// (initialized with key-schedule handshake allocations and incremented per proven record).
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
                let key = Zeroizing::new(
                    <[u8; 32]>::try_from(self.client_key.as_slice())
                        .expect("32-byte AES-256 key"),
                );
                aes256_ecb_block(&key, input)
            }
            CipherSuiteMode::Aes128GcmSha256 => {
                let key = Zeroizing::new(
                    <[u8; 16]>::try_from(self.client_key.as_slice())
                        .expect("16-byte AES-128 key"),
                );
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
        let secret_blocks = layout.secret_block_indices();
        if let Some((spec, _)) = jwt_nullifier {
            validate_jwt_nullifier_spec(layout, spec)?;
            if secret_blocks.is_empty() {
                bail!(
                    "QS-1 server: jwt_nullifier requested but Record0Layout has no secret blocks (cannot skip QS-2)"
                );
            }
        }
        let vm_units = qs1_record_vm_block_units(inner_len, m, &secret_blocks)?;
        let new_total_blocks = self
            .total_blocks_proven
            .checked_add(vm_units)
            .ok_or_else(|| anyhow!("QS-1 server: cumulative block count overflow"))?;
        if new_total_blocks > MAX_QS1_BLOCKS_PER_CONN {
            bail!(
                "QS-1 server: connection RAM budget exceeded ({new_total_blocks} > {MAX_QS1_BLOCKS_PER_CONN} blocks; rotate connection)"
            );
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
        if self.is_poisoned() {
            bail!("QS-1 server: DualFerretServer pool is poisoned and cannot be reused");
        }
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
        for hp in &h_pow_bytes[1..] {
            let r: Array<U8, 16> = self.vm.alloc()?;
            self.vm.mark_private(r)?;
            assign_secret_array(&mut self.vm, r, hp)?;
            self.vm.commit(r)?;
            h_pow_refs.push(r);
        }

        // Commit 1 random private mask `r_mask` for GF(2^128) QuickSilver quadratic check
        let r_mask_bytes: Zeroizing<[u8; 16]> = Zeroizing::new(rand::rng().random());
        let r_mask_ref: Array<U8, 16> = self.vm.alloc()?;
        self.vm.mark_private(r_mask_ref)?;
        assign_secret_array(&mut self.vm, r_mask_ref, &*r_mask_bytes)?;
        self.vm.commit(r_mask_ref)?;

        // When k > 0, commit a fresh single-use random private mask `ole_chk_mask` for the
        // MASCOT OLE pre-eps consistency check so Prover learns zero bits about H / H^j.
        let ole_chk_mask_commit = if k > 0 {
            let bytes: Zeroizing<[u8; 16]> = Zeroizing::new(rand::rng().random());
            let r: Array<U8, 16> = self.vm.alloc()?;
            self.vm.mark_private(r)?;
            assign_secret_array(&mut self.vm, r, &*bytes)?;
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
        let sec_ks_blocks =
            collect_secret_padded_blocks(rec_handles.sec_ks_futs, "QS-1 server KS_sec")?;

        // Extract AuthElemProver for E_K(J_0), H^1..H^{m+2}, and r_mask
        let nonce = gcm_nonce(&self.client_iv_0, record_seq);
        let e_k_j0_bytes = Zeroizing::new(self.native_aes_ecb_block(&gcm_j0(&nonce)));
        let e_k_j0_macs = self
            .vm
            .get_macs(rec_handles.e_k_j0_ref)
            .map_err(|e| anyhow!("QS-1 server get_macs(E_K(J_0)): {e}"))?;
        debug_assert!(
            secret_macs_eq_16(e_k_j0_macs, &e_k_j0_bytes),
            "QS-1 server MAC pointer bits mismatch (E_K(J_0))"
        );
        let e_k_j0_auth = ZeroizeAuthProver(AuthElemProver {
            val: bytes_to_ghash_block(&e_k_j0_bytes),
            mac: macs_to_ghash_vole(e_k_j0_macs),
        });
        drop(e_k_j0_bytes);

        let mut h_powers = ZeroizeAuthProverVec(Vec::with_capacity(m + 2));
        h_powers.0.push(self.h_auth);
        for (&hp_ref, hp_bytes) in h_pow_refs.iter().zip(h_pow_bytes[1..].iter()) {
            let macs = self
                .vm
                .get_macs(hp_ref)
                .map_err(|e| anyhow!("QS-1 server get_macs(H^j): {e}"))?;
            debug_assert!(
                secret_macs_eq_16(macs, hp_bytes),
                "QS-1 server MAC pointer bits mismatch (H^j)"
            );
            h_powers.0.push(AuthElemProver {
                val: bytes_to_ghash_block(hp_bytes),
                mac: macs_to_ghash_vole(macs),
            });
        }
        drop(h_pow_bytes);

        let r_mask_macs = self
            .vm
            .get_macs(r_mask_ref)
            .map_err(|e| anyhow!("QS-1 server get_macs(r_mask): {e}"))?;
        debug_assert!(
            secret_macs_eq_16(r_mask_macs, &r_mask_bytes),
            "QS-1 server MAC pointer bits mismatch (r_mask)"
        );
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
                debug_assert!(
                    secret_macs_eq_16(macs, &bytes),
                    "QS-1 server MAC pointer bits mismatch (ole_chk_mask)"
                );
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
        drop(sec_ks_blocks);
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
        drop(qs2);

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
        let vm_units = qs1_record_vm_block_units(inner_len, m, &[])?;
        let new_total_blocks = self
            .total_blocks_proven
            .checked_add(vm_units)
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
        if self.is_poisoned() {
            bail!("QS-1 server: DualFerretServer pool is poisoned and cannot be reused");
        }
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
        for hp in &h_pow_bytes[1..] {
            let r: Array<U8, 16> = self.vm.alloc()?;
            self.vm.mark_private(r)?;
            assign_secret_array(&mut self.vm, r, hp)?;
            self.vm.commit(r)?;
            h_pow_refs.push(r);
        }

        let r_mask_bytes: Zeroizing<[u8; 16]> = Zeroizing::new(rand::rng().random());
        let r_mask_ref: Array<U8, 16> = self.vm.alloc()?;
        self.vm.mark_private(r_mask_ref)?;
        assign_secret_array(&mut self.vm, r_mask_ref, &*r_mask_bytes)?;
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
        debug_assert!(
            secret_macs_eq_16(e_k_j0_macs, &e_k_j0_bytes),
            "QS-1 server MAC pointer bits mismatch (body E_K(J_0))"
        );
        let e_k_j0_auth = ZeroizeAuthProver(AuthElemProver {
            val: bytes_to_ghash_block(&e_k_j0_bytes),
            mac: macs_to_ghash_vole(e_k_j0_macs),
        });
        drop(e_k_j0_bytes);

        let mut h_powers = ZeroizeAuthProverVec(Vec::with_capacity(m + 2));
        h_powers.0.push(self.h_auth);
        for (&hp_ref, hp_bytes) in h_pow_refs.iter().zip(h_pow_bytes[1..].iter()) {
            let macs = self
                .vm
                .get_macs(hp_ref)
                .map_err(|e| anyhow!("QS-1 server body get_macs(H^j): {e}"))?;
            debug_assert!(
                secret_macs_eq_16(macs, hp_bytes),
                "QS-1 server MAC pointer bits mismatch (body H^j)"
            );
            h_powers.0.push(AuthElemProver {
                val: bytes_to_ghash_block(hp_bytes),
                mac: macs_to_ghash_vole(macs),
            });
        }
        drop(h_pow_bytes);

        let r_mask_macs = self
            .vm
            .get_macs(r_mask_ref)
            .map_err(|e| anyhow!("QS-1 server body get_macs(r_mask): {e}"))?;
        debug_assert!(
            secret_macs_eq_16(r_mask_macs, &r_mask_bytes),
            "QS-1 server MAC pointer bits mismatch (body r_mask)"
        );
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
    vm: ZkVerifier<BorrowedRcotSender<FerretSender>>,
    cipher_suite: CipherSuiteMode,
    h_ch_sf: Vec<u8>,
    delta_p: Delta,
    round_keys: AesRoundKeys,
    client_iv_0_ref: Array<U8, 12>,
    h_auth: AuthElemVerifier,
    qs2_receiver: BorrowedRcotReceiver<FerretReceiver>,
    min_next_seq: u64,
    total_blocks_proven: usize,
    poisoned: Arc<RcotPoisonState>,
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
                let decoded_s_hs =
                    fut.try_recv_array::<48>("QS-1 client (SHA-384): s_hs_traffic")?;
                if !bool::from(decoded_s_hs.ct_eq(expected_s_hs_traffic)) {
                    bail!("QS-1 client (SHA-384) rejected Z: derived s_hs_traffic mismatch");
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
                let decoded_s_hs =
                    fut.try_recv_array::<32>("QS-1 client (SHA-256): s_hs_traffic")?;
                if !bool::from(decoded_s_hs.ct_eq(expected_s_hs_traffic)) {
                    bail!("QS-1 client (SHA-256) rejected Z: derived s_hs_traffic mismatch");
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

        let init_vm_bits = handles.h_ref.to_raw().to_range().end;
        let expected_init_blocks = qs1_init_vm_block_units(cipher_suite, z_len);
        debug_assert_eq!(init_vm_bits, expected_init_blocks * 128);
        let init_blocks = init_vm_bits.div_ceil(128).max(expected_init_blocks);

        if dual.is_poisoned() {
            bail!("QS-1 client: DualFerretClient pool is poisoned and cannot be reused");
        }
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
            total_blocks_proven: init_blocks,
            poisoned: dual.poisoned.clone(),
        })
    }

    /// Runs Connection Init for `TLS_AES_128_GCM_SHA256` with a 32-byte `z`
    /// (delegates to [`Qs1ClientState::init_connection_with_suite`]).
    pub fn init_connection(
        ferret: &DualFerretClient,
        ctx: &mut Context,
        h_ch_sh: [u8; 32],
        h_ch_sf: [u8; 32],
        expected_s_hs_traffic: [u8; 32],
    ) -> impl Future<Output = Result<Self>> {
        let params = HandshakeParams::Sha256 {
            h_ch_sh,
            h_ch_sf,
            expected_s_hs_traffic,
        };
        async move { Self::init_connection_with_suite(ctx, ferret, 32, &params).await }
    }

    /// Negotiated TLS 1.3 cipher suite mode for this connection.
    pub fn cipher_suite(&self) -> CipherSuiteMode {
        self.cipher_suite
    }

    /// Returns `true` if the backing `DualFerretClient` pool has been poisoned.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.is_poisoned()
    }

    /// Cumulative 16-byte persistent QS-1 VM allocation units charged on this connection
    /// (initialized with key-schedule handshake allocations and incremented per verified record).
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
        let secret_blocks = layout.secret_block_indices();
        if let Some((spec, _)) = jwt_nullifier {
            validate_jwt_nullifier_spec(layout, spec)?;
            if secret_blocks.is_empty() {
                bail!(
                    "QS-1 client: jwt_nullifier requested but Record0Layout has no secret blocks (cannot skip QS-2)"
                );
            }
        }
        let vm_units = qs1_record_vm_block_units(inner_len, m, &secret_blocks)?;
        let new_total_blocks = self
            .total_blocks_proven
            .checked_add(vm_units)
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
        if self.is_poisoned() {
            bail!("QS-1 client: DualFerretClient pool is poisoned and cannot be reused");
        }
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
        let sec_ks_blocks =
            collect_secret_padded_blocks(rec_handles.sec_ks_futs, "QS-1 client KS_sec")?;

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
        // Note: Noldor-owned temporary witness buffers are zeroized inside `assign_secret_bytes`,
        // while upstream pinned `mpz_zk_core::store::ProverStore` retains internal witness storage
        // until `qs2` is dropped right after extracting `c_elems` MACs below.
        assign_secret_bytes(&mut qs2, secret_ref, secret_bytes)?;
        qs2.commit(secret_ref)?;

        let mut qs2_handles = build_qs2_circuit(&mut qs2, layout, secret_ref, &sec_ks_blocks)?;
        let sec_blk_indices: Vec<usize> = sec_ks_blocks.iter().map(|&(blk, _)| blk).collect();
        drop(sec_ks_blocks);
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

        // Obtain authenticated secret ciphertext blocks `C_secret_t = M_secret_t ^ KS_t` directly
        // from QS-2 output MAC pointer bits without constructing an extra plaintext block vector.
        let mut c_secret_bytes: Vec<(usize, [u8; 16])> = Vec::with_capacity(k);
        let mut c_elems = ZeroizeAuthProverVec(Vec::with_capacity(k));
        for (&blk, &c_ref) in sec_blk_indices.iter().zip(qs2_handles.c_block_refs.iter()) {
            let macs = qs2
                .get_macs(c_ref)
                .map_err(|e| anyhow!("QS-2 client get_macs(C_sec): {e}"))?;
            let ct_blk = macs_to_bytes_16(macs);
            c_elems.0.push(AuthElemProver {
                val: bytes_to_ghash_block(&ct_blk),
                mac: macs_to_ghash_vole(macs),
            });
            c_secret_bytes.push((blk, ct_blk));
        }
        drop(qs2);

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
        let vm_units = qs1_record_vm_block_units(inner_len, m, &[])?;
        let new_total_blocks = self
            .total_blocks_proven
            .checked_add(vm_units)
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
        if self.is_poisoned() {
            bail!("QS-1 client: DualFerretClient pool is poisoned and cannot be reused");
        }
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

    #[test]
    fn v6_releasing_qs1_borrowers_frees_both_ferret_pools_on_reset() {
        let mut client = DualFerretClient::new();
        let mut server = DualFerretServer::new();
        let client_qs1 = Arc::downgrade(&client.qs1_sender.inner);
        let client_qs2 = Arc::downgrade(&client.qs2_receiver.inner);
        let server_qs1 = Arc::downgrade(&server.qs1_receiver.inner);
        let server_qs2 = Arc::downgrade(&server.qs2_sender.inner);
        let borrowed = (client.qs1_sender().clone(), server.qs1_receiver().clone());
        assert!(client.has_qs1_borrowers());
        drop(borrowed);
        assert!(!client.has_qs1_borrowers());
        client = DualFerretClient::new();
        server = DualFerretServer::new();
        assert!(client_qs1.upgrade().is_none() && client_qs2.upgrade().is_none());
        assert!(server_qs1.upgrade().is_none() && server_qs2.upgrade().is_none());
        assert_eq!((client.qs1_available(), server.qs1_available()), (0, 0));
    }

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
            poison_trigger: Arc<StdMutex<Option<(usize, Arc<RcotPoisonState>)>>>,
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
                let total = this.bytes_written.fetch_add(*n, Ordering::Relaxed) + *n;
                if let Ok(mut guard) = this.poison_trigger.lock()
                    && let Some((threshold, _)) = guard.as_ref()
                    && total >= *threshold
                    && let Some((_, poison)) = guard.take()
                {
                    poison.poison();
                }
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
        p_poison_trigger: Arc<StdMutex<Option<(usize, Arc<RcotPoisonState>)>>>,
        v_poison_trigger: Arc<StdMutex<Option<(usize, Arc<RcotPoisonState>)>>>,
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
            let p_poison_trigger = Arc::new(StdMutex::new(None));
            let v_poison_trigger = Arc::new(StdMutex::new(None));

            let ca = CountingStream {
                inner: a,
                bytes_written: p_tx.clone(),
                bytes_read: p_rx,
                poison_trigger: p_poison_trigger.clone(),
            };
            let cb = CountingStream {
                inner: b,
                bytes_written: v_tx.clone(),
                bytes_read: v_rx,
                poison_trigger: v_poison_trigger.clone(),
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
                p_poison_trigger,
                v_poison_trigger,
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
        let expected_init_blocks = qs1_init_vm_block_units(CipherSuiteMode::Aes256GcmSha384, z.len());
        assert_eq!(expected_init_blocks, 324);
        assert_eq!(qs1_v.total_blocks_proven(), expected_init_blocks);
        assert_eq!(qs1_p.total_blocks_proven(), expected_init_blocks);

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

    #[tokio::test]
    async fn redacted_s_hs_traffic_debug_and_mismatch_errors() -> Result<()> {
        let true_z256 = [0x42u8; 32];
        let mut wrong_z256 = true_z256;
        wrong_z256[0] ^= 0x80;
        let h_ch_sh_256 = [0x11u8; 32];
        let h_ch_sf_256 = [0x22u8; 32];
        let true_s256 = derive_all_native_secrets(&true_z256, &h_ch_sh_256, &h_ch_sf_256);
        let wrong_s256 = derive_all_native_secrets(&wrong_z256, &h_ch_sh_256, &h_ch_sf_256);

        let params256 = HandshakeParams::Sha256 {
            h_ch_sh: h_ch_sh_256,
            h_ch_sf: h_ch_sf_256,
            expected_s_hs_traffic: true_s256.s_hs_traffic,
        };
        let dbg256 = format!("{params256:?}");
        assert!(dbg256.contains("<redacted>"));
        assert!(!dbg256.contains(&hex::encode(true_s256.s_hs_traffic)));
        assert!(!dbg256.contains(&format!("{:?}", true_s256.s_hs_traffic)));

        let true_z384 = [0x63u8; 64];
        let mut wrong_z384 = true_z384;
        wrong_z384[0] ^= 0x80;
        let h_ch_sh_384 = [0x33u8; 48];
        let h_ch_sf_384 = [0x44u8; 48];
        let true_s384 = derive_all_native_secrets_384(&true_z384, &h_ch_sh_384, &h_ch_sf_384);
        let wrong_s384 = derive_all_native_secrets_384(&wrong_z384, &h_ch_sh_384, &h_ch_sf_384);

        let params384 = HandshakeParams::Sha384 {
            h_ch_sh: h_ch_sh_384,
            h_ch_sf: h_ch_sf_384,
            expected_s_hs_traffic: true_s384.s_hs_traffic,
        };
        let dbg384 = format!("{params384:?}");
        assert!(dbg384.contains("<redacted>"));
        assert!(!dbg384.contains(&hex::encode(true_s384.s_hs_traffic)));
        assert!(!dbg384.contains(&format!("{:?}", true_s384.s_hs_traffic)));

        // SHA-256 mismatch on BOTH client and server must NOT leak expected or decoded hex.
        {
            let wire = WirePair::new()?;
            let mut ctx_p = wire.p_session.new_context()?;
            let mut ctx_v = wire.v_session.new_context()?;
            let ferret_p = DualFerretClient::new();
            let ferret_v = DualFerretServer::new();

            let (res_p, res_v) = tokio::join!(
                Qs1ClientState::init_connection_with_suite(
                    &mut ctx_p,
                    &ferret_p,
                    32,
                    &params256,
                ),
                Qs1ServerState::init_connection_with_suite(
                    &mut ctx_v,
                    &ferret_v,
                    &wrong_z256,
                    &params256,
                ),
            );
            let err_p = match res_p {
                Err(e) => e.to_string(),
                Ok(_) => panic!("expected SHA-256 client s_hs_traffic mismatch error"),
            };
            let err_v = match res_v {
                Err(e) => e.to_string(),
                Ok(_) => panic!("expected SHA-256 server s_hs_traffic mismatch error"),
            };
            for err in [&err_p, &err_v] {
                assert!(err.contains("SHA-256"), "missing suite in error: {err}");
                assert!(err.contains("mismatch"), "missing mismatch in error: {err}");
                assert!(
                    !err.contains(&hex::encode(true_s256.s_hs_traffic)),
                    "error leaked expected s_hs_traffic hex: {err}"
                );
                assert!(
                    !err.contains(&hex::encode(wrong_s256.s_hs_traffic)),
                    "error leaked derived s_hs_traffic hex: {err}"
                );
            }
            wire.close().await;
        }

        // SHA-384 mismatch on BOTH client and server must NOT leak expected or decoded hex.
        {
            let wire = WirePair::new()?;
            let mut ctx_p = wire.p_session.new_context()?;
            let mut ctx_v = wire.v_session.new_context()?;
            let ferret_p = DualFerretClient::new();
            let ferret_v = DualFerretServer::new();

            let (res_p, res_v) = tokio::join!(
                Qs1ClientState::init_connection_with_suite(
                    &mut ctx_p,
                    &ferret_p,
                    64,
                    &params384,
                ),
                Qs1ServerState::init_connection_with_suite(
                    &mut ctx_v,
                    &ferret_v,
                    &wrong_z384,
                    &params384,
                ),
            );
            let err_p = match res_p {
                Err(e) => e.to_string(),
                Ok(_) => panic!("expected SHA-384 client s_hs_traffic mismatch error"),
            };
            let err_v = match res_v {
                Err(e) => e.to_string(),
                Ok(_) => panic!("expected SHA-384 server s_hs_traffic mismatch error"),
            };
            for err in [&err_p, &err_v] {
                assert!(err.contains("SHA-384"), "missing suite in error: {err}");
                assert!(err.contains("mismatch"), "missing mismatch in error: {err}");
                assert!(
                    !err.contains(&hex::encode(true_s384.s_hs_traffic)),
                    "error leaked expected s_hs_traffic hex: {err}"
                );
                assert!(
                    !err.contains(&hex::encode(wrong_s384.s_hs_traffic)),
                    "error leaked derived s_hs_traffic hex: {err}"
                );
            }
            wire.close().await;
        }

        Ok(())
    }

    #[tokio::test]
    async fn contended_rcot_availability_and_wants_flush_do_not_panic() {
        let client = DualFerretClient::new();
        let server = DualFerretServer::new();

        {
            let _g = client.qs1_sender.inner.lock().await;
            assert_eq!(client.qs1_available(), 0);
            assert_eq!(client.qs1_sender.available(), 0);
            assert_eq!(client.qs1_sender.delta(), client.delta_p.into_inner());
            assert!(
                client.qs1_sender.wants_flush(),
                "contended wants_flush must return true so fallible flush() reports Contended"
            );
        }
        {
            let _g = client.qs2_receiver.inner.lock().await;
            assert_eq!(client.qs2_available(), 0);
            assert_eq!(client.qs2_receiver.available(), 0);
            assert!(client.qs2_receiver.wants_flush());
        }
        {
            let _g = server.qs1_receiver.inner.lock().await;
            assert_eq!(server.qs1_available(), 0);
            assert_eq!(server.qs1_receiver.available(), 0);
            assert!(server.qs1_receiver.wants_flush());
        }
        {
            let _g = server.qs2_sender.inner.lock().await;
            assert_eq!(server.qs2_available(), 0);
            assert_eq!(server.qs2_sender.available(), 0);
            assert_eq!(server.qs2_sender.delta(), server.delta_v.into_inner());
            assert!(server.qs2_sender.wants_flush());
        }
    }

    #[tokio::test]
    async fn borrowed_rcot_debug_redacts_delta_and_inner_state() {
        let client = DualFerretClient::new();
        let server = DualFerretServer::new();

        let delta_p_dbg = format!("{:?}", client.delta_p.into_inner());
        let delta_v_dbg = format!("{:?}", server.delta_v.into_inner());

        // Unlocked formatting MUST redact inner Ferret state (including correlation deltas).
        for dbg in [
            format!("{:?}", client.qs1_sender),
            format!("{:?}", client.qs2_receiver),
            format!("{:?}", server.qs1_receiver),
            format!("{:?}", server.qs2_sender),
        ] {
            assert!(dbg.contains("BorrowedRcot"), "unexpected Debug output: {dbg}");
            assert!(dbg.contains("<redacted>"), "missing redaction marker: {dbg}");
            assert!(!dbg.contains(&delta_p_dbg), "Debug output leaked delta_p: {dbg}");
            assert!(!dbg.contains(&delta_v_dbg), "Debug output leaked delta_v: {dbg}");
            assert!(!dbg.contains("delta"), "Debug output exposed delta field: {dbg}");
        }

        // Locked formatting MUST also stay redacted without blocking or panicking.
        let _g = client.qs1_sender.inner.lock().await;
        let locked_dbg = format!("{:?}", client.qs1_sender);
        assert!(locked_dbg.contains("BorrowedRcot"));
        assert!(locked_dbg.contains("<redacted>"));
        assert!(!locked_dbg.contains(&delta_p_dbg));
    }

    #[tokio::test]
    async fn contended_rcot_operations_return_busy_error_instead_of_panicking() -> Result<()> {
        let wire = WirePair::new()?;
        let mut ctx_p = wire.p_session.new_context()?;
        let mut ctx_v = wire.v_session.new_context()?;

        let mut client = DualFerretClient::new();
        let mut server = DualFerretServer::new();

        let mut sender_clone = server.qs2_sender.clone();
        let mut receiver_clone = client.qs2_receiver.clone();
        let client_qs1_lock = client.qs1_sender.clone();
        let server_qs1_lock = server.qs1_receiver.clone();

        // Contended sender handle: delta() uses cached delta without panicking, wants_flush()
        // returns true so flush() surfaces Contended, and all fallible methods return Err.
        {
            let _held = server.qs2_sender.inner.lock().await;
            assert_eq!(sender_clone.delta(), server.delta_v.into_inner());
            assert!(sender_clone.wants_flush());
            assert!(matches!(
                sender_clone.alloc(1),
                Err(BorrowedRcotError::Contended)
            ));
            assert!(matches!(
                sender_clone.try_send_rcot(1),
                Err(BorrowedRcotError::Contended)
            ));
            assert!(matches!(
                sender_clone.queue_send_rcot(1),
                Err(BorrowedRcotError::Contended)
            ));
            assert!(matches!(
                sender_clone.flush(&mut ctx_v).await,
                Err(BorrowedRcotError::Contended)
            ));
            let err0 = take_sender_rcots(&mut sender_clone, &mut ctx_v, 0)
                .await
                .unwrap_err();
            assert!(err0.to_string().contains("busy"));
            let err1 = take_sender_rcots(&mut sender_clone, &mut ctx_v, 1)
                .await
                .unwrap_err();
            assert!(err1.to_string().contains("busy"));
        }

        // Contended receiver handle: trait methods and take_receiver_rcots MUST return Err, not panic.
        {
            let _held = client.qs2_receiver.inner.lock().await;
            assert!(receiver_clone.wants_flush());
            assert!(matches!(
                receiver_clone.alloc(1),
                Err(BorrowedRcotError::Contended)
            ));
            assert!(matches!(
                receiver_clone.try_recv_rcot(1),
                Err(BorrowedRcotError::Contended)
            ));
            assert!(matches!(
                receiver_clone.queue_recv_rcot(1),
                Err(BorrowedRcotError::Contended)
            ));
            assert!(matches!(
                receiver_clone.flush(&mut ctx_p).await,
                Err(BorrowedRcotError::Contended)
            ));
            let err0 = take_receiver_rcots(&mut receiver_clone, &mut ctx_p, 0)
                .await
                .unwrap_err();
            assert!(err0.to_string().contains("busy"));
            let err1 = take_receiver_rcots(&mut receiver_clone, &mut ctx_p, 1)
                .await
                .unwrap_err();
            assert!(err1.to_string().contains("busy"));
        }

        // Contended prewarm_sequential MUST return busy error WITHOUT poisoning the pool.
        {
            let _held_c = client_qs1_lock.inner.lock().await;
            let err_c = client
                .prewarm_sequential(&mut ctx_p, 16, 0)
                .await
                .unwrap_err();
            assert!(err_c.to_string().contains("busy"));
            assert!(!client.is_poisoned());
        }
        {
            let _held_s = server_qs1_lock.inner.lock().await;
            let err_s = server
                .prewarm_sequential(&mut ctx_v, 16, 0)
                .await
                .unwrap_err();
            assert!(err_s.to_string().contains("busy"));
            assert!(!server.is_poisoned());
        }

        wire.close().await;
        Ok(())
    }

    #[test]
    fn assign_secret_bytes_avoids_packed_witness_bitvec_and_roundtrips() {
        struct RecordingMemory {
            next_bit: usize,
            assigned_bits: Vec<(usize, bool)>,
            max_chunk_bits: usize,
            fail_at_call: Option<usize>,
            calls: usize,
        }

        impl mpz_memory_core::Memory<Binary> for RecordingMemory {
            type Error = std::io::Error;

            fn is_alloc_raw(&self, slice: Slice) -> bool {
                slice.to_range().end <= self.next_bit
            }

            fn alloc_raw(&mut self, size: usize) -> std::result::Result<Slice, Self::Error> {
                let start = self.next_bit;
                self.next_bit += size;
                Ok(Slice::from_range_unchecked(start..self.next_bit))
            }

            fn is_assigned_raw(&self, _slice: Slice) -> bool {
                false
            }

            fn assign_raw(
                &mut self,
                slice: Slice,
                data: BitVec,
            ) -> std::result::Result<(), Self::Error> {
                self.calls += 1;
                if self.fail_at_call == Some(self.calls) {
                    return Err(std::io::Error::other("injected assign error"));
                }
                self.max_chunk_bits = self.max_chunk_bits.max(data.len());
                assert_eq!(slice.len(), data.len());
                let start = slice.to_range().start;
                for (i, bit) in data.iter().enumerate() {
                    self.assigned_bits.push((start + i, *bit));
                }
                Ok(())
            }

            fn is_committed_raw(&self, _slice: Slice) -> bool {
                false
            }

            fn commit_raw(&mut self, _slice: Slice) -> std::result::Result<(), Self::Error> {
                Ok(())
            }

            fn get_raw(
                &self,
                _slice: Slice,
            ) -> std::result::Result<Option<BitVec>, Self::Error> {
                Ok(None)
            }

            fn decode_raw(
                &mut self,
                _slice: Slice,
            ) -> std::result::Result<mpz_memory_core::DecodeFuture<BitVec>, Self::Error>
            {
                Err(std::io::Error::other("unused in test"))
            }
        }

        let secret = b"sk-test-secret-0123456789abcdef";

        // 1. Verify no call to assign_raw ever receives a multi-bit packed witness BitVec.
        let mut rec = RecordingMemory {
            next_bit: 0,
            assigned_bits: Vec::new(),
            max_chunk_bits: 0,
            fail_at_call: None,
            calls: 0,
        };
        let target: Vector<U8> = rec.alloc_vec(secret.len()).unwrap();
        assign_secret_bytes(&mut rec, target, secret).unwrap();
        assert_eq!(rec.max_chunk_bits, 1);
        assert_eq!(rec.assigned_bits.len(), secret.len() * 8);

        let mut reconstructed = vec![0u8; secret.len()];
        for &(idx, bit) in &rec.assigned_bits {
            if bit {
                reconstructed[idx / 8] |= 1u8 << (idx % 8);
            }
        }
        assert_eq!(reconstructed.as_slice(), secret);

        // 2. Length mismatch and mid-assignment errors fail cleanly without multi-bit chunks.
        let bad_target: Vector<U8> = rec.alloc_vec(secret.len() - 1).unwrap();
        assert!(assign_secret_bytes(&mut rec, bad_target, secret).is_err());

        let mut failing = RecordingMemory {
            next_bit: 0,
            assigned_bits: Vec::new(),
            max_chunk_bits: 0,
            fail_at_call: Some(5),
            calls: 0,
        };
        let fail_target: Vector<U8> = failing.alloc_vec(secret.len()).unwrap();
        assert!(assign_secret_bytes(&mut failing, fail_target, secret).is_err());
        assert_eq!(failing.max_chunk_bits, 1);

        // 3. Real ZkProver round-trip: assign_secret_bytes + commit + get recovers exact bytes.
        let ferret_v = DualFerretServer::new();
        let mut vm = ZkProver::new(Default::default(), ferret_v.qs1_receiver.clone());
        let z_ref: Vector<U8> = vm.alloc_vec(secret.len()).unwrap();
        vm.mark_private(z_ref).unwrap();
        assign_secret_bytes(&mut vm, z_ref, secret).unwrap();
        vm.commit(z_ref).unwrap();
        assert_eq!(vm.get(z_ref).unwrap(), Some(secret.to_vec()));
    }

    #[test]
    fn handshake_params_zeroize_on_drop_wipes_traffic_secrets() {
        fn assert_zeroize_on_drop<T: ZeroizeOnDrop>() {}
        assert_zeroize_on_drop::<HandshakeParams>();

        let mut p384 = HandshakeParams::Sha384 {
            h_ch_sh: [0x11u8; 48],
            h_ch_sf: [0x22u8; 48],
            expected_s_hs_traffic: [0x33u8; 48],
        };
        p384.zeroize();
        match &p384 {
            HandshakeParams::Sha384 {
                h_ch_sh,
                h_ch_sf,
                expected_s_hs_traffic,
            } => {
                assert_eq!(h_ch_sh, &[0u8; 48]);
                assert_eq!(h_ch_sf, &[0u8; 48]);
                assert_eq!(expected_s_hs_traffic, &[0u8; 48]);
            }
            _ => unreachable!(),
        }

        let mut p256 = HandshakeParams::Sha256 {
            h_ch_sh: [0x44u8; 32],
            h_ch_sf: [0x55u8; 32],
            expected_s_hs_traffic: [0x66u8; 32],
        };
        p256.zeroize();
        match &p256 {
            HandshakeParams::Sha256 {
                h_ch_sh,
                h_ch_sf,
                expected_s_hs_traffic,
            } => {
                assert_eq!(h_ch_sh, &[0u8; 32]);
                assert_eq!(h_ch_sf, &[0u8; 32]);
                assert_eq!(expected_s_hs_traffic, &[0u8; 32]);
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn collect_secret_padded_blocks_zeroizes_and_handles_partial_errors() {
        let make_ready_fut = |data: &[u8]| -> ZeroizeDecodeFuture {
            let mut bv = BitVec::with_capacity(data.len() * 8);
            for &byte in data {
                for bit_idx in 0..8 {
                    bv.push(((byte >> bit_idx) & 1) != 0);
                }
            }
            let (raw_fut, mut op) = mpz_memory_core::DecodeFuture::<BitVec>::new(
                Slice::from_range_unchecked(0..bv.len()),
            );
            op.send(bv).unwrap();
            ZeroizeDecodeFuture::new(raw_fut)
        };

        // 1. Valid multi-block decode zero-pads short trailing block and wipes cleanly on zeroize.
        let ks0 = [0xa5u8; 16];
        let ks1 = [0x11u8, 0x22, 0x33, 0x44, 0x55];
        let mut blocks = collect_secret_padded_blocks(
            vec![
                (2, 16, make_ready_fut(&ks0)),
                (7, 5, make_ready_fut(&ks1)),
            ],
            "test KS_sec",
        )
        .unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0], (2, ks0));
        let mut expected_ks1 = [0u8; 16];
        expected_ks1[..5].copy_from_slice(&ks1);
        assert_eq!(blocks[1], (7, expected_ks1));

        blocks.zeroize();
        assert_eq!(blocks[0], (0, [0u8; 16]));
        assert_eq!(blocks[1], (0, [0u8; 16]));

        // 2. Partial error (second block unready, third block already ready) fails cleanly and
        //    drops both accumulated blocks and unconsumed ready `ZeroizeDecodeFuture`s.
        let (pending_raw, _pending_op) =
            mpz_memory_core::DecodeFuture::<BitVec>::new(Slice::from_range_unchecked(0..8));
        let pending_fut = ZeroizeDecodeFuture::new(pending_raw);
        let err_unready = collect_secret_padded_blocks(
            vec![
                (1, 16, make_ready_fut(&ks0)),
                (2, 16, pending_fut),
                (3, 16, make_ready_fut(&ks0)),
            ],
            "test KS_sec",
        )
        .err()
        .expect("expected unready decode error");
        assert!(err_unready.to_string().contains("was not decoded"));

        // 3. Length mismatch and take > 16 fail closed cleanly.
        let err_len = collect_secret_padded_blocks(
            vec![(3, 16, make_ready_fut(&ks1))],
            "test KS_sec",
        )
        .err()
        .expect("expected length mismatch error");
        assert!(err_len.to_string().contains("expected 16"));

        let err_take = collect_secret_padded_blocks(
            vec![(4, 17, make_ready_fut(&[0x99u8; 17]))],
            "test KS_sec",
        )
        .err()
        .expect("expected oversized block error");
        assert!(err_take.to_string().contains("> 16"));
    }

    #[tokio::test]
    async fn qs1_vm_ram_accounting_charges_fixed_and_per_block_allocations() -> Result<()> {
        // 1. Unit math checks: init allocations and per-record allocations (fixed + per-block)
        //    are charged into MAX_QS1_BLOCKS_PER_CONN = 32,768 (4,194,304 VM bits) so even worst-case
        //    Rust Vec capacity doubling stays strictly <= 130 MiB (136,314,880 B).
        assert_eq!(qs1_init_vm_block_units(CipherSuiteMode::Aes256GcmSha384, 64), 324);
        assert_eq!(qs1_init_vm_block_units(CipherSuiteMode::Aes256GcmSha384, 32), 324);
        assert_eq!(qs1_init_vm_block_units(CipherSuiteMode::Aes128GcmSha256, 32), 243);
        assert_eq!(qs1_init_vm_block_units(CipherSuiteMode::Aes128GcmSha256, 64), 249);

        let one_byte_units = qs1_record_vm_block_units(1, 1, &[])?;
        assert_eq!(one_byte_units, 8); // (76 + 36 + 2 = 114 B) -> ceil(114/16) = 8
        let one_full_blk_units = qs1_record_vm_block_units(16, 1, &[])?;
        assert_eq!(one_full_blk_units, 9); // (76 + 36 + 32 = 144 B) -> ceil(144/16) = 9
        let one_sec_blk_units = qs1_record_vm_block_units(16, 1, &[0])?;
        assert_eq!(one_sec_blk_units, 8); // (92 + 36 + 0 = 128 B) -> ceil(128/16) = 8

        // Analytical worst-case Vec doubling bound across ANY chunk sequence up to
        // MAX_QS1_BLOCKS_PER_CONN: cap(Vec<Mac>) < 2 * max_bits (<= 128 MiB) and
        // cap(mask BitStore) + cap(data BitStore) <= 2 MiB => total <= 130 MiB.
        let max_bits = MAX_QS1_BLOCKS_PER_CONN * 128;
        let worst_case_doubled_bytes = (2 * max_bits) * 65 / 4;
        assert!(
            worst_case_doubled_bytes <= 130 * 1024 * 1024,
            "worst-case doubled MPZ store capacity must stay <= 130 MiB, got {worst_case_doubled_bytes} bytes"
        );

        // Simulate actual Rust RawVec::grow_amortized (cap = max(cap * 2, len + add)) for every
        // init trajectory (including SHA-384 + 32B Z's non-power-of-two 768 * 2^k trajectory!)
        // followed by 1-block records up to the MAX_QS1_BLOCKS_PER_CONN admission cap.
        let simulate_reserved_bytes = |init_chunks_bits: &[usize], init_units: usize| -> usize {
            let mut mac_len = 0usize;
            let mut mac_cap = 0usize;
            let mut bit_words_cap = 0usize;
            let mut push_alloc = |bits: usize| {
                let new_len = mac_len + bits;
                if new_len > mac_cap {
                    mac_cap = (mac_cap * 2).max(new_len).max(4);
                }
                let new_words = new_len.div_ceil(32);
                if new_words > bit_words_cap {
                    bit_words_cap = (bit_words_cap * 2).max(new_words).max(4);
                }
                mac_len = new_len;
            };
            for &chunk in init_chunks_bits {
                push_alloc(chunk);
            }
            let mut charged_units = init_units;
            while charged_units + one_full_blk_units <= MAX_QS1_BLOCKS_PER_CONN {
                // One 16-byte public record: 12+12+4+16+4+16+16+16+16+16+16 = 144 B = 1,152 bits.
                for &b in &[96, 96, 32, 128, 32, 128, 128, 128, 128, 128, 128] {
                    push_alloc(b);
                }
                charged_units += one_full_blk_units;
            }
            // ProverStore holds mac_store (16 B/Mac) + mask_store (4 B/u32) + data_store (4 B/u32).
            mac_cap * 16 + bit_words_cap * 4 * 2
        };

        // SHA-384 with 32B Z starts with 256 then 512 -> cap = 768 (3 * 2^8), doubling along 3 * 2^k.
        let mut sha384_z32_init = vec![256usize, 512, 512];
        sha384_z32_init.extend(std::iter::repeat_n(512usize, (5_184 * 8 - 1_280) / 512));
        sha384_z32_init.push((5_184 * 8 - 1_280) % 512);
        assert_eq!(sha384_z32_init.iter().sum::<usize>(), 5_184 * 8);
        let sha384_z32_reserved = simulate_reserved_bytes(
            &sha384_z32_init,
            qs1_init_vm_block_units(CipherSuiteMode::Aes256GcmSha384, 32),
        );
        // SHA-384 with 64B Z starts with 512 then 512 -> pure power-of-two trajectory.
        let sha384_z64_init = vec![512usize; (5_184 * 8) / 512];
        assert_eq!(sha384_z64_init.iter().sum::<usize>(), 5_184 * 8);
        let sha384_z64_reserved = simulate_reserved_bytes(
            &sha384_z64_init,
            qs1_init_vm_block_units(CipherSuiteMode::Aes256GcmSha384, 64),
        );
        assert!(
            sha384_z32_reserved <= 130 * 1024 * 1024,
            "SHA-384 (32B Z) reserved capacity must stay <= 130 MiB, got {sha384_z32_reserved} bytes"
        );
        assert!(
            sha384_z64_reserved <= 130 * 1024 * 1024,
            "SHA-384 (64B Z) reserved capacity must stay <= 130 MiB, got {sha384_z64_reserved} bytes"
        );

        // 2. Live Qs1ServerState & Qs1ClientState charge init allocations on BOTH roles and
        //    enforce the budget before mutating min_next_seq / total_blocks_proven or poisoning.
        let wire = WirePair::new()?;
        let mut ctx_p = wire.p_session.new_context()?;
        let mut ctx_v = wire.v_session.new_context()?;
        let ferret_p = DualFerretClient::new();
        let ferret_v = DualFerretServer::new();

        let z = [0x21u8; 32];
        let h_ch_sh = [0x22u8; 32];
        let h_ch_sf = [0x23u8; 32];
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

        // Both roles MUST charge SHA-256 (32B Z) initialization allocations immediately after init.
        let expected_sha256_init = qs1_init_vm_block_units(CipherSuiteMode::Aes128GcmSha256, 32);
        assert_eq!(expected_sha256_init, 243);
        assert_eq!(qs1_v.total_blocks_proven(), expected_sha256_init);
        assert_eq!(qs1_p.total_blocks_proven(), expected_sha256_init);

        // With only 1 block of headroom left, a 1-block plaintext record (cost = 8 units > 1)
        // MUST be rejected on BOTH client and server (pre-fix would have accepted it for cost=1!).
        qs1_v.total_blocks_proven = MAX_QS1_BLOCKS_PER_CONN - 1;
        qs1_p.total_blocks_proven = MAX_QS1_BLOCKS_PER_CONN - 1;

        let tiny_inner = [CONTENT_APPLICATION_DATA];
        let sid = [0x44u8; 32];
        let err_v = qs1_v
            .prove_plaintext_record(&mut ctx_v, 0, &tiny_inner, sid)
            .await
            .unwrap_err();
        assert!(err_v.to_string().contains("RAM budget exceeded"));
        let err_p = qs1_p
            .verify_plaintext_record(&mut ctx_p, 0, &tiny_inner, sid)
            .await
            .unwrap_err();
        assert!(err_p.to_string().contains("RAM budget exceeded"));

        assert_eq!(qs1_v.total_blocks_proven(), MAX_QS1_BLOCKS_PER_CONN - 1);
        assert_eq!(qs1_p.total_blocks_proven(), MAX_QS1_BLOCKS_PER_CONN - 1);
        assert_eq!(qs1_v.min_next_seq, 0);
        assert_eq!(qs1_p.min_next_seq, 0);
        assert!(!qs1_v.is_poisoned() && !qs1_p.is_poisoned());

        // Same enforcement on Record 0 path when headroom < fixed + per-block cost.
        let (layout, secret_bytes, _) = make_http_record0(b"GET / HTTP/1.1\r\n\r\n", &[], b"");
        let rec0_units =
            qs1_record_vm_block_units(layout.inner_len(), layout.num_blocks(), &[])?;
        assert!(rec0_units > layout.num_blocks());
        qs1_v.total_blocks_proven = MAX_QS1_BLOCKS_PER_CONN - layout.num_blocks();
        qs1_p.total_blocks_proven = MAX_QS1_BLOCKS_PER_CONN - layout.num_blocks();
        assert!(qs1_v.prove_record0(&mut ctx_v, 0, &layout, sid).await.is_err());
        assert!(
            qs1_p
                .verify_record0(&mut ctx_p, 0, &layout, &secret_bytes, sid)
                .await
                .is_err()
        );
        assert!(!qs1_v.is_poisoned() && !qs1_p.is_poisoned());

        wire.close().await;
        Ok(())
    }

    #[test]
    fn zeroizing_bitvec_wipes_backing_storage_and_assign_secret_array_uses_single_bits() {
        // 1. Verify ZeroizingBitVec wipes its backing u32 word in place before clear/drop.
        let mut zbv = ZeroizingBitVec::from_single_bit(true);
        assert_eq!(zbv.0.as_raw_slice(), &[1u32]);
        zbv.0.as_raw_mut_slice().zeroize();
        assert_eq!(zbv.0.as_raw_slice(), &[0u32]);
        zbv.zeroize();
        assert!(zbv.0.is_empty());

        // 2. Verify assign_secret_array roundtrips cleanly on real ZkProver.
        let secret_arr = [0xA5u8; 16];
        let ferret_v = DualFerretServer::new();
        let mut vm = ZkProver::new(Default::default(), ferret_v.qs1_receiver.clone());
        let arr_ref: Array<U8, 16> = vm.alloc().unwrap();
        vm.mark_private(arr_ref).unwrap();
        assign_secret_array(&mut vm, arr_ref, &secret_arr).unwrap();
        vm.commit(arr_ref).unwrap();
        assert_eq!(vm.get(arr_ref).unwrap(), Some(secret_arr));
    }

    #[tokio::test]
    async fn dual_role_rcot_backend_cannot_panic_on_delta_under_contention() -> Result<()> {
        struct DualRoleMockRcot {
            delta: Block,
        }

        impl RCOTSender<Block> for DualRoleMockRcot {
            type Error = std::io::Error;
            type Future = mpz_common::future::MaybeDone<RCOTSenderOutput<Block>>;

            fn alloc(&mut self, _count: usize) -> std::result::Result<(), Self::Error> {
                Ok(())
            }
            fn available(&self) -> usize {
                0
            }
            fn delta(&self) -> Block {
                self.delta
            }
            fn try_send_rcot(
                &mut self,
                _count: usize,
            ) -> std::result::Result<RCOTSenderOutput<Block>, Self::Error> {
                Err(std::io::Error::other("mock sender"))
            }
            fn queue_send_rcot(
                &mut self,
                _count: usize,
            ) -> std::result::Result<Self::Future, Self::Error> {
                Err(std::io::Error::other("mock sender"))
            }
        }

        impl RCOTReceiver<bool, Block> for DualRoleMockRcot {
            type Error = std::io::Error;
            type Future = mpz_common::future::MaybeDone<RCOTReceiverOutput<bool, Block>>;

            fn alloc(&mut self, _count: usize) -> std::result::Result<(), Self::Error> {
                Ok(())
            }
            fn available(&self) -> usize {
                0
            }
            fn try_recv_rcot(
                &mut self,
                _count: usize,
            ) -> std::result::Result<RCOTReceiverOutput<bool, Block>, Self::Error> {
                Err(std::io::Error::other("mock receiver"))
            }
            fn queue_recv_rcot(
                &mut self,
                _count: usize,
            ) -> std::result::Result<Self::Future, Self::Error> {
                Err(std::io::Error::other("mock receiver"))
            }
        }

        #[async_trait]
        impl Flush for DualRoleMockRcot {
            type Error = std::io::Error;

            fn wants_flush(&self) -> bool {
                false
            }

            async fn flush(&mut self, _ctx: &mut Context) -> std::result::Result<(), Self::Error> {
                Ok(())
            }
        }

        let delta = Block::new([0x5Cu8; 16]);
        let sender = BorrowedRcotSender::new(DualRoleMockRcot { delta });
        let mut sender_clone = sender.clone();
        {
            let _held = sender.inner.lock().await;
            // Sender wrapper always caches delta and NEVER panics under contention.
            assert_eq!(sender_clone.delta(), delta);
            assert!(matches!(
                sender_clone.alloc(1),
                Err(BorrowedRcotError::Contended)
            ));
        }

        // Receiver wrapper encodes the receiver role at the type level (does not implement
        // RCOTSender) and cleanly surfaces Contended on receiver operations.
        let receiver = BorrowedRcotReceiver::new(DualRoleMockRcot { delta });
        let mut receiver_clone = receiver.clone();
        {
            let _held = receiver.inner.lock().await;
            assert!(receiver_clone.wants_flush());
            assert!(matches!(
                receiver_clone.alloc(1),
                Err(BorrowedRcotError::Contended)
            ));
            assert!(matches!(
                receiver_clone.try_recv_rcot(1),
                Err(BorrowedRcotError::Contended)
            ));
        }

        Ok(())
    }

    #[tokio::test]
    async fn poisoned_dual_ferret_pool_blocks_previously_cloned_rcot_handles() -> Result<()> {
        let wire = WirePair::new()?;
        let mut ctx_p = wire.p_session.new_context()?;
        let mut ctx_v = wire.v_session.new_context()?;

        let mut client = DualFerretClient::new();
        let mut server = DualFerretServer::new();

        // Prewarm both pools so buffered RCOT correlations are immediately available before poison.
        tokio::try_join!(
            client.prewarm_sequential(&mut ctx_p, 1_024, 1_024),
            server.prewarm_sequential(&mut ctx_v, 1_024, 1_024),
        )?;
        assert!(client.qs1_available() >= 1_024);
        assert!(client.qs2_available() >= 1_024);
        assert!(server.qs1_available() >= 1_024);
        assert!(server.qs2_available() >= 1_024);

        // Clone all four handles BEFORE poisoning the parent pools.
        let mut c_qs1 = client.qs1_sender.clone();
        let mut c_qs2 = client.qs2_receiver.clone();
        let mut s_qs1 = server.qs1_receiver.clone();
        let mut s_qs2 = server.qs2_sender.clone();

        // Poison the parent pools; every previously cloned handle MUST immediately refuse reuse.
        client.poison();
        server.poison();

        assert!(c_qs1.is_poisoned() && c_qs2.is_poisoned());
        assert!(s_qs1.is_poisoned() && s_qs2.is_poisoned());
        assert_eq!(c_qs1.available(), 0);
        assert_eq!(c_qs2.available(), 0);
        assert_eq!(s_qs1.available(), 0);
        assert_eq!(s_qs2.available(), 0);
        assert_eq!(client.qs1_available(), 0);
        assert_eq!(client.qs2_available(), 0);
        assert_eq!(server.qs1_available(), 0);
        assert_eq!(server.qs2_available(), 0);

        // Sender handles (client qs1_sender and server qs2_sender) reject all operations.
        for (handle, ctx) in [(&mut c_qs1, &mut ctx_p), (&mut s_qs2, &mut ctx_v)] {
            assert!(handle.wants_flush());
            assert!(matches!(handle.alloc(1), Err(BorrowedRcotError::Poisoned)));
            assert!(matches!(
                handle.try_send_rcot(1),
                Err(BorrowedRcotError::Poisoned)
            ));
            assert!(matches!(
                handle.try_send_rcot(0),
                Err(BorrowedRcotError::Poisoned)
            ));
            assert!(matches!(
                handle.queue_send_rcot(1),
                Err(BorrowedRcotError::Poisoned)
            ));
            assert!(matches!(
                handle.flush(ctx).await,
                Err(BorrowedRcotError::Poisoned)
            ));
            assert!(
                take_sender_rcots(handle, ctx, 0)
                    .await
                    .unwrap_err()
                    .to_string()
                    .contains("poisoned")
            );
            assert!(
                take_sender_rcots(handle, ctx, 1)
                    .await
                    .unwrap_err()
                    .to_string()
                    .contains("poisoned")
            );
        }

        // Receiver handles (server qs1_receiver and client qs2_receiver) reject all operations.
        for (handle, ctx) in [(&mut s_qs1, &mut ctx_v), (&mut c_qs2, &mut ctx_p)] {
            assert!(handle.wants_flush());
            assert!(matches!(handle.alloc(1), Err(BorrowedRcotError::Poisoned)));
            assert!(matches!(
                handle.try_recv_rcot(1),
                Err(BorrowedRcotError::Poisoned)
            ));
            assert!(matches!(
                handle.try_recv_rcot(0),
                Err(BorrowedRcotError::Poisoned)
            ));
            assert!(matches!(
                handle.queue_recv_rcot(1),
                Err(BorrowedRcotError::Poisoned)
            ));
            assert!(matches!(
                handle.flush(ctx).await,
                Err(BorrowedRcotError::Poisoned)
            ));
            assert!(
                take_receiver_rcots(handle, ctx, 0)
                    .await
                    .unwrap_err()
                    .to_string()
                    .contains("poisoned")
            );
            assert!(
                take_receiver_rcots(handle, ctx, 1)
                    .await
                    .unwrap_err()
                    .to_string()
                    .contains("poisoned")
            );
        }

        // Direct flush failure on a BorrowedRcot handle also poisons all sibling clones.
        struct FailingFlushMock(Block);

        impl RCOTSender<Block> for FailingFlushMock {
            type Error = std::io::Error;
            type Future = mpz_common::future::MaybeDone<RCOTSenderOutput<Block>>;

            fn alloc(&mut self, _count: usize) -> std::result::Result<(), Self::Error> {
                Ok(())
            }
            fn available(&self) -> usize {
                16
            }
            fn delta(&self) -> Block {
                self.0
            }
            fn try_send_rcot(
                &mut self,
                _count: usize,
            ) -> std::result::Result<RCOTSenderOutput<Block>, Self::Error> {
                Err(std::io::Error::other("unused"))
            }
            fn queue_send_rcot(
                &mut self,
                _count: usize,
            ) -> std::result::Result<Self::Future, Self::Error> {
                Err(std::io::Error::other("unused"))
            }
        }

        #[async_trait]
        impl Flush for FailingFlushMock {
            type Error = std::io::Error;

            fn wants_flush(&self) -> bool {
                true
            }

            async fn flush(&mut self, _ctx: &mut Context) -> std::result::Result<(), Self::Error> {
                Err(std::io::Error::other("injected flush failure"))
            }
        }

        let mut mock_sender = BorrowedRcotSender::new(FailingFlushMock(Block::new([0x33u8; 16])));
        let mut mock_clone = mock_sender.clone();
        assert_eq!(mock_clone.available(), 16);
        assert!(matches!(
            mock_sender.flush(&mut ctx_p).await,
            Err(BorrowedRcotError::Inner(_))
        ));
        assert!(mock_sender.is_poisoned() && mock_clone.is_poisoned());
        assert_eq!(mock_clone.available(), 0);
        assert!(matches!(
            mock_clone.try_send_rcot(1),
            Err(BorrowedRcotError::Poisoned)
        ));

        wire.close().await;
        Ok(())
    }

    #[tokio::test]
    async fn take_rcots_rejects_pool_poisoned_during_flush_await() -> Result<()> {
        use std::sync::atomic::AtomicUsize;

        struct PoisonDuringFlushMock {
            delta: Block,
            avail: usize,
            pending_alloc: usize,
            shared_poison: Arc<RcotPoisonState>,
            consume_calls: Arc<AtomicUsize>,
            flush_entered: Arc<tokio::sync::Notify>,
            allow_flush_finish: Arc<tokio::sync::Notify>,
        }

        impl RCOTSender<Block> for PoisonDuringFlushMock {
            type Error = std::io::Error;
            type Future = mpz_common::future::MaybeDone<RCOTSenderOutput<Block>>;

            fn alloc(&mut self, count: usize) -> std::result::Result<(), Self::Error> {
                self.pending_alloc += count;
                Ok(())
            }
            fn available(&self) -> usize {
                self.avail
            }
            fn delta(&self) -> Block {
                self.delta
            }
            fn try_send_rcot(
                &mut self,
                _count: usize,
            ) -> std::result::Result<RCOTSenderOutput<Block>, Self::Error> {
                self.consume_calls.fetch_add(1, Ordering::SeqCst);
                Err(std::io::Error::other(
                    "unexpected try_send_rcot after poison",
                ))
            }
            fn queue_send_rcot(
                &mut self,
                _count: usize,
            ) -> std::result::Result<Self::Future, Self::Error> {
                Err(std::io::Error::other("unused"))
            }
        }

        impl RCOTReceiver<bool, Block> for PoisonDuringFlushMock {
            type Error = std::io::Error;
            type Future = mpz_common::future::MaybeDone<RCOTReceiverOutput<bool, Block>>;

            fn alloc(&mut self, count: usize) -> std::result::Result<(), Self::Error> {
                self.pending_alloc += count;
                Ok(())
            }
            fn available(&self) -> usize {
                self.avail
            }
            fn try_recv_rcot(
                &mut self,
                _count: usize,
            ) -> std::result::Result<RCOTReceiverOutput<bool, Block>, Self::Error> {
                self.consume_calls.fetch_add(1, Ordering::SeqCst);
                Err(std::io::Error::other(
                    "unexpected try_recv_rcot after poison",
                ))
            }
            fn queue_recv_rcot(
                &mut self,
                _count: usize,
            ) -> std::result::Result<Self::Future, Self::Error> {
                Err(std::io::Error::other("unused"))
            }
        }

        #[async_trait]
        impl Flush for PoisonDuringFlushMock {
            type Error = std::io::Error;

            fn wants_flush(&self) -> bool {
                self.pending_alloc > 0
            }

            async fn flush(&mut self, _ctx: &mut Context) -> std::result::Result<(), Self::Error> {
                self.flush_entered.notify_one();
                self.allow_flush_finish.notified().await;
                assert!(
                    self.shared_poison.is_poisoned(),
                    "sibling task must have poisoned shared pool during flush await"
                );
                self.avail += self.pending_alloc;
                self.pending_alloc = 0;
                Ok(())
            }
        }

        let wire = WirePair::new()?;
        let mut ctx_p = wire.p_session.new_context()?;
        let mut ctx_v = wire.v_session.new_context()?;

        // 1. Sender path (`take_sender_rcots`): poisoned concurrently during flush(ctx).await
        //    MUST fail with "poisoned" and NEVER invoke `try_send_rcot`.
        {
            let shared_poison = RcotPoisonState::new();
            let consume_calls = Arc::new(AtomicUsize::new(0));
            let flush_entered = Arc::new(tokio::sync::Notify::new());
            let allow_flush_finish = Arc::new(tokio::sync::Notify::new());

            let mock = PoisonDuringFlushMock {
                delta: Block::new([0xAAu8; 16]),
                avail: 0,
                pending_alloc: 0,
                shared_poison: shared_poison.clone(),
                consume_calls: consume_calls.clone(),
                flush_entered: flush_entered.clone(),
                allow_flush_finish: allow_flush_finish.clone(),
            };
            let mut sender = BorrowedRcotSender::new_with_poison(mock, shared_poison.clone());

            let sibling = tokio::spawn(async move {
                flush_entered.notified().await;
                shared_poison.poison();
                allow_flush_finish.notify_one();
            });

            let err = take_sender_rcots(&mut sender, &mut ctx_v, 16)
                .await
                .unwrap_err();
            sibling.await?;
            assert!(
                err.to_string().contains("poisoned"),
                "expected poisoned error from take_sender_rcots, got: {err}"
            );
            assert_eq!(
                consume_calls.load(Ordering::SeqCst),
                0,
                "take_sender_rcots must NOT call try_send_rcot after mid-flush poison"
            );
        }

        // 2. Receiver path (`take_receiver_rcots`): poisoned concurrently during flush(ctx).await
        //    MUST fail with "poisoned" and NEVER invoke `try_recv_rcot`.
        {
            let shared_poison = RcotPoisonState::new();
            let consume_calls = Arc::new(AtomicUsize::new(0));
            let flush_entered = Arc::new(tokio::sync::Notify::new());
            let allow_flush_finish = Arc::new(tokio::sync::Notify::new());

            let mock = PoisonDuringFlushMock {
                delta: Block::new([0xBBu8; 16]),
                avail: 0,
                pending_alloc: 0,
                shared_poison: shared_poison.clone(),
                consume_calls: consume_calls.clone(),
                flush_entered: flush_entered.clone(),
                allow_flush_finish: allow_flush_finish.clone(),
            };
            let mut receiver = BorrowedRcotReceiver::new_with_poison(mock, shared_poison.clone());

            let sibling = tokio::spawn(async move {
                flush_entered.notified().await;
                shared_poison.poison();
                allow_flush_finish.notify_one();
            });

            let err = take_receiver_rcots(&mut receiver, &mut ctx_p, 16)
                .await
                .unwrap_err();
            sibling.await?;
            assert!(
                err.to_string().contains("poisoned"),
                "expected poisoned error from take_receiver_rcots, got: {err}"
            );
            assert_eq!(
                consume_calls.load(Ordering::SeqCst),
                0,
                "take_receiver_rcots must NOT call try_recv_rcot after mid-flush poison"
            );
        }

        // 3. Direct BorrowedRcotSender::flush / BorrowedRcotReceiver::flush also surface
        //    BorrowedRcotError::Poisoned if another handle poisoned the pool during await.
        {
            let shared_poison = RcotPoisonState::new();
            let flush_entered = Arc::new(tokio::sync::Notify::new());
            let allow_flush_finish = Arc::new(tokio::sync::Notify::new());
            let mock = PoisonDuringFlushMock {
                delta: Block::new([0xCCu8; 16]),
                avail: 0,
                pending_alloc: 1,
                shared_poison: shared_poison.clone(),
                consume_calls: Arc::new(AtomicUsize::new(0)),
                flush_entered: flush_entered.clone(),
                allow_flush_finish: allow_flush_finish.clone(),
            };
            let mut sender = BorrowedRcotSender::new_with_poison(mock, shared_poison.clone());
            let sibling = tokio::spawn(async move {
                flush_entered.notified().await;
                shared_poison.poison();
                allow_flush_finish.notify_one();
            });
            let res = sender.flush(&mut ctx_v).await;
            sibling.await?;
            assert!(matches!(res, Err(BorrowedRcotError::Poisoned)));
        }
        {
            let shared_poison = RcotPoisonState::new();
            let flush_entered = Arc::new(tokio::sync::Notify::new());
            let allow_flush_finish = Arc::new(tokio::sync::Notify::new());
            let mock = PoisonDuringFlushMock {
                delta: Block::new([0xDDu8; 16]),
                avail: 0,
                pending_alloc: 1,
                shared_poison: shared_poison.clone(),
                consume_calls: Arc::new(AtomicUsize::new(0)),
                flush_entered: flush_entered.clone(),
                allow_flush_finish: allow_flush_finish.clone(),
            };
            let mut receiver = BorrowedRcotReceiver::new_with_poison(mock, shared_poison.clone());
            let sibling = tokio::spawn(async move {
                flush_entered.notified().await;
                shared_poison.poison();
                allow_flush_finish.notify_one();
            });
            let res = receiver.flush(&mut ctx_p).await;
            sibling.await?;
            assert!(matches!(res, Err(BorrowedRcotError::Poisoned)));
        }

        wire.close().await;
        Ok(())
    }

    #[test]
    fn dual_ferret_read_only_accessors_preserve_pool_poison_and_delta_binding() {
        let client_a = DualFerretClient::new();
        let client_b = DualFerretClient::new();
        let server_a = DualFerretServer::new();
        let server_b = DualFerretServer::new();

        // Read-only accessors expose each pool's paired Delta and handles without allowing
        // external callers to replace fields or detach a handle from its owning poison flag.
        assert_eq!(
            client_a.qs1_sender().delta(),
            client_a.delta_p().into_inner()
        );
        assert_eq!(
            client_b.qs1_sender().delta(),
            client_b.delta_p().into_inner()
        );
        assert_eq!(
            server_a.qs2_sender().delta(),
            server_a.delta_v().into_inner()
        );
        assert_eq!(
            server_b.qs2_sender().delta(),
            server_b.delta_v().into_inner()
        );

        let c_qs1 = client_a.qs1_sender().clone();
        let c_qs2 = client_a.qs2_receiver().clone();
        let s_qs1 = server_a.qs1_receiver().clone();
        let s_qs2 = server_a.qs2_sender().clone();

        assert!(!c_qs1.is_poisoned() && !c_qs2.is_poisoned());
        assert!(!s_qs1.is_poisoned() && !s_qs2.is_poisoned());

        client_a.poison();
        server_a.poison();

        assert!(client_a.qs1_sender().is_poisoned() && client_a.qs2_receiver().is_poisoned());
        assert!(c_qs1.is_poisoned() && c_qs2.is_poisoned());
        assert!(
            !client_b.is_poisoned()
                && !client_b.qs1_sender().is_poisoned()
                && !client_b.qs2_receiver().is_poisoned()
        );

        assert!(server_a.qs1_receiver().is_poisoned() && server_a.qs2_sender().is_poisoned());
        assert!(s_qs1.is_poisoned() && s_qs2.is_poisoned());
        assert!(
            !server_b.is_poisoned()
                && !server_b.qs1_receiver().is_poisoned()
                && !server_b.qs2_sender().is_poisoned()
        );
    }

    #[tokio::test]
    async fn queued_rcot_future_rejects_output_and_wakes_pending_waiters_on_pool_poison()
    -> Result<()> {
        use std::sync::atomic::AtomicUsize;
        use std::task::Wake;

        struct CountingWaker {
            wakes: AtomicUsize,
        }

        impl Wake for CountingWaker {
            fn wake(self: Arc<Self>) {
                self.wakes.fetch_add(1, Ordering::SeqCst);
            }
            fn wake_by_ref(self: &Arc<Self>) {
                self.wakes.fetch_add(1, Ordering::SeqCst);
            }
        }

        struct QueuedMockRcot {
            delta: Block,
            sender_txs: Vec<mpz_common::future::Sender<RCOTSenderOutput<Block>>>,
            receiver_txs: Vec<mpz_common::future::Sender<RCOTReceiverOutput<bool, Block>>>,
            fail_flush: bool,
        }

        impl RCOTSender<Block> for QueuedMockRcot {
            type Error = std::io::Error;
            type Future = mpz_common::future::MaybeDone<RCOTSenderOutput<Block>>;

            fn alloc(&mut self, _count: usize) -> std::result::Result<(), Self::Error> {
                Ok(())
            }
            fn available(&self) -> usize {
                0
            }
            fn delta(&self) -> Block {
                self.delta
            }
            fn try_send_rcot(
                &mut self,
                _count: usize,
            ) -> std::result::Result<RCOTSenderOutput<Block>, Self::Error> {
                Err(std::io::Error::other("unused"))
            }
            fn queue_send_rcot(
                &mut self,
                _count: usize,
            ) -> std::result::Result<Self::Future, Self::Error> {
                let (tx, rx) = new_output();
                self.sender_txs.push(tx);
                Ok(rx)
            }
        }

        impl RCOTReceiver<bool, Block> for QueuedMockRcot {
            type Error = std::io::Error;
            type Future = mpz_common::future::MaybeDone<RCOTReceiverOutput<bool, Block>>;

            fn alloc(&mut self, _count: usize) -> std::result::Result<(), Self::Error> {
                Ok(())
            }
            fn available(&self) -> usize {
                0
            }
            fn try_recv_rcot(
                &mut self,
                _count: usize,
            ) -> std::result::Result<RCOTReceiverOutput<bool, Block>, Self::Error> {
                Err(std::io::Error::other("unused"))
            }
            fn queue_recv_rcot(
                &mut self,
                _count: usize,
            ) -> std::result::Result<Self::Future, Self::Error> {
                let (tx, rx) = new_output();
                self.receiver_txs.push(tx);
                Ok(rx)
            }
        }

        #[async_trait]
        impl Flush for QueuedMockRcot {
            type Error = std::io::Error;

            fn wants_flush(&self) -> bool {
                self.fail_flush
            }

            async fn flush(&mut self, _ctx: &mut Context) -> std::result::Result<(), Self::Error> {
                if self.fail_flush {
                    Err(std::io::Error::other("simulated flush failure"))
                } else {
                    Ok(())
                }
            }
        }

        // 1. Unpoisoned happy path: pending queued futures deliver outputs and clean up wakers.
        {
            let shared_poison = RcotPoisonState::new();
            let mut sender = BorrowedRcotSender::new_with_poison(
                QueuedMockRcot {
                    delta: Block::new([0x11u8; 16]),
                    sender_txs: Vec::new(),
                    receiver_txs: Vec::new(),
                    fail_flush: false,
                },
                shared_poison.clone(),
            );
            let mut receiver = BorrowedRcotReceiver::new_with_poison(
                QueuedMockRcot {
                    delta: Block::new([0x22u8; 16]),
                    sender_txs: Vec::new(),
                    receiver_txs: Vec::new(),
                    fail_flush: false,
                },
                shared_poison.clone(),
            );

            let mut s_fut = sender.queue_send_rcot(1).unwrap();
            let mut r_fut = receiver.queue_recv_rcot(1).unwrap();
            assert!(matches!(s_fut.try_recv(), Ok(None)));
            assert!(matches!(r_fut.try_recv(), Ok(None)));

            let w_s = Arc::new(CountingWaker {
                wakes: AtomicUsize::new(0),
            });
            let w_r = Arc::new(CountingWaker {
                wakes: AtomicUsize::new(0),
            });
            let waker_s = Waker::from(w_s.clone());
            let waker_r = Waker::from(w_r.clone());
            let mut cx_s = TaskContext::from_waker(&waker_s);
            let mut cx_r = TaskContext::from_waker(&waker_r);
            assert!(Pin::new(&mut s_fut).poll(&mut cx_s).is_pending());
            assert!(Pin::new(&mut r_fut).poll(&mut cx_r).is_pending());
            assert_eq!(shared_poison.wakers.lock().unwrap().len(), 2);

            let key = Block::new([0x42u8; 16]);
            sender
                .inner
                .try_lock()
                .unwrap()
                .sender_txs
                .pop()
                .unwrap()
                .send(RCOTSenderOutput {
                    id: Default::default(),
                    keys: vec![key],
                });
            receiver
                .inner
                .try_lock()
                .unwrap()
                .receiver_txs
                .pop()
                .unwrap()
                .send(RCOTReceiverOutput {
                    id: Default::default(),
                    choices: vec![true],
                    msgs: vec![key],
                });

            let s_out = s_fut.await.unwrap();
            let r_out = r_fut.await.unwrap();
            assert_eq!(s_out.keys, vec![key]);
            assert_eq!(r_out.choices, vec![true]);
            assert_eq!(r_out.msgs, vec![key]);
            assert!(
                shared_poison.wakers.lock().unwrap().is_empty(),
                "completed queued futures must unregister their poison waker slots"
            );
        }

        // 2. Poisoning wakes pending consumers AND blocks delivery even when the underlying
        //    flush fulfills the raw oneshot channel afterward (both `poll` and `try_recv`).
        {
            let shared_poison = RcotPoisonState::new();
            let mut sender = BorrowedRcotSender::new_with_poison(
                QueuedMockRcot {
                    delta: Block::new([0x33u8; 16]),
                    sender_txs: Vec::new(),
                    receiver_txs: Vec::new(),
                    fail_flush: false,
                },
                shared_poison.clone(),
            );
            let mut receiver = BorrowedRcotReceiver::new_with_poison(
                QueuedMockRcot {
                    delta: Block::new([0x44u8; 16]),
                    sender_txs: Vec::new(),
                    receiver_txs: Vec::new(),
                    fail_flush: false,
                },
                shared_poison.clone(),
            );

            let mut s_poll_fut = sender.queue_send_rcot(1).unwrap();
            let mut s_try_fut = sender.queue_send_rcot(1).unwrap();
            let mut r_poll_fut = receiver.queue_recv_rcot(1).unwrap();
            let mut r_try_fut = receiver.queue_recv_rcot(1).unwrap();

            let w_s = Arc::new(CountingWaker {
                wakes: AtomicUsize::new(0),
            });
            let w_r = Arc::new(CountingWaker {
                wakes: AtomicUsize::new(0),
            });
            let waker_s = Waker::from(w_s.clone());
            let waker_r = Waker::from(w_r.clone());
            let mut cx_s = TaskContext::from_waker(&waker_s);
            let mut cx_r = TaskContext::from_waker(&waker_r);

            assert!(Pin::new(&mut s_poll_fut).poll(&mut cx_s).is_pending());
            assert!(Pin::new(&mut r_poll_fut).poll(&mut cx_r).is_pending());
            assert_eq!(w_s.wakes.load(Ordering::SeqCst), 0);
            assert_eq!(w_r.wakes.load(Ordering::SeqCst), 0);

            // Sibling poisons the pool -> BOTH pending consumers must be woken immediately.
            shared_poison.poison();
            assert_eq!(
                w_s.wakes.load(Ordering::SeqCst),
                1,
                "poisoning pool must wake pending sender RCOT consumer"
            );
            assert_eq!(
                w_r.wakes.load(Ordering::SeqCst),
                1,
                "poisoning pool must wake pending receiver RCOT consumer"
            );

            // Simulate an in-flight flush fulfilling ALL four raw Ferret oneshot senders AFTER poison.
            for tx in sender.inner.try_lock().unwrap().sender_txs.drain(..) {
                tx.send(RCOTSenderOutput {
                    id: Default::default(),
                    keys: vec![Block::new([0xAAu8; 16])],
                });
            }
            for tx in receiver.inner.try_lock().unwrap().receiver_txs.drain(..) {
                tx.send(RCOTReceiverOutput {
                    id: Default::default(),
                    choices: vec![true],
                    msgs: vec![Block::new([0xBBu8; 16])],
                });
            }

            // BOTH `try_recv()` AND `Future::poll` / `.await` MUST reject with Canceled (never Ok!).
            assert!(
                s_try_fut.try_recv().is_err(),
                "sender try_recv must reject correlations fulfilled after pool poison"
            );
            assert!(
                r_try_fut.try_recv().is_err(),
                "receiver try_recv must reject correlations fulfilled after pool poison"
            );
            assert!(
                s_poll_fut.await.is_err(),
                "sender poll/await must reject correlations fulfilled after pool poison"
            );
            assert!(
                r_poll_fut.await.is_err(),
                "receiver poll/await must reject correlations fulfilled after pool poison"
            );
        }

        // 3. A failing flush on a sibling handle drops its armed PoisonGuard, which wakes
        //    and cancels pending queued futures awaited in another task.
        {
            let wire = WirePair::new()?;
            let mut ctx = wire.p_session.new_context()?;

            let shared_poison = RcotPoisonState::new();
            let mut sender = BorrowedRcotSender::new_with_poison(
                QueuedMockRcot {
                    delta: Block::new([0x55u8; 16]),
                    sender_txs: Vec::new(),
                    receiver_txs: Vec::new(),
                    fail_flush: true,
                },
                shared_poison.clone(),
            );
            let mut receiver = BorrowedRcotReceiver::new_with_poison(
                QueuedMockRcot {
                    delta: Block::new([0x66u8; 16]),
                    sender_txs: Vec::new(),
                    receiver_txs: Vec::new(),
                    fail_flush: false,
                },
                shared_poison,
            );

            let r_fut = receiver.queue_recv_rcot(1).unwrap();
            let consumer = tokio::spawn(async move { r_fut.await });
            tokio::task::yield_now().await;

            // Flush failure on sender triggers PoisonGuard::drop -> poisons pool & wakes consumer.
            assert!(matches!(
                sender.flush(&mut ctx).await,
                Err(BorrowedRcotError::Inner(_))
            ));
            let res = tokio::time::timeout(std::time::Duration::from_secs(2), consumer)
                .await
                .expect("pending queued RCOT future must wake immediately on flush poison")?;
            assert!(
                res.is_err(),
                "queued RCOT future must fail closed with Canceled after sibling flush poison"
            );

            wire.close().await;
        }

        Ok(())
    }

    #[tokio::test]
    async fn dual_ferret_prewarm_and_prewarm_sequential_reject_mid_flush_poison() -> Result<()> {
        // Test all 4 DualFerret prewarm methods (`DualFerretClient::{prewarm, prewarm_sequential}`
        // and `DualFerretServer::{prewarm, prewarm_sequential}`) when a sibling poisons the pool
        // WHILE the final Ferret flush is in-flight and returns `Ok(())`.
        // Runs on tokio's default single-threaded `current_thread` runtime so observing the held
        // inner mutex guarantees `prewarm` has passed its pre-flush poison check and is parked
        // inside `flush(...).await`.

        // 1. DualFerretClient::prewarm (qs2 final flush)
        {
            let wire = WirePair::new()?;
            let mut ctx_p1 = wire.p_session.new_context()?;
            let mut ctx_p2 = wire.p_session.new_context()?;
            let mut ctx_v1 = wire.v_session.new_context()?;
            let mut ctx_v2 = wire.v_session.new_context()?;

            let mut client = DualFerretClient::new();
            let mut server = DualFerretServer::new();
            let client_poison = client.poisoned.clone();
            let qs2_mutex = client.qs2_receiver.inner.clone();
            let allow_server = Arc::new(tokio::sync::Notify::new());
            let allow_server_peer = allow_server.clone();

            let peer = tokio::spawn(async move {
                allow_server_peer.notified().await;
                server.prewarm(&mut ctx_v1, &mut ctx_v2, 0, 1).await
            });
            let poisoner = tokio::spawn(async move {
                while qs2_mutex.try_lock().is_ok() {
                    tokio::task::yield_now().await;
                }
                client_poison.poison();
                allow_server.notify_one();
            });

            let err = client
                .prewarm(&mut ctx_p1, &mut ctx_p2, 0, 1)
                .await
                .unwrap_err();
            poisoner.await?;
            peer.await??;
            assert!(err.to_string().contains("poisoned"), "got: {err}");
            assert!(client.is_poisoned());
            assert!(
                client.qs2_receiver.inner.try_lock().unwrap().available() >= 1,
                "control check: inner qs2 flush actually completed before post-flush poison recheck"
            );
            wire.close().await;
        }

        // 2. DualFerretClient::prewarm_sequential (qs1-only final flush)
        {
            let wire = WirePair::new()?;
            let mut ctx_p = wire.p_session.new_context()?;
            let mut ctx_v = wire.v_session.new_context()?;

            let mut client = DualFerretClient::new();
            let mut server = DualFerretServer::new();
            let client_poison = client.poisoned.clone();
            let qs1_mutex = client.qs1_sender.inner.clone();
            let allow_server = Arc::new(tokio::sync::Notify::new());
            let allow_server_peer = allow_server.clone();

            let peer = tokio::spawn(async move {
                allow_server_peer.notified().await;
                server.prewarm_sequential(&mut ctx_v, 1, 0).await
            });
            let poisoner = tokio::spawn(async move {
                while qs1_mutex.try_lock().is_ok() {
                    tokio::task::yield_now().await;
                }
                client_poison.poison();
                allow_server.notify_one();
            });

            let err = client
                .prewarm_sequential(&mut ctx_p, 1, 0)
                .await
                .unwrap_err();
            poisoner.await?;
            peer.await??;
            assert!(err.to_string().contains("poisoned"), "got: {err}");
            assert!(client.is_poisoned());
            assert!(
                client.qs1_sender.inner.try_lock().unwrap().available() >= 1,
                "control check: inner qs1 flush actually completed before post-flush poison recheck"
            );
            wire.close().await;
        }

        // 3. DualFerretServer::prewarm (qs2 final flush)
        {
            let wire = WirePair::new()?;
            let mut ctx_p1 = wire.p_session.new_context()?;
            let mut ctx_p2 = wire.p_session.new_context()?;
            let mut ctx_v1 = wire.v_session.new_context()?;
            let mut ctx_v2 = wire.v_session.new_context()?;

            let mut client = DualFerretClient::new();
            let mut server = DualFerretServer::new();
            let server_poison = server.poisoned.clone();
            let qs2_mutex = server.qs2_sender.inner.clone();
            let allow_client = Arc::new(tokio::sync::Notify::new());
            let allow_client_peer = allow_client.clone();

            let peer = tokio::spawn(async move {
                allow_client_peer.notified().await;
                client.prewarm(&mut ctx_p1, &mut ctx_p2, 0, 1).await
            });
            let poisoner = tokio::spawn(async move {
                while qs2_mutex.try_lock().is_ok() {
                    tokio::task::yield_now().await;
                }
                server_poison.poison();
                allow_client.notify_one();
            });

            let err = server
                .prewarm(&mut ctx_v1, &mut ctx_v2, 0, 1)
                .await
                .unwrap_err();
            poisoner.await?;
            peer.await??;
            assert!(err.to_string().contains("poisoned"), "got: {err}");
            assert!(server.is_poisoned());
            assert!(
                server.qs2_sender.inner.try_lock().unwrap().available() >= 1,
                "control check: inner server qs2 flush completed before post-flush poison recheck"
            );
            wire.close().await;
        }

        // 4. DualFerretServer::prewarm_sequential (qs1-only final flush)
        {
            let wire = WirePair::new()?;
            let mut ctx_p = wire.p_session.new_context()?;
            let mut ctx_v = wire.v_session.new_context()?;

            let mut client = DualFerretClient::new();
            let mut server = DualFerretServer::new();
            let server_poison = server.poisoned.clone();
            let qs1_mutex = server.qs1_receiver.inner.clone();
            let allow_client = Arc::new(tokio::sync::Notify::new());
            let allow_client_peer = allow_client.clone();

            let peer = tokio::spawn(async move {
                allow_client_peer.notified().await;
                client.prewarm_sequential(&mut ctx_p, 1, 0).await
            });
            let poisoner = tokio::spawn(async move {
                while qs1_mutex.try_lock().is_ok() {
                    tokio::task::yield_now().await;
                }
                server_poison.poison();
                allow_client.notify_one();
            });

            let err = server
                .prewarm_sequential(&mut ctx_v, 1, 0)
                .await
                .unwrap_err();
            poisoner.await?;
            peer.await??;
            assert!(err.to_string().contains("poisoned"), "got: {err}");
            assert!(server.is_poisoned());
            assert!(
                server.qs1_receiver.inner.try_lock().unwrap().available() >= 1,
                "control check: inner server qs1 flush completed before post-flush poison recheck"
            );
            wire.close().await;
        }

        Ok(())
    }

    #[test]
    fn poison_aware_rcot_future_poll_drains_and_scrubs_ready_output_on_both_poison_exits() {
        struct TrackedSecret {
            sender_out: RCOTSenderOutput<Block>,
            scrubbed: Arc<AtomicUsize>,
        }

        fn scrub_tracked(val: &mut TrackedSecret) {
            scrub_rcot_sender_output(&mut val.sender_out);
            assert!(val.sender_out.keys.is_empty());
            val.scrubbed.fetch_add(1, Ordering::SeqCst);
        }

        let noop_waker = Waker::noop();
        let mut cx = TaskContext::from_waker(noop_waker);

        // 1. Poison exit BEFORE polling inner: output is already queued in `MaybeDone`, pool is
        //    poisoned before `poll`, and `poll` MUST drain & scrub the ready output before
        //    clearing `inner` and returning `Poll::Ready(Err(Canceled))`.
        {
            let poison = RcotPoisonState::new();
            let scrubbed = Arc::new(AtomicUsize::new(0));
            let (tx, rx) = new_output::<TrackedSecret>();
            tx.send(TrackedSecret {
                sender_out: RCOTSenderOutput {
                    id: Default::default(),
                    keys: vec![Block::new([0xA5u8; 16])],
                },
                scrubbed: scrubbed.clone(),
            });
            poison.poison();

            let mut fut = PoisonAwareRcotFuture::new(rx, poison, scrub_tracked);
            let res = Pin::new(&mut fut).poll(&mut cx);
            assert!(
                matches!(res, Poll::Ready(Err(_))),
                "poisoned poll must return Poll::Ready(Err(Canceled))"
            );
            assert_eq!(
                scrubbed.load(Ordering::SeqCst),
                1,
                "pre-poll poison exit MUST drain and scrub ready RCOT output before clearing inner"
            );
            assert!(fut.inner.is_none(), "inner future must be cleared");
        }

        // 2. Poison exit AFTER inner returns `Poll::Pending` (caught by `waiter.register`):
        //    mock inner poisons the shared pool and queues a ready output during its first poll,
        //    returning `Poll::Pending`. `PoisonAwareRcotFuture::poll` hits the post-pending
        //    poison branch and MUST drain & scrub that ready output before clearing `inner`!
        {
            struct PendingThenPoisonAndReady {
                poison: Arc<RcotPoisonState>,
                ready: Option<TrackedSecret>,
                armed: bool,
                polls: Arc<AtomicUsize>,
            }

            impl Future for PendingThenPoisonAndReady {
                type Output = std::result::Result<TrackedSecret, OutputCanceled>;

                fn poll(
                    mut self: Pin<&mut Self>,
                    _cx: &mut TaskContext<'_>,
                ) -> Poll<Self::Output> {
                    self.polls.fetch_add(1, Ordering::SeqCst);
                    if !self.armed {
                        self.armed = true;
                        self.poison.poison();
                        Poll::Pending
                    } else if let Some(out) = self.ready.take() {
                        Poll::Ready(Ok(out))
                    } else {
                        Poll::Ready(Err(canceled_rcot_output()))
                    }
                }
            }

            impl MpzOutput<TrackedSecret> for PendingThenPoisonAndReady {
                fn try_recv(&mut self) -> std::result::Result<Option<TrackedSecret>, OutputCanceled> {
                    if self.armed {
                        Ok(self.ready.take())
                    } else {
                        Ok(None)
                    }
                }
            }

            let poison = RcotPoisonState::new();
            let scrubbed = Arc::new(AtomicUsize::new(0));
            let polls = Arc::new(AtomicUsize::new(0));
            let inner = PendingThenPoisonAndReady {
                poison: poison.clone(),
                ready: Some(TrackedSecret {
                    sender_out: RCOTSenderOutput {
                        id: Default::default(),
                        keys: vec![Block::new([0x5Au8; 16])],
                    },
                    scrubbed: scrubbed.clone(),
                }),
                armed: false,
                polls: polls.clone(),
            };

            let mut fut = PoisonAwareRcotFuture::new(inner, poison, scrub_tracked);
            let res = Pin::new(&mut fut).poll(&mut cx);
            assert!(
                matches!(res, Poll::Ready(Err(_))),
                "post-pending poison exit must return Poll::Ready(Err(Canceled))"
            );
            assert_eq!(
                polls.load(Ordering::SeqCst),
                2,
                "inner must be polled once normally and once to drain ready output on poison exit"
            );
            assert_eq!(
                scrubbed.load(Ordering::SeqCst),
                1,
                "post-pending poison exit MUST drain and scrub ready RCOT output before clearing inner"
            );
            assert!(fut.inner.is_none(), "inner future must be cleared");
        }

        // 3. Defense-in-depth `PinnedDrop`: dropping an unpolled `PoisonAwareRcotFuture` that
        //    already holds a ready output STILL drains and scrubs it before heap drop.
        {
            let poison = RcotPoisonState::new();
            let scrubbed = Arc::new(AtomicUsize::new(0));
            let (tx, rx) = new_output::<TrackedSecret>();
            tx.send(TrackedSecret {
                sender_out: RCOTSenderOutput {
                    id: Default::default(),
                    keys: vec![Block::new([0xCCu8; 16])],
                },
                scrubbed: scrubbed.clone(),
            });
            let fut = PoisonAwareRcotFuture::new(rx, poison, scrub_tracked);
            drop(fut);
            assert_eq!(
                scrubbed.load(Ordering::SeqCst),
                1,
                "dropping PoisonAwareRcotFuture with a ready output must scrub it"
            );
        }
    }

    #[tokio::test]
    async fn qs1_record_proof_methods_recheck_poison_before_disarming_guard() -> Result<()> {
        async fn setup_pair() -> Result<(WirePair, Context, Context, Qs1ClientState, Qs1ServerState)>
        {
            let wire = WirePair::new()?;
            let mut ctx_p = wire.p_session.new_context()?;
            let mut ctx_v = wire.v_session.new_context()?;

            let mut ferret_p = DualFerretClient::new();
            let mut ferret_v = DualFerretServer::new();
            tokio::try_join!(
                ferret_p.prewarm_sequential(&mut ctx_p, 500_000, 50_000),
                ferret_v.prewarm_sequential(&mut ctx_v, 500_000, 50_000),
            )?;

            let z = [0x42u8; 32];
            let h_ch_sh = [0x11u8; 32];
            let h_ch_sf = [0x22u8; 32];
            let secrets = derive_all_native_secrets(&z, &h_ch_sh, &h_ch_sf);

            let (qs1_p, qs1_v) = tokio::try_join!(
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
            Ok((wire, ctx_p, ctx_v, qs1_p, qs1_v))
        }

        let body_inner = b"{\"body\":\"ok\"}\x17";
        let (layout, secret_bytes, _) = make_http_record0(
            b"POST /v1/chat HTTP/1.1\r\nHost: api.openai.com\r\n",
            &[("authorization", b"Authorization: Bearer ", b"sk-test-secret-0123")],
            b"Content-Length: 2\r\n\r\n",
        );

        // 1. `Qs1ServerState::prove_plaintext_record`: poison server pool during client's final
        //    `quad_challenge` send (after `execute_all` has completed). Inner proof completes and
        //    client returns `Ok`, while server MUST recheck poison before disarming and fail!
        {
            let (wire, mut ctx_p, mut ctx_v, mut qs1_p, mut qs1_v) = setup_pair().await?;
            let (p0, _) = wire.snapshot();
            let (r_p0, r_v0) = tokio::join!(
                qs1_p.verify_plaintext_record(&mut ctx_p, 0, body_inner, [0xA0u8; 32]),
                qs1_v.prove_plaintext_record(&mut ctx_v, 0, body_inner, [0xA0u8; 32]),
            );
            r_p0?;
            r_v0?;
            let (p1, _) = wire.snapshot();
            let p_delta = p1 - p0;

            *wire.p_poison_trigger.lock().unwrap() =
                Some((p1 + p_delta - 24, qs1_v.poisoned.clone()));
            let (r_p1, r_v1) = tokio::join!(
                qs1_p.verify_plaintext_record(&mut ctx_p, 1, body_inner, [0xA1u8; 32]),
                qs1_v.prove_plaintext_record(&mut ctx_v, 1, body_inner, [0xA1u8; 32]),
            );
            assert!(
                wire.p_poison_trigger.lock().unwrap().is_none(),
                "poison trigger must fire during final plaintext exchange"
            );
            r_p1.expect("unpoisoned client verify_plaintext_record proves inner exchange succeeded");
            let err_v = r_v1.expect_err(
                "prove_plaintext_record MUST recheck poison flag before disarming guard",
            );
            assert!(err_v.to_string().contains("poisoned"), "got: {err_v}");
            assert!(qs1_v.is_poisoned());
            wire.close().await;
        }

        // 2. `Qs1ClientState::verify_plaintext_record`: poison client pool during server's final
        //    `TpubOpenMsg` send (after `execute_all`). Server returns `Ok`; client MUST fail!
        {
            let (wire, mut ctx_p, mut ctx_v, mut qs1_p, mut qs1_v) = setup_pair().await?;
            let (_, v0) = wire.snapshot();
            let (r_p0, r_v0) = tokio::join!(
                qs1_p.verify_plaintext_record(&mut ctx_p, 0, body_inner, [0xB0u8; 32]),
                qs1_v.prove_plaintext_record(&mut ctx_v, 0, body_inner, [0xB0u8; 32]),
            );
            r_p0?;
            r_v0?;
            let (_, v1) = wire.snapshot();
            let v_delta = v1 - v0;

            *wire.v_poison_trigger.lock().unwrap() =
                Some((v1 + v_delta - 24, qs1_p.poisoned.clone()));
            let (r_p1, r_v1) = tokio::join!(
                qs1_p.verify_plaintext_record(&mut ctx_p, 1, body_inner, [0xB1u8; 32]),
                qs1_v.prove_plaintext_record(&mut ctx_v, 1, body_inner, [0xB1u8; 32]),
            );
            assert!(
                wire.v_poison_trigger.lock().unwrap().is_none(),
                "poison trigger must fire during final TpubOpenMsg send"
            );
            r_v1.expect("unpoisoned server prove_plaintext_record proves inner exchange succeeded");
            let err_p = r_p1.expect_err(
                "verify_plaintext_record MUST recheck poison flag before disarming guard",
            );
            assert!(err_p.to_string().contains("poisoned"), "got: {err_p}");
            assert!(qs1_p.is_poisoned());
            wire.close().await;
        }

        // 3. `Qs1ServerState::prove_record0_with_nullifier`: poison server pool during client's
        //    final `MascotOleP1Msg` send (after all QS-1, QS-2, and MASCOT OLE RCOT draws).
        //    Client returns `Ok`; server MUST recheck poison before disarming and fail!
        {
            let (wire, mut ctx_p, mut ctx_v, mut qs1_p, mut qs1_v) = setup_pair().await?;
            let (p0, _) = wire.snapshot();
            let (r_p0, r_v0) = tokio::join!(
                qs1_p.verify_record0_with_nullifier(
                    &mut ctx_p,
                    0,
                    &layout,
                    &secret_bytes,
                    [0xC0u8; 32],
                    None,
                ),
                qs1_v.prove_record0_with_nullifier(&mut ctx_v, 0, &layout, [0xC0u8; 32], None),
            );
            r_p0?;
            r_v0?;
            let (p1, _) = wire.snapshot();
            let p_delta = p1 - p0;

            *wire.p_poison_trigger.lock().unwrap() =
                Some((p1 + p_delta - 24, qs1_v.poisoned.clone()));
            let (r_p1, r_v1) = tokio::join!(
                qs1_p.verify_record0_with_nullifier(
                    &mut ctx_p,
                    1,
                    &layout,
                    &secret_bytes,
                    [0xC1u8; 32],
                    None,
                ),
                qs1_v.prove_record0_with_nullifier(&mut ctx_v, 1, &layout, [0xC1u8; 32], None),
            );
            assert!(
                wire.p_poison_trigger.lock().unwrap().is_none(),
                "poison trigger must fire during final MascotOleP1Msg send"
            );
            r_p1.expect(
                "unpoisoned client verify_record0_with_nullifier proves inner exchange succeeded",
            );
            let err_v = r_v1.expect_err(
                "prove_record0_with_nullifier MUST recheck poison flag before disarming guard",
            );
            assert!(err_v.to_string().contains("poisoned"), "got: {err_v}");
            assert!(qs1_v.is_poisoned());
            wire.close().await;
        }

        // 4. `Qs1ClientState::verify_record0_with_nullifier`: poison client pool during server's
        //    final `MascotOleV2Msg` send (after all RCOT draws). Server returns `Ok`; client MUST fail!
        {
            let (wire, mut ctx_p, mut ctx_v, mut qs1_p, mut qs1_v) = setup_pair().await?;
            let (_, v0) = wire.snapshot();
            let (r_p0, r_v0) = tokio::join!(
                qs1_p.verify_record0_with_nullifier(
                    &mut ctx_p,
                    0,
                    &layout,
                    &secret_bytes,
                    [0xD0u8; 32],
                    None,
                ),
                qs1_v.prove_record0_with_nullifier(&mut ctx_v, 0, &layout, [0xD0u8; 32], None),
            );
            r_p0?;
            r_v0?;
            let (_, v1) = wire.snapshot();
            let v_delta = v1 - v0;

            *wire.v_poison_trigger.lock().unwrap() =
                Some((v1 + v_delta - 24, qs1_p.poisoned.clone()));
            let (r_p1, r_v1) = tokio::join!(
                qs1_p.verify_record0_with_nullifier(
                    &mut ctx_p,
                    1,
                    &layout,
                    &secret_bytes,
                    [0xD1u8; 32],
                    None,
                ),
                qs1_v.prove_record0_with_nullifier(&mut ctx_v, 1, &layout, [0xD1u8; 32], None),
            );
            assert!(
                wire.v_poison_trigger.lock().unwrap().is_none(),
                "poison trigger must fire during final MascotOleV2Msg send"
            );
            r_v1.expect(
                "unpoisoned server prove_record0_with_nullifier proves inner exchange succeeded",
            );
            let err_p = r_p1.expect_err(
                "verify_record0_with_nullifier MUST recheck poison flag before disarming guard",
            );
            assert!(err_p.to_string().contains("poisoned"), "got: {err_p}");
            assert!(qs1_p.is_poisoned());
            wire.close().await;
        }

        Ok(())
    }

    #[tokio::test]
    async fn poison_aware_rcot_future_parks_and_scrubs_late_delivered_outputs_after_cancellation()
    -> Result<()> {
        struct TrackedSenderOut {
            out: RCOTSenderOutput<Block>,
            scrubbed: Arc<AtomicUsize>,
        }

        fn scrub_tracked_sender(val: &mut TrackedSenderOut) {
            scrub_rcot_sender_output(&mut val.out);
            assert!(val.out.keys.is_empty());
            val.scrubbed.fetch_add(1, Ordering::SeqCst);
        }

        struct TrackedReceiverOut {
            out: RCOTReceiverOutput<bool, Block>,
            scrubbed: Arc<AtomicUsize>,
        }

        fn scrub_tracked_receiver(val: &mut TrackedReceiverOut) {
            scrub_rcot_receiver_output(&mut val.out);
            assert!(val.out.choices.is_empty());
            assert!(val.out.msgs.is_empty());
            val.scrubbed.fetch_add(1, Ordering::SeqCst);
        }

        let noop_waker = Waker::noop();
        let mut cx = TaskContext::from_waker(noop_waker);

        // 1. Cancellation (`Drop`) while STILL PENDING (even before poisoning):
        //    dropping `PoisonAwareRcotFuture` parks the receiver inside `RcotPoisonState` so a
        //    late `flush()` delivery (`tx.send(...)` + `PoisonGuard::disarm()`) scrubs it rather
        //    than dropping unwiped vectors in a closed channel.
        {
            let poison = RcotPoisonState::new();
            let scrubbed_s = Arc::new(AtomicUsize::new(0));
            let scrubbed_r = Arc::new(AtomicUsize::new(0));
            let (tx_s, rx_s) = new_output::<TrackedSenderOut>();
            let (tx_r, rx_r) = new_output::<TrackedReceiverOut>();

            let fut_s = PoisonAwareRcotFuture::new(rx_s, poison.clone(), scrub_tracked_sender);
            let fut_r = PoisonAwareRcotFuture::new(rx_r, poison.clone(), scrub_tracked_receiver);
            drop(fut_s);
            drop(fut_r);
            assert_eq!(
                poison.abandoned.lock().unwrap().len(),
                2,
                "dropped pending RCOT futures must be parked for late-delivery scrubbing"
            );

            // Simulate a later flush delivering correlation blocks into both abandoned channels.
            let flush_guard = PoisonGuard::new(&poison);
            tx_s.send(TrackedSenderOut {
                out: RCOTSenderOutput {
                    id: Default::default(),
                    keys: vec![Block::new([0xA5u8; 16]); 4],
                },
                scrubbed: scrubbed_s.clone(),
            });
            tx_r.send(TrackedReceiverOut {
                out: RCOTReceiverOutput {
                    id: Default::default(),
                    choices: vec![true, false, true, true],
                    msgs: vec![Block::new([0x5Au8; 16]); 4],
                },
                scrubbed: scrubbed_r.clone(),
            });
            flush_guard.disarm();

            assert_eq!(scrubbed_s.load(Ordering::SeqCst), 1);
            assert_eq!(scrubbed_r.load(Ordering::SeqCst), 1);
            assert!(
                poison.abandoned.lock().unwrap().is_empty(),
                "abandoned registry must be empty after late outputs are drained and scrubbed"
            );
        }

        // 2. Poison exit in `Future::poll` while STILL PENDING: late delivery on an in-flight
        //    flush that finishes (and drops `PoisonGuard`) MUST still be scrubbed.
        {
            let poison = RcotPoisonState::new();
            let scrubbed = Arc::new(AtomicUsize::new(0));
            let (tx, rx) = new_output::<TrackedSenderOut>();
            let mut fut = PoisonAwareRcotFuture::new(rx, poison.clone(), scrub_tracked_sender);

            let in_flight_guard = PoisonGuard::new(&poison);
            poison.poison();
            assert!(matches!(Pin::new(&mut fut).poll(&mut cx), Poll::Ready(Err(_))));
            assert!(fut.inner.is_none());
            assert_eq!(poison.abandoned.lock().unwrap().len(), 1);
            assert_eq!(scrubbed.load(Ordering::SeqCst), 0);

            tx.send(TrackedSenderOut {
                out: RCOTSenderOutput {
                    id: Default::default(),
                    keys: vec![Block::new([0xCCu8; 16]); 2],
                },
                scrubbed: scrubbed.clone(),
            });
            drop(in_flight_guard);

            assert_eq!(
                scrubbed.load(Ordering::SeqCst),
                1,
                "in-flight flush completing after poisoned poll must scrub late-delivered output"
            );
            assert!(poison.abandoned.lock().unwrap().is_empty());
        }

        // 3. Poison exits in `MpzOutput::try_recv` (pre-recv and post-`Ok(None)`) while STILL
        //    PENDING MUST park the receiver so late delivery is scrubbed.
        {
            let poison = RcotPoisonState::new();
            let scrubbed = Arc::new(AtomicUsize::new(0));
            let (tx, rx) = new_output::<TrackedSenderOut>();
            let mut fut = PoisonAwareRcotFuture::new(rx, poison.clone(), scrub_tracked_sender);
            poison.poison();
            assert!(fut.try_recv().is_err());
            assert_eq!(poison.abandoned.lock().unwrap().len(), 1);

            tx.send(TrackedSenderOut {
                out: RCOTSenderOutput {
                    id: Default::default(),
                    keys: vec![Block::new([0x77u8; 16])],
                },
                scrubbed: scrubbed.clone(),
            });
            poison.drain_abandoned_outputs();
            assert_eq!(scrubbed.load(Ordering::SeqCst), 1);
            assert!(poison.abandoned.lock().unwrap().is_empty());
        }

        // 4. Late delivery with no subsequent flush before `RcotPoisonState` drops:
        //    `PendingAbandonedRcot::drop` performs a final drain & scrub before heap release.
        {
            let poison = RcotPoisonState::new();
            let scrubbed = Arc::new(AtomicUsize::new(0));
            let (tx, rx) = new_output::<TrackedSenderOut>();
            let fut = PoisonAwareRcotFuture::new(rx, poison.clone(), scrub_tracked_sender);
            drop(fut);
            tx.send(TrackedSenderOut {
                out: RCOTSenderOutput {
                    id: Default::default(),
                    keys: vec![Block::new([0xEEu8; 16])],
                },
                scrubbed: scrubbed.clone(),
            });
            assert_eq!(scrubbed.load(Ordering::SeqCst), 0);
            drop(poison);
            assert_eq!(
                scrubbed.load(Ordering::SeqCst),
                1,
                "dropping RcotPoisonState must perform a final drain-and-scrub on parked receivers"
            );
        }

        // 5. End-to-end through `BorrowedRcotSender::flush` and `BorrowedRcotReceiver::flush`:
        //    queued futures canceled while pending are parked, delivered during `flush()`, and
        //    immediately drained & scrubbed when `flush()` finishes.
        {
            #[derive(Debug)]
            struct LateMockErr;

            impl std::fmt::Display for LateMockErr {
                fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                    f.write_str("late mock error")
                }
            }

            impl std::error::Error for LateMockErr {}

            struct LateDeliveryMock {
                delta: Block,
                pending_senders: Vec<mpz_common::future::Sender<RCOTSenderOutput<Block>>>,
                pending_receivers:
                    Vec<mpz_common::future::Sender<RCOTReceiverOutput<bool, Block>>>,
            }

            impl RCOTSender<Block> for LateDeliveryMock {
                type Error = LateMockErr;
                type Future = mpz_common::future::MaybeDone<RCOTSenderOutput<Block>>;
                fn alloc(&mut self, _count: usize) -> std::result::Result<(), Self::Error> {
                    Ok(())
                }
                fn available(&self) -> usize {
                    0
                }
                fn delta(&self) -> Block {
                    self.delta
                }
                fn try_send_rcot(
                    &mut self,
                    _count: usize,
                ) -> std::result::Result<RCOTSenderOutput<Block>, Self::Error> {
                    Err(LateMockErr)
                }
                fn queue_send_rcot(
                    &mut self,
                    _count: usize,
                ) -> std::result::Result<Self::Future, Self::Error> {
                    let (tx, rx) = new_output();
                    self.pending_senders.push(tx);
                    Ok(rx)
                }
            }

            impl RCOTReceiver<bool, Block> for LateDeliveryMock {
                type Error = LateMockErr;
                type Future = mpz_common::future::MaybeDone<RCOTReceiverOutput<bool, Block>>;
                fn alloc(&mut self, _count: usize) -> std::result::Result<(), Self::Error> {
                    Ok(())
                }
                fn available(&self) -> usize {
                    0
                }
                fn try_recv_rcot(
                    &mut self,
                    _count: usize,
                ) -> std::result::Result<RCOTReceiverOutput<bool, Block>, Self::Error> {
                    Err(LateMockErr)
                }
                fn queue_recv_rcot(
                    &mut self,
                    _count: usize,
                ) -> std::result::Result<Self::Future, Self::Error> {
                    let (tx, rx) = new_output();
                    self.pending_receivers.push(tx);
                    Ok(rx)
                }
            }

            #[async_trait]
            impl Flush for LateDeliveryMock {
                type Error = LateMockErr;
                fn wants_flush(&self) -> bool {
                    !self.pending_senders.is_empty() || !self.pending_receivers.is_empty()
                }
                async fn flush(&mut self, _ctx: &mut Context) -> std::result::Result<(), Self::Error> {
                    for tx in self.pending_senders.drain(..) {
                        tx.send(RCOTSenderOutput {
                            id: Default::default(),
                            keys: vec![Block::new([0x33u8; 16]); 3],
                        });
                    }
                    for tx in self.pending_receivers.drain(..) {
                        tx.send(RCOTReceiverOutput {
                            id: Default::default(),
                            choices: vec![true, false, true],
                            msgs: vec![Block::new([0x44u8; 16]); 3],
                        });
                    }
                    Ok(())
                }
            }

            let wire = WirePair::new()?;
            let mut ctx_s = wire.p_session.new_context()?;
            let mut ctx_r = wire.v_session.new_context()?;

            let shared_poison = RcotPoisonState::new();
            let mut sender = BorrowedRcotSender::new_with_poison(
                LateDeliveryMock {
                    delta: Block::new([0x11u8; 16]),
                    pending_senders: Vec::new(),
                    pending_receivers: Vec::new(),
                },
                shared_poison.clone(),
            );
            let mut receiver = BorrowedRcotReceiver::new_with_poison(
                LateDeliveryMock {
                    delta: Block::new([0x22u8; 16]),
                    pending_senders: Vec::new(),
                    pending_receivers: Vec::new(),
                },
                shared_poison.clone(),
            );

            let fut_s = sender.queue_send_rcot(3)?;
            let fut_r = receiver.queue_recv_rcot(3)?;
            drop(fut_s);
            drop(fut_r);
            assert_eq!(shared_poison.abandoned.lock().unwrap().len(), 2);

            sender.flush(&mut ctx_s).await?;
            assert_eq!(shared_poison.abandoned.lock().unwrap().len(), 1);
            receiver.flush(&mut ctx_r).await?;
            assert!(
                shared_poison.abandoned.lock().unwrap().is_empty(),
                "BorrowedRcotSender/Receiver::flush must drain and scrub late-delivered RCOT blocks"
            );
            wire.close().await;
        }

        Ok(())
    }

    #[tokio::test]
    async fn qs1_server_state_client_key_is_zeroizing_from_allocation() -> Result<()> {
        // [L5] Compile-time proof that `Qs1ServerState::client_key` is held directly in
        // `Zeroizing<Vec<u8>>` (satisfying `ZeroizeOnDrop`) from allocation through state
        // construction, plus runtime verification across both TLS 1.3 cipher suites.
        fn assert_zeroizing_client_key(_key: &Zeroizing<Vec<u8>>) {}
        fn assert_zeroize_on_drop<T: ZeroizeOnDrop>() {}
        assert_zeroize_on_drop::<Zeroizing<Vec<u8>>>();

        // 1. AES-256-GCM-SHA384 (64-byte hybrid PQ Z)
        {
            let wire = WirePair::new()?;
            let mut ctx_p = wire.p_session.new_context()?;
            let mut ctx_v = wire.v_session.new_context()?;
            let mut ferret_p = DualFerretClient::new();
            let mut ferret_v = DualFerretServer::new();
            tokio::try_join!(
                ferret_p.prewarm_sequential(&mut ctx_p, 1_500_000, 10_000),
                ferret_v.prewarm_sequential(&mut ctx_v, 1_500_000, 10_000),
            )?;

            let z = [0x73u8; 64];
            let h_ch_sh = [0x21u8; 48];
            let h_ch_sf = [0x43u8; 48];
            let secrets = derive_all_native_secrets_384(&z, &h_ch_sh, &h_ch_sf);
            let params = HandshakeParams::Sha384 {
                h_ch_sh,
                h_ch_sf,
                expected_s_hs_traffic: secrets.s_hs_traffic,
            };
            let (qs1_p, qs1_v) = tokio::try_join!(
                Qs1ClientState::init_connection_with_suite(&mut ctx_p, &ferret_p, 64, &params),
                Qs1ServerState::init_connection_with_suite(&mut ctx_v, &ferret_v, &z, &params),
            )?;
            assert_zeroizing_client_key(&qs1_v.client_key);
            assert_eq!(qs1_v.client_key(), &secrets.client_key_0);
            assert_eq!(qs1_v.client_key_256(), Some(secrets.client_key_0));
            drop(qs1_p);
            drop(qs1_v);
            wire.close().await;
        }

        // 2. AES-128-GCM-SHA256 (32-byte Z) + early failure on mismatched `s_hs_traffic`
        {
            let wire = WirePair::new()?;
            let mut ctx_p = wire.p_session.new_context()?;
            let mut ctx_v = wire.v_session.new_context()?;
            let mut ferret_p = DualFerretClient::new();
            let mut ferret_v = DualFerretServer::new();
            tokio::try_join!(
                ferret_p.prewarm_sequential(&mut ctx_p, 1_000_000, 10_000),
                ferret_v.prewarm_sequential(&mut ctx_v, 1_000_000, 10_000),
            )?;

            let z = [0x51u8; 32];
            let h_ch_sh = [0x12u8; 32];
            let h_ch_sf = [0x34u8; 32];
            let secrets = derive_all_native_secrets(&z, &h_ch_sh, &h_ch_sf);
            let params = HandshakeParams::Sha256 {
                h_ch_sh,
                h_ch_sf,
                expected_s_hs_traffic: secrets.s_hs_traffic,
            };

            let mut ctx_p0 = wire.p_session.new_context()?;
            let mut ctx_v0 = wire.v_session.new_context()?;
            let (qs1_p0, qs1_v0) = tokio::try_join!(
                Qs1ClientState::init_connection_with_suite(&mut ctx_p0, &ferret_p, 32, &params),
                Qs1ServerState::init_connection_with_suite(&mut ctx_v0, &ferret_v, &z, &params),
            )?;
            assert_zeroizing_client_key(&qs1_v0.client_key);
            assert_eq!(qs1_v0.client_key(), &secrets.client_key_0);
            assert_eq!(qs1_v0.client_key_0(), secrets.client_key_0);
            drop(qs1_p0);
            drop(qs1_v0);

            // Poisoning `ferret_v` mid-exchange MUST abort `init_connection_with_suite` cleanly
            // without leaving an unwiped key or hanging the peer.
            let mut ctx_p1 = wire.p_session.new_context()?;
            let mut ctx_v1 = wire.v_session.new_context()?;
            let (_, v1) = wire.snapshot();
            *wire.v_poison_trigger.lock().unwrap() = Some((v1 + 64, ferret_v.poisoned.clone()));
            let res = tokio::try_join!(
                Qs1ClientState::init_connection_with_suite(&mut ctx_p1, &ferret_p, 32, &params),
                Qs1ServerState::init_connection_with_suite(&mut ctx_v1, &ferret_v, &z, &params),
            );
            assert!(res.is_err(), "mid-init poisoned server pool must fail closed");
            assert!(ferret_v.is_poisoned());
            wire.close().await;
        }

        Ok(())
    }

    #[test]
    fn rcot_poison_state_concurrent_drain_is_serialized_and_never_misses_ready_output() {
        use std::sync::atomic::AtomicUsize;

        // [M2] Reproduce the exact concurrent drain race:
        // Entry 0 is a pending RCOT output; Entry 1 pauses Thread 1 inside `drain_abandoned_outputs`
        // AFTER Thread 1 already polled Entry 0 as Pending. While Thread 1 is paused, Thread 2
        // delivers Entry 0's RCOT blocks and calls `drain_abandoned_outputs()`.
        // Because `drain_abandoned_outputs()` serializes the entire sweep under the `abandoned`
        // mutex, Thread 2 waits for Thread 1 to finish and immediately scrubs Entry 0 instead of
        // observing a transiently empty registry.
        struct TrackedOut {
            out: RCOTSenderOutput<Block>,
            scrubbed: Arc<AtomicUsize>,
        }
        fn scrub_tracked(t: &mut TrackedOut) {
            scrub_rcot_sender_output(&mut t.out);
            t.scrubbed.fetch_add(1, Ordering::SeqCst);
        }

        struct PauseOnFirstPollEntry {
            entered_tx: Option<std::sync::mpsc::Sender<()>>,
            pause_ms: u64,
        }
        impl AbandonedRcotEntry for PauseOnFirstPollEntry {
            fn poll_and_scrub(&mut self) -> AbandonedPoll {
                if let Some(tx) = self.entered_tx.take() {
                    let _ = tx.send(());
                    std::thread::sleep(std::time::Duration::from_millis(self.pause_ms));
                }
                AbandonedPoll::Pending
            }
        }

        let poison = RcotPoisonState::new();
        let scrubbed = Arc::new(AtomicUsize::new(0));
        let (tx, rx) = new_output::<TrackedOut>();
        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();

        // Park Entry 0 (target RCOT receiver) followed by Entry 1 (synchronization barrier).
        poison.park_abandoned_output(Box::new(PendingAbandonedRcot {
            inner: Some(rx),
            scrub: scrub_tracked,
            _marker: PhantomData,
        }));
        poison.park_abandoned_output(Box::new(PauseOnFirstPollEntry {
            entered_tx: Some(entered_tx),
            pause_ms: 40,
        }));
        assert_eq!(poison.abandoned.lock().unwrap().len(), 2);

        let poison_t1 = poison.clone();
        let t1 = std::thread::spawn(move || {
            poison_t1.drain_abandoned_outputs();
        });

        // Wait until Thread 1 has already polled Entry 0 as `Pending` and entered Entry 1.
        entered_rx.recv().unwrap();

        // Thread 2 delivers Entry 0's payload and immediately calls `drain_abandoned_outputs()`.
        tx.send(TrackedOut {
            out: RCOTSenderOutput {
                id: Default::default(),
                keys: vec![Block::new([0xABu8; 16]); 4],
            },
            scrubbed: scrubbed.clone(),
        });
        poison.drain_abandoned_outputs();
        t1.join().unwrap();

        assert_eq!(
            scrubbed.load(Ordering::SeqCst),
            1,
            "concurrent flush drain MUST NOT miss Entry 0 that became ready during another drain"
        );
        assert_eq!(
            poison.abandoned.lock().unwrap().len(),
            1,
            "only the permanently pending barrier entry should remain"
        );
    }

    #[test]
    fn rcot_poison_state_park_abandoned_output_is_o1_per_registration() {
        use std::sync::atomic::AtomicUsize;

        // [L2] Parking N pending receivers must NOT rescan previously parked entries (O(1) per
        // drop instead of O(N^2) across batch cancellation).
        struct CountingEntry {
            polls: Arc<AtomicUsize>,
            ready_at_poll: Option<usize>,
        }
        impl AbandonedRcotEntry for CountingEntry {
            fn poll_and_scrub(&mut self) -> AbandonedPoll {
                let n = self.polls.fetch_add(1, Ordering::SeqCst) + 1;
                if self.ready_at_poll == Some(n) {
                    AbandonedPoll::Drained
                } else {
                    AbandonedPoll::Pending
                }
            }
        }

        const N: usize = 64;
        let poison = RcotPoisonState::new();
        let mut counters = Vec::with_capacity(N);
        for _ in 0..N {
            let polls = Arc::new(AtomicUsize::new(0));
            counters.push(polls.clone());
            poison.park_abandoned_output(Box::new(CountingEntry {
                polls,
                ready_at_poll: None,
            }));
        }

        assert_eq!(poison.abandoned.lock().unwrap().len(), N);
        // Each parked entry was polled ONLY during its own registration (fast path + lock
        // re-check = 2 polls), NEVER rescanned when subsequent entries were parked.
        for (idx, c) in counters.iter().enumerate() {
            assert_eq!(
                c.load(Ordering::SeqCst),
                2,
                "entry {idx} must be polled only for its own park (O(1)), not rescanned"
            );
        }

        // An entry that becomes ready between the unlocked fast path and the locked re-check is
        // scrubbed immediately and NOT pushed into the registry.
        let racing_polls = Arc::new(AtomicUsize::new(0));
        poison.park_abandoned_output(Box::new(CountingEntry {
            polls: racing_polls.clone(),
            ready_at_poll: Some(2),
        }));
        assert_eq!(racing_polls.load(Ordering::SeqCst), 2);
        assert_eq!(poison.abandoned.lock().unwrap().len(), N);

        // Full sweep via `drain_abandoned_outputs()` polls every parked entry once.
        poison.drain_abandoned_outputs();
        for (idx, c) in counters.iter().enumerate() {
            assert_eq!(
                c.load(Ordering::SeqCst),
                3,
                "drain_abandoned_outputs must poll entry {idx} exactly once"
            );
        }
    }

    #[test]
    fn zeroize_decode_future_wipes_packed_bitvec_on_conversion_and_cancellation() {
        // [M4] Verify `ZeroizingBitVec` bit-to-byte conversion matches LSB0 order, wipes its
        // backing `u32` words cleanly, rejects bit/byte mismatches, and `ZeroizeDecodeFuture`
        // handles both exact-array decoding (`s_hs_traffic` 32B/48B) and drop-on-cancellation.
        fn bytes_to_lsb0_bitvec(data: &[u8]) -> BitVec {
            let mut bv = BitVec::with_capacity(data.len() * 8);
            for &byte in data {
                for bit_idx in 0..8 {
                    bv.push(((byte >> bit_idx) & 1) != 0);
                }
            }
            bv
        }

        // 1. 48-byte SHA-384 and 32-byte SHA-256 `s_hs_traffic` raw decode round-trips.
        let s_hs_48: [u8; 48] = std::array::from_fn(|i| (i as u8).wrapping_mul(7) ^ 0x5A);
        let (raw48, mut op48) =
            DecodeFuture::<BitVec>::new(Slice::from_range_unchecked(0..48 * 8));
        op48.send(bytes_to_lsb0_bitvec(&s_hs_48)).unwrap();
        let mut fut48 = ZeroizeDecodeFuture::new(raw48);
        let decoded48 = fut48.try_recv_array::<48>("test s_hs_48").unwrap();
        assert_eq!(*decoded48, s_hs_48);

        let s_hs_32: [u8; 32] = std::array::from_fn(|i| (i as u8).wrapping_mul(13) ^ 0xC3);
        let (raw32, mut op32) =
            DecodeFuture::<BitVec>::new(Slice::from_range_unchecked(0..32 * 8));
        op32.send(bytes_to_lsb0_bitvec(&s_hs_32)).unwrap();
        let mut fut32 = ZeroizeDecodeFuture::new(raw32);
        let decoded32 = fut32.try_recv_array::<32>("test s_hs_32").unwrap();
        assert_eq!(*decoded32, s_hs_32);

        // 2. Non-byte-aligned and wrong-length raw `BitVec`s fail closed cleanly.
        let mut odd_bits = BitVec::new();
        odd_bits.push(true);
        odd_bits.push(false);
        odd_bits.push(true);
        let odd_zbv = ZeroizingBitVec(odd_bits);
        assert!(odd_zbv.to_zeroizing_padded_block(1, "odd").is_err());
        assert!(odd_zbv.to_zeroizing_array::<1>("odd").is_err());

        // 3. `ZeroizingBitVec::zeroize()` overwrites every backing `u32` word in place.
        let mut zbv = ZeroizingBitVec(bytes_to_lsb0_bitvec(&s_hs_48));
        assert!(zbv.0.as_raw_slice().iter().any(|&w| w != 0));
        zbv.0.as_raw_mut_slice().zeroize();
        assert!(zbv.0.as_raw_slice().iter().all(|&w| w == 0));
        drop(zbv);

        // 4. Dropping a ready `ZeroizeDecodeFuture` without consuming drains and scrubs the
        //    buffered `BitVec` inside `Drop` (`needs_drop` is true).
        assert!(std::mem::needs_drop::<ZeroizeDecodeFuture>());
        let (raw_cancel, mut op_cancel) =
            DecodeFuture::<BitVec>::new(Slice::from_range_unchecked(0..32 * 8));
        op_cancel.send(bytes_to_lsb0_bitvec(&s_hs_32)).unwrap();
        let fut_cancel = ZeroizeDecodeFuture::new(raw_cancel);
        drop(fut_cancel);
    }

    #[tokio::test]
    async fn qs1_server_init_connection_future_guards_z_before_first_poll() -> Result<()> {
        // [L3] `Qs1ServerState::init_connection` wraps `z` in `Zeroizing<[u8; 32]>` synchronously
        // BEFORE constructing the returned `Send` future so even dropping the future before its
        // first poll runs `Zeroizing`'s destructor.
        fn assert_send_and_needs_drop<F: Future + Send>(_: &F) {
            assert!(
                std::mem::needs_drop::<F>(),
                "init_connection future must run Zeroizing drop even when dropped unpolled"
            );
        }

        let wire = WirePair::new()?;
        let mut ctx_p = wire.p_session.new_context()?;
        let mut ctx_v = wire.v_session.new_context()?;
        let mut ferret_p = DualFerretClient::new();
        let mut ferret_v = DualFerretServer::new();
        tokio::try_join!(
            ferret_p.prewarm_sequential(&mut ctx_p, 1_000_000, 10_000),
            ferret_v.prewarm_sequential(&mut ctx_v, 1_000_000, 10_000),
        )?;

        let z = [0x6Bu8; 32];
        let h_ch_sh = [0x11u8; 32];
        let h_ch_sf = [0x22u8; 32];
        let secrets = derive_all_native_secrets(&z, &h_ch_sh, &h_ch_sf);

        // 1. Construct the compatibility `init_connection` future and drop it BEFORE first poll.
        //    Open a matching unused client context so `tlsn-mux` stream IDs remain in lockstep.
        {
            let _ctx_p_unused = wire.p_session.new_context()?;
            let mut ctx_unpolled = wire.v_session.new_context()?;
            let unpolled_fut = Qs1ServerState::init_connection(
                &ferret_v,
                &mut ctx_unpolled,
                z,
                h_ch_sh,
                h_ch_sf,
                secrets.s_hs_traffic,
            );
            assert_send_and_needs_drop(&unpolled_fut);
            drop(unpolled_fut);
        }

        // 2. Pool remains healthy and normal `init_connection` succeeds end-to-end.
        let mut ctx_p0 = wire.p_session.new_context()?;
        let mut ctx_v0 = wire.v_session.new_context()?;
        let (qs1_p, qs1_v) = tokio::try_join!(
            Qs1ClientState::init_connection(
                &ferret_p,
                &mut ctx_p0,
                h_ch_sh,
                h_ch_sf,
                secrets.s_hs_traffic,
            ),
            Qs1ServerState::init_connection(
                &ferret_v,
                &mut ctx_v0,
                z,
                h_ch_sh,
                h_ch_sf,
                secrets.s_hs_traffic,
            ),
        )?;
        assert_eq!(qs1_v.client_key_0(), secrets.client_key_0);
        assert_eq!(qs1_v.client_iv_0(), secrets.client_iv_0);
        drop(qs1_p);
        drop(qs1_v);
        wire.close().await;
        Ok(())
    }

    #[test]
    fn alloc_pub_secret_array_assigns_public_inputs_by_ref_on_prover_and_verifier() {
        let keystream = Zeroizing::new([
            0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF, 0xFE, 0xDC, 0xBA, 0x98, 0x76, 0x54,
            0x32, 0x10,
        ]);

        // 1. ZkProver (QS-2 client role) via `&mut dyn Vm<Binary>`.
        let ferret_p = DualFerretClient::new();
        let mut prover_vm = ZkProver::new(Default::default(), ferret_p.qs2_receiver.clone());
        let prover_ref = alloc_pub_secret_array(&mut prover_vm, &keystream).unwrap();
        assert_eq!(prover_vm.get(prover_ref).unwrap(), Some(*keystream));

        // 2. ZkVerifier (QS-2 server role) via `&mut dyn Vm<Binary>`.
        let ferret_v = DualFerretServer::new();
        let mut verifier_vm = ZkVerifier::new(
            Default::default(),
            ferret_v.delta_v,
            ferret_v.qs2_sender.clone(),
        );
        let verifier_ref = alloc_pub_secret_array(&mut verifier_vm, &keystream).unwrap();
        assert_eq!(verifier_vm.get(verifier_ref).unwrap(), Some(*keystream));
    }

    #[test]
    fn secret_macs_eq_16_verifies_constant_time_without_leaking_secret_bytes_on_panic() {
        let expected: [u8; 16] = [
            0xDE, 0xAD, 0xBE, 0xEF, 0xCA, 0xFE, 0xBA, 0xBE, 0x13, 0x37, 0x42, 0x99, 0x71, 0x82,
            0x93, 0xA4,
        ];
        let mut wrong = expected;
        wrong[7] ^= 0x01;

        let make_macs = |bytes: &[u8; 16]| -> Vec<Mac> {
            let mut macs = Vec::with_capacity(128);
            for &b in bytes {
                for bit in 0..8 {
                    let ptr = ((b >> bit) & 1) != 0;
                    let mut blk = Block::ZERO;
                    blk.set_lsb(ptr);
                    macs.push(Mac::from(blk));
                }
            }
            macs
        };

        let matching_macs = make_macs(&expected);
        assert!(secret_macs_eq_16(&matching_macs, &expected));

        let mismatched_macs = make_macs(&wrong);
        assert!(!secret_macs_eq_16(&mismatched_macs, &expected));

        // Verify a panic using the fixed-message pattern never includes any secret byte values.
        let fixed_msg = "QS-1 server MAC pointer bits mismatch (H)";
        let panic_res = std::panic::catch_unwind(|| {
            assert!(secret_macs_eq_16(&mismatched_macs, &expected), "{fixed_msg}");
        });
        let payload = panic_res.expect_err("mismatched secret MACs must trigger assertion");
        let msg = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
            .expect("string panic payload");
        assert_eq!(msg, fixed_msg);
        assert!(!msg.contains("222")); // 0xDE decimal
        assert!(!msg.contains("173")); // 0xAD decimal
        assert!(!msg.contains("de"));
    }
}
