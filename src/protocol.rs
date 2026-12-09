//! Post-Quantum Persistent Wire Protocol, Live SSE Streaming Relay, Verifier Daemon,
//! Dual-PQ Receipt Signing/Verification, Close-Time Anti-Body-Tamper Audit, and Local Self-Bench
//! for `noldor` (NSA CNSA 2.0 + Hybrid Post-Quantum TLS 1.3 Attestation).

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    fmt, io,
    net::SocketAddr,
    path::{Path, PathBuf},
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    task::{Context as TaskContext, Poll, Waker},
    time::{Duration, Instant},
};

use anyhow::{Context as AnyhowContext, Result, anyhow, bail};
use futures::{AsyncReadExt as _, AsyncWriteExt as _};
use mpz_common::{
    Context as MpzContext, Session as MpzSession, ThreadPool, ThreadPoolBuildError, io::Io,
    mux::Mux,
};
use pin_project_lite::pin_project;
use ring::rand::{SecureRandom as _, SystemRandom};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest as _, Sha256, Sha384};
use tlsn_mux::{Connection as MuxConnection, Handle as MuxHandleInner, Stream as MuxStream};
use tokio::{
    io::{AsyncRead, AsyncReadExt as _, AsyncWrite, AsyncWriteExt as _, ReadBuf},
    net::{TcpListener, TcpStream},
    sync::Mutex as AsyncMutex,
    time::{timeout, timeout_at},
};
use tokio_util::compat::TokioAsyncReadCompatExt;
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::{
    http::{
        HttpResponseStreamTracker, SplitRequest, decode_body_delta, encode_body_delta,
        parse_and_split_http_request, parse_request_model_and_summary, read_http_request,
        redact_headers_for_receipt, scan_for_secret_leaks, verifier_validate_record0_layout,
        zstd_decode_bounded,
    },
    jwt_nullifier::{
        JwtClaimKey, JwtNullifierSpec, TaskNullifierRegistry, compute_ram_nullifier_sha384,
        derive_nullifier_salt, finalize_qs2_nullifier_sha384, locate_jwt_nullifier_spec,
        locate_jwt_nullifier_spec_with_key, validate_jwt_nullifier_spec,
    },
    policy::{
        ExtractedRequestPolicyInfo, ModelPolicy, extract_request_model_and_effort_for_endpoint,
        extract_response_model_and_effort, parse_json_value_no_duplicate_keys,
    },
    pq::{
        EphemeralX25519MlKem768, GROUP_X25519_MLKEM768, PqDualKeypair, PqDualSignature,
        PqDualVerifyingKey, X25519_MLKEM768_CLIENT_SHARE_LEN, client_connect_pq_authenticated,
        encapsulate_x25519_mlkem768_for_test, server_accept_pq_authenticated,
    },
    sandbox::PiiAuditReport,
    tls13::{
        CIPHER_TLS_AES_128_GCM_SHA256, CIPHER_TLS_AES_256_GCM_SHA384, CONTENT_ALERT,
        CONTENT_APPLICATION_DATA, CONTENT_CHANGE_CIPHER_SPEC, CONTENT_HANDSHAKE,
        EphemeralX25519, GROUP_X25519, HS_CLIENT_HELLO, HS_ENCRYPTED_EXTENSIONS, HS_FINISHED,
        HS_KEY_UPDATE, HS_NEW_SESSION_TICKET, HS_SERVER_HELLO, MAX_TLS_PLAINTEXT, RawRecord,
        build_client_finished_record, build_client_finished_record_384,
        build_client_hello_pq_cnsa2, decrypt_and_verify_server_handshake,
        decrypt_and_verify_server_handshake_384, decrypt_tls13_record, decrypt_tls13_record_256,
        derive_all_native_secrets_384, derive_all_native_secrets_z, derive_handshake_secrets_384,
        derive_handshake_secrets_z, derive_key_iv, derive_key_iv_256, derive_next_app_secret,
        derive_next_app_secret_384, encrypt_tls13_record, encrypt_tls13_record_256,
        has_complete_finished, hkdf_expand_label, hkdf_expand_label_384, hmac_sha256_native,
        hmac_sha384_native, parse_handshake_messages, parse_server_hello_checked, sha256_bytes,
        sha384_bytes, validate_app_record_bounds,
    },
    types::{BodyPayload, Record0Layout, WireMetrics},
    ws::{
        CodexWsTurnTracker, MAX_WS_FRAME_BYTES, ValidatedWsUpgrade, Ws101Response, WsMessage,
        WsOpcode, WsStreamDecoder, encode_ws_message, is_codex_ws_turn_request,
        parse_and_verify_ws_101, validate_ws_upgrade_layout,
    },
    zk_engine::{
        DualFerretClient, DualFerretServer, HandshakeParams, Qs1ClientState, Qs1ServerState,
    },
};

/// Wire protocol version exchanged in `DaemonHello`.
pub const DAEMON_PROTOCOL_VERSION: u32 = 1;

/// Receipt protocol identifier.
pub const RECEIPT_PROTOCOL_ID: &str = "noldor-cnsa2-v1";

/// Maximum framed bincode control message size (32 MiB).
const MAX_CTRL_MSG_BYTES: usize = 32 << 20;

/// Maximum plaintext buffered on Verifier in `commit_before_decrypt` mode (31 MiB).
const MAX_COMMIT_BEFORE_DECRYPT_BYTES: usize = MAX_CTRL_MSG_BYTES - (1 << 20);

/// Default anti-Sybil nullifier derivation epoch label.
const DEFAULT_NULLIFIER_EPOCH: &str = "default-epoch-v1";

/// Maximum bounded zstd decompressed body size (64 MiB).
const MAX_BODY_BYTES: usize = 64 << 20;

/// Maximum allowed Ferret RCOT pre-warm request for QS-1.
const MAX_PREWARM_QS1_COTS: usize = 4_000_000;

/// Maximum allowed Ferret RCOT pre-warm request for QS-2 + MASCOT OLE.
const MAX_PREWARM_QS2_COTS: usize = 500_000;

/// Maximum concurrent pending TLS handshakes per Verifier daemon link.
const MAX_PENDING_HANDSHAKES: usize = 4;

/// Maximum concurrent active TLS sessions per Verifier daemon link.
const MAX_ACTIVE_SESSIONS: usize = 8;

/// Maximum buffered post-handshake TLS handshake bytes per session (64 KiB).
const MAX_POST_HS_BUF_BYTES: usize = 64 * 1024;

/// Maximum cumulative raw server TLS ciphertext bytes retained per connection for close-time audit (64 MiB).
const MAX_SERVER_AUDIT_LOG_BYTES: usize = 64 << 20;

/// TLS 1.3 handshake type for post-handshake `CertificateRequest` (RFC 8446 §4.3.2 / §4.6.2).
const HS_CERTIFICATE_REQUEST: u8 = 13;

/// Default Ferret RCOT pre-warm target for QS-1 (covers 22-SHA384 init + multiple turns in 1 LPN batch).
pub const DEFAULT_PREWARM_QS1_COTS: usize = 2_000_000;

/// Default Ferret RCOT pre-warm target for QS-2 + MASCOT OLE.
pub const DEFAULT_PREWARM_QS2_COTS: usize = 100_000;

/// Default upstream TLS read timeout per record (accommodates long LLM reasoning pauses).
const UPSTREAM_RECORD_TIMEOUT: Duration = Duration::from_secs(180);

/// Timeout for the initial 1-RTT PQ transport handshake between Relay and Verifier.
const PQ_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(30);

/// Timeout for reading an expected control message during an active handshake/turn.
const CTRL_READ_TIMEOUT: Duration = Duration::from_secs(240);

/// Idle timeout for waiting on the next top-level command on a persistent daemon link.
const IDLE_CTRL_READ_TIMEOUT: Duration = Duration::from_secs(600);

/// ML-DSA-87 domain separation context for pre-send fast-body commitment signatures.
const FAST_BODY_COMMIT_SIG_CTX: &[u8] = b"noldor/fast-body-commit/v1";

/// ML-DSA-87 domain separation context for close-time `Z` audit disclosure signatures.
const CLOSE_AUDIT_SIG_CTX: &[u8] = b"noldor/close-audit/v1";

/// Coarse static reason codes sent by Relay in `AbortOpen` / `AbortTurn` so local OS/DNS/socket
/// diagnostics never leak to an untrusted Verifier.
const ABORT_REASON_UPSTREAM_CONNECT_FAILED: &str = "upstream_connect_failed";
const ABORT_REASON_UPSTREAM_TIMEOUT: &str = "upstream_timeout";
const ABORT_REASON_UPSTREAM_IO_ERROR: &str = "upstream_io_error";
const ABORT_REASON_RESPONSE_PARSE_FAILED: &str = "response_parse_failed";
#[allow(dead_code)]
const ABORT_REASON_CLIENT_ABORTED: &str = "client_aborted";
const ABORT_REASON_LOCAL_PROTOCOL_ERROR: &str = "local_protocol_error";

// ============================================================================
// 1. CountingStream & WireCounter (exact TCP-level P->V / V->P byte accounting)
// ============================================================================

/// Shared atomic byte counters for measuring exact Relay <-> Verifier wire traffic.
#[derive(Debug, Clone, Default)]
pub struct WireCounter {
    pub bytes_written: Arc<AtomicUsize>,
    pub bytes_read: Arc<AtomicUsize>,
}

impl WireCounter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `(up_bytes, down_bytes)` measured on the underlying TCP socket.
    pub fn snapshot(&self) -> (usize, usize) {
        (
            self.bytes_written.load(Ordering::Relaxed),
            self.bytes_read.load(Ordering::Relaxed),
        )
    }

    /// Returns `(delta_up, delta_down)` since `before`.
    pub fn delta(&self, before: (usize, usize)) -> (usize, usize) {
        let now = self.snapshot();
        (
            now.0.saturating_sub(before.0),
            now.1.saturating_sub(before.1),
        )
    }
}

pin_project! {
    /// Transparent `AsyncRead + AsyncWrite` wrapper counting exact bytes transferred on the wire.
    #[derive(Debug)]
    pub struct CountingStream<S> {
        #[pin]
        inner: S,
        counter: WireCounter,
    }
}

impl<S> CountingStream<S> {
    pub fn new(inner: S, counter: WireCounter) -> Self {
        Self { inner, counter }
    }
}

impl<S: AsyncRead> AsyncRead for CountingStream<S> {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let before = buf.filled().len();
        let this = self.project();
        let res = this.inner.poll_read(cx, buf);
        if let Poll::Ready(Ok(())) = &res {
            let n = buf.filled().len() - before;
            this.counter.bytes_read.fetch_add(n, Ordering::Relaxed);
        }
        res
    }
}

impl<S: AsyncWrite> AsyncWrite for CountingStream<S> {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let this = self.project();
        let res = this.inner.poll_write(cx, buf);
        if let Poll::Ready(Ok(n)) = &res {
            this.counter.bytes_written.fetch_add(*n, Ordering::Relaxed);
        }
        res
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        self.project().inner.poll_flush(cx)
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        self.project().inner.poll_shutdown(cx)
    }
}

/// Process peak resident set size in MB (SI MB, matching `attest-tls13`).
pub fn peak_rss_mb() -> f64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    if cfg!(target_os = "macos") {
        ru.ru_maxrss as f64 / 1e6
    } else {
        ru.ru_maxrss as f64 / 1e3
    }
}

// ============================================================================
// 2. Standard RFC 4648 Base64 codec (no extra dependency needed)
// ============================================================================

pub fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = Vec::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0usize;
    while i + 3 <= input.len() {
        let n = ((input[i] as u32) << 16)
            | ((input[i + 1] as u32) << 8)
            | (input[i + 2] as u32);
        out.push(TABLE[((n >> 18) & 0x3f) as usize]);
        out.push(TABLE[((n >> 12) & 0x3f) as usize]);
        out.push(TABLE[((n >> 6) & 0x3f) as usize]);
        out.push(TABLE[(n & 0x3f) as usize]);
        i += 3;
    }
    let rem = input.len() - i;
    if rem == 1 {
        let n = (input[i] as u32) << 16;
        out.push(TABLE[((n >> 18) & 0x3f) as usize]);
        out.push(TABLE[((n >> 12) & 0x3f) as usize]);
        out.push(b'=');
        out.push(b'=');
    } else if rem == 2 {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8);
        out.push(TABLE[((n >> 18) & 0x3f) as usize]);
        out.push(TABLE[((n >> 12) & 0x3f) as usize]);
        out.push(TABLE[((n >> 6) & 0x3f) as usize]);
        out.push(b'=');
    }
    String::from_utf8(out).expect("base64 output is ASCII")
}

pub fn base64_decode(input: &str) -> Result<Vec<u8>> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }

    let cleaned: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if cleaned.is_empty() {
        return Ok(Vec::new());
    }
    if cleaned.len() % 4 != 0 {
        bail!("invalid base64 length {}", cleaned.len());
    }

    let mut out = Vec::with_capacity((cleaned.len() / 4) * 3);
    let chunks = cleaned.chunks_exact(4);
    let total_chunks = chunks.len();
    for (idx, chunk) in chunks.enumerate() {
        let is_last = idx + 1 == total_chunks;
        let a = val(chunk[0]).ok_or_else(|| anyhow!("invalid base64 byte {}", chunk[0]))?;
        let b = val(chunk[1]).ok_or_else(|| anyhow!("invalid base64 byte {}", chunk[1]))?;

        if chunk[2] == b'=' {
            if !is_last || chunk[3] != b'=' {
                bail!("invalid base64 padding");
            }
            out.push((a << 2) | (b >> 4));
        } else if chunk[3] == b'=' {
            if !is_last {
                bail!("invalid base64 padding");
            }
            let c = val(chunk[2]).ok_or_else(|| anyhow!("invalid base64 byte {}", chunk[2]))?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
        } else {
            let c = val(chunk[2]).ok_or_else(|| anyhow!("invalid base64 byte {}", chunk[2]))?;
            let d = val(chunk[3]).ok_or_else(|| anyhow!("invalid base64 byte {}", chunk[3]))?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
            out.push((c << 6) | d);
        }
    }
    Ok(out)
}

// ============================================================================
// 3. Multiplexed `tlsn_mux` + `mpz_common::Session` Plumbing
// ============================================================================

struct MuxWrapper {
    handle: MuxHandleInner,
}

impl std::fmt::Debug for MuxWrapper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MuxWrapper").finish_non_exhaustive()
    }
}

impl Mux for MuxWrapper {
    fn open(&self, id: &[u8]) -> std::result::Result<Io, io::Error> {
        let stream = self.handle.new_stream(id).map_err(io::Error::other)?;
        Ok(Io::from_io(stream))
    }
}

struct MuxDriver {
    should_close: Arc<AtomicBool>,
    waker: Arc<Mutex<Option<Waker>>>,
    task: Option<tokio::task::JoinHandle<()>>,
}

impl MuxDriver {
    async fn close(mut self) {
        self.should_close.store(true, Ordering::Release);
        if let Ok(mut guard) = self.waker.lock() {
            if let Some(w) = guard.take() {
                w.wake();
            }
        }
        if let Some(task) = self.task.take() {
            let _ = task.await;
        }
    }
}

impl Drop for MuxDriver {
    fn drop(&mut self) {
        self.should_close.store(true, Ordering::Release);
        if let Ok(mut guard) = self.waker.lock() {
            if let Some(w) = guard.take() {
                w.wake();
            }
        }
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

fn spawn_mux<S: AsyncRead + AsyncWrite + Send + Unpin + 'static>(
    stream: S,
) -> Result<(MuxHandleInner, MuxDriver)> {
    let mut conn = MuxConnection::new(stream.compat(), Default::default());
    let handle = conn.handle()?;
    let should_close = Arc::new(AtomicBool::new(false));
    let waker: Arc<Mutex<Option<Waker>>> = Arc::new(Mutex::new(None));
    let sc = should_close.clone();
    let wk = waker.clone();
    let task = tokio::spawn(async move {
        let _ = futures::future::poll_fn(|cx: &mut TaskContext<'_>| {
            if let Ok(mut guard) = wk.lock() {
                *guard = Some(cx.waker().clone());
            }
            if sc.load(Ordering::Acquire) {
                conn.close();
            }
            conn.poll(cx)
        })
        .await;
    });
    Ok((
        handle,
        MuxDriver {
            should_close,
            waker,
            task: Some(task),
        },
    ))
}

fn build_mpz_session(handle: MuxHandleInner) -> MpzSession {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);
    match ThreadPool::builder().num_threads(cores).build_global() {
        Ok(()) | Err(ThreadPoolBuildError::AlreadyInitialized) => {}
        Err(e) => panic!("failed to initialize mpz global ThreadPool: {e}"),
    }
    MpzSession::builder()
        .pool(ThreadPool::global())
        .build(MuxWrapper { handle })
        .expect("mpz session should build")
}

async fn send_ctrl<W: futures::AsyncWrite + Unpin, T: Serialize>(w: &mut W, msg: &T) -> Result<()> {
    let data = bincode::serialize(msg)?;
    if data.len() > MAX_CTRL_MSG_BYTES {
        bail!(
            "outbound control message too large: {} B (max {MAX_CTRL_MSG_BYTES} B)",
            data.len()
        );
    }
    let len = u32::try_from(data.len()).context("control message exceeds u32::MAX")?;
    w.write_all(&len.to_be_bytes()).await?;
    w.write_all(&data).await?;
    w.flush().await?;
    Ok(())
}

async fn read_exact_chunked<R: futures::AsyncRead + Unpin>(
    r: &mut R,
    len: usize,
) -> Result<Vec<u8>> {
    const CHUNK_BYTES: usize = 64 * 1024;
    let mut buf = Vec::with_capacity(len.min(CHUNK_BYTES));
    while buf.len() < len {
        let remaining = len - buf.len();
        let step = remaining.min(CHUNK_BYTES);
        let old_len = buf.len();
        buf.resize(old_len + step, 0);
        let n = r.read(&mut buf[old_len..]).await?;
        buf.truncate(old_len + n);
        if n == 0 {
            bail!(
                "unexpected EOF while reading control message ({} / {len} bytes received)",
                buf.len()
            );
        }
    }
    Ok(buf)
}

async fn recv_ctrl_with_timeout<R: futures::AsyncRead + Unpin, T: for<'de> Deserialize<'de>>(
    r: &mut R,
    dur: Duration,
) -> Result<T> {
    timeout(dur, async {
        let mut len_buf = [0u8; 4];
        r.read_exact(&mut len_buf).await?;
        let len = u32::from_be_bytes(len_buf) as usize;
        if len > MAX_CTRL_MSG_BYTES {
            bail!("control message too large: {len} B (max {MAX_CTRL_MSG_BYTES} B)");
        }
        let buf = read_exact_chunked(r, len).await?;
        Ok(bincode::deserialize(&buf)?)
    })
    .await
    .map_err(|_| anyhow!("timeout waiting for control message ({}s)", dur.as_secs()))?
}

async fn recv_ctrl<R: futures::AsyncRead + Unpin, T: for<'de> Deserialize<'de>>(
    r: &mut R,
) -> Result<T> {
    recv_ctrl_with_timeout(r, CTRL_READ_TIMEOUT).await
}

async fn recv_ctrl_opt_with_timeout<R: futures::AsyncRead + Unpin, T: for<'de> Deserialize<'de>>(
    r: &mut R,
    dur: Duration,
) -> Result<Option<T>> {
    timeout(dur, async {
        let mut len_buf = [0u8; 4];
        let first = r.read(&mut len_buf[..1]).await?;
        if first == 0 {
            return Ok(None);
        }
        r.read_exact(&mut len_buf[1..]).await?;
        let len = u32::from_be_bytes(len_buf) as usize;
        if len > MAX_CTRL_MSG_BYTES {
            bail!("control message too large: {len} B (max {MAX_CTRL_MSG_BYTES} B)");
        }
        let buf = read_exact_chunked(r, len).await?;
        Ok(Some(bincode::deserialize(&buf)?))
    })
    .await
    .map_err(|_| anyhow!("timeout waiting for control message ({}s)", dur.as_secs()))?
}

async fn read_tls_record_opt<R: AsyncRead + Unpin>(r: &mut R) -> Result<Option<RawRecord>> {
    let mut hdr = [0u8; 5];
    let n = r.read(&mut hdr[..1]).await?;
    if n == 0 {
        return Ok(None);
    }
    r.read_exact(&mut hdr[1..]).await?;
    let len = u16::from_be_bytes([hdr[3], hdr[4]]) as usize;
    if len > MAX_TLS_PLAINTEXT + 256 + 16 {
        bail!("TLS record too large: {len} bytes");
    }
    let mut payload = vec![0u8; len];
    r.read_exact(&mut payload).await?;
    Ok(Some(RawRecord {
        typ: hdr[0],
        version: [hdr[1], hdr[2]],
        payload,
    }))
}

fn fill_os_random(buf: &mut [u8]) -> Result<()> {
    SystemRandom::new()
        .fill(buf)
        .map_err(|_| anyhow!("OS CSPRNG fill failed"))
}

// ============================================================================
// 4. Receipt, Verification, Chain Check, Audit, and Metrics Structures
// ============================================================================

/// Canonical CNSA 2.0 + Dual-PQ attestation receipt payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoldorReceipt {
    pub protocol: String,
    pub timestamp_utc: String,
    pub host: String,
    pub tls_version: String,
    pub cipher_suite: String,
    pub key_exchange_group: String,
    pub base_ot: String,
    pub signature_scheme: String,
    pub request_line: String,
    pub request_headers_masked: String,
    pub record0_masked_sha384: String,
    pub secret_header_names: Vec<String>,
    pub request_body_sha384: String,
    pub request_body_bytes: usize,
    pub request_model: Option<String>,
    pub request_prompt_preview: String,
    pub request_body_encoding: String,
    pub request_body_zstd_b64: String,
    pub body_commit_sha384: String,
    pub strict_body_zk: bool,
    pub response_status: String,
    pub response_status_code: u16,
    pub response_headers_redacted: Vec<(String, String)>,
    pub response_body_sha384: String,
    pub response_body_bytes: usize,
    pub response_model: Option<String>,
    pub response_text_preview: String,
    pub response_body_zstd_b64: String,
    pub server_cert_leaf_sha384: String,
    pub turn_index: u64,
    pub conn_id: u64,
    pub reused_tls_connection: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub account_nullifier_sha384: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nullifier_source: Option<String>,
    #[serde(default)]
    pub commit_before_decrypt: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_reasoning_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_reasoning_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noldor_version: Option<String>,
}

/// Receipt signed with BOTH `ML-DSA-87` (FIPS 204) AND `SLH-DSA-SHA2-256f` (FIPS 205).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedReceipt {
    pub payload: NoldorReceipt,
    pub verifier_pubkey: PqDualVerifyingKey,
    pub signature: PqDualSignature,
}

/// Decoded and verified receipt contents returned by [`SignedReceipt::verify`].
#[derive(Debug, Clone)]
pub struct VerifiedReceiptData {
    pub request_body: Vec<u8>,
    pub response_body: Vec<u8>,
    pub verifier_fingerprint_sha384: String,
}

impl SignedReceipt {
    /// Produces the deterministic canonical JSON bytes signed by `PqDualKeypair`.
    pub fn canonical_payload_bytes(payload: &NoldorReceipt) -> Result<Vec<u8>> {
        serde_json::to_vec(payload).context("serialize canonical NoldorReceipt JSON")
    }

    /// Signs `payload` with BOTH `ML-DSA-87` AND `SLH-DSA-SHA2-256f`.
    pub fn sign(payload: NoldorReceipt, keypair: &PqDualKeypair) -> Result<Self> {
        let bytes = Self::canonical_payload_bytes(&payload)?;
        let signature = keypair.sign(&bytes)?;
        Ok(Self {
            payload,
            verifier_pubkey: keypair.verifying_key(),
            signature,
        })
    }

    /// Verifies:
    /// 1. Pinned `PqDualVerifyingKey` equality (if `expected_pubkey` is `Some`).
    /// 2. BOTH `ML-DSA-87` AND `SLH-DSA-SHA2-256f` signatures over canonical JSON bytes.
    /// 3. SHA-384 and byte length of embedded zstd-compressed request and response bodies.
    pub fn verify(
        &self,
        expected_pubkey: Option<&PqDualVerifyingKey>,
    ) -> Result<VerifiedReceiptData> {
        if self.payload.protocol != RECEIPT_PROTOCOL_ID {
            bail!(
                "unsupported receipt protocol {:?} (expected {:?})",
                self.payload.protocol,
                RECEIPT_PROTOCOL_ID
            );
        }

        if let Some(exp) = expected_pubkey
            && &self.verifier_pubkey != exp
        {
            bail!(
                "verifier dual-PQ public key mismatch: receipt fingerprint={} expected={}",
                self.verifier_pubkey.fingerprint_sha384_hex(),
                exp.fingerprint_sha384_hex()
            );
        }

        let canonical = Self::canonical_payload_bytes(&self.payload)?;
        self.verifier_pubkey
            .verify(&canonical, &self.signature)
            .context("dual post-quantum receipt signature verification failed")?;

        // Verify embedded zstd request body against request_body_sha384 + request_body_bytes.
        let req_zstd = base64_decode(&self.payload.request_body_zstd_b64)
            .context("base64 decode request_body_zstd_b64")?;
        let request_body = zstd_decode_bounded(&req_zstd, MAX_BODY_BYTES)
            .context("bounded zstd decode request_body_zstd_b64")?;
        if request_body.len() != self.payload.request_body_bytes {
            bail!(
                "request_body length mismatch: decoded {} B != receipt {} B",
                request_body.len(),
                self.payload.request_body_bytes
            );
        }
        let actual_req_sha = hex::encode(sha384_bytes(&request_body));
        if actual_req_sha != self.payload.request_body_sha384 {
            bail!(
                "request_body SHA-384 mismatch: computed {} != receipt {}",
                actual_req_sha,
                self.payload.request_body_sha384
            );
        }

        // Verify embedded zstd response body against response_body_sha384 + response_body_bytes.
        let resp_zstd = base64_decode(&self.payload.response_body_zstd_b64)
            .context("base64 decode response_body_zstd_b64")?;
        let response_body = zstd_decode_bounded(&resp_zstd, MAX_BODY_BYTES)
            .context("bounded zstd decode response_body_zstd_b64")?;
        if response_body.len() != self.payload.response_body_bytes {
            bail!(
                "response_body length mismatch: decoded {} B != receipt {} B",
                response_body.len(),
                self.payload.response_body_bytes
            );
        }
        let actual_resp_sha = hex::encode(sha384_bytes(&response_body));
        if actual_resp_sha != self.payload.response_body_sha384 {
            bail!(
                "response_body SHA-384 mismatch: computed {} != receipt {}",
                actual_resp_sha,
                self.payload.response_body_sha384
            );
        }

        Ok(VerifiedReceiptData {
            request_body,
            response_body,
            verifier_fingerprint_sha384: self.verifier_pubkey.fingerprint_sha384_hex(),
        })
    }
}

/// Offline anti-cheat [`ModelPolicy`] verification against a cryptographically verified
/// [`SignedReceipt`] and its decoded [`VerifiedReceiptData`].
///
/// Decodes `verified.request_body` according to `rcpt.payload.request_body_encoding` (bounded
/// `zstd`/`gzip`, failing closed on unknown/corrupted encodings) and enforces BOTH
/// [`ModelPolicy::validate_request`] AND [`ModelPolicy::validate_response`] directly on the
/// attested request and response bodies.
pub fn verify_receipt_policy(
    rcpt: &SignedReceipt,
    verified: &VerifiedReceiptData,
    policy: &ModelPolicy,
) -> Result<()> {
    if !policy.is_active() {
        return Ok(());
    }
    let rl = rcpt.payload.request_line.trim();
    let mut rl_parts = rl.split_ascii_whitespace();
    let (Some(method), Some(target), Some(proto), None) = (
        rl_parts.next(),
        rl_parts.next(),
        rl_parts.next(),
        rl_parts.next(),
    ) else {
        bail!(
            "POLICY_REJECTED: receipt request_line is malformed: {:?}",
            rcpt.payload.request_line
        );
    };
    if !proto.starts_with("HTTP/") {
        bail!(
            "POLICY_REJECTED: receipt request_line has unsupported protocol: {:?}",
            rcpt.payload.request_line
        );
    }
    let is_primary =
        rl.starts_with("WS ") || is_primary_http_inference(&rcpt.payload.host, method, target);
    if !is_primary {
        bail!(
            "POLICY_REJECTED: receipt request_line is not a primary inference request ({:?} on host {:?})",
            rcpt.payload.request_line,
            rcpt.payload.host
        );
    }
    if verified.request_body.len() != rcpt.payload.request_body_bytes
        || hex::encode(sha384_bytes(&verified.request_body)) != rcpt.payload.request_body_sha384
    {
        bail!("POLICY_REJECTED: verified request_body does not match receipt SHA-384/length");
    }
    if verified.response_body.len() != rcpt.payload.response_body_bytes
        || hex::encode(sha384_bytes(&verified.response_body)) != rcpt.payload.response_body_sha384
    {
        bail!("POLICY_REJECTED: verified response_body does not match receipt SHA-384/length");
    }
    let decoded_req = decode_request_body_for_json(
        &verified.request_body,
        &rcpt.payload.request_body_encoding,
    )
    .map_err(|e| anyhow!("POLICY_REJECTED: failed to decode receipt request body: {e:#}"))?;
    let req_info = policy.validate_request_for_endpoint(
        Some(&rcpt.payload.host),
        Some(target),
        &decoded_req,
    )?;
    policy.validate_response_with_status(
        &req_info,
        Some(&rcpt.payload.response_status),
        &verified.response_body,
        rcpt.payload.response_model.as_deref(),
    )?;
    Ok(())
}

/// Multi-turn prefix-chain verification link report between turn `i - 1` and turn `i`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChainLinkReport {
    pub prev_turn_index: u64,
    pub curr_turn_index: u64,
    pub same_host: bool,
    pub same_verifier: bool,
    pub turn_order_ok: bool,
    pub timestamp_order_ok: bool,
    pub context_consistent: bool,
    pub assistant_turn_matched: bool,
    pub transcript_array_field: Option<String>,
    pub prev_items_len: Option<usize>,
    pub curr_items_len: Option<usize>,
    pub exact_prefix_match: bool,
    pub raw_lcp_bytes: usize,
    pub raw_lcp_ratio: f64,
}

/// Full multi-turn receipt chain verification summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChainVerificationReport {
    pub chain_verified: bool,
    pub receipts_verified: usize,
    pub verifier_fingerprint_sha384: String,
    pub host: String,
    pub links: Vec<ChainLinkReport>,
}

/// Verifies a chronological sequence of signed receipts and checks multi-turn transcript
/// prefix-chain growth (Anthropic `messages` / OpenAI `input` arrays, turn/timestamp ordering,
/// `system`/`instructions`/`tools` consistency, assistant response continuity, and raw byte LCP).
pub fn verify_receipt_chain(
    receipts: &[SignedReceipt],
    expected_pubkey: Option<&PqDualVerifyingKey>,
) -> Result<ChainVerificationReport> {
    if receipts.is_empty() {
        bail!("receipt chain must contain at least one receipt");
    }

    let mut verified_bodies: Vec<Vec<u8>> = Vec::with_capacity(receipts.len());
    let mut verified_responses: Vec<Vec<u8>> = Vec::with_capacity(receipts.len());
    let mut seen_payload_hashes: HashSet<[u8; 48]> = HashSet::with_capacity(receipts.len());
    let mut seen_conn_turns: HashSet<(String, u64, u64)> = HashSet::with_capacity(receipts.len());

    for (idx, r) in receipts.iter().enumerate() {
        let v = r
            .verify(expected_pubkey)
            .with_context(|| format!("chain receipt #{idx} verification failed"))?;
        let canonical = SignedReceipt::canonical_payload_bytes(&r.payload)?;
        let digest = sha384_bytes(&canonical);
        if !seen_payload_hashes.insert(digest) {
            bail!("duplicate receipt detected in chain at index {idx}");
        }
        let conn_turn_key = (
            v.verifier_fingerprint_sha384.clone(),
            r.payload.conn_id,
            r.payload.turn_index,
        );
        if !seen_conn_turns.insert(conn_turn_key) {
            bail!(
                "duplicate (conn_id={}, turn_index={}) receipt detected in chain at index {idx}",
                r.payload.conn_id,
                r.payload.turn_index
            );
        }
        verified_bodies.push(v.request_body);
        verified_responses.push(v.response_body);
    }

    let first_fp = receipts[0].verifier_pubkey.fingerprint_sha384_hex();
    let first_host = receipts[0].payload.host.clone();
    let mut links = Vec::with_capacity(receipts.len().saturating_sub(1));
    let mut all_ok = true;

    // [Audit2 CRITICAL-2 / HIGH-2] Reject duplicate-key JSON and Turn-1 opaque server-side state
    // (`previous_response_id`, `conversation`, `prompt`, `cachedContent`, etc.) on `receipts[0]`.
    let first_body = decode_request_body_for_json(
        &verified_bodies[0],
        &receipts[0].payload.request_body_encoding,
    )
    .context("decode request body for chain receipt #0")?;
    match parse_json_value_no_duplicate_keys(&first_body) {
        Ok(v0) if v0.is_object() => {
            if request_has_opaque_server_state(&v0).is_some() {
                all_ok = false;
            }
        }
        _ => {
            all_ok = false;
        }
    }

    for i in 1..receipts.len() {
        let prev = &receipts[i - 1];
        let curr = &receipts[i];
        let prev_body = decode_request_body_for_json(
            &verified_bodies[i - 1],
            &prev.payload.request_body_encoding,
        )
        .with_context(|| format!("decode request body for chain receipt #{}", i - 1))?;
        let curr_body = decode_request_body_for_json(
            &verified_bodies[i],
            &curr.payload.request_body_encoding,
        )
        .with_context(|| format!("decode request body for chain receipt #{i}"))?;

        let same_host = prev.payload.host == curr.payload.host;
        let same_verifier = prev.verifier_pubkey == curr.verifier_pubkey;
        let same_task_and_nullifier = prev.payload.task_id == curr.payload.task_id
            && prev.payload.account_nullifier_sha384 == curr.payload.account_nullifier_sha384;
        let turn_order_ok = if prev.payload.conn_id == curr.payload.conn_id {
            curr.payload.turn_index > prev.payload.turn_index
        } else {
            true
        };
        let timestamp_order_ok = match (
            chrono::DateTime::parse_from_rfc3339(&prev.payload.timestamp_utc),
            chrono::DateTime::parse_from_rfc3339(&curr.payload.timestamp_utc),
        ) {
            (Ok(t_prev), Ok(t_curr)) => t_curr >= t_prev,
            _ => false,
        };

        let raw_lcp_bytes = prev_body
            .iter()
            .zip(curr_body.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let raw_lcp_ratio = if prev_body.is_empty() {
            1.0
        } else {
            raw_lcp_bytes as f64 / prev_body.len() as f64
        };

        let (
            transcript_array_field,
            prev_items_len,
            curr_items_len,
            exact_prefix_match,
            context_consistent,
            assistant_turn_matched,
        ) = match (
            parse_json_value_no_duplicate_keys(&prev_body).ok(),
            parse_json_value_no_duplicate_keys(&curr_body).ok(),
        ) {
            (Some(pv), Some(cv)) if pv.is_object() && cv.is_object() => {
                let ctx_ok = primary_request_contexts_match(&pv, &cv);
                match cv.get("previous_response_id") {
                    Some(Value::String(prev_rid)) => {
                        let prev_len = pv.get("input").and_then(Value::as_array).map(Vec::len);
                        let curr_len = cv.get("input").and_then(Value::as_array).map(Vec::len);
                        let expected_rid =
                            extract_response_id_from_response(&verified_responses[i - 1]);
                        let delta_ok = !delta_input_has_disallowed_roles(&cv);
                        let rid_ok = !prev_rid.is_empty()
                            && expected_rid.as_deref() == Some(prev_rid.as_str())
                            && delta_ok;
                        (
                            Some("previous_response_id".to_string()),
                            prev_len,
                            curr_len,
                            rid_ok,
                            ctx_ok,
                            rid_ok,
                        )
                    }
                    Some(Value::Null) | None => match extract_transcript_array_pair(&pv, &cv) {
                        TranscriptPair::Matched {
                            field: field_name,
                            prev: pa,
                            curr: ca,
                        } => {
                            let pa_norm: Vec<Value> =
                                pa.iter().map(normalize_ephemeral_cache_metadata).collect();
                            let ca_norm: Vec<Value> =
                                ca.iter().map(normalize_ephemeral_cache_metadata).collect();
                            let prefix_ok = ca_norm.len() > pa_norm.len()
                                && ca_norm[..pa_norm.len()] == pa_norm[..];
                            let asst_ok = verify_assistant_turn_continuity(
                                &verified_responses[i - 1],
                                &prev.payload.response_text_preview,
                                &ca[pa.len().min(ca.len())..],
                            );
                            (
                                Some(field_name.to_string()),
                                Some(pa.len()),
                                Some(ca.len()),
                                prefix_ok,
                                ctx_ok,
                                asst_ok,
                            )
                        }
                        TranscriptPair::Ambiguous => (None, None, None, false, false, false),
                        TranscriptPair::None => (
                            None,
                            None,
                            None,
                            curr_body.len() > prev_body.len() && raw_lcp_bytes == prev_body.len(),
                            ctx_ok,
                            false,
                        ),
                    },
                    Some(_) => (
                        Some("previous_response_id".to_string()),
                        None,
                        None,
                        false,
                        false,
                        false,
                    ),
                }
            }
            _ => (None, None, None, false, false, false),
        };

        let assistant_check_ok = if transcript_array_field.is_some() {
            assistant_turn_matched
        } else {
            true
        };

        if !same_host
            || !same_verifier
            || !same_task_and_nullifier
            || !turn_order_ok
            || !timestamp_order_ok
            || !context_consistent
            || !exact_prefix_match
            || !assistant_check_ok
        {
            all_ok = false;
        }

        links.push(ChainLinkReport {
            prev_turn_index: prev.payload.turn_index,
            curr_turn_index: curr.payload.turn_index,
            same_host,
            same_verifier,
            turn_order_ok,
            timestamp_order_ok,
            context_consistent,
            assistant_turn_matched,
            transcript_array_field,
            prev_items_len,
            curr_items_len,
            exact_prefix_match,
            raw_lcp_bytes,
            raw_lcp_ratio,
        });
    }

    Ok(ChainVerificationReport {
        chain_verified: all_ok,
        receipts_verified: receipts.len(),
        verifier_fingerprint_sha384: first_fp,
        host: first_host,
        links,
    })
}

enum SingleTranscript {
    Found(&'static str, Vec<Value>),
    None,
    Ambiguous,
}

enum TranscriptPair {
    Matched {
        field: &'static str,
        prev: Vec<Value>,
        curr: Vec<Value>,
    },
    None,
    Ambiguous,
}

/// Rejects JSON objects containing MORE THAN ONE competing transcript key among
/// `["messages", "input", "contents", "/request/contents"]`, and treats an OpenAI
/// Responses string `"input": "..."` as a 1-item user message array.
fn extract_single_transcript(v: &Value) -> SingleTranscript {
    let Some(obj) = v.as_object() else {
        return SingleTranscript::None;
    };
    let mut found: Option<(&'static str, Vec<Value>)> = None;
    let mut key_count = 0usize;

    if let Some(m) = obj.get("messages").filter(|x| !x.is_null()) {
        key_count += 1;
        if let Some(arr) = m.as_array() {
            found = Some(("messages", arr.clone()));
        }
    }
    if let Some(inp) = obj.get("input").filter(|x| !x.is_null()) {
        key_count += 1;
        if let Some(arr) = inp.as_array() {
            found = Some(("input", arr.clone()));
        } else if let Some(s) = inp.as_str() {
            found = Some((
                "input",
                vec![serde_json::json!({ "role": "user", "content": s })],
            ));
        }
    }
    if let Some(rc) = v.pointer("/request/contents").filter(|x| !x.is_null()) {
        key_count += 1;
        if let Some(arr) = rc.as_array() {
            found = Some(("request.contents", arr.clone()));
        }
    }
    if let Some(c) = obj.get("contents").filter(|x| !x.is_null()) {
        key_count += 1;
        if let Some(arr) = c.as_array() {
            found = Some(("contents", arr.clone()));
        }
    }

    if key_count > 1 {
        return SingleTranscript::Ambiguous;
    }
    match found {
        Some((field, items)) => SingleTranscript::Found(field, items),
        None => SingleTranscript::None,
    }
}

fn extract_transcript_array_pair(pv: &Value, cv: &Value) -> TranscriptPair {
    match (extract_single_transcript(pv), extract_single_transcript(cv)) {
        (SingleTranscript::Ambiguous, _) | (_, SingleTranscript::Ambiguous) => {
            TranscriptPair::Ambiguous
        }
        (SingleTranscript::Found(pf, pa), SingleTranscript::Found(cf, ca)) if pf == cf => {
            TranscriptPair::Matched {
                field: pf,
                prev: pa,
                curr: ca,
            }
        }
        (SingleTranscript::Found(_, _), SingleTranscript::Found(_, _))
        | (SingleTranscript::Found(_, _), SingleTranscript::None)
        | (SingleTranscript::None, SingleTranscript::Found(_, _)) => TranscriptPair::Ambiguous,
        (SingleTranscript::None, SingleTranscript::None) => TranscriptPair::None,
    }
}

/// Returns the JSON pointer of any opaque server-side state reference present in `val`
/// (non-null, non-empty string), used to forbid Turn-1 server-state smuggling.
fn request_has_opaque_server_state(val: &Value) -> Option<&'static str> {
    const OPAQUE_STATE_POINTERS: &[&str] = &[
        "/previous_response_id",
        "/conversation",
        "/prompt",
        "/cachedContent",
        "/cached_content",
        "/request/cachedContent",
        "/request/cached_content",
    ];
    for &ptr in OPAQUE_STATE_POINTERS {
        if let Some(v) = val.pointer(ptr) {
            let is_empty =
                matches!(v, Value::Null) || matches!(v, Value::String(s) if s.is_empty());
            if !is_empty {
                return Some(ptr);
            }
        }
    }
    None
}

/// Returns `true` if `curr_val.input` is an array containing any disallowed role
/// (`system`, `assistant`, `model`) or fabricated tool-call item in a `previous_response_id`
/// delta turn.
///
/// Note: OpenAI Codex CLI legitimately emits attested `role: "developer"` items (e.g. initial
/// `additional_tools`, `<permissions instructions>`, and `<skills_instructions>`) in Responses
/// API delta turns after its `generate: false` warm-up; those bytes remain fully attested in the
/// signed receipt, whereas forged `assistant`/`model` turns, `system` overrides, and fabricated
/// tool calls are always rejected.
fn delta_input_has_disallowed_roles(curr_val: &Value) -> bool {
    let Some(items) = curr_val.get("input").and_then(Value::as_array) else {
        return false;
    };
    for item in items {
        if matches!(
            item.get("role").and_then(Value::as_str),
            Some("system" | "assistant" | "model")
        ) {
            return true;
        }
        if item_has_tool_call(item) {
            return true;
        }
    }
    false
}

fn chain_contexts_match(pv: &Value, cv: &Value) -> bool {
    let norm = |v: Option<&Value>| v.map(normalize_ephemeral_cache_metadata);
    const CHAIN_CTX_POINTERS: &[&str] = &[
        "/system",
        "/instructions",
        "/tools",
        "/systemInstruction",
        "/system_instruction",
        "/request/systemInstruction",
        "/request/system_instruction",
        "/request/tools",
        "/cachedContent",
        "/cached_content",
        "/request/cachedContent",
        "/request/cached_content",
        "/prompt",
        "/conversation",
        "/tool_choice",
        "/request/toolConfig",
        "/request/tool_config",
        "/reasoning",
        "/reasoning_effort",
        "/thinking",
        "/output_config",
        "/temperature",
        "/max_tokens",
        "/max_output_tokens",
        "/generationConfig",
        "/request/generationConfig",
        "/generation_config",
        "/request/generation_config",
    ];
    CHAIN_CTX_POINTERS
        .iter()
        .all(|ptr| norm(pv.pointer(ptr)) == norm(cv.pointer(ptr)))
}

fn primary_request_contexts_match(pv: &Value, cv: &Value) -> bool {
    let norm = |v: Option<&Value>| v.map(normalize_ephemeral_cache_metadata);
    chain_contexts_match(pv, cv)
        && norm(pv.get("model")) == norm(cv.get("model"))
        && norm(pv.pointer("/request/model")) == norm(cv.pointer("/request/model"))
}

/// Returns `true` iff `curr_body` is a valid LLM request JSON whose context fields
/// (`system`, `instructions`, `tools`, `systemInstruction`, `system_instruction`,
/// `/request/systemInstruction`, `/request/system_instruction`, `/request/tools`,
/// `model`, `/request/model`, `cachedContent`, `/request/cachedContent`, reasoning/generation
/// settings, etc.) match `prev_body`, whose single unambiguous transcript array (`messages`,
/// `input`, `request.contents`, or `contents`) strictly extends `prev_body`'s array as an
/// exact normalized prefix, and whose immediate assistant/model turn matches the previous
/// attested response.
fn primary_request_extends_previous(
    prev_body: &[u8],
    curr_body: &[u8],
    prev_response_body: Option<&[u8]>,
    prev_response_preview: &str,
) -> bool {
    let (Ok(pv), Ok(cv)) = (
        parse_json_value_no_duplicate_keys(prev_body),
        parse_json_value_no_duplicate_keys(curr_body),
    ) else {
        return false;
    };
    if !pv.is_object() || !cv.is_object() {
        return false;
    }
    if cv
        .get("previous_response_id")
        .is_some_and(|v| !v.is_null())
    {
        return false;
    }
    if !primary_request_contexts_match(&pv, &cv) {
        return false;
    }
    let TranscriptPair::Matched {
        prev: pa,
        curr: ca,
        ..
    } = extract_transcript_array_pair(&pv, &cv)
    else {
        return false;
    };
    if pa.is_empty() || ca.len() <= pa.len() {
        return false;
    }
    let pa_norm: Vec<Value> = pa.iter().map(normalize_ephemeral_cache_metadata).collect();
    let ca_norm: Vec<Value> = ca[..pa.len()]
        .iter()
        .map(normalize_ephemeral_cache_metadata)
        .collect();
    if ca_norm != pa_norm {
        return false;
    }
    if let Some(resp_bytes) = prev_response_body {
        verify_assistant_turn_continuity(resp_bytes, prev_response_preview, &ca[pa.len()..])
    } else {
        verify_assistant_turn_continuity(&[], prev_response_preview, &ca[pa.len()..])
    }
}

fn normalize_ephemeral_cache_metadata(v: &Value) -> Value {
    match v {
        Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, val) in map {
                if k == "cache_control" {
                    continue;
                }
                let mut norm = normalize_ephemeral_cache_metadata(val);
                // Anthropic CLIs wrap `"content": "str"` in `[{"type":"text","text":"str","cache_control":...}]`
                // on the latest turn and unwrap it back to `"str"` on the next turn.
                if k == "content" {
                    if let Value::Array(arr) = &norm {
                        if arr.len() == 1 {
                            if let Value::Object(item) = &arr[0] {
                                if item.len() == 2
                                    && matches!(
                                        item.get("type").and_then(Value::as_str),
                                        Some("text" | "input_text")
                                    )
                                {
                                    if let Some(Value::String(s)) = item.get("text") {
                                        norm = Value::String(s.clone());
                                    }
                                }
                            }
                        }
                    }
                }
                out.insert(k.clone(), norm);
            }
            Value::Object(out)
        }
        Value::Array(arr) => {
            Value::Array(arr.iter().map(normalize_ephemeral_cache_metadata).collect())
        }
        other => other.clone(),
    }
}

/// Extracts the server-attested OpenAI/Codex `response.id` from a JSON, SSE (`data: {...}`),
/// or WebSocket NDJSON (`{...}`) response body for verifying `previous_response_id` chains.
fn extract_response_id_from_response(response_body: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(response_body).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        if let Some(id) = val
            .pointer("/response/id")
            .or_else(|| val.get("id"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            return Some(id.to_string());
        }
    }
    let mut found: Option<String> = None;
    for line in text.lines() {
        let line = line.trim_end_matches('\r');
        let payload = if let Some(rest) = line.strip_prefix("data:") {
            rest.trim()
        } else {
            let t = line.trim();
            if t.starts_with('{') { t } else { continue }
        };
        if payload.is_empty() || payload == "[DONE]" {
            continue;
        }
        let Ok(ev) = serde_json::from_str::<Value>(payload) else {
            continue;
        };
        if let Some(id) = ev
            .pointer("/response/id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            found = Some(id.to_string());
        }
    }
    found
}

fn verify_assistant_turn_continuity(
    prev_response_body: &[u8],
    prev_response_preview: &str,
    new_items: &[Value],
) -> bool {
    let Some(actual) = inspect_new_request_items(new_items) else {
        return false;
    };

    let expected = extract_assistant_text_from_response(prev_response_body);
    let expected_ref = if expected.trim().is_empty() {
        prev_response_preview.trim()
    } else {
        expected.trim()
    };
    let expected_tools = extract_tool_call_names_from_response(prev_response_body);

    if expected_ref.is_empty() {
        if !actual.text.trim().is_empty() {
            return false;
        }
        if !expected_tools.is_empty() {
            return actual.tool_calls == expected_tools;
        }
        return actual.has_assistant && actual.tool_calls.is_empty();
    }

    if !actual.has_assistant || actual.text.trim() != expected_ref {
        return false;
    }
    if expected_tools.is_empty() {
        actual.tool_calls.is_empty()
    } else {
        actual.tool_calls == expected_tools
    }
}

fn is_tool_call_type(t: &str) -> bool {
    t.ends_with("_call") || matches!(t, "tool_use" | "server_tool_use" | "function_call")
}

fn extract_tool_name_from_obj<'a>(obj: &'a Value, fallback: &'a str) -> String {
    obj.get("name")
        .and_then(Value::as_str)
        .or_else(|| obj.pointer("/function/name").and_then(Value::as_str))
        .or_else(|| obj.get("tool_name").and_then(Value::as_str))
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(fallback)
        .to_string()
}

fn item_has_tool_call(item: &Value) -> bool {
    if item
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(is_tool_call_type)
    {
        return true;
    }
    if item
        .get("tool_calls")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty())
    {
        return true;
    }
    if let Some(blocks) = item.get("content").and_then(Value::as_array) {
        for blk in blocks {
            if blk
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(is_tool_call_type)
            {
                return true;
            }
        }
    }
    if let Some(parts) = item.get("parts").and_then(Value::as_array) {
        for part in parts {
            if part.get("functionCall").is_some() || part.get("function_call").is_some() {
                return true;
            }
        }
    }
    false
}

fn extract_tool_call_names_from_json_response(val: &Value) -> Vec<String> {
    let mut out = Vec::new();
    // 1. Anthropic Messages JSON: {"content":[{"type":"tool_use","name":"..."}]}
    if let Some(blocks) = val.get("content").and_then(Value::as_array) {
        for b in blocks {
            if let Some(t) = b.get("type").and_then(Value::as_str)
                && is_tool_call_type(t)
            {
                out.push(extract_tool_name_from_obj(b, t));
            }
        }
    }
    // 2. OpenAI Responses JSON: {"output":[...]} or {"response":{"output":[...]}}
    let output_arr = val
        .get("output")
        .or_else(|| val.pointer("/response/output"))
        .and_then(Value::as_array);
    if let Some(output) = output_arr {
        for item in output {
            if let Some(t) = item.get("type").and_then(Value::as_str)
                && is_tool_call_type(t)
            {
                out.push(extract_tool_name_from_obj(item, t));
            }
            if let Some(tcs) = item.get("tool_calls").and_then(Value::as_array) {
                for tc in tcs {
                    out.push(extract_tool_name_from_obj(tc, "tool_call"));
                }
            }
        }
    }
    // 3. OpenAI Chat Completions JSON: {"choices":[{"message":{"tool_calls":[...]}}]}
    if let Some(choices) = val.get("choices").and_then(Value::as_array) {
        for c in choices {
            if let Some(tcs) = c.pointer("/message/tool_calls").and_then(Value::as_array) {
                for tc in tcs {
                    out.push(extract_tool_name_from_obj(tc, "tool_call"));
                }
            }
        }
    }
    // 4. Gemini / Antigravity Cloud Code JSON: {"response":{"candidates":[...]}} or {"candidates":[...]}
    let cand_root = val.get("response").unwrap_or(val);
    if let Some(candidates) = cand_root.get("candidates").and_then(Value::as_array) {
        for cand in candidates {
            if let Some(parts) = cand.pointer("/content/parts").and_then(Value::as_array) {
                for part in parts {
                    if let Some(fc) = part
                        .get("functionCall")
                        .or_else(|| part.get("function_call"))
                    {
                        out.push(extract_tool_name_from_obj(fc, "function_call"));
                    }
                }
            }
        }
    }
    out
}

fn extract_tool_call_names_from_response(response_body: &[u8]) -> Vec<String> {
    let Ok(text) = std::str::from_utf8(response_body) else {
        return Vec::new();
    };
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        return extract_tool_call_names_from_json_response(&val);
    }

    let mut sse_tools: Vec<String> = Vec::new();
    let mut done_item_tools: Vec<String> = Vec::new();
    let mut added_item_tools: Vec<String> = Vec::new();
    let mut completed_tools: Option<Vec<String>> = None;

    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let payload = if let Some(rest) = line.strip_prefix("data:") {
            rest.trim()
        } else if line.starts_with('{') {
            line
        } else {
            continue;
        };
        if payload.is_empty() || payload == "[DONE]" {
            continue;
        }
        let Ok(ev) = serde_json::from_str::<Value>(payload) else {
            continue;
        };
        let ev_type = ev.get("type").and_then(Value::as_str);
        // Anthropic SSE: {"type":"content_block_start","content_block":{"type":"tool_use","name":"..."}}
        if ev_type == Some("content_block_start")
            && let Some(blk) = ev.get("content_block")
            && let Some(t) = blk.get("type").and_then(Value::as_str)
            && is_tool_call_type(t)
        {
            sse_tools.push(extract_tool_name_from_obj(blk, t));
            continue;
        }
        // OpenAI Responses SSE / WS NDJSON: completed/incomplete event carries authoritative output list
        if matches!(ev_type, Some("response.completed" | "response.incomplete"))
            && let Some(resp) = ev.get("response")
        {
            completed_tools = Some(extract_tool_call_names_from_json_response(resp));
            continue;
        }
        if ev_type == Some("response.output_item.done")
            && let Some(item) = ev.get("item")
            && let Some(t) = item.get("type").and_then(Value::as_str)
            && is_tool_call_type(t)
        {
            done_item_tools.push(extract_tool_name_from_obj(item, t));
            continue;
        }
        if ev_type == Some("response.output_item.added")
            && let Some(item) = ev.get("item")
            && let Some(t) = item.get("type").and_then(Value::as_str)
            && is_tool_call_type(t)
        {
            added_item_tools.push(extract_tool_name_from_obj(item, t));
            continue;
        }
        // OpenAI Chat Completions SSE: choices[].delta.tool_calls[].function.name
        if let Some(choices) = ev.get("choices").and_then(Value::as_array) {
            for c in choices {
                if let Some(tcs) = c.pointer("/delta/tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        if let Some(name) = tc
                            .pointer("/function/name")
                            .or_else(|| tc.get("name"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.trim().is_empty())
                        {
                            sse_tools.push(name.to_string());
                        }
                    }
                }
            }
            continue;
        }
        // Gemini / Antigravity Cloud Code SSE: candidates[].content.parts[].functionCall
        let cand_root = ev.get("response").unwrap_or(&ev);
        if let Some(candidates) = cand_root.get("candidates").and_then(Value::as_array) {
            for cand in candidates {
                if let Some(parts) = cand.pointer("/content/parts").and_then(Value::as_array) {
                    for part in parts {
                        if let Some(fc) = part
                            .get("functionCall")
                            .or_else(|| part.get("function_call"))
                        {
                            sse_tools.push(extract_tool_name_from_obj(fc, "function_call"));
                        }
                    }
                }
            }
        }
    }

    if let Some(tools) = completed_tools {
        tools
    } else if !sse_tools.is_empty() {
        sse_tools
    } else if !done_item_tools.is_empty() {
        done_item_tools
    } else {
        added_item_tools
    }
}

fn extract_assistant_text_from_response(response_body: &[u8]) -> String {
    let Ok(text) = std::str::from_utf8(response_body) else {
        return String::new();
    };
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    // 1. Try non-streaming JSON first.
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        if let Some(s) = extract_assistant_text_from_json_response(&val) {
            return s;
        }
    }

    // 2. Parse SSE `data: {...}` events AND Codex WebSocket NDJSON `{...}` lines
    //    (Anthropic, OpenAI Responses, Chat Completions, Gemini/Antigravity).
    let mut sse_text = String::new();
    let mut done_fallback = String::new();
    let mut completed_fallback: Option<String> = None;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let payload = if let Some(rest) = line.strip_prefix("data:") {
            rest.trim()
        } else if line.starts_with('{') {
            line
        } else {
            continue;
        };
        if payload.is_empty() || payload == "[DONE]" {
            continue;
        }
        let Ok(ev) = serde_json::from_str::<Value>(payload) else {
            continue;
        };
        // Anthropic: {"type":"content_block_delta","delta":{"type":"text_delta","text":"..."}}
        if ev.get("type").and_then(Value::as_str) == Some("content_block_delta")
            && let Some(t) = ev
                .get("delta")
                .and_then(|d| d.get("text"))
                .and_then(Value::as_str)
        {
            sse_text.push_str(t);
            continue;
        }
        // OpenAI Responses API (HTTP SSE & Codex WebSocket NDJSON):
        // {"type":"response.output_text.delta","delta":"..."}
        if ev.get("type").and_then(Value::as_str) == Some("response.output_text.delta")
            && let Some(t) = ev.get("delta").and_then(Value::as_str)
        {
            sse_text.push_str(t);
            continue;
        }
        // OpenAI Responses output_text.done fallback
        if ev.get("type").and_then(Value::as_str) == Some("response.output_text.done")
            && let Some(t) = ev.get("text").and_then(Value::as_str)
        {
            done_fallback.push_str(t);
            continue;
        }
        // OpenAI Responses completed/incomplete fallback (HTTP SSE & Codex WebSocket NDJSON)
        if matches!(
            ev.get("type").and_then(Value::as_str),
            Some("response.completed" | "response.incomplete")
        ) && let Some(resp) = ev.get("response")
            && let Some(s) = extract_assistant_text_from_json_response(resp)
        {
            completed_fallback = Some(s);
            continue;
        }
        // OpenAI Chat Completions SSE: {"choices":[{"delta":{"content":"..."}}]}
        if let Some(choices) = ev.get("choices").and_then(Value::as_array) {
            for c in choices {
                if let Some(t) = c
                    .get("delta")
                    .and_then(|d| d.get("content"))
                    .and_then(Value::as_str)
                {
                    sse_text.push_str(t);
                }
            }
            continue;
        }
        // Gemini / Antigravity Cloud Code SSE/JSON event:
        // {"response":{"candidates":[...]}} or {"candidates":[...]}
        if let Some(s) = extract_gemini_candidates_text(ev.get("response").unwrap_or(&ev)) {
            sse_text.push_str(&s);
        }
    }

    if !sse_text.is_empty() {
        sse_text
    } else if let Some(s) = completed_fallback {
        s
    } else {
        done_fallback
    }
}

fn extract_gemini_candidates_text(val: &Value) -> Option<String> {
    let candidates = val.get("candidates").and_then(Value::as_array)?;
    let mut out = String::new();
    for cand in candidates {
        if let Some(parts) = cand
            .pointer("/content/parts")
            .and_then(Value::as_array)
        {
            for part in parts {
                if part.get("thought").and_then(Value::as_bool) == Some(true) {
                    continue;
                }
                if let Some(t) = part.get("text").and_then(Value::as_str) {
                    out.push_str(t);
                }
            }
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

fn extract_assistant_text_from_json_response(val: &Value) -> Option<String> {
    // OpenAI Responses top-level `output_text`
    if let Some(s) = val.get("output_text").and_then(Value::as_str)
        && !s.is_empty()
    {
        return Some(s.to_string());
    }
    // Anthropic Messages JSON: {"content":[{"type":"text","text":"..."}]}
    if let Some(blocks) = val.get("content").and_then(Value::as_array) {
        let mut out = String::new();
        for b in blocks {
            if b.get("thought").and_then(Value::as_bool) == Some(true) {
                continue;
            }
            let is_text_block = b
                .get("type")
                .and_then(Value::as_str)
                .is_none_or(|t| matches!(t, "text" | "output_text"));
            if is_text_block
                && let Some(t) = b.get("text").and_then(Value::as_str)
            {
                out.push_str(t);
            }
        }
        if !out.is_empty() {
            return Some(out);
        }
    }
    // OpenAI Responses JSON: {"output":[{"role":"assistant","content":[{"text":"..."}]}]}
    if let Some(output) = val.get("output").and_then(Value::as_array) {
        let mut out = String::new();
        for item in output {
            if item.get("type").and_then(Value::as_str) == Some("reasoning") {
                continue;
            }
            if let Some(blocks) = item.get("content").and_then(Value::as_array) {
                for b in blocks {
                    if b.get("thought").and_then(Value::as_bool) == Some(true) {
                        continue;
                    }
                    let is_text_block = b
                        .get("type")
                        .and_then(Value::as_str)
                        .is_none_or(|t| matches!(t, "text" | "output_text"));
                    if is_text_block
                        && let Some(t) = b.get("text").and_then(Value::as_str)
                    {
                        out.push_str(t);
                    }
                }
            } else if let Some(s) = item.get("content").and_then(Value::as_str) {
                out.push_str(s);
            } else if item.get("thought").and_then(Value::as_bool) != Some(true)
                && let Some(s) = item.get("text").and_then(Value::as_str)
            {
                out.push_str(s);
            }
        }
        if !out.is_empty() {
            return Some(out);
        }
    }
    // OpenAI Chat Completions JSON: {"choices":[{"message":{"content":"..."}}]}
    if let Some(choices) = val.get("choices").and_then(Value::as_array) {
        let mut out = String::new();
        for c in choices {
            if let Some(s) = c
                .get("message")
                .and_then(|m| m.get("content"))
                .and_then(Value::as_str)
            {
                out.push_str(s);
            }
        }
        if !out.is_empty() {
            return Some(out);
        }
    }
    // Gemini / Antigravity Cloud Code JSON: {"response":{"candidates":[...]}} or {"candidates":[...]}
    if let Some(s) = extract_gemini_candidates_text(val.get("response").unwrap_or(val)) {
        return Some(s);
    }
    None
}

struct InspectedAssistantTurn {
    has_assistant: bool,
    tool_calls: Vec<String>,
    text: String,
}

/// Inspects ALL newly appended items (`items`) in a multi-turn continuation request:
/// - Rejects ANY `role == "developer" | "system"` item anywhere in `items`.
/// - Extracts assistant/model text and tool-call names from the immediate assistant turn
///   (ignoring `thought: true` parts/blocks).
/// - Once the first `role == "user"` / `role == "tool"` / `*_call_output` / `tool_result` item
///   ends the immediate assistant turn, scans ALL remaining items and rejects ANY subsequent
///   `role == "assistant" | "model" | "developer" | "system"` item OR any fabricated tool call
///   (`*_call`, `tool_use`, `function_call`, `tool_calls`).
fn inspect_new_request_items(items: &[Value]) -> Option<InspectedAssistantTurn> {
    let mut has_assistant = false;
    let mut tool_calls: Vec<String> = Vec::new();
    let mut out = String::new();
    let mut ended_assistant_turn = false;

    for item in items {
        let role = item.get("role").and_then(Value::as_str);
        let item_type = item.get("type").and_then(Value::as_str);

        if matches!(role, Some("developer" | "system")) {
            return None;
        }

        let is_user_or_tool_output = matches!(role, Some("user" | "tool"))
            || item_type.is_some_and(|t| t.ends_with("_call_output") || t == "tool_result");

        if ended_assistant_turn {
            if matches!(role, Some("assistant" | "model" | "developer" | "system")) {
                return None;
            }
            if item_has_tool_call(item) {
                return None;
            }
            continue;
        }

        if is_user_or_tool_output {
            if item_has_tool_call(item) {
                return None;
            }
            ended_assistant_turn = true;
            continue;
        }

        if let Some(t) = item_type
            && is_tool_call_type(t)
        {
            tool_calls.push(extract_tool_name_from_obj(item, t));
        }
        if let Some(tcs) = item.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                tool_calls.push(extract_tool_name_from_obj(tc, "tool_call"));
            }
        }
        if !matches!(role, Some("assistant" | "model")) {
            continue;
        }
        has_assistant = true;
        if let Some(content) = item.get("content") {
            if let Some(s) = content.as_str() {
                out.push_str(s);
            } else if let Some(blocks) = content.as_array() {
                for blk in blocks {
                    if blk.get("thought").and_then(Value::as_bool) == Some(true) {
                        continue;
                    }
                    let blk_type = blk.get("type").and_then(Value::as_str);
                    if let Some(t) = blk_type
                        && is_tool_call_type(t)
                    {
                        tool_calls.push(extract_tool_name_from_obj(blk, t));
                    }
                    let is_text_block =
                        blk_type.is_none_or(|t| matches!(t, "text" | "output_text"));
                    if is_text_block
                        && let Some(t) = blk.get("text").and_then(Value::as_str)
                    {
                        out.push_str(t);
                    }
                }
            }
        } else if let Some(parts) = item.get("parts").and_then(Value::as_array) {
            for part in parts {
                if part.get("thought").and_then(Value::as_bool) == Some(true) {
                    continue;
                }
                if let Some(fc) = part
                    .get("functionCall")
                    .or_else(|| part.get("function_call"))
                {
                    tool_calls.push(extract_tool_name_from_obj(fc, "function_call"));
                }
                if let Some(t) = part.get("text").and_then(Value::as_str) {
                    out.push_str(t);
                }
            }
        }
    }

    Some(InspectedAssistantTurn {
        has_assistant,
        tool_calls,
        text: out,
    })
}

/// Bounded RFC 1952 gzip decompression reusing `crate::http::gunzip` directly
/// (enforces 64 MiB output cap, member/block limits, and full CRC32/ISIZE checksum verification).
fn gunzip_bounded(compressed: &[u8]) -> Result<Vec<u8>> {
    if compressed.is_empty() {
        return Ok(Vec::new());
    }
    if compressed.len() > MAX_BODY_BYTES {
        bail!(
            "gzip payload ({} B) exceeds maximum supported request size ({MAX_BODY_BYTES} B)",
            compressed.len()
        );
    }
    crate::http::gunzip(compressed)
}

/// Decodes an HTTP request body per its `Content-Encoding` header (supporting `identity`,
/// `zstd`, `gzip`, `x-gzip`, and up to 4 stacked layers in RFC 9110 §8.4 outermost-first order).
///
/// Returns `Cow::Borrowed` when no decompression is needed (avoiding 64 MiB clones on hot paths),
/// and fails closed on corrupted compressed payloads or unsupported encodings.
fn decode_request_body_for_json<'a>(body: &'a [u8], encoding: &str) -> Result<Cow<'a, [u8]>> {
    let tokens: Vec<String> = encoding
        .split(',')
        .map(|t| t.trim_matches(|c| c == ' ' || c == '\t').to_ascii_lowercase())
        .filter(|t| !t.is_empty())
        .collect();

    let non_identity = tokens.iter().filter(|t| t.as_str() != "identity").count();
    if non_identity > 4 {
        bail!("request Content-Encoding exceeds maximum stacked layers ({non_identity} > 4)");
    }

    if body.is_empty() {
        return Ok(Cow::Borrowed(&[]));
    }

    if non_identity == 0 {
        if body.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]) {
            return zstd_decode_bounded(body, MAX_BODY_BYTES)
                .context("zstd decode request body")
                .map(Cow::Owned);
        }
        if body.starts_with(&[0x1f, 0x8b]) {
            return gunzip_bounded(body)
                .context("gzip decode request body")
                .map(Cow::Owned);
        }
        return Ok(Cow::Borrowed(body));
    }

    let mut current = body.to_vec();
    for coding in tokens.iter().rev() {
        match coding.as_str() {
            "identity" => {}
            "zstd" => {
                current = zstd_decode_bounded(&current, MAX_BODY_BYTES)
                    .context("zstd decode request body")?;
            }
            "gzip" | "x-gzip" => {
                current = gunzip_bounded(&current).context("gzip decode request body")?;
            }
            other => {
                bail!("unsupported request Content-Encoding {other:?}");
            }
        }
    }
    Ok(Cow::Owned(current))
}

/// Phase-by-phase wall-clock timings for a single attested turn.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TurnTimings {
    pub ferret_cold_s: f64,
    pub tls_handshake_s: f64,
    pub qs1_init_s: f64,
    pub record0_zk_s: f64,
    pub body_records_s: f64,
    pub upstream_ttfb_s: f64,
    pub upstream_stream_s: f64,
    pub receipt_sign_verify_s: f64,
    pub total_s: f64,
}

/// Secret leak scan summary recorded in `.meta.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SecretScanReport {
    pub scanned_buffers: usize,
    pub secrets_checked: usize,
    pub hits: usize,
    pub leaks: Vec<String>,
}

/// Close-time anti-body-tamper audit result for one upstream TLS 1.3 connection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConnectionAuditReport {
    pub conn_id: u64,
    pub host: String,
    pub cipher_suite: String,
    pub key_exchange_group: String,
    pub turns_completed: u64,
    pub turns_audited: usize,
    pub body_records_audited: usize,
    pub anti_body_tamper_ok: bool,
    pub error: Option<String>,
}

/// Per-turn metadata written to `wire-NNN.meta.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnMeta {
    pub protocol: String,
    pub turn_index: u64,
    pub conn_id: u64,
    pub host: String,
    pub cipher_suite: String,
    pub key_exchange_group: String,
    pub base_ot: String,
    pub signature_scheme: String,
    pub request_line: String,
    pub response_status: String,
    pub request_header_bytes: usize,
    pub request_body_bytes: usize,
    pub response_wire_bytes: usize,
    pub response_body_bytes: usize,
    pub record0_blocks: usize,
    pub record0_secret_blocks: usize,
    pub strict_body_zk: bool,
    pub keep_alive_pooled: bool,
    pub anti_body_tamper_ok: Option<bool>,
    pub wire: WireMetrics,
    pub timings: TurnTimings,
    pub receipt_file_bytes: usize,
    pub process_peak_rss_mb: f64,
    pub secret_scan: SecretScanReport,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pii_audit: Option<PiiAuditReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub account_nullifier_sha384: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nullifier_source: Option<String>,
    #[serde(default)]
    pub commit_before_decrypt: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_reasoning_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_reasoning_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noldor_version: Option<String>,
    pub receipt: String,
}

/// Full output returned by [`RelayDaemon::execute_turn`].
#[derive(Debug, Clone)]
pub struct TurnExecutionResult {
    pub signed_receipt: SignedReceipt,
    pub wire: WireMetrics,
    pub timings: TurnTimings,
    pub request_header_bytes: usize,
    pub request_body_bytes: usize,
    pub response_wire_bytes: usize,
    pub response_body_bytes: usize,
    pub record0_blocks: usize,
    pub record0_secret_blocks: usize,
    pub strict_body_zk: bool,
    pub keep_alive_pooled: bool,
    pub response_keep_alive: bool,
    pub anti_body_tamper_ok: Option<bool>,
    pub closed_audit: Option<ConnectionAuditReport>,
    pub prior_closed_audits: Vec<ConnectionAuditReport>,
}

// ============================================================================
// 5. Wire Control Messages (`ClientMsg` <-> `ServerMsg`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
enum ClientMsg {
    DaemonHello {
        protocol_version: u32,
    },
    PrewarmFerret {
        qs1_cots: usize,
        qs2_cots: usize,
    },
    OpenConnection {
        conn_id: u64,
        host: String,
        prefer_cnsa2: bool,
    },
    ServerHello {
        conn_id: u64,
        ch_hs: Vec<u8>,
        sh_hs: Vec<u8>,
    },
    ServerHandshakeFlight {
        conn_id: u64,
        enc_hs_records: Vec<RawRecord>,
    },
    BeginQs1Init {
        conn_id: u64,
    },
    AbortOpen {
        conn_id: u64,
        reason: String,
    },
    StartTurn {
        conn_id: u64,
        turn_id: u64,
        layout: Record0Layout,
        body_delta: BodyPayload,
        strict_body_zk: bool,
        commit_before_decrypt: bool,
        task_id: Option<String>,
        jwt_nullifier_spec: Option<JwtNullifierSpec>,
        p_nonce: [u8; 32],
    },
    StartWsUpgrade {
        conn_id: u64,
        layout: Record0Layout,
        p_nonce: [u8; 32],
        task_id: Option<String>,
        jwt_nullifier_spec: Option<JwtNullifierSpec>,
    },
    WsServerRecord {
        conn_id: u64,
        record: RawRecord,
    },
    WsStartTurn {
        conn_id: u64,
        turn_id: u64,
        body_delta: BodyPayload,
        strict_body_zk: bool,
        commit_before_decrypt: bool,
        task_id: Option<String>,
        p_nonce: [u8; 32],
    },
    WsSendControl {
        conn_id: u64,
        opcode_u8: u8,
        payload: Vec<u8>,
        strict_body_zk: bool,
        p_nonce: [u8; 32],
    },
    WsIdleServerRecord {
        conn_id: u64,
        record: RawRecord,
    },
    ServerRecord {
        conn_id: u64,
        turn_id: u64,
        record: RawRecord,
    },
    ServerEof {
        conn_id: u64,
        turn_id: u64,
    },
    AbortTurn {
        conn_id: u64,
        turn_id: u64,
        reason: String,
    },
    CloseConnection {
        conn_id: u64,
    },
    Shutdown,
}

#[derive(Clone, Serialize, Deserialize)]
enum ServerMsg {
    DaemonHello {
        protocol_version: u32,
        prewarm_on_connect: bool,
        verifier_pubkey: PqDualVerifyingKey,
    },
    PrewarmReady,
    KeyShares {
        conn_id: u64,
        x25519_mlkem768_share: Vec<u8>,
        x25519_pub: [u8; 32],
    },
    ServerHandshakeKey {
        conn_id: u64,
        cipher_suite: u16,
        key_exchange_group: u16,
        s_hs_traffic: Vec<u8>,
    },
    HandshakeReady {
        conn_id: u64,
        cipher_suite: u16,
        key_exchange_group: u16,
        z_len: usize,
        client_finished_record: RawRecord,
        h_ch_sh: Vec<u8>,
        h_ch_sf: Vec<u8>,
        server_cert_leaf_sha384: Vec<u8>,
    },
    Qs1InitReady {
        conn_id: u64,
    },
    TurnReady {
        conn_id: u64,
        turn_id: u64,
        record0_seq: u64,
        body_record_count: usize,
        v_nonce: [u8; 32],
        nullifier_salt: Option<[u8; 32]>,
    },
    Record0Ok {
        conn_id: u64,
        turn_id: u64,
    },
    WsUpgradeReady {
        conn_id: u64,
        record0_seq: u64,
        v_nonce: [u8; 32],
        nullifier_salt: Option<[u8; 32]>,
    },
    WsUpgradeRecord0Ok {
        conn_id: u64,
    },
    WsUpgradeProgress {
        conn_id: u64,
        ready_101: bool,
        raw_101_head: Vec<u8>,
        leftover_server_bytes: Vec<u8>,
        headers_redacted: Vec<(String, String)>,
        account_nullifier_sha384: Option<String>,
        nullifier_source: Option<String>,
    },
    WsTurnReady {
        conn_id: u64,
        turn_id: u64,
        first_body_seq: u64,
        ws_frame_bytes: Vec<u8>,
        record_count: usize,
        v_nonce: [u8; 32],
    },
    WsClientRecords {
        conn_id: u64,
        turn_id: u64,
        first_body_seq: u64,
        ws_frame_bytes: Vec<u8>,
        records: Vec<RawRecord>,
        body_commit_sha384: Vec<u8>,
        commit_sig_mldsa87: Vec<u8>,
    },
    WsControlReady {
        conn_id: u64,
        first_seq: u64,
        ws_frame_bytes: Vec<u8>,
        record_count: usize,
        v_nonce: [u8; 32],
    },
    WsControlRecords {
        conn_id: u64,
        first_seq: u64,
        ws_frame_bytes: Vec<u8>,
        records: Vec<RawRecord>,
        body_commit_sha384: Vec<u8>,
        commit_sig_mldsa87: Vec<u8>,
    },
    WsIdleChunk {
        conn_id: u64,
        plaintext: Vec<u8>,
        upstream_closed: bool,
        needs_pong: Option<Vec<u8>>,
    },
    BodyRecords {
        conn_id: u64,
        turn_id: u64,
        first_body_seq: u64,
        records: Vec<RawRecord>,
        body_commit_sha384: Vec<u8>,
        commit_sig_mldsa87: Vec<u8>,
    },
    ResponseChunk {
        conn_id: u64,
        turn_id: u64,
        plaintext: Vec<u8>,
        is_complete: bool,
        upstream_closed: bool,
    },
    TurnComplete {
        conn_id: u64,
        turn_id: u64,
        /// Canonical JSON bytes of [`SignedReceipt`] (transported as JSON so
        /// `#[serde(default, skip_serializing_if = "Option::is_none")]` on
        /// [`NoldorReceipt`] never conflicts with non-self-describing `bincode`).
        signed_receipt_json: Vec<u8>,
        keep_alive_ok: bool,
    },
    ConnectionClosed {
        conn_id: u64,
        cipher_suite: u16,
        z: Vec<u8>,
        close_sig_mldsa87: Vec<u8>,
    },
    Ack,
    Error {
        conn_id: Option<u64>,
        message: String,
    },
}

impl fmt::Debug for ServerMsg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DaemonHello {
                protocol_version,
                prewarm_on_connect,
                verifier_pubkey,
            } => f
                .debug_struct("DaemonHello")
                .field("protocol_version", protocol_version)
                .field("prewarm_on_connect", prewarm_on_connect)
                .field(
                    "verifier_fingerprint_sha384",
                    &verifier_pubkey.fingerprint_sha384_hex(),
                )
                .finish(),
            Self::PrewarmReady => f.write_str("PrewarmReady"),
            Self::KeyShares {
                conn_id,
                x25519_mlkem768_share,
                ..
            } => f
                .debug_struct("KeyShares")
                .field("conn_id", conn_id)
                .field("pq_share_len", &x25519_mlkem768_share.len())
                .finish_non_exhaustive(),
            Self::ServerHandshakeKey {
                conn_id,
                cipher_suite,
                key_exchange_group,
                s_hs_traffic,
            } => f
                .debug_struct("ServerHandshakeKey")
                .field("conn_id", conn_id)
                .field("cipher_suite", &format_args!("0x{cipher_suite:04x}"))
                .field(
                    "key_exchange_group",
                    &format_args!("0x{key_exchange_group:04x}"),
                )
                .field(
                    "s_hs_traffic",
                    &format_args!("<REDACTED {} B>", s_hs_traffic.len()),
                )
                .finish(),
            Self::HandshakeReady {
                conn_id,
                cipher_suite,
                key_exchange_group,
                z_len,
                ..
            } => f
                .debug_struct("HandshakeReady")
                .field("conn_id", conn_id)
                .field("cipher_suite", &format_args!("0x{cipher_suite:04x}"))
                .field(
                    "key_exchange_group",
                    &format_args!("0x{key_exchange_group:04x}"),
                )
                .field("z_len", z_len)
                .finish_non_exhaustive(),
            Self::Qs1InitReady { conn_id } => f
                .debug_struct("Qs1InitReady")
                .field("conn_id", conn_id)
                .finish(),
            Self::TurnReady {
                conn_id,
                turn_id,
                record0_seq,
                body_record_count,
                nullifier_salt,
                ..
            } => f
                .debug_struct("TurnReady")
                .field("conn_id", conn_id)
                .field("turn_id", turn_id)
                .field("record0_seq", record0_seq)
                .field("body_record_count", body_record_count)
                .field("has_nullifier_salt", &nullifier_salt.is_some())
                .finish_non_exhaustive(),
            Self::Record0Ok { conn_id, turn_id } => f
                .debug_struct("Record0Ok")
                .field("conn_id", conn_id)
                .field("turn_id", turn_id)
                .finish(),
            Self::WsUpgradeReady {
                conn_id,
                record0_seq,
                nullifier_salt,
                ..
            } => f
                .debug_struct("WsUpgradeReady")
                .field("conn_id", conn_id)
                .field("record0_seq", record0_seq)
                .field("has_nullifier_salt", &nullifier_salt.is_some())
                .finish_non_exhaustive(),
            Self::WsUpgradeRecord0Ok { conn_id } => f
                .debug_struct("WsUpgradeRecord0Ok")
                .field("conn_id", conn_id)
                .finish(),
            Self::WsUpgradeProgress {
                conn_id,
                ready_101,
                raw_101_head,
                leftover_server_bytes,
                account_nullifier_sha384,
                nullifier_source,
                ..
            } => f
                .debug_struct("WsUpgradeProgress")
                .field("conn_id", conn_id)
                .field("ready_101", ready_101)
                .field("raw_101_head_len", &raw_101_head.len())
                .field("leftover_len", &leftover_server_bytes.len())
                .field("has_nullifier", &account_nullifier_sha384.is_some())
                .field("nullifier_source", nullifier_source)
                .finish_non_exhaustive(),
            Self::WsTurnReady {
                conn_id,
                turn_id,
                first_body_seq,
                ws_frame_bytes,
                record_count,
                ..
            } => f
                .debug_struct("WsTurnReady")
                .field("conn_id", conn_id)
                .field("turn_id", turn_id)
                .field("first_body_seq", first_body_seq)
                .field("ws_frame_bytes_len", &ws_frame_bytes.len())
                .field("record_count", record_count)
                .finish_non_exhaustive(),
            Self::WsClientRecords {
                conn_id,
                turn_id,
                first_body_seq,
                ws_frame_bytes,
                records,
                body_commit_sha384,
                commit_sig_mldsa87,
            } => f
                .debug_struct("WsClientRecords")
                .field("conn_id", conn_id)
                .field("turn_id", turn_id)
                .field("first_body_seq", first_body_seq)
                .field("ws_frame_bytes_len", &ws_frame_bytes.len())
                .field("records_len", &records.len())
                .field("body_commit_len", &body_commit_sha384.len())
                .field("commit_sig_len", &commit_sig_mldsa87.len())
                .finish(),
            Self::WsControlReady {
                conn_id,
                first_seq,
                ws_frame_bytes,
                record_count,
                ..
            } => f
                .debug_struct("WsControlReady")
                .field("conn_id", conn_id)
                .field("first_seq", first_seq)
                .field("ws_frame_bytes_len", &ws_frame_bytes.len())
                .field("record_count", record_count)
                .finish_non_exhaustive(),
            Self::WsControlRecords {
                conn_id,
                first_seq,
                ws_frame_bytes,
                records,
                body_commit_sha384,
                commit_sig_mldsa87,
            } => f
                .debug_struct("WsControlRecords")
                .field("conn_id", conn_id)
                .field("first_seq", first_seq)
                .field("ws_frame_bytes_len", &ws_frame_bytes.len())
                .field("records_len", &records.len())
                .field("body_commit_len", &body_commit_sha384.len())
                .field("commit_sig_len", &commit_sig_mldsa87.len())
                .finish(),
            Self::WsIdleChunk {
                conn_id,
                plaintext,
                upstream_closed,
                needs_pong,
            } => f
                .debug_struct("WsIdleChunk")
                .field("conn_id", conn_id)
                .field("plaintext_len", &plaintext.len())
                .field("upstream_closed", upstream_closed)
                .field("needs_pong", &needs_pong.as_ref().map(Vec::len))
                .finish(),
            Self::BodyRecords {
                conn_id,
                turn_id,
                first_body_seq,
                records,
                body_commit_sha384,
                commit_sig_mldsa87,
            } => f
                .debug_struct("BodyRecords")
                .field("conn_id", conn_id)
                .field("turn_id", turn_id)
                .field("first_body_seq", first_body_seq)
                .field("records_len", &records.len())
                .field("body_commit_len", &body_commit_sha384.len())
                .field("commit_sig_len", &commit_sig_mldsa87.len())
                .finish(),
            Self::ResponseChunk {
                conn_id,
                turn_id,
                plaintext,
                is_complete,
                upstream_closed,
            } => f
                .debug_struct("ResponseChunk")
                .field("conn_id", conn_id)
                .field("turn_id", turn_id)
                .field("plaintext_len", &plaintext.len())
                .field("is_complete", is_complete)
                .field("upstream_closed", upstream_closed)
                .finish(),
            Self::TurnComplete {
                conn_id,
                turn_id,
                keep_alive_ok,
                ..
            } => f
                .debug_struct("TurnComplete")
                .field("conn_id", conn_id)
                .field("turn_id", turn_id)
                .field("keep_alive_ok", keep_alive_ok)
                .finish_non_exhaustive(),
            Self::ConnectionClosed {
                conn_id,
                cipher_suite,
                z,
                close_sig_mldsa87,
            } => f
                .debug_struct("ConnectionClosed")
                .field("conn_id", conn_id)
                .field("cipher_suite", &format_args!("0x{cipher_suite:04x}"))
                .field("z", &format_args!("<REDACTED {} B>", z.len()))
                .field("close_sig_len", &close_sig_mldsa87.len())
                .finish(),
            Self::Ack => f.write_str("Ack"),
            Self::Error { conn_id, message } => f
                .debug_struct("Error")
                .field("conn_id", conn_id)
                .field("message", message)
                .finish(),
        }
    }
}

// ============================================================================
// 6. Crypto & Layout Helpers
// ============================================================================

pub fn cipher_suite_name(cs: u16) -> &'static str {
    match cs {
        CIPHER_TLS_AES_256_GCM_SHA384 => "TLS_AES_256_GCM_SHA384",
        CIPHER_TLS_AES_128_GCM_SHA256 => "TLS_AES_128_GCM_SHA256",
        _ => "UNKNOWN",
    }
}

pub fn key_exchange_group_name(grp: u16) -> &'static str {
    match grp {
        GROUP_X25519_MLKEM768 => "X25519MLKEM768",
        GROUP_X25519 => "X25519",
        _ => "UNKNOWN",
    }
}

fn derive_joint_turn_sid(
    conn_id: u64,
    turn_id: u64,
    record0_seq: u64,
    masked_inner_plaintext: &[u8],
    p_nonce: &[u8; 32],
    v_nonce: &[u8; 32],
) -> [u8; 32] {
    let masked_sha = sha384_bytes(masked_inner_plaintext);
    let mut h = blake3::Hasher::new();
    h.update(b"noldor/turn-sid/v1");
    h.update(&conn_id.to_be_bytes());
    h.update(&turn_id.to_be_bytes());
    h.update(&record0_seq.to_be_bytes());
    h.update(&masked_sha);
    h.update(p_nonce);
    h.update(v_nonce);
    *h.finalize().as_bytes()
}

/// Mixes canonical lowercase `(host, task_id)` into the Verifier-supplied QS-2 `nullifier_salt`
/// before entering `MpcSha256`, making it impossible for a curious Verifier to reuse a constant
/// salt across distinct `(host, task_id)` pairs to link `qs2_hash` values across tasks.
fn derive_effective_qs2_salt(host: &str, task_id: &str, server_salt: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"noldor/qs2-salt/v1\0");
    h.update(host.to_ascii_lowercase().as_bytes());
    h.update(b"\0");
    h.update(task_id.as_bytes());
    h.update(b"\0");
    h.update(server_salt);
    h.finalize().into()
}

fn fast_body_commit_signing_msg(
    conn_id: u64,
    turn_id: u64,
    first_body_seq: u64,
    body_commit_sha384: &[u8; 48],
) -> Vec<u8> {
    let mut msg = Vec::with_capacity(8 + 8 + 8 + 48);
    msg.extend_from_slice(&conn_id.to_be_bytes());
    msg.extend_from_slice(&turn_id.to_be_bytes());
    msg.extend_from_slice(&first_body_seq.to_be_bytes());
    msg.extend_from_slice(body_commit_sha384);
    msg
}

fn close_audit_signing_msg(conn_id: u64, cipher_suite: u16, z: &[u8]) -> Vec<u8> {
    let mut msg = Vec::with_capacity(8 + 2 + 4 + z.len());
    msg.extend_from_slice(&conn_id.to_be_bytes());
    msg.extend_from_slice(&cipher_suite.to_be_bytes());
    msg.extend_from_slice(&(z.len() as u32).to_be_bytes());
    msg.extend_from_slice(z);
    msg
}

fn derive_body_record_sid(turn_sid: &[u8; 32], chunk_idx: u64) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"noldor/body-record-sid/v1");
    h.update(turn_sid);
    h.update(&chunk_idx.to_be_bytes());
    *h.finalize().as_bytes()
}

fn compute_body_commit_sha384(
    conn_id: u64,
    turn_id: u64,
    body: &[u8],
    records: &[RawRecord],
) -> [u8; 48] {
    let body_hash = sha384_bytes(body);
    let mut rec_hasher = Sha384::new();
    rec_hasher.update(&(records.len() as u64).to_be_bytes());
    for r in records {
        let wire = r.to_wire();
        rec_hasher.update(&(wire.len() as u64).to_be_bytes());
        rec_hasher.update(&wire);
    }
    let recs_hash = rec_hasher.finalize();

    let mut commit = Sha384::new();
    commit.update(b"noldor/body-commit/v1");
    commit.update(&conn_id.to_be_bytes());
    commit.update(&turn_id.to_be_bytes());
    commit.update(&body_hash);
    commit.update(&recs_hash);
    let digest = commit.finalize();
    let mut out = [0u8; 48];
    out.copy_from_slice(&digest);
    out
}

/// Renders `Record0Layout` headers as clean UTF-8 with secret spans replaced by length-free `<REDACTED>`.
pub fn render_masked_headers(layout: &Record0Layout) -> String {
    let head = &layout.masked_inner_plaintext[..layout.header_len];
    let mut out = String::with_capacity(head.len() + 64);
    let mut cursor = 0usize;
    for span in &layout.secret_spans {
        if span.start > cursor {
            out.push_str(&String::from_utf8_lossy(&head[cursor..span.start]));
        }
        out.push_str("<REDACTED>");
        cursor = span.end;
    }
    if cursor < head.len() {
        out.push_str(&String::from_utf8_lossy(&head[cursor..]));
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResponseSanitizeMode {
    OpenAi,
    Google,
    Anthropic,
    PassThrough,
}

fn response_sanitize_mode(host: &str) -> ResponseSanitizeMode {
    if host_eq(host, "chatgpt.com") || host_eq(host, "api.openai.com") {
        ResponseSanitizeMode::OpenAi
    } else if host_eq(host, "daily-cloudcode-pa.googleapis.com") {
        ResponseSanitizeMode::Google
    } else if host_eq(host, "api.anthropic.com") {
        ResponseSanitizeMode::Anthropic
    } else {
        ResponseSanitizeMode::PassThrough
    }
}

fn is_dropped_openai_event_type(event_type: &str) -> bool {
    matches!(
        event_type,
        "codex.rate_limits" | "codex.response.metadata" | "responsesapi.websocket_timing"
    )
}

fn is_dropped_openai_event(val: &Value) -> bool {
    val.get("type")
        .and_then(Value::as_str)
        .is_some_and(is_dropped_openai_event_type)
}

fn sanitize_json_value(mode: ResponseSanitizeMode, val: &mut Value) -> bool {
    let mut changed = false;
    match val {
        Value::Object(map) => {
            match mode {
                ResponseSanitizeMode::OpenAi => {
                    for key in ["safety_identifier", "access_programs", "user", "prompt_cache_key"]
                    {
                        if map.remove(key).is_some() {
                            changed = true;
                        }
                    }
                    if let Some(Value::Object(usage_map)) = map.get_mut("usage")
                        && usage_map.remove("attribution").is_some()
                    {
                        changed = true;
                    }
                }
                ResponseSanitizeMode::Google => {
                    for key in ["traceId", "responseId"] {
                        if map.remove(key).is_some() {
                            changed = true;
                        }
                    }
                }
                ResponseSanitizeMode::Anthropic => {
                    if map.remove("safety_identifier").is_some() {
                        changed = true;
                    }
                }
                ResponseSanitizeMode::PassThrough => {}
            }
            for child in map.values_mut() {
                if sanitize_json_value(mode, child) {
                    changed = true;
                }
            }
        }
        Value::Array(arr) => {
            for item in arr.iter_mut() {
                if sanitize_json_value(mode, item) {
                    changed = true;
                }
            }
        }
        _ => {}
    }
    changed
}

fn split_lines_preserving_endings(text: &str) -> Vec<(&str, &str)> {
    let mut lines = Vec::new();
    let bytes = text.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\n' {
            if i > start && bytes[i - 1] == b'\r' {
                lines.push((&text[start..i - 1], &text[i - 1..=i]));
            } else {
                lines.push((&text[start..i], &text[i..=i]));
            }
            start = i + 1;
        }
        i += 1;
    }
    if start < bytes.len() {
        lines.push((&text[start..], ""));
    }
    lines
}

/// Deterministically strips account-identifying, timing, and telemetry fields from upstream
/// response bodies before embedding/hashing them in a [`NoldorReceipt`].
///
/// Both Verifier and Relay run this exact function on the attested response bytes so receipt
/// hashes, byte lengths, `SignedReceipt::verify`, `verify_receipt_policy`, and
/// `verify_receipt_chain` agree bit-for-bit while preserving model/reasoning/content/chain fields
/// (`id`, `model`, `modelVersion`, `reasoning`, `reasoning_effort`, `output`, `output_text`,
/// `choices`, `candidates`, `delta`, `type`, `status`, `usage`, `usageMetadata`, `response`).
pub fn sanitize_response_body_for_receipt(host: &str, response_body: &[u8]) -> Vec<u8> {
    let mode = response_sanitize_mode(host);
    if mode == ResponseSanitizeMode::PassThrough || response_body.is_empty() {
        return response_body.to_vec();
    }

    let Ok(text) = std::str::from_utf8(response_body) else {
        return response_body.to_vec();
    };
    let trimmed = text.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty() {
        return response_body.to_vec();
    }

    // 1. Single JSON object/array (non-streaming JSON or single-line NDJSON).
    if let Ok(mut val) = serde_json::from_str::<Value>(trimmed) {
        if mode == ResponseSanitizeMode::OpenAi && is_dropped_openai_event(&val) {
            return Vec::new();
        }
        if !sanitize_json_value(mode, &mut val) {
            return response_body.to_vec();
        }
        let mut out = serde_json::to_vec(&val).expect("serde_json::Value serialization is infallible");
        if text.ends_with("\r\n") {
            out.extend_from_slice(b"\r\n");
        } else if text.ends_with('\n') {
            out.push(b'\n');
        }
        return out;
    }

    let lines = split_lines_preserving_endings(text);
    let is_sse = lines
        .iter()
        .any(|(content, _)| content.trim_start().starts_with("data:"));

    // 2. Server-Sent Events (`data: {...}\n\n` with optional `event:` lines).
    if is_sse {
        let mut out = String::with_capacity(text.len());
        let mut any_changed = false;
        let mut idx = 0usize;

        // Preserve any leading blank lines before the first event block.
        while idx < lines.len() && lines[idx].0.is_empty() {
            out.push_str(lines[idx].0);
            out.push_str(lines[idx].1);
            idx += 1;
        }

        while idx < lines.len() {
            let block_start = idx;
            while idx < lines.len() && !lines[idx].0.is_empty() {
                idx += 1;
            }
            let non_empty = &lines[block_start..idx];

            let blanks_start = idx;
            while idx < lines.len() && lines[idx].0.is_empty() {
                idx += 1;
            }
            let trailing_blanks = &lines[blanks_start..idx];

            let data_indices: Vec<usize> = non_empty
                .iter()
                .enumerate()
                .filter_map(|(i, (c, _))| c.trim_start().starts_with("data:").then_some(i))
                .collect();

            if data_indices.is_empty() {
                let is_dropped_event_only = mode == ResponseSanitizeMode::OpenAi
                    && non_empty.iter().any(|(c, _)| {
                        c.trim_start()
                            .strip_prefix("event:")
                            .map(str::trim)
                            .is_some_and(is_dropped_openai_event_type)
                    });
                if is_dropped_event_only {
                    any_changed = true;
                } else {
                    for &(c, e) in non_empty.iter().chain(trailing_blanks.iter()) {
                        out.push_str(c);
                        out.push_str(e);
                    }
                }
            } else if data_indices.len() == 1 {
                let d_idx = data_indices[0];
                let payload = non_empty[d_idx]
                    .0
                    .trim_start()
                    .strip_prefix("data:")
                    .expect("filtered by starts_with(data:)")
                    .trim();
                if payload.is_empty() || payload == "[DONE]" {
                    for &(c, e) in non_empty.iter().chain(trailing_blanks.iter()) {
                        out.push_str(c);
                        out.push_str(e);
                    }
                } else if let Ok(mut val) = serde_json::from_str::<Value>(payload) {
                    if mode == ResponseSanitizeMode::OpenAi && is_dropped_openai_event(&val) {
                        any_changed = true;
                    } else if sanitize_json_value(mode, &mut val) {
                        any_changed = true;
                        let serialized = serde_json::to_string(&val)
                            .expect("serde_json::Value serialization is infallible");
                        for (j, &(c, e)) in non_empty.iter().enumerate() {
                            if j == d_idx {
                                out.push_str("data: ");
                                out.push_str(&serialized);
                                out.push_str(e);
                            } else {
                                out.push_str(c);
                                out.push_str(e);
                            }
                        }
                        for &(c, e) in trailing_blanks {
                            out.push_str(c);
                            out.push_str(e);
                        }
                    } else {
                        for &(c, e) in non_empty.iter().chain(trailing_blanks.iter()) {
                            out.push_str(c);
                            out.push_str(e);
                        }
                    }
                } else {
                    for &(c, e) in non_empty.iter().chain(trailing_blanks.iter()) {
                        out.push_str(c);
                        out.push_str(e);
                    }
                }
            } else {
                // Multiple `data:` lines without a separating blank line: either a single
                // multi-line JSON SSE payload (WHATWG SSE spec) or compact consecutive `data: {...}` events.
                let joined_data: String = data_indices
                    .iter()
                    .map(|&di| {
                        let rest = non_empty[di]
                            .0
                            .trim_start()
                            .strip_prefix("data:")
                            .expect("filtered by starts_with(data:)");
                        rest.strip_prefix(' ').unwrap_or(rest)
                    })
                    .collect::<Vec<_>>()
                    .join("\n");

                if let Ok(mut val) = serde_json::from_str::<Value>(joined_data.trim()) {
                    if mode == ResponseSanitizeMode::OpenAi && is_dropped_openai_event(&val) {
                        any_changed = true;
                    } else if sanitize_json_value(mode, &mut val) {
                        any_changed = true;
                        let serialized = serde_json::to_string(&val)
                            .expect("serde_json::Value serialization is infallible");
                        for (j, &(c, e)) in non_empty.iter().enumerate() {
                            if !data_indices.contains(&j) {
                                out.push_str(c);
                                out.push_str(e);
                            }
                        }
                        let last_ending = non_empty[*data_indices.last().unwrap()].1;
                        out.push_str("data: ");
                        out.push_str(&serialized);
                        out.push_str(last_ending);
                        for &(c, e) in trailing_blanks {
                            out.push_str(c);
                            out.push_str(e);
                        }
                    } else {
                        for &(c, e) in non_empty.iter().chain(trailing_blanks.iter()) {
                            out.push_str(c);
                            out.push_str(e);
                        }
                    }
                } else {
                    let mut pending_event: Option<(&str, &str)> = None;
                    let mut emitted_any = false;
                    for &(c, e) in non_empty {
                        let ts = c.trim_start();
                        if ts.starts_with("event:") {
                            if let Some((ec, ee)) = pending_event.take() {
                                out.push_str(ec);
                                out.push_str(ee);
                                emitted_any = true;
                            }
                            pending_event = Some((c, e));
                        } else if let Some(rest) = ts.strip_prefix("data:") {
                            let payload = rest.trim();
                            if !payload.is_empty()
                                && payload != "[DONE]"
                                && let Ok(mut val) = serde_json::from_str::<Value>(payload)
                            {
                                if mode == ResponseSanitizeMode::OpenAi
                                    && is_dropped_openai_event(&val)
                                {
                                    pending_event = None;
                                    any_changed = true;
                                } else if sanitize_json_value(mode, &mut val) {
                                    if let Some((ec, ee)) = pending_event.take() {
                                        out.push_str(ec);
                                        out.push_str(ee);
                                    }
                                    out.push_str("data: ");
                                    out.push_str(
                                        &serde_json::to_string(&val).expect(
                                            "serde_json::Value serialization is infallible",
                                        ),
                                    );
                                    out.push_str(e);
                                    emitted_any = true;
                                    any_changed = true;
                                } else {
                                    if let Some((ec, ee)) = pending_event.take() {
                                        out.push_str(ec);
                                        out.push_str(ee);
                                    }
                                    out.push_str(c);
                                    out.push_str(e);
                                    emitted_any = true;
                                }
                            } else {
                                if let Some((ec, ee)) = pending_event.take() {
                                    out.push_str(ec);
                                    out.push_str(ee);
                                }
                                out.push_str(c);
                                out.push_str(e);
                                emitted_any = true;
                            }
                        } else {
                            if let Some((ec, ee)) = pending_event.take() {
                                out.push_str(ec);
                                out.push_str(ee);
                            }
                            out.push_str(c);
                            out.push_str(e);
                            emitted_any = true;
                        }
                    }
                    if let Some((ec, ee)) = pending_event.take() {
                        let is_dropped = mode == ResponseSanitizeMode::OpenAi
                            && ec
                                .trim_start()
                                .strip_prefix("event:")
                                .map(str::trim)
                                .is_some_and(is_dropped_openai_event_type);
                        if is_dropped {
                            any_changed = true;
                        } else {
                            out.push_str(ec);
                            out.push_str(ee);
                            emitted_any = true;
                        }
                    }
                    if emitted_any {
                        for &(c, e) in trailing_blanks {
                            out.push_str(c);
                            out.push_str(e);
                        }
                    }
                }
            }
        }

        return if any_changed {
            out.into_bytes()
        } else {
            response_body.to_vec()
        };
    }

    // 3. NDJSON (e.g. Codex WebSocket canonical response stream `{...}\n`).
    let mut out = String::with_capacity(text.len());
    let mut any_changed = false;
    for &(content, ending) in &lines {
        let t = content.trim();
        if (t.starts_with('{') || t.starts_with('['))
            && let Ok(mut val) = serde_json::from_str::<Value>(t)
        {
            if mode == ResponseSanitizeMode::OpenAi && is_dropped_openai_event(&val) {
                any_changed = true;
                continue;
            }
            if sanitize_json_value(mode, &mut val) {
                any_changed = true;
                out.push_str(
                    &serde_json::to_string(&val)
                        .expect("serde_json::Value serialization is infallible"),
                );
                out.push_str(ending);
                continue;
            }
        }
        out.push_str(content);
        out.push_str(ending);
    }

    if any_changed {
        out.into_bytes()
    } else {
        response_body.to_vec()
    }
}

struct ParsedClientHelloForVerifier {
    session_id: [u8; 32],
    offered_ciphers: Vec<u16>,
    has_expected_pq_share: bool,
    has_expected_x25519_share: bool,
}

/// Strictly validates the TLS 1.3 `ClientHello` handshake message on the Verifier side:
/// - `ch_hs[0] == HS_CLIENT_HELLO` and exact 24-bit length (no trailing bytes).
/// - Contains a 32-byte `legacy_session_id`.
/// - SNI (`server_name` extension) matches `expected_host` (for non-IP DNS hosts).
/// - `key_share` extension contains Verifier's offered `X25519MLKEM768` / `X25519` shares.
fn verifier_validate_client_hello(
    ch_hs: &[u8],
    expected_host: &str,
    expected_pq_share: &[u8],
    expected_x25519_pub: &[u8; 32],
) -> Result<ParsedClientHelloForVerifier> {
    if ch_hs.len() < 4 {
        bail!("ClientHello too short ({} B)", ch_hs.len());
    }
    if ch_hs[0] != HS_CLIENT_HELLO {
        bail!(
            "expected ClientHello ({HS_CLIENT_HELLO}), got handshake type {}",
            ch_hs[0]
        );
    }
    let body_len =
        ((ch_hs[1] as usize) << 16) | ((ch_hs[2] as usize) << 8) | (ch_hs[3] as usize);
    if ch_hs.len() != 4 + body_len {
        bail!(
            "ClientHello 24-bit length mismatch: header declares {body_len} B, got {} B",
            ch_hs.len() - 4
        );
    }

    let b = &ch_hs[4..];
    if b.len() < 2 + 32 + 1 {
        bail!("ClientHello body truncated before session_id");
    }
    if b[0] != 0x03 || b[1] != 0x03 {
        bail!(
            "ClientHello unexpected legacy_version {:02x}{:02x}",
            b[0],
            b[1]
        );
    }
    let mut pos = 34usize;
    let sid_len = b[pos] as usize;
    pos += 1;
    if sid_len != 32 || pos + sid_len > b.len() {
        bail!("ClientHello must include a 32-byte legacy_session_id (got {sid_len})");
    }
    let mut session_id = [0u8; 32];
    session_id.copy_from_slice(&b[pos..pos + 32]);
    pos += 32;

    if pos + 2 > b.len() {
        bail!("ClientHello truncated before cipher_suites");
    }
    let cs_len = u16::from_be_bytes([b[pos], b[pos + 1]]) as usize;
    pos += 2;
    if cs_len < 2 || cs_len % 2 != 0 || pos + cs_len > b.len() {
        bail!("ClientHello invalid cipher_suites length {cs_len}");
    }
    let mut offered_ciphers = Vec::with_capacity(cs_len / 2);
    for chunk in b[pos..pos + cs_len].chunks_exact(2) {
        offered_ciphers.push(u16::from_be_bytes([chunk[0], chunk[1]]));
    }
    pos += cs_len;

    if pos + 1 > b.len() {
        bail!("ClientHello truncated before compression_methods");
    }
    let comp_len = b[pos] as usize;
    pos += 1;
    if comp_len == 0 || pos + comp_len > b.len() {
        bail!("ClientHello invalid compression_methods length {comp_len}");
    }
    pos += comp_len;

    if pos + 2 > b.len() {
        bail!("ClientHello truncated before extensions");
    }
    let ext_len = u16::from_be_bytes([b[pos], b[pos + 1]]) as usize;
    pos += 2;
    if pos + ext_len != b.len() {
        bail!(
            "ClientHello extensions length mismatch ({} != {})",
            ext_len,
            b.len() - pos
        );
    }

    let mut sni_host: Option<String> = None;
    let mut has_expected_pq_share = false;
    let mut has_expected_x25519_share = false;
    let mut seen_exts: HashSet<u16> = HashSet::new();

    let end = pos + ext_len;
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
            bail!("ClientHello contains duplicate extension 0x{etyp:04x}");
        }
        let edata = &b[pos..pos + elen];
        pos += elen;

        match etyp {
            0x0000 => {
                // server_name (SNI)
                if edata.len() < 5 {
                    bail!("ClientHello SNI extension truncated");
                }
                let list_len = u16::from_be_bytes([edata[0], edata[1]]) as usize;
                if list_len + 2 != edata.len() {
                    bail!("ClientHello SNI list length mismatch");
                }
                let mut spos = 2usize;
                while spos < edata.len() {
                    if spos + 3 > edata.len() {
                        bail!("ClientHello SNI entry truncated");
                    }
                    let name_type = edata[spos];
                    let name_len = u16::from_be_bytes([edata[spos + 1], edata[spos + 2]]) as usize;
                    spos += 3;
                    if spos + name_len > edata.len() {
                        bail!("ClientHello SNI host_name truncated");
                    }
                    if name_type == 0x00 {
                        let name = std::str::from_utf8(&edata[spos..spos + name_len])
                            .context("ClientHello SNI host_name is not UTF-8")?;
                        if sni_host.is_some() {
                            bail!("ClientHello contains duplicate SNI host_name entries");
                        }
                        sni_host = Some(name.to_string());
                    }
                    spos += name_len;
                }
            }
            0x0033 => {
                // key_share
                if edata.len() < 2 {
                    bail!("ClientHello key_share extension truncated");
                }
                let ks_len = u16::from_be_bytes([edata[0], edata[1]]) as usize;
                if ks_len + 2 != edata.len() {
                    bail!("ClientHello key_share list length mismatch");
                }
                let mut kpos = 2usize;
                while kpos < edata.len() {
                    if kpos + 4 > edata.len() {
                        bail!("ClientHello key_share entry truncated");
                    }
                    let grp = u16::from_be_bytes([edata[kpos], edata[kpos + 1]]);
                    let klen = u16::from_be_bytes([edata[kpos + 2], edata[kpos + 3]]) as usize;
                    kpos += 4;
                    if kpos + klen > edata.len() {
                        bail!("ClientHello key_share payload truncated");
                    }
                    let kbytes = &edata[kpos..kpos + klen];
                    if grp == GROUP_X25519_MLKEM768 && kbytes == expected_pq_share {
                        has_expected_pq_share = true;
                    } else if grp == GROUP_X25519 && kbytes == expected_x25519_pub.as_slice() {
                        has_expected_x25519_share = true;
                    }
                    kpos += klen;
                }
            }
            _ => {}
        }
    }

    if expected_host.parse::<std::net::IpAddr>().is_err() {
        let Some(sni) = sni_host else {
            bail!("ClientHello missing required SNI for host {expected_host:?}");
        };
        if !sni.eq_ignore_ascii_case(expected_host) {
            bail!(
                "ClientHello SNI ({sni:?}) does not match OpenConnection host ({expected_host:?})"
            );
        }
    }

    if !has_expected_pq_share && !has_expected_x25519_share {
        bail!("ClientHello does not offer Verifier's ephemeral key share");
    }

    Ok(ParsedClientHelloForVerifier {
        session_id,
        offered_ciphers,
        has_expected_pq_share,
        has_expected_x25519_share,
    })
}

fn validate_dns_host(host: &str) -> Result<()> {
    if host.is_empty()
        || host.len() > 253
        || host.starts_with('.')
        || host.ends_with('.')
        || host.contains("..")
        || host
            .bytes()
            .any(|b| b <= 0x20 || b > 0x7e || b == b'/' || b == b'\\' || b.is_ascii_uppercase())
    {
        bail!(
            "invalid or non-canonical target host (must be canonical lowercase DNS hostname without trailing '.'): {host:?}"
        );
    }
    if host.parse::<std::net::IpAddr>().is_err()
        && !host
            .bytes()
            .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'.' | b'-'))
    {
        bail!("invalid canonical lowercase DNS hostname: {host:?}");
    }
    Ok(())
}

fn validate_task_id(task_id: &str) -> Result<()> {
    if task_id.is_empty() || task_id.len() > 128 {
        bail!(
            "invalid task_id length {} (must be 1..=128 bytes)",
            task_id.len()
        );
    }
    if !task_id.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
        bail!("invalid task_id: all bytes must be printable non-whitespace ASCII 0x21..=0x7E");
    }
    Ok(())
}

fn is_valid_sha384_hex(s: &str) -> bool {
    s.len() == 96 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn host_eq(host: &str, expected: &str) -> bool {
    let bare = host.split(':').next().unwrap_or(host);
    bare.eq_ignore_ascii_case(expected)
}

fn is_known_llm_host(host: &str) -> bool {
    host_eq(host, "chatgpt.com")
        || host_eq(host, "api.anthropic.com")
        || host_eq(host, "api.openai.com")
        || host_eq(host, "daily-cloudcode-pa.googleapis.com")
}

fn is_non_canonical_http_path(path: &str) -> bool {
    if !path.starts_with('/')
        || path.contains("//")
        || path.contains('\\')
        || path.contains(';')
        || path.split('/').any(|seg| seg == "." || seg == "..")
    {
        return true;
    }
    let lower = path.to_ascii_lowercase();
    lower.contains("%2e") || lower.contains("%2f") || lower.contains("%5c")
}

pub fn is_primary_http_inference(host: &str, method: &str, target: &str) -> bool {
    if !method.eq_ignore_ascii_case("POST") {
        return false;
    }
    let path = target.split(['?', '#']).next().unwrap_or(target);
    // Fail closed as primary on any non-canonical path!
    if is_non_canonical_http_path(path) {
        return true;
    }
    let lower = path.to_ascii_lowercase();
    if host_eq(host, "api.anthropic.com") {
        return !matches!(
            lower.as_str(),
            "/v1/messages/count_tokens" | "/api/event_logging" | "/api/event_logging/batch"
        );
    }
    if host_eq(host, "daily-cloudcode-pa.googleapis.com") {
        return !matches!(
            lower.as_str(),
            "/v1internal:loadcodeassist"
                | "/v1internal:fetchadmincontrols"
                | "/v1internal:fetchavailablemodels"
                | "/v1internal:retrieveuserquotasummary"
                | "/v1internal:fetchuserinfo"
                | "/v1internal:listexperiments"
                | "/v1internal:writetrajectoryacls"
                | "/v1internal:recordtrajectoryanalytics"
                | "/v1internal:recordcodeassistmetrics"
                | "/v1internal:counttokens"
        );
    }
    true
}

fn is_google_load_code_assist(host: &str, method: &str, target: &str) -> bool {
    if !host_eq(host, "daily-cloudcode-pa.googleapis.com") || !method.eq_ignore_ascii_case("POST") {
        return false;
    }
    let path = target.split(['?', '#']).next().unwrap_or(target);
    !is_non_canonical_http_path(path) && path.eq_ignore_ascii_case("/v1internal:loadcodeassist")
}

/// Returns `true` if a `:loadCodeAssist` request target carries a fragment (`#`) or ANY query
/// parameter other than benign `alt` / `$alt` formatting parameters (forbidding `?project=...`,
/// `?cloudaicompanionProject=...`, `?duetProject=...`, etc.).
fn load_code_assist_target_has_disallowed_query(target: &str) -> bool {
    if target.contains('#') {
        return true;
    }
    let Some((_, query)) = target.split_once('?') else {
        return false;
    };
    if query.is_empty() {
        return false;
    }
    for pair in query.split('&') {
        let key = pair.split('=').next().unwrap_or("");
        if !(key.eq_ignore_ascii_case("alt") || key.eq_ignore_ascii_case("$alt")) {
            return true;
        }
    }
    false
}

fn is_chatgpt_forbidden_secondary_auth_header(name: &str) -> bool {
    name.eq_ignore_ascii_case("cookie")
        || name.eq_ignore_ascii_case("x-api-key")
        || name.eq_ignore_ascii_case("api-key")
}

fn is_canonical_chatgpt_codex_responses_target(target: &str) -> bool {
    if target.contains('#') {
        return false;
    }
    let path = target.split('?').next().unwrap_or(target);
    !is_non_canonical_http_path(path) && path == "/backend-api/codex/responses"
}

fn canonicalize_google_project_id(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    let stripped = lower.strip_prefix("projects/").unwrap_or(&lower);
    if stripped.is_empty() || stripped.contains('/') {
        return None;
    }
    Some(stripped.to_string())
}

fn is_google_project_override_key(k: &str) -> bool {
    k.eq_ignore_ascii_case("cloudaicompanionproject")
        || k.eq_ignore_ascii_case("cloudaicompanion_project")
        || k.eq_ignore_ascii_case("duetproject")
        || k.eq_ignore_ascii_case("duet_project")
        || k.eq_ignore_ascii_case("project")
}

fn json_contains_google_project_override(v: &Value) -> bool {
    match v {
        Value::Object(map) => {
            for (k, val) in map {
                if is_google_project_override_key(k) {
                    match val {
                        Value::Null => {}
                        Value::String(s) if s.trim().is_empty() => {}
                        _ => return true,
                    }
                }
                if json_contains_google_project_override(val) {
                    return true;
                }
            }
            false
        }
        Value::Array(arr) => arr.iter().any(json_contains_google_project_override),
        _ => false,
    }
}

fn load_code_assist_request_has_project_override(decoded_req_body: &[u8]) -> Result<bool> {
    if decoded_req_body.is_empty() {
        return Ok(false);
    }
    let val: Value = parse_json_value_no_duplicate_keys(decoded_req_body)
        .context("parse :loadCodeAssist request body as JSON")?;
    if !val.is_object() {
        bail!(":loadCodeAssist request body must be a JSON object");
    }
    Ok(json_contains_google_project_override(&val))
}

fn extract_unique_header_value(
    headers: &[(String, String)],
    header_name_lower: &str,
) -> Result<Option<String>> {
    let mut found: Option<String> = None;
    for (k, v) in headers {
        if k.eq_ignore_ascii_case(header_name_lower) {
            let trimmed = v.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(ref prev) = found {
                if prev != trimmed {
                    bail!(
                        "conflicting duplicate {header_name_lower:?} response headers ({prev:?} vs {trimmed:?})"
                    );
                }
            } else {
                found = Some(trimmed.to_string());
            }
        }
    }
    Ok(found)
}

fn extract_google_project_from_load_code_assist(body: &[u8]) -> Option<String> {
    let val: Value = serde_json::from_slice(body).ok()?;
    let proj = val
        .get("cloudaicompanionProject")
        .and_then(Value::as_str)?;
    canonicalize_google_project_id(proj)
}

fn extract_google_project_from_request(decoded_req_body: &[u8]) -> Option<String> {
    let val: Value = parse_json_value_no_duplicate_keys(decoded_req_body).ok()?;
    let proj = val.get("project").and_then(Value::as_str)?;
    canonicalize_google_project_id(proj)
}

fn extract_response_header_nullifier(
    k_epoch: &[u8; 32],
    host: &str,
    task_id: &str,
    resp_headers: &[(String, String)],
) -> Result<Option<(String, String)>> {
    if host_eq(host, "chatgpt.com") || host_eq(host, "daily-cloudcode-pa.googleapis.com") {
        return Ok(None);
    }

    if host_eq(host, "api.anthropic.com") {
        if let Some(org_id) =
            extract_unique_header_value(resp_headers, "anthropic-organization-id")?
        {
            return Ok(Some((
                compute_ram_nullifier_sha384(k_epoch, host, task_id, &org_id),
                "response:anthropic-organization-id".to_string(),
            )));
        }
        return Ok(None);
    }

    if host_eq(host, "api.openai.com") {
        if let Some(org_id) = extract_unique_header_value(resp_headers, "openai-organization")? {
            return Ok(Some((
                compute_ram_nullifier_sha384(k_epoch, host, task_id, &org_id),
                "response:openai-organization".to_string(),
            )));
        }
        return Ok(None);
    }

    if let Some(org_id) = extract_unique_header_value(resp_headers, "anthropic-organization-id")? {
        return Ok(Some((
            compute_ram_nullifier_sha384(k_epoch, host, task_id, &org_id),
            "response:anthropic-organization-id".to_string(),
        )));
    }
    if let Some(org_id) = extract_unique_header_value(resp_headers, "openai-organization")? {
        return Ok(Some((
            compute_ram_nullifier_sha384(k_epoch, host, task_id, &org_id),
            "response:openai-organization".to_string(),
        )));
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
fn resolve_http_nullifier(
    k_epoch: &[u8; 32],
    host: &str,
    task_id: &str,
    is_primary: bool,
    qs2_proven: Option<&(String, String)>,
    resp_headers: &[(String, String)],
    session_google_project_id: Option<&str>,
    decoded_req_body: &[u8],
) -> Result<Option<(String, String)>> {
    if host_eq(host, "chatgpt.com") {
        // chatgpt.com MUST use the in-ZK QS-2 JWT nullifier; NEVER trust `chatgpt-account-id`.
        return Ok(qs2_proven.cloned());
    }

    if host_eq(host, "api.anthropic.com") || host_eq(host, "api.openai.com") {
        return extract_response_header_nullifier(k_epoch, host, task_id, resp_headers);
    }

    if host_eq(host, "daily-cloudcode-pa.googleapis.com") {
        let Some(sess_proj) = session_google_project_id else {
            // Never fall back to unverified client-supplied `"project"` without a prior
            // server-attested 2xx `:loadCodeAssist` response on this TLS session!
            return Ok(None);
        };
        let req_project = extract_google_project_from_request(decoded_req_body);
        if is_primary {
            let Some(req_proj) = req_project.as_deref() else {
                bail!("Google Cloud Code primary inference request missing canonical 'project' field");
            };
            if sess_proj != req_proj {
                bail!(
                    "Google project mismatch between verified :loadCodeAssist project and request project"
                );
            }
        } else if let Some(req_proj) = req_project.as_deref()
            && sess_proj != req_proj
        {
            bail!(
                "Google project mismatch between verified :loadCodeAssist project and request project"
            );
        }
        let nullifier_source = if sess_proj == "aicode-consumers" {
            tracing::warn!(
                host = %host,
                task_id = %task_id,
                "Google Cloud Code cloudaicompanionProject \"aicode-consumers\" is a shared consumer project ID (not unique per consumer user); tagging nullifier_source as google:cloudaicompanionProject(shared-consumer)"
            );
            "google:cloudaicompanionProject(shared-consumer)".to_string()
        } else {
            "google:cloudaicompanionProject".to_string()
        };
        return Ok(Some((
            compute_ram_nullifier_sha384(k_epoch, host, task_id, sess_proj),
            nullifier_source,
        )));
    }

    // Other hosts (e.g. local sim): priority order:
    // (1) proven QS-2 JWT nullifier
    if let Some(pair) = qs2_proven {
        return Ok(Some(pair.clone()));
    }
    // (2) raw response `anthropic-organization-id` or `openai-organization`
    if let Some(pair) = extract_response_header_nullifier(k_epoch, host, task_id, resp_headers)? {
        return Ok(Some(pair));
    }
    // (3) verified session `cloudaicompanionProject` (never fall back to unverified client `"project"`)
    if let Some(sess_proj) = session_google_project_id {
        if let Some(req_proj) = extract_google_project_from_request(decoded_req_body)
            && sess_proj != req_proj
        {
            bail!(
                "Google project mismatch between verified :loadCodeAssist project and request project"
            );
        }
        let nullifier_source = if sess_proj == "aicode-consumers" {
            tracing::warn!(
                host = %host,
                task_id = %task_id,
                "Google Cloud Code cloudaicompanionProject \"aicode-consumers\" is a shared consumer project ID (not unique per consumer user); tagging nullifier_source as google:cloudaicompanionProject(shared-consumer)"
            );
            "google:cloudaicompanionProject(shared-consumer)".to_string()
        } else {
            "google:cloudaicompanionProject".to_string()
        };
        return Ok(Some((
            compute_ram_nullifier_sha384(k_epoch, host, task_id, sess_proj),
            nullifier_source,
        )));
    }

    Ok(None)
}

fn resolve_relay_jwt_nullifier_spec(
    host: &str,
    task_id: Option<&str>,
    split: &SplitRequest,
) -> Result<Option<JwtNullifierSpec>> {
    if task_id.is_none() {
        return Ok(None);
    }
    let has_auth = split
        .record0_layout
        .secret_spans
        .iter()
        .any(|s| s.header_name.eq_ignore_ascii_case("authorization"));
    if !has_auth {
        return Ok(None);
    }
    if host_eq(host, "chatgpt.com") {
        let spec = locate_jwt_nullifier_spec_with_key(
            &split.record0_layout,
            &split.secret_bytes,
            JwtClaimKey::ChatgptUserId,
        )?;
        return Ok(Some(spec));
    }
    match locate_jwt_nullifier_spec(&split.record0_layout, &split.secret_bytes) {
        Ok(spec) => Ok(spec),
        Err(_) => Ok(None),
    }
}

fn build_ws_control_message(opcode_u8: u8, payload: Vec<u8>) -> Result<WsMessage> {
    if payload.len() > 125 {
        bail!(
            "WebSocket control frame payload ({} B) exceeds 125-byte RFC 6455 limit",
            payload.len()
        );
    }
    match opcode_u8 {
        x if x == WsOpcode::Ping as u8 => Ok(WsMessage::Ping(payload)),
        x if x == WsOpcode::Pong as u8 => Ok(WsMessage::Pong(payload)),
        x if x == WsOpcode::Close as u8 => {
            if payload.is_empty() {
                Ok(WsMessage::Close(None, String::new()))
            } else if payload.len() == 1 {
                bail!("invalid 1-byte WebSocket Close payload");
            } else {
                let code = u16::from_be_bytes([payload[0], payload[1]]);
                let reason = String::from_utf8(payload[2..].to_vec())
                    .context("invalid UTF-8 in WebSocket Close reason")?;
                Ok(WsMessage::Close(Some(code), reason))
            }
        }
        other => bail!("unsupported WebSocket control opcode {other:#04x} (expected Close/Ping/Pong)"),
    }
}

async fn verify_ws_frame_matches_message(
    ws_frame_bytes: &[u8],
    expected: &WsMessage,
) -> Result<()> {
    // [Audit3 MEDIUM-7] Require a SINGLE unfragmented, masked, canonical-length RFC 6455 frame
    // before decoding so a Byzantine Verifier cannot bloat `ws_frame_bytes` with many fragments.
    if ws_frame_bytes.len() < 6 {
        bail!(
            "Verifier-constructed client WebSocket frame too short ({} B)",
            ws_frame_bytes.len()
        );
    }
    if (ws_frame_bytes[0] & 0x80) == 0 {
        bail!("Verifier-constructed client WebSocket frame must be unfragmented (FIN=1)");
    }
    if (ws_frame_bytes[0] & 0x70) != 0 {
        bail!("Verifier-constructed client WebSocket frame has non-zero RSV bits");
    }
    if (ws_frame_bytes[1] & 0x80) == 0 {
        bail!("Verifier-constructed client WebSocket frame must be masked (MASK=1)");
    }
    let expected_payload_len = match expected {
        WsMessage::Text(s) => s.len(),
        WsMessage::Binary(b) | WsMessage::Ping(b) | WsMessage::Pong(b) => b.len(),
        WsMessage::Close(None, reason) => reason.len(),
        WsMessage::Close(Some(_), reason) => 2 + reason.len(),
    };
    let len7 = ws_frame_bytes[1] & 0x7f;
    let (extra_len_bytes, declared_len): (usize, usize) = match len7 {
        0..=125 => (0, len7 as usize),
        126 => {
            if ws_frame_bytes.len() < 8 {
                bail!("Verifier-constructed client WebSocket frame truncated in 16-bit length");
            }
            let n = u16::from_be_bytes([ws_frame_bytes[2], ws_frame_bytes[3]]) as usize;
            if n < 126 {
                bail!("Verifier-constructed client WebSocket frame uses non-canonical 16-bit length {n}");
            }
            (2, n)
        }
        127 => {
            if ws_frame_bytes.len() < 14 {
                bail!("Verifier-constructed client WebSocket frame truncated in 64-bit length");
            }
            let n64 = u64::from_be_bytes([
                ws_frame_bytes[2],
                ws_frame_bytes[3],
                ws_frame_bytes[4],
                ws_frame_bytes[5],
                ws_frame_bytes[6],
                ws_frame_bytes[7],
                ws_frame_bytes[8],
                ws_frame_bytes[9],
            ]);
            if (n64 >> 63) != 0 || n64 < 65536 {
                bail!("Verifier-constructed client WebSocket frame uses invalid/non-canonical 64-bit length {n64}");
            }
            let n = usize::try_from(n64)
                .map_err(|_| anyhow!("WebSocket frame 64-bit length overflows usize"))?;
            (8, n)
        }
        _ => unreachable!(),
    };
    let expected_total_len = 2usize
        .checked_add(extra_len_bytes)
        .and_then(|v| v.checked_add(4))
        .and_then(|v| v.checked_add(expected_payload_len))
        .ok_or_else(|| anyhow!("WebSocket frame length overflow"))?;
    if declared_len != expected_payload_len || ws_frame_bytes.len() != expected_total_len {
        bail!(
            "Verifier-constructed client WebSocket frame is fragmented or length-mismatched (wire={} B, declared_payload={} B, expected_wire={} B, expected_payload={} B)",
            ws_frame_bytes.len(),
            declared_len,
            expected_total_len,
            expected_payload_len
        );
    }

    let mut reader: &[u8] = ws_frame_bytes;
    let mut dec = WsStreamDecoder::new(true);
    let first = dec
        .read_next_message(&mut reader)
        .await
        .context("decode Verifier-constructed masked client WebSocket frame")?
        .ok_or_else(|| anyhow!("Verifier-constructed client WebSocket frame was empty"))?;
    if &first != expected {
        bail!("Verifier-constructed client WebSocket frame does not match Relay payload");
    }
    if let Some(extra) = dec
        .read_next_message(&mut reader)
        .await
        .context("trailing bytes in Verifier-constructed client WebSocket frame")?
    {
        bail!(
            "Verifier-constructed client WebSocket frame contained unexpected extra message: {extra:?}"
        );
    }
    Ok(())
}

// ============================================================================
// 7. TLS 1.3 Local Sim Handshake Verification (ONLY for `self-bench` / unit tests)
// ============================================================================

fn verify_server_handshake_local_sim_384(
    ch_hs: &[u8],
    sh_hs: &[u8],
    enc_records: &[RawRecord],
    s_hs_traffic: &[u8; 48],
) -> Result<([u8; 48], [u8; 48])> {
    let (s_hs_key, s_hs_iv) = derive_key_iv_256(s_hs_traffic);
    let mut hs_bytes = Vec::new();
    let mut seq = 0u64;
    for rec in enc_records {
        if rec.typ == CONTENT_CHANGE_CIPHER_SPEC {
            continue;
        }
        let (inner_type, pt) = decrypt_tls13_record_256(&s_hs_key, &s_hs_iv, seq, rec)?;
        seq += 1;
        if inner_type != CONTENT_HANDSHAKE {
            bail!("sim handshake: expected handshake record, got {inner_type}");
        }
        hs_bytes.extend_from_slice(&pt);
    }

    let msgs = parse_handshake_messages(&hs_bytes)?;
    let mut transcript = Vec::with_capacity(ch_hs.len() + sh_hs.len() + hs_bytes.len());
    transcript.extend_from_slice(ch_hs);
    transcript.extend_from_slice(sh_hs);

    let mut verified_sf = false;
    for (typ, raw_msg) in msgs {
        if typ == HS_FINISHED {
            if raw_msg.len() != 52 {
                bail!("sim SHA-384 Finished length {}", raw_msg.len());
            }
            let th_cv = sha384_bytes(&transcript);
            let sf_key: [u8; 48] = hkdf_expand_label_384(s_hs_traffic, b"finished", b"", 48)
                .try_into()
                .unwrap();
            let expected = hmac_sha384_native(&sf_key, &th_cv);
            if raw_msg[4..] != expected[..] {
                bail!("sim SHA-384 server Finished verify_data mismatch");
            }
            verified_sf = true;
        }
        transcript.extend_from_slice(&raw_msg);
    }
    if !verified_sf {
        bail!("sim SHA-384 server handshake missing Finished");
    }
    let h_ch_sf = sha384_bytes(&transcript);
    let leaf_sha = sha384_bytes(b"noldor-local-sim-cert-v1");
    Ok((h_ch_sf, leaf_sha))
}

fn verify_server_handshake_local_sim_256(
    ch_hs: &[u8],
    sh_hs: &[u8],
    enc_records: &[RawRecord],
    s_hs_traffic: &[u8; 32],
) -> Result<([u8; 32], [u8; 48])> {
    let (s_hs_key, s_hs_iv) = derive_key_iv(s_hs_traffic);
    let mut hs_bytes = Vec::new();
    let mut seq = 0u64;
    for rec in enc_records {
        if rec.typ == CONTENT_CHANGE_CIPHER_SPEC {
            continue;
        }
        let (inner_type, pt) = decrypt_tls13_record(&s_hs_key, &s_hs_iv, seq, rec)?;
        seq += 1;
        if inner_type != CONTENT_HANDSHAKE {
            bail!("sim handshake: expected handshake record, got {inner_type}");
        }
        hs_bytes.extend_from_slice(&pt);
    }

    let msgs = parse_handshake_messages(&hs_bytes)?;
    let mut transcript = Vec::with_capacity(ch_hs.len() + sh_hs.len() + hs_bytes.len());
    transcript.extend_from_slice(ch_hs);
    transcript.extend_from_slice(sh_hs);

    let mut verified_sf = false;
    for (typ, raw_msg) in msgs {
        if typ == HS_FINISHED {
            if raw_msg.len() != 36 {
                bail!("sim SHA-256 Finished length {}", raw_msg.len());
            }
            let th_cv = sha256_bytes(&transcript);
            let sf_key: [u8; 32] = hkdf_expand_label(s_hs_traffic, b"finished", b"", 32)
                .try_into()
                .unwrap();
            let expected = hmac_sha256_native(&sf_key, &th_cv);
            if raw_msg[4..] != expected[..] {
                bail!("sim SHA-256 server Finished verify_data mismatch");
            }
            verified_sf = true;
        }
        transcript.extend_from_slice(&raw_msg);
    }
    if !verified_sf {
        bail!("sim SHA-256 server handshake missing Finished");
    }
    let h_ch_sf = sha256_bytes(&transcript);
    let leaf_sha = sha384_bytes(b"noldor-local-sim-cert-v1");
    Ok((h_ch_sf, leaf_sha))
}

// ============================================================================
// 8. Verifier Server (Persistent PQ Daemon Link + Multi-Connection TLS Pool)
// ============================================================================

/// Configuration for the Verifier daemon handler.
#[derive(Debug, Clone)]
pub struct VerifierConfig {
    /// If `true`, Verifier advertises `prewarm_on_connect = true` so Relay pre-warms
    /// the Dual-Ferret pool right at daemon startup (amortizing cold setup before Turn 1).
    pub prewarm_on_connect: bool,
    /// Epoch label used to derive the verifier's keyed anti-Sybil nullifier HMAC key.
    pub nullifier_epoch: String,
    /// If `true`, enforces per-task account nullifier uniqueness via `nullifier_registry`
    /// and single-connection monotonic transcript extension.
    pub enforce_unique_task_nullifier: bool,
    /// Persistent or in-memory uniqueness registry tracking attested `(task_id, nullifier)` pairs.
    pub nullifier_registry: Arc<TaskNullifierRegistry>,
    /// If `true`, rejects primary HTTP/WS turns with `task_id` set unless `commit_before_decrypt == true`.
    pub require_commit_before_decrypt: bool,
    /// Optional live anti-cheat model allowlist + minimum reasoning effort policy.
    pub model_policy: Option<ModelPolicy>,
    /// INTERNAL ONLY (`self-bench` / tests): skips Mozilla WebPKI cert verification for
    /// loopback simulated TLS 1.3 servers. Always `false` in production CLI!
    pub(crate) allow_local_sim_no_webpki: bool,
}

impl VerifierConfig {
    pub fn production(prewarm_on_connect: bool) -> Self {
        Self {
            prewarm_on_connect,
            nullifier_epoch: DEFAULT_NULLIFIER_EPOCH.to_string(),
            enforce_unique_task_nullifier: false,
            nullifier_registry: Arc::new(TaskNullifierRegistry::new_in_memory()),
            require_commit_before_decrypt: false,
            model_policy: None,
            allow_local_sim_no_webpki: false,
        }
    }

    pub fn with_nullifier_epoch(mut self, epoch: String) -> Self {
        self.nullifier_epoch = epoch;
        self
    }

    pub fn with_enforce_unique_task_nullifier(mut self, enforce: bool) -> Self {
        self.enforce_unique_task_nullifier = enforce;
        self
    }

    pub fn with_nullifier_registry(mut self, registry: Arc<TaskNullifierRegistry>) -> Self {
        self.nullifier_registry = registry;
        self
    }

    pub fn with_require_commit_before_decrypt(mut self, require: bool) -> Self {
        self.require_commit_before_decrypt = require;
        self
    }

    pub fn with_model_policy(mut self, policy: Option<ModelPolicy>) -> Self {
        self.model_policy = policy;
        self
    }
}

#[derive(Zeroize, ZeroizeOnDrop)]
enum ClientKeyMaterial {
    Aes256 { key: [u8; 32], iv: [u8; 12] },
    Aes128 { key: [u8; 16], iv: [u8; 12] },
}

impl ClientKeyMaterial {
    fn encrypt_app_record(&self, seq: u64, plaintext: &[u8]) -> Result<RawRecord> {
        match self {
            Self::Aes256 { key, iv } => {
                encrypt_tls13_record_256(key, iv, seq, CONTENT_APPLICATION_DATA, plaintext)
            }
            Self::Aes128 { key, iv } => {
                encrypt_tls13_record(key, iv, seq, CONTENT_APPLICATION_DATA, plaintext)
            }
        }
    }
}

#[derive(Zeroize, ZeroizeOnDrop)]
enum ServerTrafficState {
    Aes256Sha384 {
        app_secret: [u8; 48],
        key: [u8; 32],
        iv: [u8; 12],
        seq: u64,
    },
    Aes128Sha256 {
        app_secret: [u8; 32],
        key: [u8; 16],
        iv: [u8; 12],
        seq: u64,
    },
}

impl ServerTrafficState {
    fn decrypt_record(&mut self, rec: &RawRecord) -> Result<(u8, Vec<u8>)> {
        match self {
            Self::Aes256Sha384 { key, iv, seq, .. } => {
                let next_seq = seq
                    .checked_add(1)
                    .ok_or_else(|| anyhow!("TLS 1.3 server sequence number overflow (u64::MAX)"))?;
                let res = decrypt_tls13_record_256(key, iv, *seq, rec)?;
                *seq = next_seq;
                Ok(res)
            }
            Self::Aes128Sha256 { key, iv, seq, .. } => {
                let next_seq = seq
                    .checked_add(1)
                    .ok_or_else(|| anyhow!("TLS 1.3 server sequence number overflow (u64::MAX)"))?;
                let res = decrypt_tls13_record(key, iv, *seq, rec)?;
                *seq = next_seq;
                Ok(res)
            }
        }
    }

    fn apply_key_update(&mut self) {
        match self {
            Self::Aes256Sha384 {
                app_secret,
                key,
                iv,
                seq,
            } => {
                *app_secret = derive_next_app_secret_384(app_secret);
                let (k, i) = derive_key_iv_256(app_secret);
                *key = k;
                *iv = i;
                *seq = 0;
            }
            Self::Aes128Sha256 {
                app_secret,
                key,
                iv,
                seq,
            } => {
                *app_secret = derive_next_app_secret(app_secret);
                let (k, i) = derive_key_iv(app_secret);
                *key = k;
                *iv = i;
                *seq = 0;
            }
        }
    }
}

enum PendingHandshake {
    AwaitingServerHello {
        host: String,
        ephem_pq: EphemeralX25519MlKem768,
        pq_share: Vec<u8>,
        ephem_x25519: EphemeralX25519,
        x25519_pub: [u8; 32],
    },
    AwaitingFlight {
        host: String,
        cipher_suite: u16,
        key_exchange_group: u16,
        ch_hs: Vec<u8>,
        sh_hs: Vec<u8>,
        z: Zeroizing<Vec<u8>>,
        h_ch_sh: Vec<u8>,
        s_hs_traffic: Zeroizing<Vec<u8>>,
    },
    AwaitingQs1Init {
        host: String,
        cipher_suite: u16,
        key_exchange_group: u16,
        z: Zeroizing<Vec<u8>>,
        server_cert_leaf_sha384: [u8; 48],
        hs_params: HandshakeParams,
        client_key_mat: ClientKeyMaterial,
        server_traffic: ServerTrafficState,
    },
}

struct ActiveWsState {
    validated_upgrade: ValidatedWsUpgrade,
    upgrade_headers_masked: String,
    upgrade_record0_masked_sha384: String,
    upgrade_headers_redacted: Vec<(String, String)>,
    server_decoder: WsStreamDecoder,
    task_id: Option<String>,
    account_nullifier_sha384: Option<String>,
    nullifier_source: Option<String>,
    last_response_id: Option<String>,
    last_response_body: Option<Vec<u8>>,
    last_response_preview: String,
}

struct ActiveTlsSession {
    host: String,
    cipher_suite: u16,
    key_exchange_group: u16,
    z: Zeroizing<Vec<u8>>,
    server_cert_leaf_sha384: [u8; 48],
    qs1_ctx: Option<MpzContext>,
    qs1_state: Option<Qs1ServerState>,
    client_key_mat: ClientKeyMaterial,
    client_seq: u64,
    server_traffic: Option<ServerTrafficState>,
    post_hs_buf: Vec<u8>,
    last_request_body: Option<Vec<u8>>,
    last_primary_request_body: Option<Vec<u8>>,
    last_primary_response_body: Option<Vec<u8>>,
    last_primary_response_preview: String,
    registered_task_nullifier: Option<(String, String)>,
    bound_task_id: Option<Option<String>>,
    google_project_id: Option<String>,
    ws_state: Option<ActiveWsState>,
    turns_completed: u64,
    force_close_after_turn: bool,
    closed_for_turns: bool,
    z_disclosure_forbidden: bool,
}

impl ActiveTlsSession {
    /// Irreversibly seals this session against any future turns or idle server-record decryption,
    /// immediately dropping & zeroizing `server_traffic`, QS-1 state, and all large request/response
    /// buffers / WebSocket decoder state while keeping `z` available until `CloseConnection` destroys
    /// the session (and performs close-time audit ONLY if `z_disclosure_forbidden` is `false`).
    fn close_for_turns(&mut self) {
        self.closed_for_turns = true;
        self.force_close_after_turn = true;
        self.qs1_state = None;
        self.qs1_ctx = None;
        self.server_traffic = None;
        self.post_hs_buf.clear();
        self.post_hs_buf.shrink_to_fit();
        self.last_request_body = None;
        self.last_primary_request_body = None;
        self.last_primary_response_body = None;
        self.last_primary_response_preview.clear();
        self.last_primary_response_preview.shrink_to_fit();
        self.ws_state = None;
    }
}

/// Summary stats returned when a Relay daemon disconnects from Verifier.
#[derive(Debug, Clone)]
pub struct VerifierDaemonSummary {
    pub turns_signed: u64,
    pub connections_opened: u64,
    pub rx_bytes: usize,
    pub tx_bytes: usize,
}

fn ensure_policy_rejected_prefix(err: anyhow::Error) -> String {
    let msg = format!("{err:#}");
    if msg.starts_with("POLICY_REJECTED:") {
        msg
    } else {
        format!("POLICY_REJECTED: {msg}")
    }
}

/// Checks or registers `(tid, nullifier)` against `session.registered_task_nullifier` and
/// `registry`. Returns `Ok(())` on fresh registration or matching active-session nullifier,
/// or `Err(error_message)` on duplicate / mismatch / registry I/O failure.
fn enforce_session_task_nullifier(
    session: &mut ActiveTlsSession,
    registry: &TaskNullifierRegistry,
    tid: &str,
    nullifier: &str,
) -> std::result::Result<(), String> {
    match session.registered_task_nullifier.as_ref() {
        None => match registry.check_and_record(tid, nullifier) {
            Ok(true) => {
                session.registered_task_nullifier = Some((tid.to_string(), nullifier.to_string()));
                Ok(())
            }
            Ok(false) => Err(format!(
                "SYBIL_DUPLICATE: account nullifier already attested for task_id={tid:?}"
            )),
            Err(e) => Err(format!("nullifier registry error: {e:#}")),
        },
        Some((prev_tid, prev_null)) => {
            if prev_tid != tid || prev_null != nullifier {
                Err(format!(
                    "SYBIL_DUPLICATE: keep-alive session nullifier/task mismatch for task_id={tid:?}"
                ))
            } else {
                Ok(())
            }
        }
    }
}

/// Runs one persistent PQ-encrypted Verifier daemon connection for a connected Relay.
pub async fn run_verifier_connection(
    sock: TcpStream,
    keypair: Arc<PqDualKeypair>,
    config: VerifierConfig,
) -> Result<VerifierDaemonSummary> {
    sock.set_nodelay(true)?;
    let counter = WireCounter::new();
    let counting = CountingStream::new(sock, counter.clone());

    // 1. Upgrade TCP link with 1-RTT Hybrid ML-KEM-1024 + X25519 -> AES-256-GCM,
    //    authenticated by Verifier's persistent Dual-PQ keypair (ML-DSA-87 + SLH-DSA-SHA2-256f).
    let pq_stream = timeout(
        PQ_HANDSHAKE_TIMEOUT,
        server_accept_pq_authenticated(counting, Some(&keypair)),
    )
    .await
    .map_err(|_| anyhow!("verifier PQ transport handshake timed out"))?
    .context("verifier PQ transport handshake failed")?;

    let (mux_handle, mux_driver) = spawn_mux(pq_stream)?;
    let mut ctrl = mux_handle.new_stream(b"ctrl")?;
    let mpz_session = build_mpz_session(mux_handle.clone());

    // Derive Verifier's per-epoch anti-Sybil nullifier HMAC key once for this connection.
    let k_epoch = keypair.derive_nullifier_epoch_key(&config.nullifier_epoch);

    // One persistent Dual-Ferret pool for ALL turns and ALL upstream TLS reconnects!
    let mut dual_ferret = DualFerretServer::new();
    let mut pending: HashMap<u64, PendingHandshake> = HashMap::new();
    let mut sessions: HashMap<u64, ActiveTlsSession> = HashMap::new();
    let mut hello_done = false;
    let mut prewarmed = false;
    let mut max_conn_id: u64 = 0;
    let mut max_turn_id: u64 = 0;
    let mut turns_signed: u64 = 0;
    let mut connections_opened: u64 = 0;

    loop {
        let Some(msg) =
            recv_ctrl_opt_with_timeout::<_, ClientMsg>(&mut ctrl, IDLE_CTRL_READ_TIMEOUT).await?
        else {
            break;
        };

        if !hello_done && !matches!(msg, ClientMsg::DaemonHello { .. } | ClientMsg::Shutdown) {
            send_ctrl(
                &mut ctrl,
                &ServerMsg::Error {
                    conn_id: None,
                    message: "DaemonHello must complete before any other command".to_string(),
                },
            )
            .await?;
            break;
        }

        match msg {
            ClientMsg::DaemonHello { protocol_version } => {
                if hello_done {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: None,
                            message: "duplicate DaemonHello rejected".to_string(),
                        },
                    )
                    .await?;
                    continue;
                }
                if protocol_version != DAEMON_PROTOCOL_VERSION {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: None,
                            message: format!(
                                "protocol version mismatch: relay={protocol_version}, verifier={DAEMON_PROTOCOL_VERSION}"
                            ),
                        },
                    )
                    .await?;
                    break;
                }
                hello_done = true;
                send_ctrl(
                    &mut ctrl,
                    &ServerMsg::DaemonHello {
                        protocol_version: DAEMON_PROTOCOL_VERSION,
                        prewarm_on_connect: config.prewarm_on_connect,
                        verifier_pubkey: keypair.verifying_key(),
                    },
                )
                .await?;
            }

            ClientMsg::PrewarmFerret { qs1_cots, qs2_cots } => {
                if prewarmed {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: None,
                            message: "Dual-Ferret pool already prewarmed".to_string(),
                        },
                    )
                    .await?;
                    continue;
                }
                if qs1_cots > MAX_PREWARM_QS1_COTS || qs2_cots > MAX_PREWARM_QS2_COTS {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: None,
                            message: format!(
                                "PrewarmFerret exceeds cap (qs1={qs1_cots} max={MAX_PREWARM_QS1_COTS}, qs2={qs2_cots} max={MAX_PREWARM_QS2_COTS})"
                            ),
                        },
                    )
                    .await?;
                    continue;
                }
                if dual_ferret.is_poisoned() {
                    bail!("DualFerretServer is poisoned before prewarm; terminating link");
                }
                send_ctrl(&mut ctrl, &ServerMsg::PrewarmReady).await?;
                let mut prewarm_ctx = mpz_session.new_context()?;
                dual_ferret
                    .prewarm_sequential(&mut prewarm_ctx, qs1_cots, qs2_cots)
                    .await
                    .context("verifier DualFerretServer prewarm_sequential")?;
                if dual_ferret.is_poisoned() {
                    bail!("DualFerretServer poisoned during prewarm; terminating link");
                }
                prewarmed = true;
            }

            ClientMsg::OpenConnection {
                conn_id,
                host,
                prefer_cnsa2: _,
            } => {
                if conn_id <= max_conn_id
                    || pending.contains_key(&conn_id)
                    || sessions.contains_key(&conn_id)
                {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!(
                                "invalid or non-increasing conn_id={conn_id} (max_conn_id={max_conn_id})"
                            ),
                        },
                    )
                    .await?;
                    continue;
                }
                if pending.len() >= MAX_PENDING_HANDSHAKES {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!(
                                "too many pending handshakes (max {MAX_PENDING_HANDSHAKES})"
                            ),
                        },
                    )
                    .await?;
                    continue;
                }
                if sessions.len() >= MAX_ACTIVE_SESSIONS {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!(
                                "too many active TLS sessions (max {MAX_ACTIVE_SESSIONS})"
                            ),
                        },
                    )
                    .await?;
                    continue;
                }
                if let Err(e) = validate_dns_host(&host) {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: e.to_string(),
                        },
                    )
                    .await?;
                    continue;
                }
                let (ephem_pq, pq_share) = EphemeralX25519MlKem768::generate()?;
                let (ephem_x25519, x25519_pub) = EphemeralX25519::generate()?;
                max_conn_id = conn_id;
                pending.insert(
                    conn_id,
                    PendingHandshake::AwaitingServerHello {
                        host,
                        ephem_pq,
                        pq_share: pq_share.clone(),
                        ephem_x25519,
                        x25519_pub,
                    },
                );
                send_ctrl(
                    &mut ctrl,
                    &ServerMsg::KeyShares {
                        conn_id,
                        x25519_mlkem768_share: pq_share,
                        x25519_pub,
                    },
                )
                .await?;
            }

            ClientMsg::ServerHello {
                conn_id,
                ch_hs,
                sh_hs,
            } => {
                let Some(PendingHandshake::AwaitingServerHello {
                    host,
                    ephem_pq,
                    pq_share,
                    ephem_x25519,
                    x25519_pub,
                }) = pending.remove(&conn_id)
                else {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!("no pending OpenConnection for conn_id={conn_id}"),
                        },
                    )
                    .await?;
                    continue;
                };

                let parsed_ch = match verifier_validate_client_hello(
                    &ch_hs,
                    &host,
                    &pq_share,
                    &x25519_pub,
                ) {
                    Ok(p) => p,
                    Err(e) => {
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!("ClientHello validation failed: {e:#}"),
                            },
                        )
                        .await?;
                        continue;
                    }
                };

                let allowed_ciphers = [
                    CIPHER_TLS_AES_256_GCM_SHA384,
                    CIPHER_TLS_AES_128_GCM_SHA256,
                ];
                let allowed_groups = [GROUP_X25519_MLKEM768, GROUP_X25519];
                let parsed_sh = match parse_server_hello_checked(
                    &sh_hs,
                    &parsed_ch.session_id,
                    &allowed_ciphers,
                    &allowed_groups,
                ) {
                    Ok(p) => p,
                    Err(e) => {
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!("parse ServerHello failed: {e:#}"),
                            },
                        )
                        .await?;
                        continue;
                    }
                };

                if !parsed_ch.offered_ciphers.contains(&parsed_sh.cipher_suite) {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!(
                                "ServerHello cipher suite 0x{:04x} was not offered in ClientHello",
                                parsed_sh.cipher_suite
                            ),
                        },
                    )
                    .await?;
                    continue;
                }

                // Decapsulate Verifier-owned ephemeral shared secret Z (64 B PQ or 32 B X25519).
                let z_res: Result<Vec<u8>> = match parsed_sh.key_share_group {
                    GROUP_X25519_MLKEM768 => {
                        if !parsed_ch.has_expected_pq_share {
                            Err(anyhow!(
                                "ServerHello selected X25519MLKEM768 but ClientHello did not offer Verifier's PQ share"
                            ))
                        } else {
                            ephem_pq
                                .decapsulate(&parsed_sh.server_key_share)
                                .map(|a| a.to_vec())
                        }
                    }
                    GROUP_X25519 => {
                        if !parsed_ch.has_expected_x25519_share {
                            Err(anyhow!(
                                "ServerHello selected X25519 but ClientHello did not offer Verifier's X25519 share"
                            ))
                        } else {
                            ephem_x25519
                                .agree(&parsed_sh.server_key_share)
                                .map(|a| a.to_vec())
                        }
                    }
                    other => Err(anyhow!(
                        "unsupported ServerHello key_share group: 0x{other:04x}"
                    )),
                };
                let z = match z_res {
                    Ok(z) => Zeroizing::new(z),
                    Err(e) => {
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!("key agreement/decapsulation failed: {e:#}"),
                            },
                        )
                        .await?;
                        continue;
                    }
                };

                let mut ch_sh = Vec::with_capacity(ch_hs.len() + sh_hs.len());
                ch_sh.extend_from_slice(&ch_hs);
                ch_sh.extend_from_slice(&sh_hs);

                let (h_ch_sh, s_hs_traffic) = match parsed_sh.cipher_suite {
                    CIPHER_TLS_AES_256_GCM_SHA384 => {
                        let h = sha384_bytes(&ch_sh);
                        let (_, _, s_hs) = derive_handshake_secrets_384(&z, &h);
                        (h.to_vec(), Zeroizing::new(s_hs.to_vec()))
                    }
                    CIPHER_TLS_AES_128_GCM_SHA256 => {
                        let h = sha256_bytes(&ch_sh);
                        let (_, _, s_hs) = derive_handshake_secrets_z(&z, &h);
                        (h.to_vec(), Zeroizing::new(s_hs.to_vec()))
                    }
                    other => {
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!(
                                    "unsupported TLS 1.3 cipher suite 0x{other:04x} (need 0x1302 or 0x1301)"
                                ),
                            },
                        )
                        .await?;
                        continue;
                    }
                };

                let s_hs_wire = s_hs_traffic.to_vec();
                pending.insert(
                    conn_id,
                    PendingHandshake::AwaitingFlight {
                        host,
                        cipher_suite: parsed_sh.cipher_suite,
                        key_exchange_group: parsed_sh.key_share_group,
                        ch_hs,
                        sh_hs,
                        z,
                        h_ch_sh,
                        s_hs_traffic,
                    },
                );

                let mut sh_key_msg = ServerMsg::ServerHandshakeKey {
                    conn_id,
                    cipher_suite: parsed_sh.cipher_suite,
                    key_exchange_group: parsed_sh.key_share_group,
                    s_hs_traffic: s_hs_wire,
                };
                let send_res = send_ctrl(&mut ctrl, &sh_key_msg).await;
                if let ServerMsg::ServerHandshakeKey {
                    ref mut s_hs_traffic,
                    ..
                } = sh_key_msg
                {
                    s_hs_traffic.zeroize();
                }
                send_res?;
            }

            ClientMsg::AbortOpen { conn_id, reason } => {
                pending.remove(&conn_id);
                tracing::debug!("verifier aborted pending conn_id={conn_id}: {reason}");
                send_ctrl(&mut ctrl, &ServerMsg::Ack).await?;
            }

            ClientMsg::ServerHandshakeFlight {
                conn_id,
                enc_hs_records,
            } => {
                let Some(PendingHandshake::AwaitingFlight {
                    host,
                    cipher_suite,
                    key_exchange_group,
                    ch_hs,
                    sh_hs,
                    z,
                    h_ch_sh,
                    s_hs_traffic,
                }) = pending.remove(&conn_id)
                else {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!("no pending handshake flight for conn_id={conn_id}"),
                        },
                    )
                    .await?;
                    continue;
                };

                // Verify server X.509 certificate chain (Mozilla WebPKI), CertificateVerify, ALPN, and ServerFinished,
                // derive full application keys, and build encrypted ClientFinished.
                let setup_res: Result<(
                    RawRecord,
                    Vec<u8>,
                    [u8; 48],
                    HandshakeParams,
                    ClientKeyMaterial,
                    ServerTrafficState,
                )> = (|| match cipher_suite {
                    CIPHER_TLS_AES_256_GCM_SHA384 => {
                        let s_hs_arr: [u8; 48] = s_hs_traffic
                            .as_slice()
                            .try_into()
                            .map_err(|_| anyhow!("invalid s_hs_traffic length for SHA-384"))?;
                        let h_ch_sh_arr: [u8; 48] = h_ch_sh
                            .as_slice()
                            .try_into()
                            .map_err(|_| anyhow!("invalid h_ch_sh length for SHA-384"))?;

                        let (h_ch_sf_arr, leaf_sha) = if config.allow_local_sim_no_webpki {
                            verify_server_handshake_local_sim_384(
                                &ch_hs,
                                &sh_hs,
                                &enc_hs_records,
                                &s_hs_arr,
                            )?
                        } else {
                            let verified = decrypt_and_verify_server_handshake_384(
                                &host,
                                &ch_hs,
                                &sh_hs,
                                &enc_hs_records,
                                &s_hs_arr,
                            )?;
                            if !verified.alpn.as_deref().is_none_or(|a| a == "http/1.1") {
                                bail!(
                                    "unsupported negotiated ALPN {:?}; noldor requires http/1.1",
                                    verified.alpn
                                );
                            }
                            let leaf_sha = sha384_bytes(&verified.server_certs_der[0]);
                            (verified.h_ch_sf, leaf_sha)
                        };

                        let native = derive_all_native_secrets_384(&z, &h_ch_sh_arr, &h_ch_sf_arr);
                        let cf = build_client_finished_record_384(&native.c_hs_traffic, &h_ch_sf_arr);
                        let params = HandshakeParams::Sha384 {
                            h_ch_sh: h_ch_sh_arr,
                            h_ch_sf: h_ch_sf_arr,
                            expected_s_hs_traffic: native.s_hs_traffic,
                        };
                        let ckm = ClientKeyMaterial::Aes256 {
                            key: native.client_key_0,
                            iv: native.client_iv_0,
                        };
                        let srv = ServerTrafficState::Aes256Sha384 {
                            app_secret: native.server_app_0,
                            key: native.server_key_0,
                            iv: native.server_iv_0,
                            seq: 0,
                        };
                        Ok((cf, h_ch_sf_arr.to_vec(), leaf_sha, params, ckm, srv))
                    }
                    CIPHER_TLS_AES_128_GCM_SHA256 => {
                        let s_hs_arr: [u8; 32] = s_hs_traffic
                            .as_slice()
                            .try_into()
                            .map_err(|_| anyhow!("invalid s_hs_traffic length for SHA-256"))?;
                        let h_ch_sh_arr: [u8; 32] = h_ch_sh
                            .as_slice()
                            .try_into()
                            .map_err(|_| anyhow!("invalid h_ch_sh length for SHA-256"))?;

                        let (h_ch_sf_arr, leaf_sha) = if config.allow_local_sim_no_webpki {
                            verify_server_handshake_local_sim_256(
                                &ch_hs,
                                &sh_hs,
                                &enc_hs_records,
                                &s_hs_arr,
                            )?
                        } else {
                            let verified = decrypt_and_verify_server_handshake(
                                &host,
                                &ch_hs,
                                &sh_hs,
                                &enc_hs_records,
                                &s_hs_arr,
                            )?;
                            if !verified.alpn.as_deref().is_none_or(|a| a == "http/1.1") {
                                bail!(
                                    "unsupported negotiated ALPN {:?}; noldor requires http/1.1",
                                    verified.alpn
                                );
                            }
                            let leaf_sha = sha384_bytes(&verified.server_certs_der[0]);
                            (verified.h_ch_sf, leaf_sha)
                        };

                        let native = derive_all_native_secrets_z(&z, &h_ch_sh_arr, &h_ch_sf_arr);
                        let cf = build_client_finished_record(&native.c_hs_traffic, &h_ch_sf_arr);
                        let params = HandshakeParams::Sha256 {
                            h_ch_sh: h_ch_sh_arr,
                            h_ch_sf: h_ch_sf_arr,
                            expected_s_hs_traffic: native.s_hs_traffic,
                        };
                        let ckm = ClientKeyMaterial::Aes128 {
                            key: native.client_key_0,
                            iv: native.client_iv_0,
                        };
                        let srv = ServerTrafficState::Aes128Sha256 {
                            app_secret: native.server_app_0,
                            key: native.server_key_0,
                            iv: native.server_iv_0,
                            seq: 0,
                        };
                        Ok((cf, h_ch_sf_arr.to_vec(), leaf_sha, params, ckm, srv))
                    }
                    other => Err(anyhow!("unsupported cipher suite 0x{other:04x}")),
                })();

                let (cf_record, h_ch_sf, leaf_sha, hs_params, client_key_mat, server_traffic) =
                    match setup_res {
                        Ok(v) => v,
                        Err(e) => {
                            send_ctrl(
                                &mut ctrl,
                                &ServerMsg::Error {
                                    conn_id: Some(conn_id),
                                    message: format!("server handshake verification failed: {e:#}"),
                                },
                            )
                            .await?;
                            continue;
                        }
                    };

                let z_len = z.len();
                // Wait for explicit `ClientMsg::BeginQs1Init` after Relay validates `HandshakeReady`
                // so a Relay-side mismatch never deadlocks MPZ context initialization!
                pending.insert(
                    conn_id,
                    PendingHandshake::AwaitingQs1Init {
                        host,
                        cipher_suite,
                        key_exchange_group,
                        z,
                        server_cert_leaf_sha384: leaf_sha,
                        hs_params,
                        client_key_mat,
                        server_traffic,
                    },
                );

                send_ctrl(
                    &mut ctrl,
                    &ServerMsg::HandshakeReady {
                        conn_id,
                        cipher_suite,
                        key_exchange_group,
                        z_len,
                        client_finished_record: cf_record,
                        h_ch_sh,
                        h_ch_sf,
                        server_cert_leaf_sha384: leaf_sha.to_vec(),
                    },
                )
                .await?;
            }

            ClientMsg::BeginQs1Init { conn_id } => {
                let Some(PendingHandshake::AwaitingQs1Init {
                    host,
                    cipher_suite,
                    key_exchange_group,
                    z,
                    server_cert_leaf_sha384,
                    hs_params,
                    client_key_mat,
                    server_traffic,
                }) = pending.remove(&conn_id)
                else {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!("no pending AwaitingQs1Init for conn_id={conn_id}"),
                        },
                    )
                    .await?;
                    continue;
                };

                if sessions.len() >= MAX_ACTIVE_SESSIONS {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!(
                                "too many active TLS sessions (max {MAX_ACTIVE_SESSIONS})"
                            ),
                        },
                    )
                    .await?;
                    continue;
                }
                if dual_ferret.is_poisoned() {
                    bail!("DualFerretServer poisoned before QS-1 init; terminating link");
                }

                send_ctrl(&mut ctrl, &ServerMsg::Qs1InitReady { conn_id }).await?;

                let mut qs1_ctx = mpz_session.new_context()?;
                let qs1_state = Qs1ServerState::init_connection_with_suite(
                    &mut qs1_ctx,
                    &dual_ferret,
                    &z,
                    &hs_params,
                )
                .await
                .with_context(|| format!("QS-1 server init_connection_with_suite conn={conn_id}"))?;
                if dual_ferret.is_poisoned() {
                    bail!("DualFerretServer poisoned during QS-1 init; terminating link");
                }

                connections_opened += 1;
                sessions.insert(
                    conn_id,
                    ActiveTlsSession {
                        host,
                        cipher_suite,
                        key_exchange_group,
                        z,
                        server_cert_leaf_sha384,
                        qs1_ctx: Some(qs1_ctx),
                        qs1_state: Some(qs1_state),
                        client_key_mat,
                        client_seq: 0,
                        server_traffic: Some(server_traffic),
                        post_hs_buf: Vec::new(),
                        last_request_body: None,
                        last_primary_request_body: None,
                        last_primary_response_body: None,
                        last_primary_response_preview: String::new(),
                        registered_task_nullifier: None,
                        bound_task_id: None,
                        google_project_id: None,
                        ws_state: None,
                        turns_completed: 0,
                        force_close_after_turn: false,
                        closed_for_turns: false,
                        z_disclosure_forbidden: false,
                    },
                );
            }

            ClientMsg::StartTurn {
                conn_id,
                turn_id,
                layout,
                body_delta,
                strict_body_zk,
                commit_before_decrypt,
                task_id,
                jwt_nullifier_spec,
                p_nonce,
            } => {
                if turn_id <= max_turn_id {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!(
                                "non-increasing turn_id={turn_id} (max_turn_id={max_turn_id})"
                            ),
                        },
                    )
                    .await?;
                    continue;
                }
                max_turn_id = turn_id;

                if let Some(ref tid) = task_id
                    && let Err(e) = validate_task_id(tid)
                {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!("invalid task_id: {e:#}"),
                        },
                    )
                    .await?;
                    continue;
                }
                if jwt_nullifier_spec.is_some() && task_id.is_none() {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: "jwt_nullifier_spec provided without task_id".to_string(),
                        },
                    )
                    .await?;
                    continue;
                }

                let Some(session) = sessions.get_mut(&conn_id) else {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!("unknown conn_id={conn_id}"),
                        },
                    )
                    .await?;
                    continue;
                };

                // [C-1] Refuse any HTTP turn on a closed or WebSocket-upgraded session.
                if session.closed_for_turns
                    || session.force_close_after_turn
                    || session.qs1_state.is_none()
                    || session.qs1_ctx.is_none()
                    || session.server_traffic.is_none()
                    || session.ws_state.is_some()
                {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!(
                                "session conn_id={conn_id} is closed for further turns (must CloseConnection)"
                            ),
                        },
                    )
                    .await?;
                    continue;
                }

                if dual_ferret.is_poisoned() {
                    bail!("DualFerretServer poisoned before StartTurn; terminating link");
                }

                let body = match decode_body_delta(session.last_request_body.as_deref(), &body_delta)
                {
                    Ok(b) => b,
                    Err(e) => {
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!("body delta decode failed: {e:#}"),
                            },
                        )
                        .await?;
                        continue;
                    }
                };

                let validated =
                    match verifier_validate_record0_layout(&layout, &session.host, body.len()) {
                        Ok(v) => v,
                        Err(e) => {
                            send_ctrl(
                                &mut ctrl,
                                &ServerMsg::Error {
                                    conn_id: Some(conn_id),
                                    message: format!("Record0Layout validation failed: {e:#}"),
                                },
                            )
                            .await?;
                            continue;
                        }
                    };

                // chatgpt.com MUST prove an immutable JWT user-ID claim inside QS-2 whenever task_id is set!
                if task_id.is_some()
                    && host_eq(&session.host, "chatgpt.com")
                    && jwt_nullifier_spec.is_none()
                {
                    session.close_for_turns();
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: "chatgpt.com requires an in-ZK QS-2 JWT nullifier spec when task_id is set (chatgpt-account-id is spoofable and never trusted)".to_string(),
                        },
                    )
                    .await?;
                    continue;
                }

                if let Some(ref spec) = jwt_nullifier_spec {
                    // [Audit1 HIGH-1] Pin JwtClaimKey::ChatgptUserId exclusively on chatgpt.com
                    // so one OpenAI JWT cannot produce two distinct nullifiers (chatgpt_user_id vs sub).
                    if host_eq(&session.host, "chatgpt.com")
                        && spec.claim_key != JwtClaimKey::ChatgptUserId
                    {
                        session.close_for_turns();
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!(
                                    "chatgpt.com requires JwtClaimKey::ChatgptUserId (got {:?}); fallback to 'sub' is forbidden",
                                    spec.claim_key.name()
                                ),
                            },
                        )
                        .await?;
                        continue;
                    }
                    if let Err(e) = validate_jwt_nullifier_spec(&layout, spec) {
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!("JwtNullifierSpec validation failed: {e:#}"),
                            },
                        )
                        .await?;
                        continue;
                    }
                    if layout.secret_block_indices().is_empty() {
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: "JwtNullifierSpec requested but Record0Layout has no secret blocks".to_string(),
                            },
                        )
                        .await?;
                        continue;
                    }
                }

                let is_primary =
                    is_primary_http_inference(&session.host, &validated.method, &validated.target);

                // [Audit2 CRITICAL-1 / Audit3 CRITICAL-1] Enforce immutable task_id binding on
                // keep-alive HTTP TLS sessions: once a task nullifier is registered, reject ANY
                // subsequent turn (primary OR non-primary) that drops (`None`) or changes `task_id`;
                // also reject attaching a `task_id` to a session started without one, or changing
                // the bound `task_id` on primary turns when unique-nullifier enforcement is active.
                if let Some((ref prev_tid, _)) = session.registered_task_nullifier
                    && task_id.as_deref() != Some(prev_tid.as_str())
                {
                    let msg = format!(
                        "SYBIL_DUPLICATE: cannot drop or change task_id on active TLS session ({prev_tid:?} -> {task_id:?})"
                    );
                    session.close_for_turns();
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: msg,
                        },
                    )
                    .await?;
                    continue;
                }
                if let Some(ref bound) = session.bound_task_id {
                    if bound.is_none() && task_id.is_some() {
                        session.close_for_turns();
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!(
                                    "SYBIL_DUPLICATE: cannot attach task_id={task_id:?} to active TLS session started without task_id"
                                ),
                            },
                        )
                        .await?;
                        continue;
                    }
                    if config.enforce_unique_task_nullifier && is_primary && bound != &task_id {
                        let msg = format!(
                            "SYBIL_DUPLICATE: cannot change bound task_id on active TLS session ({bound:?} -> {task_id:?})"
                        );
                        session.close_for_turns();
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: msg,
                            },
                        )
                        .await?;
                        continue;
                    }
                }
                if is_primary || task_id.is_some() {
                    session.bound_task_id.get_or_insert_with(|| task_id.clone());
                }

                // [Audit2 MEDIUM-2] On chatgpt.com with anti-Sybil enforcement active, forbid
                // secondary auth headers (Cookie / x-api-key / api-key) and pin primary inference
                // requests to canonical `/backend-api/codex/responses`.
                if task_id.is_some()
                    && config.enforce_unique_task_nullifier
                    && host_eq(&session.host, "chatgpt.com")
                {
                    if let Some(bad_hdr) = validated
                        .secret_header_names
                        .iter()
                        .find(|h| is_chatgpt_forbidden_secondary_auth_header(h))
                    {
                        session.close_for_turns();
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!(
                                    "POLICY_REJECTED: chatgpt.com forbids secondary auth header {bad_hdr:?} when task_id anti-Sybil is enforced"
                                ),
                            },
                        )
                        .await?;
                        continue;
                    }
                    if is_primary && !is_canonical_chatgpt_codex_responses_target(&validated.target)
                    {
                        session.close_for_turns();
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!(
                                    "POLICY_REJECTED: chatgpt.com primary HTTP turn must target canonical /backend-api/codex/responses (got {:?})",
                                    validated.target
                                ),
                            },
                        )
                        .await?;
                        continue;
                    }
                }

                // [Audit1 HIGH-3 / Audit3 CRITICAL-1] Verifier-enforced commit_before_decrypt
                // policy on primary turns whenever task_id is set OR session already holds a
                // registered task nullifier.
                if config.require_commit_before_decrypt
                    && is_primary
                    && (task_id.is_some() || session.registered_task_nullifier.is_some())
                    && !commit_before_decrypt
                {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: "POLICY_REJECTED: verifier requires commit_before_decrypt=true when task_id is set".to_string(),
                        },
                    )
                    .await?;
                    continue;
                }

                let req_body_encoding_str = validated
                    .content_encoding
                    .as_deref()
                    .unwrap_or("identity");
                let decoded_req_body = match decode_request_body_for_json(&body, req_body_encoding_str)
                {
                    Ok(b) => b,
                    Err(e) => {
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!("request body Content-Encoding decode failed: {e:#}"),
                            },
                        )
                        .await?;
                        continue;
                    }
                };

                // [Audit2 HIGH-1 / Audit3 HIGH-4] Forbid `x-goog-user-project` on Google Cloud Code
                // whenever anti-Sybil tracking is active, and UNCONDITIONALLY harden `:loadCodeAssist`
                // against query-parameter, header, or nested JSON project overrides!
                let is_load_code_assist =
                    is_google_load_code_assist(&session.host, &validated.method, &validated.target);
                let has_goog_user_project_hdr = validated
                    .secret_header_names
                    .iter()
                    .any(|h| h.eq_ignore_ascii_case("x-goog-user-project"));
                if has_goog_user_project_hdr
                    && (is_load_code_assist
                        || (host_eq(&session.host, "daily-cloudcode-pa.googleapis.com")
                            && (config.enforce_unique_task_nullifier || task_id.is_some())))
                {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: "POLICY_REJECTED: daily-cloudcode-pa.googleapis.com request must not include x-goog-user-project header".to_string(),
                        },
                    )
                    .await?;
                    continue;
                }
                if is_load_code_assist {
                    if load_code_assist_target_has_disallowed_query(&validated.target) {
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!(
                                    "POLICY_REJECTED: :loadCodeAssist target contains disallowed query parameters: {:?}",
                                    validated.target
                                ),
                            },
                        )
                        .await?;
                        continue;
                    }
                    match load_code_assist_request_has_project_override(&decoded_req_body) {
                        Ok(false) => {}
                        Ok(true) => {
                            send_ctrl(
                                &mut ctrl,
                                &ServerMsg::Error {
                                    conn_id: Some(conn_id),
                                    message: "POLICY_REJECTED: :loadCodeAssist request must not include a caller-chosen project override".to_string(),
                                },
                            )
                            .await?;
                            continue;
                        }
                        Err(e) => {
                            send_ctrl(
                                &mut ctrl,
                                &ServerMsg::Error {
                                    conn_id: Some(conn_id),
                                    message: format!("POLICY_REJECTED: invalid :loadCodeAssist request body: {e:#}"),
                                },
                            )
                            .await?;
                            continue;
                        }
                    }
                }

                // Live endpoint-aware ModelPolicy request check BEFORE prove_record0 / BodyRecords AND BEFORE TaskNullifierRegistry!
                let req_policy_info: Option<ExtractedRequestPolicyInfo> = if is_primary
                    && let Some(ref mp) = config.model_policy
                    && mp.is_active()
                {
                    match mp.validate_request_for_endpoint(
                        Some(&session.host),
                        Some(&validated.target),
                        &decoded_req_body,
                    ) {
                        Ok(info) => Some(info),
                        Err(e) => {
                            send_ctrl(
                                &mut ctrl,
                                &ServerMsg::Error {
                                    conn_id: Some(conn_id),
                                    message: ensure_policy_rejected_prefix(e),
                                },
                            )
                            .await?;
                            continue;
                        }
                    }
                } else {
                    extract_request_model_and_effort_for_endpoint(
                        Some(&session.host),
                        Some(&validated.target),
                        &decoded_req_body,
                    )
                    .ok()
                };

                // [Audit2 HIGH-2] Reject opaque server-side state references (`previous_response_id`,
                // `conversation`, `prompt`, `cachedContent`, etc.) and duplicate-key JSON on Turn 1
                // primary inference requests!
                if is_primary
                    && session.last_primary_request_body.is_none()
                    && (task_id.is_some()
                        || config.enforce_unique_task_nullifier
                        || config.model_policy.as_ref().is_some_and(|m| m.is_active()))
                {
                    match parse_json_value_no_duplicate_keys(&decoded_req_body) {
                        Ok(val) => {
                            if let Some(field) = request_has_opaque_server_state(&val) {
                                session.close_for_turns();
                                send_ctrl(
                                    &mut ctrl,
                                    &ServerMsg::Error {
                                        conn_id: Some(conn_id),
                                        message: format!(
                                            "POLICY_REJECTED: Turn 1 primary inference request must not reference opaque server-side state ({field})"
                                        ),
                                    },
                                )
                                .await?;
                                continue;
                            }
                        }
                        Err(e) => {
                            session.close_for_turns();
                            send_ctrl(
                                &mut ctrl,
                                &ServerMsg::Error {
                                    conn_id: Some(conn_id),
                                    message: format!(
                                        "POLICY_REJECTED: invalid or duplicate-key JSON in primary request body: {e:#}"
                                    ),
                                },
                            )
                            .await?;
                            continue;
                        }
                    }
                }

                // Early anti-Sybil check on already-registered keep-alive HTTP sessions:
                // reject task_id swaps or prompt-reset / non-extending transcripts BEFORE burning ZK or RTT!
                if config.enforce_unique_task_nullifier
                    && is_primary
                    && let (Some(tid), Some((prev_tid, _))) =
                        (task_id.as_deref(), session.registered_task_nullifier.as_ref())
                {
                    if prev_tid != tid {
                        let msg = format!(
                            "SYBIL_DUPLICATE: cannot change task_id on active TLS session ({prev_tid:?} -> {tid:?})"
                        );
                        session.close_for_turns();
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: msg,
                            },
                        )
                        .await?;
                        continue;
                    }
                    let extends_prev = session
                        .last_primary_request_body
                        .as_deref()
                        .is_some_and(|prev| {
                            primary_request_extends_previous(
                                prev,
                                &decoded_req_body,
                                session.last_primary_response_body.as_deref(),
                                &session.last_primary_response_preview,
                            )
                        });
                    if !extends_prev {
                        session.close_for_turns();
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: "SYBIL_DUPLICATE: primary request on keep-alive connection does not monotonically extend previous turn transcript".to_string(),
                            },
                        )
                        .await?;
                        continue;
                    }
                }

                // [Audit1 HIGH-3 & HIGH-4] On daily-cloudcode-pa.googleapis.com primary turns with task_id,
                // require prior 2xx :loadCodeAssist session project matching canonical request "project",
                // and run TaskNullifierRegistry::check_and_record BEFORE Record 0 / BodyRecords!
                let mut nullifier_checked_early = false;
                if is_primary
                    && host_eq(&session.host, "daily-cloudcode-pa.googleapis.com")
                    && let Some(tid) = task_id.as_deref()
                {
                    let Some(sess_proj) = session.google_project_id.as_deref() else {
                        session.close_for_turns();
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: "missing verified Google :loadCodeAssist cloudaicompanionProject before primary inference with task_id".to_string(),
                            },
                        )
                        .await?;
                        continue;
                    };
                    let Some(req_proj) = extract_google_project_from_request(&decoded_req_body)
                    else {
                        session.close_for_turns();
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: "Google Cloud Code primary inference request missing canonical 'project' field".to_string(),
                            },
                        )
                        .await?;
                        continue;
                    };
                    if sess_proj != req_proj {
                        session.close_for_turns();
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: "Google project mismatch between verified :loadCodeAssist project and request project".to_string(),
                            },
                        )
                        .await?;
                        continue;
                    }
                    if config.enforce_unique_task_nullifier {
                        let google_null =
                            compute_ram_nullifier_sha384(&k_epoch, &session.host, tid, sess_proj);
                        if let Err(err_msg) = enforce_session_task_nullifier(
                            session,
                            &config.nullifier_registry,
                            tid,
                            &google_null,
                        ) {
                            session.close_for_turns();
                            send_ctrl(
                                &mut ctrl,
                                &ServerMsg::Error {
                                    conn_id: Some(conn_id),
                                    message: err_msg,
                                },
                            )
                            .await?;
                            continue;
                        }
                        nullifier_checked_early = true;
                    }
                }

                let nullifier_salt = match (task_id.as_deref(), jwt_nullifier_spec.as_ref()) {
                    (Some(tid), Some(_)) => {
                        Some(derive_nullifier_salt(&k_epoch, &session.host, tid))
                    }
                    _ => None,
                };

                let body_record_count = if body.is_empty() {
                    0
                } else {
                    body.len().div_ceil(MAX_TLS_PLAINTEXT)
                };
                let record0_seq = session.client_seq;
                let Some(after_rec0_seq) = record0_seq.checked_add(1) else {
                    session.close_for_turns();
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: "TLS client sequence number overflow".to_string(),
                        },
                    )
                    .await?;
                    continue;
                };
                if after_rec0_seq
                    .checked_add(body_record_count as u64)
                    .is_none()
                {
                    session.close_for_turns();
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: "TLS client sequence number overflow for body records"
                                .to_string(),
                        },
                    )
                    .await?;
                    continue;
                }

                session.last_request_body = Some(body.clone());
                session.client_seq = after_rec0_seq;

                // [Audit1 CRITICAL-3 / Audit2 #2] Forbid Z disclosure BEFORE handing out any
                // encrypted request record in commit_before_decrypt mode; restore ONLY AFTER
                // nullifier checks, ModelPolicy, Dual-PQ signing, and released ResponseChunk!
                let prev_z_forbidden = session.z_disclosure_forbidden;
                if commit_before_decrypt {
                    session.z_disclosure_forbidden = true;
                }

                // [H-3] Joint turn session ID derived from both Relay p_nonce and Verifier v_nonce.
                let mut v_nonce = [0u8; 32];
                fill_os_random(&mut v_nonce)?;
                let sid = derive_joint_turn_sid(
                    conn_id,
                    turn_id,
                    record0_seq,
                    &layout.masked_inner_plaintext,
                    &p_nonce,
                    &v_nonce,
                );

                send_ctrl(
                    &mut ctrl,
                    &ServerMsg::TurnReady {
                        conn_id,
                        turn_id,
                        record0_seq,
                        body_record_count,
                        v_nonce,
                        nullifier_salt,
                    },
                )
                .await?;

                // 1. Record 0: 100% preventive Dual-QuickSilver + MASCOT OLE-GHASH (+ optional QS-2 JWT nullifier)!
                let effective_tid = task_id.as_deref().unwrap_or("");
                let jwt_arg = match (jwt_nullifier_spec.as_ref(), nullifier_salt) {
                    (Some(spec), Some(salt)) => Some((
                        spec,
                        derive_effective_qs2_salt(&session.host, effective_tid, &salt),
                    )),
                    _ => None,
                };
                let rec0_res = {
                    let qs1_state = session
                        .qs1_state
                        .as_mut()
                        .ok_or_else(|| anyhow!("missing qs1_state on active session"))?;
                    let qs1_ctx = session
                        .qs1_ctx
                        .as_mut()
                        .ok_or_else(|| anyhow!("missing qs1_ctx on active session"))?;
                    qs1_state
                        .prove_record0_with_nullifier(qs1_ctx, record0_seq, &layout, sid, jwt_arg)
                        .await
                };
                let rec0_out = match rec0_res {
                    Ok(out) => out,
                    Err(e) => {
                        tracing::warn!(
                            "verifier prove_record0 failed on conn={conn_id} turn={turn_id}: {e:#}"
                        );
                        session.close_for_turns();
                        let _ = send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!("prove_record0 failed: {e:#}"),
                            },
                        )
                        .await;
                        // [C-6] Tear down daemon link cleanly so a desynced DualFerret pool is NEVER reused.
                        return Err(e.context(format!(
                            "verifier prove_record0 failed conn={conn_id} turn={turn_id}"
                        )));
                    }
                };
                if dual_ferret.is_poisoned() {
                    session.close_for_turns();
                    bail!("DualFerretServer poisoned during prove_record0; terminating link");
                }

                let qs2_proven_nullifier: Option<(String, String)> = match (
                    task_id.as_deref(),
                    jwt_nullifier_spec.as_ref(),
                    rec0_out.qs2_nullifier_hash,
                ) {
                    (Some(tid), Some(spec), Some(qs2_hash)) => Some((
                        finalize_qs2_nullifier_sha384(&k_epoch, &session.host, tid, &qs2_hash),
                        format!("qs2-jwt:{}", spec.claim_key.name()),
                    )),
                    (Some(_), Some(_), None) => {
                        session.close_for_turns();
                        bail!("QS-2 JWT nullifier requested but prove_record0 returned None");
                    }
                    _ => None,
                };

                // [Audit1 HIGH-3] Immediately enforce TaskNullifierRegistry on chatgpt.com HTTP
                // (and any QS-2 JWT nullifier) right after Record 0, BEFORE BodyRecords / strict body ZK!
                if config.enforce_unique_task_nullifier
                    && is_primary
                    && !nullifier_checked_early
                    && let (Some(tid), Some((nullifier, _))) =
                        (task_id.as_deref(), qs2_proven_nullifier.as_ref())
                {
                    if let Err(err_msg) = enforce_session_task_nullifier(
                        session,
                        &config.nullifier_registry,
                        tid,
                        nullifier,
                    ) {
                        session.close_for_turns();
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: err_msg,
                            },
                        )
                        .await?;
                        continue;
                    }
                    nullifier_checked_early = true;
                }

                // 2. Body Records (Records 1..K)
                let body_commit_sha384: [u8; 48];
                if strict_body_zk {
                    // Signal post-Record-0 gate passed before entering QS-1 body proofs.
                    send_ctrl(&mut ctrl, &ServerMsg::Record0Ok { conn_id, turn_id }).await?;
                    let mut body_records = Vec::with_capacity(body_record_count);
                    for (idx, chunk) in body.chunks(MAX_TLS_PLAINTEXT).enumerate() {
                        let seq = session.client_seq;
                        session.client_seq = session
                            .client_seq
                            .checked_add(1)
                            .ok_or_else(|| anyhow!("TLS client sequence number overflow"))?;
                        let mut inner = Vec::with_capacity(chunk.len() + 1);
                        inner.extend_from_slice(chunk);
                        inner.push(CONTENT_APPLICATION_DATA);
                        let b_sid = derive_body_record_sid(&sid, idx as u64);
                        let body_res = {
                            let qs1_state = session
                                .qs1_state
                                .as_mut()
                                .ok_or_else(|| anyhow!("missing qs1_state on active session"))?;
                            let qs1_ctx = session
                                .qs1_ctx
                                .as_mut()
                                .ok_or_else(|| anyhow!("missing qs1_ctx on active session"))?;
                            qs1_state
                                .prove_plaintext_record(qs1_ctx, seq, &inner, b_sid)
                                .await
                        };
                        match body_res {
                            Ok(rec) => body_records.push(rec),
                            Err(e) => {
                                tracing::warn!(
                                    "verifier prove_plaintext_record failed conn={conn_id} turn={turn_id}: {e:#}"
                                );
                                session.close_for_turns();
                                let _ = send_ctrl(
                                    &mut ctrl,
                                    &ServerMsg::Error {
                                        conn_id: Some(conn_id),
                                        message: format!("prove_plaintext_record failed: {e:#}"),
                                    },
                                )
                                .await;
                                return Err(e.context(format!(
                                    "verifier prove_plaintext_record failed conn={conn_id} turn={turn_id}"
                                )));
                            }
                        }
                    }
                    if dual_ferret.is_poisoned() {
                        session.close_for_turns();
                        bail!(
                            "DualFerretServer poisoned during prove_plaintext_record; terminating link"
                        );
                    }
                    body_commit_sha384 =
                        compute_body_commit_sha384(conn_id, turn_id, &body, &body_records);
                } else {
                    let first_body_seq = session.client_seq;
                    let mut body_records = Vec::with_capacity(body_record_count);
                    for chunk in body.chunks(MAX_TLS_PLAINTEXT) {
                        let seq = session.client_seq;
                        session.client_seq = session
                            .client_seq
                            .checked_add(1)
                            .ok_or_else(|| anyhow!("TLS client sequence number overflow"))?;
                        let rec = session.client_key_mat.encrypt_app_record(seq, chunk)?;
                        body_records.push(rec);
                    }
                    body_commit_sha384 =
                        compute_body_commit_sha384(conn_id, turn_id, &body, &body_records);
                    let commit_msg = fast_body_commit_signing_msg(
                        conn_id,
                        turn_id,
                        first_body_seq,
                        &body_commit_sha384,
                    );
                    let commit_sig_mldsa87 =
                        keypair.sign_fast_mldsa87(FAST_BODY_COMMIT_SIG_CTX, &commit_msg)?;
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::BodyRecords {
                            conn_id,
                            turn_id,
                            first_body_seq,
                            records: body_records,
                            body_commit_sha384: body_commit_sha384.to_vec(),
                            commit_sig_mldsa87,
                        },
                    )
                    .await?;
                }

                // 3. Live streaming (or commit_before_decrypt buffered) response decryption loop
                let mut tracker = HttpResponseStreamTracker::for_method(&validated.method);
                let mut buffered_plaintext: Vec<u8> = Vec::new();
                let mut upstream_closed = false;
                let mut turn_aborted = false;
                let mut turn_error: Option<String> = None;

                loop {
                    let Some(next_msg) =
                        recv_ctrl_opt_with_timeout::<_, ClientMsg>(&mut ctrl, CTRL_READ_TIMEOUT)
                            .await?
                    else {
                        session.close_for_turns();
                        turn_aborted = true;
                        break;
                    };

                    match next_msg {
                        ClientMsg::ServerRecord {
                            conn_id: r_conn,
                            turn_id: r_turn,
                            record,
                        } if r_conn == conn_id && r_turn == turn_id => {
                            if record.typ == CONTENT_CHANGE_CIPHER_SPEC {
                                // RFC 8446 §5: ChangeCipherSpec is forbidden after handshake completes.
                                session.close_for_turns();
                                turn_error =
                                    Some("unexpected post-handshake ChangeCipherSpec record".into());
                                break;
                            }

                            if let Err(e) = validate_app_record_bounds(&record) {
                                session.close_for_turns();
                                turn_error =
                                    Some(format!("invalid server TLS record bounds: {e:#}"));
                                break;
                            }

                            let (inner_type, pt) = match session
                                .server_traffic
                                .as_mut()
                                .ok_or_else(|| anyhow!("server traffic state dropped"))
                                .and_then(|st| st.decrypt_record(&record))
                            {
                                Ok(v) => v,
                                Err(e) => {
                                    session.close_for_turns();
                                    turn_error =
                                        Some(format!("server record decrypt failed: {e:#}"));
                                    break;
                                }
                            };

                            match inner_type {
                                CONTENT_HANDSHAKE => {
                                    if session.post_hs_buf.len().saturating_add(pt.len())
                                        > MAX_POST_HS_BUF_BYTES
                                    {
                                        session.close_for_turns();
                                        turn_error = Some(format!(
                                            "post-handshake buffer exceeded {} bytes",
                                            MAX_POST_HS_BUF_BYTES
                                        ));
                                        break;
                                    }
                                    session.post_hs_buf.extend_from_slice(&pt);
                                    if let Err(e) = drain_post_handshake_messages(
                                        &mut session.post_hs_buf,
                                        session
                                            .server_traffic
                                            .as_mut()
                                            .expect("server_traffic present"),
                                        &mut session.force_close_after_turn,
                                    ) {
                                        session.close_for_turns();
                                        turn_error =
                                            Some(format!("post-handshake message error: {e:#}"));
                                        break;
                                    }
                                    send_ctrl(
                                        &mut ctrl,
                                        &ServerMsg::ResponseChunk {
                                            conn_id,
                                            turn_id,
                                            plaintext: Vec::new(),
                                            is_complete: false,
                                            upstream_closed: false,
                                        },
                                    )
                                    .await?;
                                }
                                CONTENT_ALERT => {
                                    // [M-1] Require exact TLS 1.3 warning close_notify `[1, 0]`.
                                    if pt == [1, 0] {
                                        tracker.mark_eof();
                                        upstream_closed = true;
                                        session.close_for_turns();
                                        if tracker.is_complete() {
                                            if !commit_before_decrypt {
                                                send_ctrl(
                                                    &mut ctrl,
                                                    &ServerMsg::ResponseChunk {
                                                        conn_id,
                                                        turn_id,
                                                        plaintext: Vec::new(),
                                                        is_complete: true,
                                                        upstream_closed: true,
                                                    },
                                                )
                                                .await?;
                                            }
                                            break;
                                        } else {
                                            turn_error = Some(
                                                "server sent close_notify before HTTP response completed"
                                                    .into(),
                                            );
                                            break;
                                        }
                                    } else {
                                        let lvl = pt.first().copied().unwrap_or(0);
                                        let desc = pt.get(1).copied().unwrap_or(0);
                                        session.close_for_turns();
                                        turn_error = Some(format!(
                                            "upstream TLS alert during response: level={lvl} desc={desc} len={}",
                                            pt.len()
                                        ));
                                        break;
                                    }
                                }
                                CONTENT_APPLICATION_DATA => {
                                    // [M-1] Disallow interleaved incomplete post-handshake fragments.
                                    if !session.post_hs_buf.is_empty() {
                                        session.close_for_turns();
                                        turn_error = Some(format!(
                                            "incomplete post-handshake message ({} B) buffered before ApplicationData",
                                            session.post_hs_buf.len()
                                        ));
                                        break;
                                    }
                                    let was_headers_complete = tracker.headers_complete();
                                    if let Err(e) = tracker.feed(&pt) {
                                        session.close_for_turns();
                                        turn_error = Some(if commit_before_decrypt {
                                            "HTTP response framing error (details withheld under commit_before_decrypt)"
                                                .into()
                                        } else {
                                            format!("HTTP response framing error: {e:#}")
                                        });
                                        break;
                                    }

                                    // [Audit1 HIGH-3] Early response-header TaskNullifierRegistry check
                                    // the INSTANT final HTTP response headers complete — BEFORE forwarding
                                    // or buffering ANY body chunks!
                                    if !was_headers_complete
                                        && tracker.headers_complete()
                                        && !nullifier_checked_early
                                        && config.enforce_unique_task_nullifier
                                        && is_primary
                                        && let Some(tid) = task_id.as_deref()
                                        && let Some(raw_hdrs) = tracker.raw_response_headers()
                                    {
                                        match extract_response_header_nullifier(
                                            &k_epoch,
                                            &session.host,
                                            tid,
                                            raw_hdrs,
                                        ) {
                                            Ok(Some((nullifier, _))) => {
                                                if let Err(err_msg) =
                                                    enforce_session_task_nullifier(
                                                        session,
                                                        &config.nullifier_registry,
                                                        tid,
                                                        &nullifier,
                                                    )
                                                {
                                                    session.close_for_turns();
                                                    turn_error = Some(err_msg);
                                                    break;
                                                }
                                                nullifier_checked_early = true;
                                            }
                                            Ok(None) => {
                                                if host_eq(&session.host, "api.anthropic.com")
                                                    || host_eq(&session.host, "api.openai.com")
                                                {
                                                    session.close_for_turns();
                                                    turn_error = Some(format!(
                                                        "missing verified account nullifier header for primary inference on host={} with task_id={:?}",
                                                        session.host, task_id
                                                    ));
                                                    break;
                                                }
                                            }
                                            Err(e) => {
                                                session.close_for_turns();
                                                turn_error = Some(if commit_before_decrypt {
                                                    "account nullifier extraction failed (details withheld under commit_before_decrypt)"
                                                        .into()
                                                } else {
                                                    format!(
                                                        "account nullifier extraction failed: {e:#}"
                                                    )
                                                });
                                                break;
                                            }
                                        }
                                    }

                                    let is_complete = tracker.is_complete();
                                    if commit_before_decrypt {
                                        if buffered_plaintext.len().saturating_add(pt.len())
                                            > MAX_COMMIT_BEFORE_DECRYPT_BYTES
                                        {
                                            session.close_for_turns();
                                            turn_error = Some(format!(
                                                "commit_before_decrypt response exceeded buffer limit ({MAX_COMMIT_BEFORE_DECRYPT_BYTES} B)"
                                            ));
                                            break;
                                        }
                                        buffered_plaintext.extend_from_slice(&pt);
                                        if is_complete {
                                            break;
                                        }
                                        send_ctrl(
                                            &mut ctrl,
                                            &ServerMsg::ResponseChunk {
                                                conn_id,
                                                turn_id,
                                                plaintext: Vec::new(),
                                                is_complete: false,
                                                upstream_closed: false,
                                            },
                                        )
                                        .await?;
                                    } else {
                                        send_ctrl(
                                            &mut ctrl,
                                            &ServerMsg::ResponseChunk {
                                                conn_id,
                                                turn_id,
                                                plaintext: pt,
                                                is_complete,
                                                upstream_closed: false,
                                            },
                                        )
                                        .await?;
                                        if is_complete {
                                            break;
                                        }
                                    }
                                }
                                other => {
                                    session.close_for_turns();
                                    turn_error = Some(format!(
                                        "unexpected TLS 1.3 inner content type {other}"
                                    ));
                                    break;
                                }
                            }
                        }

                        ClientMsg::ServerEof {
                            conn_id: r_conn,
                            turn_id: r_turn,
                        } if r_conn == conn_id && r_turn == turn_id => {
                            // [C-7] NEVER accept unauthenticated TCP EOF as valid response termination
                            // (even in UntilEof mode — UntilEof MUST terminate via TLS close_notify `[1, 0]`).
                            upstream_closed = true;
                            session.close_for_turns();
                            if !tracker.is_complete() {
                                turn_error = Some(
                                    "unauthenticated upstream TCP EOF before HTTP response completed (missing TLS close_notify)"
                                        .into(),
                                );
                                break;
                            }
                            if !commit_before_decrypt {
                                send_ctrl(
                                    &mut ctrl,
                                    &ServerMsg::ResponseChunk {
                                        conn_id,
                                        turn_id,
                                        plaintext: Vec::new(),
                                        is_complete: true,
                                        upstream_closed: true,
                                    },
                                )
                                .await?;
                            }
                            break;
                        }

                        ClientMsg::AbortTurn {
                            conn_id: r_conn,
                            turn_id: r_turn,
                            reason,
                        } if r_conn == conn_id && r_turn == turn_id => {
                            tracing::debug!(
                                "verifier turn aborted conn={conn_id} turn={turn_id}: {reason}"
                            );
                            // [C-1] Permanently seal session against any further StartTurn!
                            session.close_for_turns();
                            send_ctrl(&mut ctrl, &ServerMsg::Ack).await?;
                            turn_aborted = true;
                            break;
                        }

                        other => {
                            session.close_for_turns();
                            bail!(
                                "unexpected ClientMsg during active turn conn={conn_id} turn={turn_id}: {other:?}"
                            );
                        }
                    }
                }

                if turn_aborted {
                    session.close_for_turns();
                    continue;
                }
                if let Some(err_msg) = turn_error {
                    session.close_for_turns();
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: err_msg,
                        },
                    )
                    .await?;
                    continue;
                }

                // 4. Parse response, compute Anti-Sybil nullifier & enforce TaskNullifierRegistry
                //    BEFORE releasing buffered plaintext (in commit_before_decrypt mode) or signing!
                let parsed_resp = match tracker.parsed_summary() {
                    Ok(p) => p,
                    Err(e) => {
                        session.close_for_turns();
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: if commit_before_decrypt {
                                    "response summary error (details withheld under commit_before_decrypt)"
                                        .into()
                                } else {
                                    format!("response summary error: {e:#}")
                                },
                            },
                        )
                        .await?;
                        continue;
                    }
                };

                // Capture Google Cloud Code `cloudaicompanionProject` from `:loadCodeAssist` response.
                if is_google_load_code_assist(&session.host, &validated.method, &validated.target)
                    && (200..300).contains(&parsed_resp.status_code)
                    && let Some(proj) = extract_google_project_from_load_code_assist(&parsed_resp.body)
                {
                    if let Some(ref prev_proj) = session.google_project_id
                        && prev_proj != &proj
                    {
                        // [Audit1 LOW-1] Never echo withheld response fields in commit_before_decrypt errors.
                        let msg = if commit_before_decrypt {
                            "conflicting loadCodeAssist cloudaicompanionProject on session"
                                .to_string()
                        } else {
                            format!(
                                "conflicting loadCodeAssist cloudaicompanionProject on session ({prev_proj:?} vs {proj:?})"
                            )
                        };
                        session.close_for_turns();
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: msg,
                            },
                        )
                        .await?;
                        continue;
                    }
                    if proj == "aicode-consumers" {
                        tracing::warn!(
                            conn_id,
                            host = %session.host,
                            "Google :loadCodeAssist returned shared consumer project \"aicode-consumers\" (not unique per consumer user)"
                        );
                    }
                    session.google_project_id = Some(proj);
                }

                // [Audit2 HIGH-4 / MEDIUM-1] Never extract or stamp response-header/session
                // account nullifiers onto non-primary HTTP receipts (e.g. GET /v1/responses/...,
                // /count_tokens, :loadCodeAssist) when unique task nullifiers are enforced.
                let (account_nullifier_sha384, nullifier_source) =
                    if !is_primary && config.enforce_unique_task_nullifier {
                        (None, None)
                    } else {
                        match task_id.as_deref() {
                            Some(tid) => match resolve_http_nullifier(
                                &k_epoch,
                                &session.host,
                                tid,
                                is_primary,
                                qs2_proven_nullifier.as_ref(),
                                &parsed_resp.headers,
                                session.google_project_id.as_deref(),
                                &decoded_req_body,
                            ) {
                                Ok(Some((nullifier, source))) => (Some(nullifier), Some(source)),
                                Ok(None) => (None, None),
                                Err(e) => {
                                    session.close_for_turns();
                                    send_ctrl(
                                        &mut ctrl,
                                        &ServerMsg::Error {
                                            conn_id: Some(conn_id),
                                            message: if commit_before_decrypt {
                                                "account nullifier extraction failed (details withheld under commit_before_decrypt)"
                                                    .into()
                                            } else {
                                                format!("account nullifier extraction failed: {e:#}")
                                            },
                                        },
                                    )
                                    .await?;
                                    continue;
                                }
                            },
                            None => (None, None),
                        }
                    };

                // Fail-closed: if task_id is set on a primary inference endpoint AND
                // (enforce_unique_task_nullifier OR host is one of the 4 known LLM hosts),
                // a verified account nullifier MUST be present!
                if task_id.is_some()
                    && is_primary
                    && (config.enforce_unique_task_nullifier || is_known_llm_host(&session.host))
                    && account_nullifier_sha384.is_none()
                {
                    session.close_for_turns();
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!(
                                "missing verified account nullifier for primary inference on host={} with task_id={:?}",
                                session.host, task_id
                            ),
                        },
                    )
                    .await?;
                    continue;
                }

                // Multi-turn-safe TaskNullifierRegistry enforcement (BEFORE ModelPolicy response check,
                // signing, or revealing commit_before_decrypt plaintext!).
                if config.enforce_unique_task_nullifier
                    && is_primary
                    && let (Some(tid), Some(nullifier)) = (
                        task_id.as_deref(),
                        account_nullifier_sha384.as_deref(),
                    )
                {
                    if !nullifier_checked_early {
                        if let Err(err_msg) = enforce_session_task_nullifier(
                            session,
                            &config.nullifier_registry,
                            tid,
                            nullifier,
                        ) {
                            session.close_for_turns();
                            send_ctrl(
                                &mut ctrl,
                                &ServerMsg::Error {
                                    conn_id: Some(conn_id),
                                    message: err_msg,
                                },
                            )
                            .await?;
                            continue;
                        }
                    } else if session
                        .registered_task_nullifier
                        .as_ref()
                        .is_none_or(|(rt, rn)| rt != tid || rn != nullifier)
                    {
                        session.close_for_turns();
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!(
                                    "SYBIL_DUPLICATE: keep-alive session nullifier/task mismatch for task_id={tid:?}"
                                ),
                            },
                        )
                        .await?;
                        continue;
                    }
                }

                // Live ModelPolicy post-response check (including HTTP status validation) BEFORE
                // signing SignedReceipt AND BEFORE releasing commit_before_decrypt plaintext!
                let resp_policy_info = extract_response_model_and_effort(&parsed_resp.body);
                if is_primary
                    && let Some(ref mp) = config.model_policy
                    && mp.is_active()
                {
                    let req_info_ref = req_policy_info
                        .as_ref()
                        .expect("req_policy_info validated before send");
                    if let Err(e) = mp.validate_response_with_status(
                        req_info_ref,
                        Some(&parsed_resp.status_line),
                        &parsed_resp.body,
                        parsed_resp.response_model.as_deref(),
                    ) {
                        session.close_for_turns();
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: if commit_before_decrypt {
                                    "POLICY_REJECTED: upstream response failed model/reasoning policy validation"
                                        .into()
                                } else {
                                    ensure_policy_rejected_prefix(e)
                                },
                            },
                        )
                        .await?;
                        continue;
                    }
                }

                let receipt_resp_body =
                    sanitize_response_body_for_receipt(&session.host, &parsed_resp.body);

                // [Audit3 CRITICAL-1] Defense-in-depth: never overwrite continuity baseline if a
                // registered task session somehow saw task_id == None.
                if is_primary && !(session.registered_task_nullifier.is_some() && task_id.is_none())
                {
                    session.last_primary_request_body = Some(decoded_req_body.into_owned());
                    session.last_primary_response_body = Some(receipt_resp_body.clone());
                    session.last_primary_response_preview =
                        parsed_resp.response_text_preview.clone();
                }

                let keep_alive_ok =
                    parsed_resp.keep_alive && !session.force_close_after_turn && !upstream_closed;
                if !keep_alive_ok || session.force_close_after_turn || upstream_closed {
                    // [C-1] Seal session immediately when not keep-alive / upstream closed / forced close.
                    session.close_for_turns();
                }

                let reused_tls_connection = session.turns_completed > 0;
                session.turns_completed += 1;
                turns_signed += 1;

                let (parsed_req_model, req_prompt_preview) = parse_request_model_and_summary(
                    &body,
                    validated.content_encoding.as_deref(),
                );
                let req_model = parsed_req_model.or_else(|| {
                    req_policy_info
                        .as_ref()
                        .and_then(|i| i.raw_model.clone())
                });
                let request_reasoning_effort = req_policy_info
                    .as_ref()
                    .and_then(|i| i.effective_effort)
                    .map(|e| e.as_str().to_string());
                let response_model = parsed_resp
                    .response_model
                    .or(resp_policy_info.raw_model);
                let response_reasoning_effort = resp_policy_info
                    .echoed_effort
                    .map(|e| e.as_str().to_string());

                let req_body_encoding = validated
                    .content_encoding
                    .unwrap_or_else(|| "identity".to_string());
                let req_body_zstd = zstd::encode_all(body.as_slice(), 3)
                    .context("zstd compress request body for receipt")?;
                let resp_body_zstd = zstd::encode_all(receipt_resp_body.as_slice(), 3)
                    .context("zstd compress response body for receipt")?;

                let receipt_payload = NoldorReceipt {
                    protocol: RECEIPT_PROTOCOL_ID.to_string(),
                    timestamp_utc: chrono::Utc::now().to_rfc3339(),
                    host: session.host.clone(),
                    tls_version: "TLS 1.3".to_string(),
                    cipher_suite: cipher_suite_name(session.cipher_suite).to_string(),
                    key_exchange_group: key_exchange_group_name(session.key_exchange_group)
                        .to_string(),
                    base_ot: "ML-KEM-1024+ChouOrlandi".to_string(),
                    signature_scheme: "ML-DSA-87+SLH-DSA-SHA2-256f".to_string(),
                    request_line: validated.request_line,
                    request_headers_masked: render_masked_headers(&layout),
                    record0_masked_sha384: hex::encode(sha384_bytes(
                        &layout.masked_inner_plaintext,
                    )),
                    secret_header_names: validated.secret_header_names,
                    request_body_sha384: hex::encode(sha384_bytes(&body)),
                    request_body_bytes: body.len(),
                    request_model: req_model,
                    request_prompt_preview: req_prompt_preview,
                    request_body_encoding: req_body_encoding,
                    request_body_zstd_b64: base64_encode(&req_body_zstd),
                    body_commit_sha384: hex::encode(body_commit_sha384),
                    strict_body_zk,
                    response_status: parsed_resp.status_line,
                    response_status_code: parsed_resp.status_code,
                    response_headers_redacted: redact_headers_for_receipt(&parsed_resp.headers),
                    response_body_sha384: hex::encode(sha384_bytes(&receipt_resp_body)),
                    response_body_bytes: receipt_resp_body.len(),
                    response_model,
                    response_text_preview: parsed_resp.response_text_preview,
                    response_body_zstd_b64: base64_encode(&resp_body_zstd),
                    server_cert_leaf_sha384: hex::encode(session.server_cert_leaf_sha384),
                    turn_index: turn_id,
                    conn_id,
                    reused_tls_connection,
                    task_id,
                    account_nullifier_sha384,
                    nullifier_source,
                    commit_before_decrypt,
                    request_reasoning_effort,
                    response_reasoning_effort,
                    noldor_version: Some(crate::VERSION.to_string()),
                };

                let signed_receipt = SignedReceipt::sign(receipt_payload, &keypair)?;
                let signed_receipt_json = serde_json::to_vec(&signed_receipt)
                    .context("serialize SignedReceipt JSON for TurnComplete")?;
                let turn_complete_msg = ServerMsg::TurnComplete {
                    conn_id,
                    turn_id,
                    signed_receipt_json,
                    keep_alive_ok,
                };
                // [Audit3 MEDIUM-8] Pre-check serialized TurnComplete wire size BEFORE releasing
                // `buffered_plaintext` and BEFORE restoring `session.z_disclosure_forbidden`!
                let turn_complete_wire_size = bincode::serialized_size(&turn_complete_msg)
                    .context("measure TurnComplete wire size")?
                    as usize;
                if turn_complete_wire_size > MAX_CTRL_MSG_BYTES {
                    session.close_for_turns();
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!(
                                "TurnComplete receipt exceeds MAX_CTRL_MSG_BYTES ({turn_complete_wire_size} > {MAX_CTRL_MSG_BYTES})"
                            ),
                        },
                    )
                    .await?;
                    continue;
                }

                // Commit-Before-Decrypt: release ALL buffered plaintext ONLY AFTER nullifier check,
                // ModelPolicy check, Dual-PQ receipt signature, AND TurnComplete wire-size check
                // have ALL succeeded! Restore `z_disclosure_forbidden` ONLY AFTER sending ResponseChunk!
                if commit_before_decrypt {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::ResponseChunk {
                            conn_id,
                            turn_id,
                            plaintext: buffered_plaintext,
                            is_complete: true,
                            upstream_closed,
                        },
                    )
                    .await?;
                    session.z_disclosure_forbidden = prev_z_forbidden;
                }

                send_ctrl(&mut ctrl, &turn_complete_msg).await?;
            }

            ClientMsg::StartWsUpgrade {
                conn_id,
                layout,
                p_nonce,
                task_id,
                jwt_nullifier_spec,
            } => {
                if let Some(ref tid) = task_id
                    && let Err(e) = validate_task_id(tid)
                {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!("invalid task_id: {e:#}"),
                        },
                    )
                    .await?;
                    continue;
                }
                if jwt_nullifier_spec.is_some() && task_id.is_none() {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: "jwt_nullifier_spec provided without task_id".to_string(),
                        },
                    )
                    .await?;
                    continue;
                }

                let Some(session) = sessions.get_mut(&conn_id) else {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!("unknown conn_id={conn_id}"),
                        },
                    )
                    .await?;
                    continue;
                };

                if session.closed_for_turns
                    || session.force_close_after_turn
                    || session.turns_completed != 0
                    || session.client_seq != 0
                    || session.ws_state.is_some()
                    || session.qs1_state.is_none()
                    || session.qs1_ctx.is_none()
                    || session.server_traffic.is_none()
                {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!(
                                "session conn_id={conn_id} is not eligible for StartWsUpgrade (must be fresh unused TLS connection)"
                            ),
                        },
                    )
                    .await?;
                    continue;
                }

                if dual_ferret.is_poisoned() {
                    bail!("DualFerretServer poisoned before StartWsUpgrade; terminating link");
                }

                let validated_upgrade = match validate_ws_upgrade_layout(&layout, &session.host) {
                    Ok(v) => v,
                    Err(e) => {
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!("WebSocket upgrade layout validation failed: {e:#}"),
                            },
                        )
                        .await?;
                        continue;
                    }
                };

                // [Audit2 MEDIUM-2] On chatgpt.com with anti-Sybil enforcement active, forbid
                // secondary auth headers (Cookie / x-api-key / api-key) and pin WS upgrades to
                // canonical `/backend-api/codex/responses`.
                if task_id.is_some()
                    && config.enforce_unique_task_nullifier
                    && host_eq(&session.host, "chatgpt.com")
                {
                    if let Some(bad_hdr) = validated_upgrade
                        .secret_header_names
                        .iter()
                        .find(|h| is_chatgpt_forbidden_secondary_auth_header(h))
                    {
                        session.close_for_turns();
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!(
                                    "POLICY_REJECTED: chatgpt.com WebSocket upgrade forbids secondary auth header {bad_hdr:?} when task_id anti-Sybil is enforced"
                                ),
                            },
                        )
                        .await?;
                        continue;
                    }
                    if !is_canonical_chatgpt_codex_responses_target(&validated_upgrade.target) {
                        session.close_for_turns();
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!(
                                    "POLICY_REJECTED: chatgpt.com WebSocket upgrade must target canonical /backend-api/codex/responses (got {:?})",
                                    validated_upgrade.target
                                ),
                            },
                        )
                        .await?;
                        continue;
                    }
                }

                if task_id.is_some()
                    && host_eq(&session.host, "chatgpt.com")
                    && jwt_nullifier_spec.is_none()
                {
                    session.close_for_turns();
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: "chatgpt.com WebSocket upgrade requires an in-ZK QS-2 JWT nullifier spec when task_id is set (chatgpt-account-id is never trusted)".to_string(),
                        },
                    )
                    .await?;
                    continue;
                }

                if let Some(ref spec) = jwt_nullifier_spec {
                    // [Audit1 HIGH-1] Pin JwtClaimKey::ChatgptUserId exclusively on chatgpt.com.
                    if host_eq(&session.host, "chatgpt.com")
                        && spec.claim_key != JwtClaimKey::ChatgptUserId
                    {
                        session.close_for_turns();
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!(
                                    "chatgpt.com WebSocket upgrade requires JwtClaimKey::ChatgptUserId (got {:?}); fallback to 'sub' is forbidden",
                                    spec.claim_key.name()
                                ),
                            },
                        )
                        .await?;
                        continue;
                    }
                    if let Err(e) = validate_jwt_nullifier_spec(&layout, spec) {
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!("JwtNullifierSpec validation failed: {e:#}"),
                            },
                        )
                        .await?;
                        continue;
                    }
                    if layout.secret_block_indices().is_empty() {
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: "JwtNullifierSpec requested but Record0Layout has no secret blocks".to_string(),
                            },
                        )
                        .await?;
                        continue;
                    }
                }

                let nullifier_salt = match (task_id.as_deref(), jwt_nullifier_spec.as_ref()) {
                    (Some(tid), Some(_)) => {
                        Some(derive_nullifier_salt(&k_epoch, &session.host, tid))
                    }
                    _ => None,
                };

                let record0_seq = session.client_seq; // 0
                session.client_seq = 1;

                let mut v_nonce = [0u8; 32];
                fill_os_random(&mut v_nonce)?;
                let sid = derive_joint_turn_sid(
                    conn_id,
                    0,
                    record0_seq,
                    &layout.masked_inner_plaintext,
                    &p_nonce,
                    &v_nonce,
                );

                send_ctrl(
                    &mut ctrl,
                    &ServerMsg::WsUpgradeReady {
                        conn_id,
                        record0_seq,
                        v_nonce,
                        nullifier_salt,
                    },
                )
                .await?;

                let effective_tid = task_id.as_deref().unwrap_or("");
                let jwt_arg = match (jwt_nullifier_spec.as_ref(), nullifier_salt) {
                    (Some(spec), Some(salt)) => Some((
                        spec,
                        derive_effective_qs2_salt(&session.host, effective_tid, &salt),
                    )),
                    _ => None,
                };
                let rec0_res = {
                    let qs1_state = session
                        .qs1_state
                        .as_mut()
                        .ok_or_else(|| anyhow!("missing qs1_state on active session"))?;
                    let qs1_ctx = session
                        .qs1_ctx
                        .as_mut()
                        .ok_or_else(|| anyhow!("missing qs1_ctx on active session"))?;
                    qs1_state
                        .prove_record0_with_nullifier(qs1_ctx, record0_seq, &layout, sid, jwt_arg)
                        .await
                };
                let rec0_out = match rec0_res {
                    Ok(out) => out,
                    Err(e) => {
                        tracing::warn!(
                            "verifier WS prove_record0 failed on conn={conn_id}: {e:#}"
                        );
                        session.close_for_turns();
                        let _ = send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!("WS prove_record0 failed: {e:#}"),
                            },
                        )
                        .await;
                        return Err(e.context(format!(
                            "verifier WS prove_record0 failed conn={conn_id}"
                        )));
                    }
                };
                if dual_ferret.is_poisoned() {
                    session.close_for_turns();
                    bail!("DualFerretServer poisoned during WS prove_record0; terminating link");
                }

                let mut account_nullifier_sha384: Option<String> = None;
                let mut nullifier_source: Option<String> = None;
                if let (Some(tid), Some(spec)) = (task_id.as_deref(), jwt_nullifier_spec.as_ref()) {
                    let Some(qs2_hash) = rec0_out.qs2_nullifier_hash else {
                        session.close_for_turns();
                        bail!("WS QS-2 JWT nullifier requested but prove_record0 returned None");
                    };
                    let nullifier =
                        finalize_qs2_nullifier_sha384(&k_epoch, &session.host, tid, &qs2_hash);
                    let source = format!("qs2-jwt:{}", spec.claim_key.name());

                    // Pre-check TaskNullifierRegistry RIGHT AT WS UPGRADE (after QS-2 proves JWT, BEFORE 101!)
                    // without burning the slot yet; the slot is atomically recorded on Turn 1 in WsStartTurn
                    // AFTER ModelPolicy::validate_request passes and BEFORE sending WsClientRecords upstream.
                    if config.enforce_unique_task_nullifier
                        && config.nullifier_registry.contains(tid, &nullifier)
                    {
                        session.close_for_turns();
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!(
                                    "SYBIL_DUPLICATE: WebSocket account nullifier already attested for task_id={tid:?}"
                                ),
                            },
                        )
                        .await?;
                        continue;
                    }

                    account_nullifier_sha384 = Some(nullifier);
                    nullifier_source = Some(source);
                }

                // Gate Relay to write Record 0 to upstream ONLY AFTER QS-2 & Sybil registry passed!
                send_ctrl(&mut ctrl, &ServerMsg::WsUpgradeRecord0Ok { conn_id }).await?;

                // 101 Switching Protocols handshake loop
                let mut upgrade_buf: Vec<u8> = Vec::new();
                let mut ws101: Option<Ws101Response> = None;
                let mut upgrade_aborted = false;
                let mut upgrade_error: Option<String> = None;

                loop {
                    let Some(next_msg) =
                        recv_ctrl_opt_with_timeout::<_, ClientMsg>(&mut ctrl, CTRL_READ_TIMEOUT)
                            .await?
                    else {
                        session.close_for_turns();
                        upgrade_aborted = true;
                        break;
                    };

                    match next_msg {
                        ClientMsg::WsServerRecord {
                            conn_id: r_conn,
                            record,
                        } if r_conn == conn_id => {
                            if record.typ == CONTENT_CHANGE_CIPHER_SPEC {
                                session.close_for_turns();
                                upgrade_error = Some(
                                    "unexpected post-handshake ChangeCipherSpec during WS 101"
                                        .into(),
                                );
                                break;
                            }
                            if let Err(e) = validate_app_record_bounds(&record) {
                                session.close_for_turns();
                                upgrade_error =
                                    Some(format!("invalid server TLS record bounds: {e:#}"));
                                break;
                            }
                            let (inner_type, pt) = match session
                                .server_traffic
                                .as_mut()
                                .ok_or_else(|| anyhow!("server traffic state dropped"))
                                .and_then(|st| st.decrypt_record(&record))
                            {
                                Ok(v) => v,
                                Err(e) => {
                                    session.close_for_turns();
                                    upgrade_error = Some(format!(
                                        "WS 101 server record decrypt failed: {e:#}"
                                    ));
                                    break;
                                }
                            };

                            match inner_type {
                                CONTENT_HANDSHAKE => {
                                    if session.post_hs_buf.len().saturating_add(pt.len())
                                        > MAX_POST_HS_BUF_BYTES
                                    {
                                        session.close_for_turns();
                                        upgrade_error = Some(format!(
                                            "post-handshake buffer exceeded {} bytes",
                                            MAX_POST_HS_BUF_BYTES
                                        ));
                                        break;
                                    }
                                    session.post_hs_buf.extend_from_slice(&pt);
                                    if let Err(e) = drain_post_handshake_messages(
                                        &mut session.post_hs_buf,
                                        session
                                            .server_traffic
                                            .as_mut()
                                            .expect("server_traffic present"),
                                        &mut session.force_close_after_turn,
                                    ) {
                                        session.close_for_turns();
                                        upgrade_error =
                                            Some(format!("post-handshake message error: {e:#}"));
                                        break;
                                    }
                                    send_ctrl(
                                        &mut ctrl,
                                        &ServerMsg::WsUpgradeProgress {
                                            conn_id,
                                            ready_101: false,
                                            raw_101_head: Vec::new(),
                                            leftover_server_bytes: Vec::new(),
                                            headers_redacted: Vec::new(),
                                            account_nullifier_sha384: None,
                                            nullifier_source: None,
                                        },
                                    )
                                    .await?;
                                }
                                CONTENT_ALERT => {
                                    let lvl = pt.first().copied().unwrap_or(0);
                                    let desc = pt.get(1).copied().unwrap_or(0);
                                    session.close_for_turns();
                                    upgrade_error = Some(format!(
                                        "upstream TLS alert during WS 101 upgrade: level={lvl} desc={desc}"
                                    ));
                                    break;
                                }
                                CONTENT_APPLICATION_DATA => {
                                    if !session.post_hs_buf.is_empty() {
                                        session.close_for_turns();
                                        upgrade_error = Some(format!(
                                            "incomplete post-handshake message ({} B) before WS 101 ApplicationData",
                                            session.post_hs_buf.len()
                                        ));
                                        break;
                                    }
                                    if upgrade_buf.len().saturating_add(pt.len())
                                        > 64 * 1024 + MAX_TLS_PLAINTEXT
                                    {
                                        session.close_for_turns();
                                        upgrade_error = Some(
                                            "WebSocket 101 response buffer exceeded cap".into(),
                                        );
                                        break;
                                    }
                                    upgrade_buf.extend_from_slice(&pt);
                                    match parse_and_verify_ws_101(
                                        &upgrade_buf,
                                        &validated_upgrade.sec_websocket_key,
                                    ) {
                                        Ok(Some(parsed)) => {
                                            ws101 = Some(parsed);
                                            break;
                                        }
                                        Ok(None) => {
                                            send_ctrl(
                                                &mut ctrl,
                                                &ServerMsg::WsUpgradeProgress {
                                                    conn_id,
                                                    ready_101: false,
                                                    raw_101_head: Vec::new(),
                                                    leftover_server_bytes: Vec::new(),
                                                    headers_redacted: Vec::new(),
                                                    account_nullifier_sha384: None,
                                                    nullifier_source: None,
                                                },
                                            )
                                            .await?;
                                        }
                                        Err(e) => {
                                            session.close_for_turns();
                                            upgrade_error = Some(format!(
                                                "WebSocket 101 verification failed: {e:#}"
                                            ));
                                            break;
                                        }
                                    }
                                }
                                other => {
                                    session.close_for_turns();
                                    upgrade_error = Some(format!(
                                        "unexpected TLS 1.3 inner content type {other} during WS 101"
                                    ));
                                    break;
                                }
                            }
                        }

                        ClientMsg::AbortTurn {
                            conn_id: r_conn,
                            reason,
                            ..
                        } if r_conn == conn_id => {
                            tracing::debug!("verifier WS upgrade aborted conn={conn_id}: {reason}");
                            session.close_for_turns();
                            send_ctrl(&mut ctrl, &ServerMsg::Ack).await?;
                            upgrade_aborted = true;
                            break;
                        }

                        other => {
                            session.close_for_turns();
                            bail!(
                                "unexpected ClientMsg during WS 101 upgrade conn={conn_id}: {other:?}"
                            );
                        }
                    }
                }

                if upgrade_aborted {
                    session.close_for_turns();
                    continue;
                }
                if let Some(err_msg) = upgrade_error {
                    session.close_for_turns();
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: err_msg,
                        },
                    )
                    .await?;
                    continue;
                }

                let ws101 = ws101.expect("ws101 must be Some on clean break");

                // Fallback nullifier extraction on non-chatgpt.com WS hosts if no QS-2 JWT nullifier was used.
                if let Some(tid) = task_id.as_deref()
                    && account_nullifier_sha384.is_none()
                {
                    match resolve_http_nullifier(
                        &k_epoch,
                        &session.host,
                        tid,
                        true,
                        None,
                        &ws101.headers,
                        session.google_project_id.as_deref(),
                        &[],
                    ) {
                        Ok(Some((nullifier, source))) => {
                            if config.enforce_unique_task_nullifier
                                && config.nullifier_registry.contains(tid, &nullifier)
                            {
                                session.close_for_turns();
                                send_ctrl(
                                    &mut ctrl,
                                    &ServerMsg::Error {
                                        conn_id: Some(conn_id),
                                        message: format!(
                                            "SYBIL_DUPLICATE: WebSocket account nullifier already attested for task_id={tid:?}"
                                        ),
                                    },
                                )
                                .await?;
                                continue;
                            }
                            account_nullifier_sha384 = Some(nullifier);
                            nullifier_source = Some(source);
                        }
                        Ok(None) => {}
                        Err(e) => {
                            session.close_for_turns();
                            send_ctrl(
                                &mut ctrl,
                                &ServerMsg::Error {
                                    conn_id: Some(conn_id),
                                    message: format!("WS account nullifier error: {e:#}"),
                                },
                            )
                            .await?;
                            continue;
                        }
                    }
                }

                // Fail-closed for WebSocket upgrades with task_id when no nullifier could be extracted.
                if task_id.is_some()
                    && (config.enforce_unique_task_nullifier || is_known_llm_host(&session.host))
                    && account_nullifier_sha384.is_none()
                {
                    session.close_for_turns();
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!(
                                "missing verified account nullifier for WebSocket upgrade on host={} with task_id={:?}",
                                session.host, task_id
                            ),
                        },
                    )
                    .await?;
                    continue;
                }

                // Initialize server WS decoder and feed any leftover frame bytes cleanly (preserving partial frames!).
                let mut server_decoder = WsStreamDecoder::new(false);
                let mut leftover_had_close = false;
                if !ws101.leftover.is_empty() {
                    match server_decoder.feed(&ws101.leftover) {
                        Ok(initial_msgs) => {
                            if initial_msgs
                                .iter()
                                .any(|m| matches!(m, WsMessage::Close(_, _)))
                            {
                                leftover_had_close = true;
                            }
                        }
                        Err(e) => {
                            session.close_for_turns();
                            send_ctrl(
                                &mut ctrl,
                                &ServerMsg::Error {
                                    conn_id: Some(conn_id),
                                    message: format!(
                                        "invalid WebSocket frame in 101 leftover bytes: {e:#}"
                                    ),
                                },
                            )
                            .await?;
                            continue;
                        }
                    }
                }

                let headers_redacted = redact_headers_for_receipt(&ws101.headers);
                let upgrade_headers_masked = render_masked_headers(&layout);
                let upgrade_record0_masked_sha384 =
                    hex::encode(sha384_bytes(&layout.masked_inner_plaintext));

                session.ws_state = Some(ActiveWsState {
                    validated_upgrade,
                    upgrade_headers_masked,
                    upgrade_record0_masked_sha384,
                    upgrade_headers_redacted: headers_redacted.clone(),
                    server_decoder,
                    task_id,
                    account_nullifier_sha384: account_nullifier_sha384.clone(),
                    nullifier_source: nullifier_source.clone(),
                    last_response_id: None,
                    last_response_body: None,
                    last_response_preview: String::new(),
                });
                if leftover_had_close {
                    session.close_for_turns();
                }

                send_ctrl(
                    &mut ctrl,
                    &ServerMsg::WsUpgradeProgress {
                        conn_id,
                        ready_101: true,
                        raw_101_head: ws101.raw_head,
                        leftover_server_bytes: ws101.leftover,
                        headers_redacted,
                        account_nullifier_sha384,
                        nullifier_source,
                    },
                )
                .await?;
            }

            ClientMsg::WsStartTurn {
                conn_id,
                turn_id,
                body_delta,
                strict_body_zk,
                commit_before_decrypt,
                task_id,
                p_nonce,
            } => {
                if turn_id <= max_turn_id {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!(
                                "non-increasing turn_id={turn_id} (max_turn_id={max_turn_id})"
                            ),
                        },
                    )
                    .await?;
                    continue;
                }
                max_turn_id = turn_id;

                if let Some(ref tid) = task_id
                    && let Err(e) = validate_task_id(tid)
                {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!("invalid task_id: {e:#}"),
                        },
                    )
                    .await?;
                    continue;
                }

                let Some(session) = sessions.get_mut(&conn_id) else {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!("unknown conn_id={conn_id}"),
                        },
                    )
                    .await?;
                    continue;
                };

                if session.closed_for_turns
                    || session.force_close_after_turn
                    || session.ws_state.is_none()
                    || session.server_traffic.is_none()
                {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!(
                                "WebSocket session conn_id={conn_id} is closed or not upgraded"
                            ),
                        },
                    )
                    .await?;
                    continue;
                }

                // Reject if any turn tries to change task_id from the upgrade's bound task_id!
                let ws_bound_task_id = session.ws_state.as_ref().unwrap().task_id.clone();
                if ws_bound_task_id != task_id {
                    session.close_for_turns();
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!(
                                "SYBIL_DUPLICATE: WebSocket turn task_id ({task_id:?}) does not match upgraded session task_id ({ws_bound_task_id:?})"
                            ),
                        },
                    )
                    .await?;
                    continue;
                }

                // [Audit1 HIGH-3 / Audit3 CRITICAL-1] Verifier-enforced commit_before_decrypt
                // policy on WS turns with task_id or registered task nullifier.
                if config.require_commit_before_decrypt
                    && (task_id.is_some() || session.registered_task_nullifier.is_some())
                    && !commit_before_decrypt
                {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: "POLICY_REJECTED: verifier requires commit_before_decrypt=true when task_id is set".to_string(),
                        },
                    )
                    .await?;
                    continue;
                }

                if strict_body_zk
                    && (dual_ferret.is_poisoned()
                        || session.qs1_state.is_none()
                        || session.qs1_ctx.is_none())
                {
                    session.close_for_turns();
                    bail!("DualFerretServer/QS-1 unavailable for strict_body_zk WsStartTurn");
                }

                let body = match decode_body_delta(session.last_request_body.as_deref(), &body_delta)
                {
                    Ok(b) => b,
                    Err(e) => {
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!("WS body delta decode failed: {e:#}"),
                            },
                        )
                        .await?;
                        continue;
                    }
                };

                // [Audit3 HIGH-3] Bound WS client turn payload BEFORE UTF-8 / JSON parsing!
                if body.len() > MAX_WS_FRAME_BYTES {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!(
                                "WS client turn payload ({} B) exceeds MAX_WS_FRAME_BYTES ({MAX_WS_FRAME_BYTES} B)",
                                body.len()
                            ),
                        },
                    )
                    .await?;
                    continue;
                }

                let body_str = match std::str::from_utf8(&body) {
                    Ok(s) => s,
                    Err(e) => {
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!("WS client turn payload is not valid UTF-8: {e}"),
                            },
                        )
                        .await?;
                        continue;
                    }
                };
                if !is_codex_ws_turn_request(body_str) {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: "WS turn payload must be a valid Codex JSON response.create or response.append event".to_string(),
                        },
                    )
                    .await?;
                    continue;
                }

                // Live endpoint-aware ModelPolicy request check BEFORE WsTurnReady / WsClientRecords!
                let ws_target = session
                    .ws_state
                    .as_ref()
                    .unwrap()
                    .validated_upgrade
                    .target
                    .clone();
                let req_policy_info: Option<ExtractedRequestPolicyInfo> = if let Some(ref mp) =
                    config.model_policy
                    && mp.is_active()
                {
                    match mp.validate_request_for_endpoint(
                        Some(&session.host),
                        Some(&ws_target),
                        &body,
                    ) {
                        Ok(info) => Some(info),
                        Err(e) => {
                            send_ctrl(
                                &mut ctrl,
                                &ServerMsg::Error {
                                    conn_id: Some(conn_id),
                                    message: ensure_policy_rejected_prefix(e),
                                },
                            )
                            .await?;
                            continue;
                        }
                    }
                } else {
                    extract_request_model_and_effort_for_endpoint(
                        Some(&session.host),
                        Some(&ws_target),
                        &body,
                    )
                    .ok()
                };

                // [Audit2 HIGH-2] Reject opaque server-side state references (`previous_response_id`,
                // `conversation`, `prompt`, `cachedContent`, etc.) and duplicate-key JSON on Turn 1
                // BEFORE burning the WS nullifier slot!
                if session.turns_completed == 0
                    && (task_id.is_some()
                        || config.enforce_unique_task_nullifier
                        || config.model_policy.as_ref().is_some_and(|m| m.is_active()))
                {
                    match parse_json_value_no_duplicate_keys(&body) {
                        Ok(val) => {
                            if let Some(field) = request_has_opaque_server_state(&val) {
                                session.close_for_turns();
                                send_ctrl(
                                    &mut ctrl,
                                    &ServerMsg::Error {
                                        conn_id: Some(conn_id),
                                        message: format!(
                                            "POLICY_REJECTED: Turn 1 WebSocket turn must not reference opaque server-side state ({field})"
                                        ),
                                    },
                                )
                                .await?;
                                continue;
                            }
                        }
                        Err(e) => {
                            session.close_for_turns();
                            send_ctrl(
                                &mut ctrl,
                                &ServerMsg::Error {
                                    conn_id: Some(conn_id),
                                    message: format!(
                                        "POLICY_REJECTED: invalid or duplicate-key JSON in WS turn payload: {e:#}"
                                    ),
                                },
                            )
                            .await?;
                            continue;
                        }
                    }
                }

                // Atomically burn the WS nullifier on Turn 1 AFTER ModelPolicy passes and BEFORE
                // encrypting/sending WsClientRecords to upstream (so policy-rejected turns never
                // burn the user's task nullifier, while concurrent WS Sybils still race-safely fail!).
                if config.enforce_unique_task_nullifier
                    && session.registered_task_nullifier.is_none()
                {
                    let ws_pair = session.ws_state.as_ref().and_then(|ws| {
                        match (&ws.task_id, &ws.account_nullifier_sha384) {
                            (Some(tid), Some(nullifier)) => Some((tid.clone(), nullifier.clone())),
                            _ => None,
                        }
                    });
                    if let Some((tid, nullifier)) = ws_pair {
                        match config.nullifier_registry.check_and_record(&tid, &nullifier) {
                            Ok(true) => {
                                session.registered_task_nullifier = Some((tid, nullifier));
                            }
                            Ok(false) => {
                                session.close_for_turns();
                                send_ctrl(
                                    &mut ctrl,
                                    &ServerMsg::Error {
                                        conn_id: Some(conn_id),
                                        message: format!(
                                            "SYBIL_DUPLICATE: WebSocket account nullifier already attested for task_id={tid:?}"
                                        ),
                                    },
                                )
                                .await?;
                                continue;
                            }
                            Err(e) => {
                                session.close_for_turns();
                                send_ctrl(
                                    &mut ctrl,
                                    &ServerMsg::Error {
                                        conn_id: Some(conn_id),
                                        message: format!("nullifier registry error: {e:#}"),
                                    },
                                )
                                .await?;
                                continue;
                            }
                        }
                    }
                }

                // [Audit1 CRITICAL-4 / Audit2 #1 / Audit2 CRITICAL-2 & HIGH-2] Enforce monotonic
                // multi-turn continuity on WsStartTurn: either matching `previous_response_id`
                // (+ full `primary_request_contexts_match` + no disallowed delta `input` roles) OR
                // full transcript prefix + assistant continuity via `primary_request_extends_previous`!
                if config.enforce_unique_task_nullifier
                    && session.registered_task_nullifier.is_some()
                    && session.turns_completed > 0
                {
                    let continuity_ok = (|| -> bool {
                        let Ok(curr_val) = parse_json_value_no_duplicate_keys(&body) else {
                            return false;
                        };
                        let Some(prev_req_bytes) = session.last_primary_request_body.as_deref()
                        else {
                            return false;
                        };
                        let ws_ref = session.ws_state.as_ref().expect("ws_state present");
                        match curr_val.get("previous_response_id") {
                            Some(Value::String(prev_rid)) => {
                                if prev_rid.is_empty()
                                    || ws_ref.last_response_id.as_deref() != Some(prev_rid.as_str())
                                {
                                    return false;
                                }
                                let Ok(prev_val) =
                                    parse_json_value_no_duplicate_keys(prev_req_bytes)
                                else {
                                    return false;
                                };
                                primary_request_contexts_match(&prev_val, &curr_val)
                                    && !delta_input_has_disallowed_roles(&curr_val)
                            }
                            Some(Value::Null) | None => primary_request_extends_previous(
                                prev_req_bytes,
                                &body,
                                ws_ref.last_response_body.as_deref(),
                                &ws_ref.last_response_preview,
                            ),
                            Some(_) => false,
                        }
                    })();
                    if !continuity_ok {
                        session.close_for_turns();
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: "SYBIL_DUPLICATE: WebSocket turn does not monotonically extend previous turn transcript or match previous_response_id".to_string(),
                            },
                        )
                        .await?;
                        continue;
                    }
                }

                let ws_frame_bytes = match encode_ws_message(&WsMessage::Text(body_str.to_string()), true) {
                    Ok(f) => f,
                    Err(e) => {
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!("encode masked client WS frame failed: {e:#}"),
                            },
                        )
                        .await?;
                        continue;
                    }
                };

                let record_count = ws_frame_bytes.len().div_ceil(MAX_TLS_PLAINTEXT);
                let first_body_seq = session.client_seq;
                if first_body_seq.checked_add(record_count as u64).is_none() {
                    session.close_for_turns();
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: "TLS client sequence number overflow for WS turn records"
                                .to_string(),
                        },
                    )
                    .await?;
                    continue;
                }

                session.last_request_body = Some(body.clone());

                // [Audit1 CRITICAL-3 / Audit2 #2] Forbid Z disclosure BEFORE handing out any
                // encrypted client WS frame records in commit_before_decrypt mode!
                let prev_z_forbidden = session.z_disclosure_forbidden;
                if commit_before_decrypt {
                    session.z_disclosure_forbidden = true;
                }

                // Encrypt or QS-1 prove the masked client RFC 6455 frame!
                let body_commit_sha384: [u8; 48];
                if strict_body_zk {
                    let mut v_nonce = [0u8; 32];
                    fill_os_random(&mut v_nonce)?;
                    let sid = derive_joint_turn_sid(
                        conn_id,
                        turn_id,
                        first_body_seq,
                        &ws_frame_bytes,
                        &p_nonce,
                        &v_nonce,
                    );
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::WsTurnReady {
                            conn_id,
                            turn_id,
                            first_body_seq,
                            ws_frame_bytes: ws_frame_bytes.clone(),
                            record_count,
                            v_nonce,
                        },
                    )
                    .await?;

                    let mut records = Vec::with_capacity(record_count);
                    for (idx, chunk) in ws_frame_bytes.chunks(MAX_TLS_PLAINTEXT).enumerate() {
                        let seq = session.client_seq;
                        session.client_seq = session
                            .client_seq
                            .checked_add(1)
                            .ok_or_else(|| anyhow!("TLS client sequence number overflow"))?;
                        let mut inner = Vec::with_capacity(chunk.len() + 1);
                        inner.extend_from_slice(chunk);
                        inner.push(CONTENT_APPLICATION_DATA);
                        let b_sid = derive_body_record_sid(&sid, idx as u64);
                        let body_res = {
                            let qs1_state = session
                                .qs1_state
                                .as_mut()
                                .ok_or_else(|| anyhow!("missing qs1_state on active WS session"))?;
                            let qs1_ctx = session
                                .qs1_ctx
                                .as_mut()
                                .ok_or_else(|| anyhow!("missing qs1_ctx on active WS session"))?;
                            qs1_state
                                .prove_plaintext_record(qs1_ctx, seq, &inner, b_sid)
                                .await
                        };
                        match body_res {
                            Ok(rec) => records.push(rec),
                            Err(e) => {
                                tracing::warn!(
                                    "verifier WS prove_plaintext_record failed conn={conn_id} turn={turn_id}: {e:#}"
                                );
                                session.close_for_turns();
                                let _ = send_ctrl(
                                    &mut ctrl,
                                    &ServerMsg::Error {
                                        conn_id: Some(conn_id),
                                        message: format!(
                                            "WS prove_plaintext_record failed: {e:#}"
                                        ),
                                    },
                                )
                                .await;
                                return Err(e.context(format!(
                                    "verifier WS prove_plaintext_record failed conn={conn_id} turn={turn_id}"
                                )));
                            }
                        }
                    }
                    if dual_ferret.is_poisoned() {
                        session.close_for_turns();
                        bail!(
                            "DualFerretServer poisoned during WS prove_plaintext_record; terminating link"
                        );
                    }
                    body_commit_sha384 =
                        compute_body_commit_sha384(conn_id, turn_id, &ws_frame_bytes, &records);
                } else {
                    let mut records = Vec::with_capacity(record_count);
                    for chunk in ws_frame_bytes.chunks(MAX_TLS_PLAINTEXT) {
                        let seq = session.client_seq;
                        session.client_seq = session
                            .client_seq
                            .checked_add(1)
                            .ok_or_else(|| anyhow!("TLS client sequence number overflow"))?;
                        let rec = session.client_key_mat.encrypt_app_record(seq, chunk)?;
                        records.push(rec);
                    }
                    body_commit_sha384 =
                        compute_body_commit_sha384(conn_id, turn_id, &ws_frame_bytes, &records);
                    let commit_msg = fast_body_commit_signing_msg(
                        conn_id,
                        turn_id,
                        first_body_seq,
                        &body_commit_sha384,
                    );
                    let commit_sig_mldsa87 =
                        keypair.sign_fast_mldsa87(FAST_BODY_COMMIT_SIG_CTX, &commit_msg)?;
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::WsClientRecords {
                            conn_id,
                            turn_id,
                            first_body_seq,
                            ws_frame_bytes,
                            records,
                            body_commit_sha384: body_commit_sha384.to_vec(),
                            commit_sig_mldsa87,
                        },
                    )
                    .await?;
                }

                // Streaming server WS record decryption & CodexWsTurnTracker loop
                let mut tracker = CodexWsTurnTracker::new();
                let mut buffered_plaintext: Vec<u8> = Vec::new();
                let mut upstream_closed = false;
                let mut turn_aborted = false;
                let mut turn_error: Option<String> = None;

                loop {
                    let Some(next_msg) =
                        recv_ctrl_opt_with_timeout::<_, ClientMsg>(&mut ctrl, CTRL_READ_TIMEOUT)
                            .await?
                    else {
                        session.close_for_turns();
                        turn_aborted = true;
                        break;
                    };

                    match next_msg {
                        ClientMsg::ServerRecord {
                            conn_id: r_conn,
                            turn_id: r_turn,
                            record,
                        } if r_conn == conn_id && r_turn == turn_id => {
                            if record.typ == CONTENT_CHANGE_CIPHER_SPEC {
                                session.close_for_turns();
                                turn_error = Some(
                                    "unexpected post-handshake ChangeCipherSpec during WS turn"
                                        .into(),
                                );
                                break;
                            }
                            if let Err(e) = validate_app_record_bounds(&record) {
                                session.close_for_turns();
                                turn_error =
                                    Some(format!("invalid server TLS record bounds: {e:#}"));
                                break;
                            }
                            let (inner_type, pt) = match session
                                .server_traffic
                                .as_mut()
                                .ok_or_else(|| anyhow!("server traffic state dropped"))
                                .and_then(|st| st.decrypt_record(&record))
                            {
                                Ok(v) => v,
                                Err(e) => {
                                    session.close_for_turns();
                                    turn_error = Some(format!(
                                        "WS server record decrypt failed: {e:#}"
                                    ));
                                    break;
                                }
                            };

                            match inner_type {
                                CONTENT_HANDSHAKE => {
                                    if session.post_hs_buf.len().saturating_add(pt.len())
                                        > MAX_POST_HS_BUF_BYTES
                                    {
                                        session.close_for_turns();
                                        turn_error = Some(format!(
                                            "post-handshake buffer exceeded {} bytes",
                                            MAX_POST_HS_BUF_BYTES
                                        ));
                                        break;
                                    }
                                    session.post_hs_buf.extend_from_slice(&pt);
                                    if let Err(e) = drain_post_handshake_messages(
                                        &mut session.post_hs_buf,
                                        session
                                            .server_traffic
                                            .as_mut()
                                            .expect("server_traffic present"),
                                        &mut session.force_close_after_turn,
                                    ) {
                                        session.close_for_turns();
                                        turn_error =
                                            Some(format!("post-handshake message error: {e:#}"));
                                        break;
                                    }
                                    send_ctrl(
                                        &mut ctrl,
                                        &ServerMsg::ResponseChunk {
                                            conn_id,
                                            turn_id,
                                            plaintext: Vec::new(),
                                            is_complete: false,
                                            upstream_closed: false,
                                        },
                                    )
                                    .await?;
                                }
                                CONTENT_ALERT => {
                                    upstream_closed = true;
                                    session.close_for_turns();
                                    if pt == [1, 0] {
                                        turn_error = Some(
                                            "upstream sent TLS close_notify before Codex WebSocket turn reached terminal event"
                                                .into(),
                                        );
                                    } else {
                                        let lvl = pt.first().copied().unwrap_or(0);
                                        let desc = pt.get(1).copied().unwrap_or(0);
                                        turn_error = Some(format!(
                                            "upstream TLS alert during WS turn: level={lvl} desc={desc}"
                                        ));
                                    }
                                    break;
                                }
                                CONTENT_APPLICATION_DATA => {
                                    if !session.post_hs_buf.is_empty() {
                                        session.close_for_turns();
                                        turn_error = Some(format!(
                                            "incomplete post-handshake message ({} B) before WS ApplicationData",
                                            session.post_hs_buf.len()
                                        ));
                                        break;
                                    }
                                    let ws_msgs = match session
                                        .ws_state
                                        .as_mut()
                                        .unwrap()
                                        .server_decoder
                                        .feed(&pt)
                                    {
                                        Ok(m) => m,
                                        Err(e) => {
                                            session.close_for_turns();
                                            turn_error = Some(if commit_before_decrypt {
                                                "server WebSocket frame decode error (details withheld under commit_before_decrypt)"
                                                    .into()
                                            } else {
                                                format!("server WebSocket frame decode error: {e:#}")
                                            });
                                            break;
                                        }
                                    };
                                    for ws_msg in ws_msgs {
                                        match ws_msg {
                                            WsMessage::Text(ev) => {
                                                // [Audit3 HIGH-5] Reject unattested trailing Text frames after terminal event!
                                                if tracker.is_complete() {
                                                    session.close_for_turns();
                                                    turn_error = Some(
                                                        "unexpected trailing WebSocket Text frame after Codex turn completed"
                                                            .into(),
                                                    );
                                                    break;
                                                }
                                                if let Err(e) = tracker.feed_server_text(&ev) {
                                                    session.close_for_turns();
                                                    turn_error = Some(if commit_before_decrypt {
                                                        "Codex WS server event error (details withheld under commit_before_decrypt)"
                                                            .into()
                                                    } else {
                                                        format!("Codex WS server event error: {e:#}")
                                                    });
                                                    break;
                                                }
                                            }
                                            WsMessage::Binary(_) => {
                                                // [Audit3 HIGH-5] Reject unattested trailing Binary frames after terminal event!
                                                if tracker.is_complete() {
                                                    session.close_for_turns();
                                                    turn_error = Some(
                                                        "unexpected trailing WebSocket Binary frame after Codex turn completed"
                                                            .into(),
                                                    );
                                                    break;
                                                }
                                            }
                                            WsMessage::Close(_, _) => {
                                                upstream_closed = true;
                                                session.force_close_after_turn = true;
                                            }
                                            WsMessage::Ping(_) | WsMessage::Pong(_) => {}
                                        }
                                    }
                                    if turn_error.is_some() {
                                        break;
                                    }
                                    let is_complete = tracker.is_complete();
                                    // [Audit3 HIGH-5] Reject any partial/incomplete trailing frame buffered after terminal event!
                                    if is_complete
                                        && session
                                            .ws_state
                                            .as_ref()
                                            .unwrap()
                                            .server_decoder
                                            .has_buffered_incomplete()
                                    {
                                        session.close_for_turns();
                                        turn_error = Some(
                                            "unexpected trailing incomplete WebSocket frame buffered after Codex turn completed"
                                                .into(),
                                        );
                                        break;
                                    }
                                    if upstream_closed && !is_complete {
                                        session.close_for_turns();
                                        turn_error = Some(
                                            "upstream sent WebSocket Close before Codex turn reached terminal event"
                                                .into(),
                                        );
                                        break;
                                    }
                                    if commit_before_decrypt {
                                        if buffered_plaintext.len().saturating_add(pt.len())
                                            > MAX_COMMIT_BEFORE_DECRYPT_BYTES
                                        {
                                            session.close_for_turns();
                                            turn_error = Some(format!(
                                                "commit_before_decrypt WS turn exceeded buffer limit ({MAX_COMMIT_BEFORE_DECRYPT_BYTES} B)"
                                            ));
                                            break;
                                        }
                                        buffered_plaintext.extend_from_slice(&pt);
                                        if is_complete {
                                            break;
                                        }
                                        send_ctrl(
                                            &mut ctrl,
                                            &ServerMsg::ResponseChunk {
                                                conn_id,
                                                turn_id,
                                                plaintext: Vec::new(),
                                                is_complete: false,
                                                upstream_closed: false,
                                            },
                                        )
                                        .await?;
                                    } else {
                                        send_ctrl(
                                            &mut ctrl,
                                            &ServerMsg::ResponseChunk {
                                                conn_id,
                                                turn_id,
                                                plaintext: pt,
                                                is_complete,
                                                upstream_closed,
                                            },
                                        )
                                        .await?;
                                        if is_complete {
                                            break;
                                        }
                                    }
                                }
                                other => {
                                    session.close_for_turns();
                                    turn_error = Some(format!(
                                        "unexpected TLS 1.3 inner content type {other} during WS turn"
                                    ));
                                    break;
                                }
                            }
                        }

                        ClientMsg::ServerEof {
                            conn_id: r_conn,
                            turn_id: r_turn,
                        } if r_conn == conn_id && r_turn == turn_id => {
                            upstream_closed = true;
                            session.close_for_turns();
                            turn_error = Some(
                                "unauthenticated upstream TCP EOF before Codex WebSocket turn completed"
                                    .into(),
                            );
                            break;
                        }

                        ClientMsg::AbortTurn {
                            conn_id: r_conn,
                            turn_id: r_turn,
                            reason,
                        } if r_conn == conn_id && r_turn == turn_id => {
                            tracing::debug!(
                                "verifier WS turn aborted conn={conn_id} turn={turn_id}: {reason}"
                            );
                            session.close_for_turns();
                            send_ctrl(&mut ctrl, &ServerMsg::Ack).await?;
                            turn_aborted = true;
                            break;
                        }

                        other => {
                            session.close_for_turns();
                            bail!(
                                "unexpected ClientMsg during active WS turn conn={conn_id} turn={turn_id}: {other:?}"
                            );
                        }
                    }
                }

                if turn_aborted {
                    session.close_for_turns();
                    continue;
                }
                if let Some(err_msg) = turn_error {
                    session.close_for_turns();
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: err_msg,
                        },
                    )
                    .await?;
                    continue;
                }

                let resp_body = tracker.canonical_response_bytes();
                let resp_preview = tracker.response_text_preview();
                let resp_policy_info = extract_response_model_and_effort(&resp_body);
                let terminal = tracker.terminal_event_type().unwrap_or("unknown");
                let ws_status_line = format!("WS 101 Switching Protocols ({terminal})");

                // Live ModelPolicy post-response check (including WS terminal status validation)
                // BEFORE signing SignedReceipt AND BEFORE releasing commit_before_decrypt plaintext!
                if let Some(ref mp) = config.model_policy
                    && mp.is_active()
                {
                    let req_info_ref = req_policy_info
                        .as_ref()
                        .expect("req_policy_info validated before send");
                    if let Err(e) = mp.validate_response_with_status(
                        req_info_ref,
                        Some(&ws_status_line),
                        &resp_body,
                        tracker.response_model(),
                    ) {
                        session.close_for_turns();
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: if commit_before_decrypt {
                                    "POLICY_REJECTED: upstream response failed model/reasoning policy validation"
                                        .into()
                                } else {
                                    ensure_policy_rejected_prefix(e)
                                },
                            },
                        )
                        .await?;
                        continue;
                    }
                }

                let receipt_resp_body = sanitize_response_body_for_receipt(&session.host, &resp_body);

                // Update monotonic WS continuity state on successful turn completion.
                session.last_primary_request_body = Some(body.clone());
                {
                    let ws_mut = session.ws_state.as_mut().unwrap();
                    ws_mut.last_response_id = tracker.response_id().map(str::to_string);
                    ws_mut.last_response_body = Some(receipt_resp_body.clone());
                    ws_mut.last_response_preview = resp_preview.clone();
                }

                let keep_alive_ok = !session.force_close_after_turn && !upstream_closed;

                let reused_tls_connection = session.turns_completed > 0;
                session.turns_completed += 1;
                turns_signed += 1;

                let (parsed_req_model, req_prompt_preview) =
                    parse_request_model_and_summary(&body, None);
                let req_model = parsed_req_model.or_else(|| {
                    req_policy_info
                        .as_ref()
                        .and_then(|i| i.raw_model.clone())
                });
                let request_reasoning_effort = req_policy_info
                    .as_ref()
                    .and_then(|i| i.effective_effort)
                    .map(|e| e.as_str().to_string());
                let response_model = tracker
                    .response_model()
                    .map(str::to_string)
                    .or(resp_policy_info.raw_model);
                let response_reasoning_effort = resp_policy_info
                    .echoed_effort
                    .map(|e| e.as_str().to_string());

                let req_body_zstd = zstd::encode_all(body.as_slice(), 3)
                    .context("zstd compress WS request body for receipt")?;
                let resp_body_zstd = zstd::encode_all(receipt_resp_body.as_slice(), 3)
                    .context("zstd compress WS response body for receipt")?;

                let receipt_payload = {
                    let ws_ref = session.ws_state.as_ref().unwrap();
                    NoldorReceipt {
                        protocol: RECEIPT_PROTOCOL_ID.to_string(),
                        timestamp_utc: chrono::Utc::now().to_rfc3339(),
                        host: session.host.clone(),
                        tls_version: "TLS 1.3".to_string(),
                        cipher_suite: cipher_suite_name(session.cipher_suite).to_string(),
                        key_exchange_group: key_exchange_group_name(session.key_exchange_group)
                            .to_string(),
                        base_ot: "ML-KEM-1024+ChouOrlandi".to_string(),
                        signature_scheme: "ML-DSA-87+SLH-DSA-SHA2-256f".to_string(),
                        request_line: format!("WS {} HTTP/1.1", ws_ref.validated_upgrade.target),
                        request_headers_masked: ws_ref.upgrade_headers_masked.clone(),
                        record0_masked_sha384: ws_ref.upgrade_record0_masked_sha384.clone(),
                        secret_header_names: ws_ref.validated_upgrade.secret_header_names.clone(),
                        request_body_sha384: hex::encode(sha384_bytes(&body)),
                        request_body_bytes: body.len(),
                        request_model: req_model,
                        request_prompt_preview: req_prompt_preview,
                        request_body_encoding: "identity".to_string(),
                        request_body_zstd_b64: base64_encode(&req_body_zstd),
                        body_commit_sha384: hex::encode(body_commit_sha384),
                        strict_body_zk,
                        response_status: ws_status_line,
                        response_status_code: tracker.status_code_equivalent(),
                        response_headers_redacted: ws_ref.upgrade_headers_redacted.clone(),
                        response_body_sha384: hex::encode(sha384_bytes(&receipt_resp_body)),
                        response_body_bytes: receipt_resp_body.len(),
                        response_model,
                        response_text_preview: resp_preview,
                        response_body_zstd_b64: base64_encode(&resp_body_zstd),
                        server_cert_leaf_sha384: hex::encode(session.server_cert_leaf_sha384),
                        turn_index: turn_id,
                        conn_id,
                        reused_tls_connection,
                        task_id: ws_ref.task_id.clone(),
                        account_nullifier_sha384: ws_ref.account_nullifier_sha384.clone(),
                        nullifier_source: ws_ref.nullifier_source.clone(),
                        commit_before_decrypt,
                        request_reasoning_effort,
                        response_reasoning_effort,
                        noldor_version: Some(crate::VERSION.to_string()),
                    }
                };
                if !keep_alive_ok {
                    session.close_for_turns();
                }

                let signed_receipt = SignedReceipt::sign(receipt_payload, &keypair)?;
                let signed_receipt_json = serde_json::to_vec(&signed_receipt)
                    .context("serialize WS SignedReceipt JSON for TurnComplete")?;
                let turn_complete_msg = ServerMsg::TurnComplete {
                    conn_id,
                    turn_id,
                    signed_receipt_json,
                    keep_alive_ok,
                };
                // [Audit3 MEDIUM-8] Pre-check serialized TurnComplete wire size BEFORE releasing
                // `buffered_plaintext` and BEFORE restoring `session.z_disclosure_forbidden`!
                let turn_complete_wire_size = bincode::serialized_size(&turn_complete_msg)
                    .context("measure WS TurnComplete wire size")?
                    as usize;
                if turn_complete_wire_size > MAX_CTRL_MSG_BYTES {
                    session.close_for_turns();
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!(
                                "WS TurnComplete receipt exceeds MAX_CTRL_MSG_BYTES ({turn_complete_wire_size} > {MAX_CTRL_MSG_BYTES})"
                            ),
                        },
                    )
                    .await?;
                    continue;
                }

                if commit_before_decrypt {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::ResponseChunk {
                            conn_id,
                            turn_id,
                            plaintext: buffered_plaintext,
                            is_complete: true,
                            upstream_closed,
                        },
                    )
                    .await?;
                    session.z_disclosure_forbidden = prev_z_forbidden;
                }

                send_ctrl(&mut ctrl, &turn_complete_msg).await?;
            }

            ClientMsg::WsSendControl {
                conn_id,
                opcode_u8,
                payload,
                strict_body_zk,
                p_nonce,
            } => {
                let Some(session) = sessions.get_mut(&conn_id) else {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!("unknown conn_id={conn_id}"),
                        },
                    )
                    .await?;
                    continue;
                };
                if session.closed_for_turns || session.ws_state.is_none() {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!(
                                "WebSocket session conn_id={conn_id} is closed or not upgraded"
                            ),
                        },
                    )
                    .await?;
                    continue;
                }
                if strict_body_zk
                    && (dual_ferret.is_poisoned()
                        || session.qs1_state.is_none()
                        || session.qs1_ctx.is_none())
                {
                    session.close_for_turns();
                    bail!("DualFerretServer/QS-1 unavailable for strict_body_zk WsSendControl");
                }

                let ws_msg = match build_ws_control_message(opcode_u8, payload) {
                    Ok(m) => m,
                    Err(e) => {
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!("invalid WsSendControl frame: {e:#}"),
                            },
                        )
                        .await?;
                        continue;
                    }
                };
                let is_close = matches!(ws_msg, WsMessage::Close(_, _));
                let ws_frame_bytes = match encode_ws_message(&ws_msg, true) {
                    Ok(b) => b,
                    Err(e) => {
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!("encode WS control frame failed: {e:#}"),
                            },
                        )
                        .await?;
                        continue;
                    }
                };

                let record_count = ws_frame_bytes.len().div_ceil(MAX_TLS_PLAINTEXT);
                let first_seq = session.client_seq;
                if first_seq.checked_add(record_count as u64).is_none() {
                    session.close_for_turns();
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: "TLS client sequence number overflow for WS control frame"
                                .to_string(),
                        },
                    )
                    .await?;
                    continue;
                }

                if strict_body_zk {
                    // [Audit2 #4] Prove WS control frame plaintext records inside QS-1 so
                    // `--strict-body-zk` covers Ping/Pong/Close frames with zero bypass!
                    let mut v_nonce = [0u8; 32];
                    fill_os_random(&mut v_nonce)?;
                    let sid = derive_joint_turn_sid(
                        conn_id,
                        0,
                        first_seq,
                        &ws_frame_bytes,
                        &p_nonce,
                        &v_nonce,
                    );
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::WsControlReady {
                            conn_id,
                            first_seq,
                            ws_frame_bytes: ws_frame_bytes.clone(),
                            record_count,
                            v_nonce,
                        },
                    )
                    .await?;

                    for (idx, chunk) in ws_frame_bytes.chunks(MAX_TLS_PLAINTEXT).enumerate() {
                        let seq = session.client_seq;
                        session.client_seq = session
                            .client_seq
                            .checked_add(1)
                            .ok_or_else(|| anyhow!("TLS client sequence number overflow"))?;
                        let mut inner = Vec::with_capacity(chunk.len() + 1);
                        inner.extend_from_slice(chunk);
                        inner.push(CONTENT_APPLICATION_DATA);
                        let b_sid = derive_body_record_sid(&sid, idx as u64);
                        let body_res = {
                            let qs1_state = session
                                .qs1_state
                                .as_mut()
                                .ok_or_else(|| anyhow!("missing qs1_state on active WS session"))?;
                            let qs1_ctx = session
                                .qs1_ctx
                                .as_mut()
                                .ok_or_else(|| anyhow!("missing qs1_ctx on active WS session"))?;
                            qs1_state
                                .prove_plaintext_record(qs1_ctx, seq, &inner, b_sid)
                                .await
                        };
                        if let Err(e) = body_res {
                            tracing::warn!(
                                "verifier WS control prove_plaintext_record failed conn={conn_id}: {e:#}"
                            );
                            session.close_for_turns();
                            let _ = send_ctrl(
                                &mut ctrl,
                                &ServerMsg::Error {
                                    conn_id: Some(conn_id),
                                    message: format!(
                                        "WS control prove_plaintext_record failed: {e:#}"
                                    ),
                                },
                            )
                            .await;
                            return Err(e.context(format!(
                                "verifier WS control prove_plaintext_record failed conn={conn_id}"
                            )));
                        }
                    }
                    if dual_ferret.is_poisoned() {
                        session.close_for_turns();
                        bail!(
                            "DualFerretServer poisoned during WS control prove_plaintext_record; terminating link"
                        );
                    }
                    if is_close {
                        session.close_for_turns();
                    }
                } else {
                    let mut records = Vec::with_capacity(record_count);
                    for chunk in ws_frame_bytes.chunks(MAX_TLS_PLAINTEXT) {
                        let seq = session.client_seq;
                        session.client_seq = session
                            .client_seq
                            .checked_add(1)
                            .ok_or_else(|| anyhow!("TLS client sequence number overflow"))?;
                        let rec = session.client_key_mat.encrypt_app_record(seq, chunk)?;
                        records.push(rec);
                    }
                    let body_commit_sha384 =
                        compute_body_commit_sha384(conn_id, 0, &ws_frame_bytes, &records);
                    let commit_msg =
                        fast_body_commit_signing_msg(conn_id, 0, first_seq, &body_commit_sha384);
                    let commit_sig_mldsa87 =
                        keypair.sign_fast_mldsa87(FAST_BODY_COMMIT_SIG_CTX, &commit_msg)?;

                    if is_close {
                        session.close_for_turns();
                    }

                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::WsControlRecords {
                            conn_id,
                            first_seq,
                            ws_frame_bytes,
                            records,
                            body_commit_sha384: body_commit_sha384.to_vec(),
                            commit_sig_mldsa87,
                        },
                    )
                    .await?;
                }
            }

            ClientMsg::WsIdleServerRecord { conn_id, record } => {
                let Some(session) = sessions.get_mut(&conn_id) else {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!("unknown conn_id={conn_id}"),
                        },
                    )
                    .await?;
                    continue;
                };
                // [Audit2 #3] Reject WsIdleServerRecord on any sealed/closed session or dropped server_traffic!
                if session.closed_for_turns
                    || session.ws_state.is_none()
                    || session.server_traffic.is_none()
                {
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!(
                                "conn_id={conn_id} is closed or not an active WebSocket session"
                            ),
                        },
                    )
                    .await?;
                    continue;
                }
                if record.typ == CONTENT_CHANGE_CIPHER_SPEC {
                    session.close_for_turns();
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: "unexpected post-handshake ChangeCipherSpec during WS idle"
                                .to_string(),
                        },
                    )
                    .await?;
                    continue;
                }
                if let Err(e) = validate_app_record_bounds(&record) {
                    session.close_for_turns();
                    send_ctrl(
                        &mut ctrl,
                        &ServerMsg::Error {
                            conn_id: Some(conn_id),
                            message: format!("invalid WS idle server TLS record bounds: {e:#}"),
                        },
                    )
                    .await?;
                    continue;
                }
                let (inner_type, pt) = match session
                    .server_traffic
                    .as_mut()
                    .expect("server_traffic checked above")
                    .decrypt_record(&record)
                {
                    Ok(v) => v,
                    Err(e) => {
                        session.close_for_turns();
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!("WS idle server record decrypt failed: {e:#}"),
                            },
                        )
                        .await?;
                        continue;
                    }
                };

                match inner_type {
                    CONTENT_HANDSHAKE => {
                        if session.post_hs_buf.len().saturating_add(pt.len())
                            > MAX_POST_HS_BUF_BYTES
                        {
                            session.close_for_turns();
                            send_ctrl(
                                &mut ctrl,
                                &ServerMsg::Error {
                                    conn_id: Some(conn_id),
                                    message: format!(
                                        "post-handshake buffer exceeded {} bytes",
                                        MAX_POST_HS_BUF_BYTES
                                    ),
                                },
                            )
                            .await?;
                            continue;
                        }
                        session.post_hs_buf.extend_from_slice(&pt);
                        if let Err(e) = drain_post_handshake_messages(
                            &mut session.post_hs_buf,
                            session
                                .server_traffic
                                .as_mut()
                                .expect("server_traffic present"),
                            &mut session.force_close_after_turn,
                        ) {
                            session.close_for_turns();
                            send_ctrl(
                                &mut ctrl,
                                &ServerMsg::Error {
                                    conn_id: Some(conn_id),
                                    message: format!("post-handshake message error: {e:#}"),
                                },
                            )
                            .await?;
                            continue;
                        }
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::WsIdleChunk {
                                conn_id,
                                plaintext: Vec::new(),
                                upstream_closed: false,
                                needs_pong: None,
                            },
                        )
                        .await?;
                    }
                    CONTENT_ALERT => {
                        session.close_for_turns();
                        if pt == [1, 0] {
                            send_ctrl(
                                &mut ctrl,
                                &ServerMsg::WsIdleChunk {
                                    conn_id,
                                    plaintext: Vec::new(),
                                    upstream_closed: true,
                                    needs_pong: None,
                                },
                            )
                            .await?;
                        } else {
                            let lvl = pt.first().copied().unwrap_or(0);
                            let desc = pt.get(1).copied().unwrap_or(0);
                            send_ctrl(
                                &mut ctrl,
                                &ServerMsg::Error {
                                    conn_id: Some(conn_id),
                                    message: format!(
                                        "upstream TLS alert during WS idle: level={lvl} desc={desc}"
                                    ),
                                },
                            )
                            .await?;
                        }
                    }
                    CONTENT_APPLICATION_DATA => {
                        if !session.post_hs_buf.is_empty() {
                            session.close_for_turns();
                            send_ctrl(
                                &mut ctrl,
                                &ServerMsg::Error {
                                    conn_id: Some(conn_id),
                                    message: format!(
                                        "incomplete post-handshake message ({} B) before WS idle ApplicationData",
                                        session.post_hs_buf.len()
                                    ),
                                },
                            )
                            .await?;
                            continue;
                        }
                        let ws_msgs = match session
                            .ws_state
                            .as_mut()
                            .unwrap()
                            .server_decoder
                            .feed(&pt)
                        {
                            Ok(m) => m,
                            Err(e) => {
                                session.close_for_turns();
                                send_ctrl(
                                    &mut ctrl,
                                    &ServerMsg::Error {
                                        conn_id: Some(conn_id),
                                        message: format!(
                                            "WS idle server frame decode error: {e:#}"
                                        ),
                                    },
                                )
                                .await?;
                                continue;
                            }
                        };
                        let mut upstream_closed = false;
                        let mut needs_pong: Option<Vec<u8>> = None;
                        for ws_msg in ws_msgs {
                            match ws_msg {
                                WsMessage::Close(_, _) => {
                                    upstream_closed = true;
                                    session.close_for_turns();
                                }
                                WsMessage::Ping(p) => {
                                    needs_pong = Some(p);
                                }
                                _ => {}
                            }
                        }
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::WsIdleChunk {
                                conn_id,
                                plaintext: pt,
                                upstream_closed,
                                needs_pong,
                            },
                        )
                        .await?;
                    }
                    other => {
                        session.close_for_turns();
                        send_ctrl(
                            &mut ctrl,
                            &ServerMsg::Error {
                                conn_id: Some(conn_id),
                                message: format!(
                                    "unexpected TLS 1.3 inner content type {other} during WS idle"
                                ),
                            },
                        )
                        .await?;
                    }
                }
            }

            ClientMsg::CloseConnection { conn_id } => {
                pending.remove(&conn_id);
                if let Some(session) = sessions.remove(&conn_id) {
                    if session.z_disclosure_forbidden {
                        // [Audit1 CRITICAL-3 / Audit2 #2] Destroy session (zeroizing Z) and
                        // NEVER reveal Z when a commit_before_decrypt turn was withheld/aborted/rejected!
                        drop(session);
                        send_ctrl(&mut ctrl, &ServerMsg::Ack).await?;
                    } else {
                        // [C-5] Reveal ephemeral handshake shared secret Z + ML-DSA-87 signature
                        // ONLY AFTER Relay closed the upstream TCP socket and Verifier destroyed conn_id!
                        let close_msg =
                            close_audit_signing_msg(conn_id, session.cipher_suite, &session.z);
                        let close_sig_mldsa87 =
                            keypair.sign_fast_mldsa87(CLOSE_AUDIT_SIG_CTX, &close_msg)?;
                        let mut closed_msg = ServerMsg::ConnectionClosed {
                            conn_id,
                            cipher_suite: session.cipher_suite,
                            z: session.z.to_vec(),
                            close_sig_mldsa87,
                        };
                        let send_res = send_ctrl(&mut ctrl, &closed_msg).await;
                        if let ServerMsg::ConnectionClosed { ref mut z, .. } = closed_msg {
                            z.zeroize();
                        }
                        send_res?;
                    }
                } else {
                    send_ctrl(&mut ctrl, &ServerMsg::Ack).await?;
                }
            }

            ClientMsg::Shutdown => {
                send_ctrl(&mut ctrl, &ServerMsg::Ack).await?;
                break;
            }

            other => {
                send_ctrl(
                    &mut ctrl,
                    &ServerMsg::Error {
                        conn_id: None,
                        message: format!("unexpected ClientMsg at top level: {other:?}"),
                    },
                )
                .await?;
            }
        }
    }

    let _ = ctrl.close().await;
    mux_driver.close().await;
    let (tx_bytes, rx_bytes) = counter.snapshot();
    Ok(VerifierDaemonSummary {
        turns_signed,
        connections_opened,
        rx_bytes,
        tx_bytes,
    })
}

fn drain_post_handshake_messages(
    buf: &mut Vec<u8>,
    server_traffic: &mut ServerTrafficState,
    force_close_after_turn: &mut bool,
) -> Result<()> {
    let mut pos = 0usize;
    while pos + 4 <= buf.len() {
        let typ = buf[pos];
        let len = ((buf[pos + 1] as usize) << 16)
            | ((buf[pos + 2] as usize) << 8)
            | (buf[pos + 3] as usize);
        if pos + 4 + len > buf.len() {
            break;
        }
        let body = &buf[pos + 4..pos + 4 + len];
        match typ {
            HS_NEW_SESSION_TICKET => {
                tracing::debug!("verifier ignored post-handshake NewSessionTicket ({len} B)");
            }
            HS_CERTIFICATE_REQUEST => {
                tracing::debug!("verifier ignored post-handshake CertificateRequest ({len} B)");
            }
            HS_KEY_UPDATE => {
                // [M-1] RFC 8446 §5.1: KeyUpdate MUST end on the exact TLS record boundary.
                if pos + 4 + len != buf.len() {
                    bail!(
                        "TLS 1.3 KeyUpdate does not end on exact record boundary ({} != {})",
                        pos + 4 + len,
                        buf.len()
                    );
                }
                if len != 1 {
                    bail!("invalid TLS 1.3 KeyUpdate body length {len}");
                }
                let update_req = body[0];
                if update_req > 1 {
                    bail!("invalid TLS 1.3 KeyUpdate request value {update_req}");
                }
                server_traffic.apply_key_update();
                tracing::debug!(
                    "verifier applied server KeyUpdate (update_requested={update_req})"
                );
                if update_req == 1 {
                    // Server requested a client KeyUpdate; close cleanly after this turn so
                    // QS-1 client_key_0 stays consistent without breaking the active stream.
                    *force_close_after_turn = true;
                }
            }
            other => {
                bail!("unexpected TLS 1.3 post-handshake handshake message type {other} ({len} B)");
            }
        }
        pos += 4 + len;
    }
    if pos > 0 {
        buf.drain(..pos);
    }
    Ok(())
}

// ============================================================================
// 9. Relay Daemon Client (Persistent PQ Link + Persistent Upstream TLS 1.3 Pool)
// ============================================================================

/// Configuration for connecting [`RelayDaemon`] to Verifier and upstream host.
#[derive(Debug, Clone)]
pub struct RelayConfig {
    pub verifier_addr: SocketAddr,
    pub verifier_pubkey: Option<PqDualVerifyingKey>,
    pub upstream_host: String,
    pub upstream_port: u16,
    /// Optional TCP dial override (used ONLY by `self-bench` to dial loopback simulated TLS 1.3 server
    /// while preserving `upstream_host` as the SNI and `Host` header!).
    pub(crate) upstream_dial_override: Option<SocketAddr>,
    pub prefer_cnsa2: bool,
    pub strict_body_zk: bool,
    pub keep_alive: bool,
    /// Optional directory where every `ConnectionAuditReport` is persisted immediately.
    pub audit_out_dir: Option<PathBuf>,
    /// Optional anti-Sybil task identifier bound into receipts and per-task account nullifiers.
    pub task_id: Option<String>,
    /// If `true`, Verifier buffers all decrypted response plaintext until nullifier checks and
    /// Dual-PQ receipt signing succeed before revealing a single byte to Relay.
    pub commit_before_decrypt: bool,
    /// INTERNAL ONLY (`self-bench` / tests): skips Mozilla WebPKI cert check for loopback sim.
    pub(crate) skip_webpki_for_sim: bool,
}

impl RelayConfig {
    pub fn production(
        verifier_addr: SocketAddr,
        verifier_pubkey: Option<PqDualVerifyingKey>,
        upstream_host: String,
        upstream_port: u16,
        prefer_cnsa2: bool,
        strict_body_zk: bool,
        keep_alive: bool,
    ) -> Self {
        Self {
            verifier_addr,
            verifier_pubkey,
            upstream_host,
            upstream_port,
            upstream_dial_override: None,
            prefer_cnsa2,
            strict_body_zk,
            keep_alive,
            audit_out_dir: None,
            task_id: None,
            commit_before_decrypt: false,
            skip_webpki_for_sim: false,
        }
    }

    pub fn with_audit_out_dir(mut self, dir: Option<PathBuf>) -> Self {
        self.audit_out_dir = dir;
        self
    }

    pub fn with_task_id(mut self, task_id: Option<String>) -> Self {
        self.task_id = task_id;
        self
    }

    pub fn with_commit_before_decrypt(mut self, commit_before_decrypt: bool) -> Self {
        self.commit_before_decrypt = commit_before_decrypt;
        self
    }
}

/// Active upgraded RFC 6455 WebSocket session over a dedicated attested TLS 1.3 connection.
pub struct WsSessionHandle {
    upstream: PooledUpstream,
    upstream_read_buf: Vec<u8>,
    target: String,
    upgrade_headers_masked: String,
    upgrade_record0_masked_sha384: String,
    upgrade_secret_header_names: Vec<String>,
    upgrade_headers_redacted: Vec<(String, String)>,
    upgrade_request_header_bytes: usize,
    local_server_decoder: WsStreamDecoder,
    task_id: Option<String>,
    account_nullifier_sha384: Option<String>,
    nullifier_source: Option<String>,
    qs2_jwt_proven: bool,
}

impl WsSessionHandle {
    pub fn conn_id(&self) -> u64 {
        self.upstream.conn_id
    }

    pub fn upstream_tcp_mut(&mut self) -> &mut TcpStream {
        &mut self.upstream.tcp
    }

    /// Cancel-safe reader returning the next complete upstream TLS 1.3 `RawRecord` (or `None` on EOF).
    /// Safe to use directly inside `tokio::select!` alongside local WebSocket reads.
    pub async fn read_next_upstream_tls_record(&mut self) -> Result<Option<RawRecord>> {
        read_tls_record_cancel_safe(&mut self.upstream.tcp, &mut self.upstream_read_buf).await
    }

    pub fn target(&self) -> &str {
        &self.target
    }

    pub fn host(&self) -> &str {
        &self.upstream.host
    }

    pub fn turns_completed(&self) -> u64 {
        self.upstream.turns_completed
    }

    pub fn task_id(&self) -> Option<&str> {
        self.task_id.as_deref()
    }

    pub fn account_nullifier_sha384(&self) -> Option<&str> {
        self.account_nullifier_sha384.as_deref()
    }

    pub fn nullifier_source(&self) -> Option<&str> {
        self.nullifier_source.as_deref()
    }

    pub fn upgrade_request_header_bytes(&self) -> usize {
        self.upgrade_request_header_bytes
    }
}

impl fmt::Debug for WsSessionHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WsSessionHandle")
            .field("conn_id", &self.upstream.conn_id)
            .field("host", &self.upstream.host)
            .field("turns_completed", &self.upstream.turns_completed)
            .field("task_id", &self.task_id)
            .field("account_nullifier_sha384", &self.account_nullifier_sha384)
            .field("nullifier_source", &self.nullifier_source)
            .finish()
    }
}

/// Result returned by [`RelayDaemon::open_ws_session`] once RFC 6455 `101 Switching Protocols`
/// and optional QS-2 JWT nullifier + Sybil uniqueness checks succeed.
#[derive(Debug)]
pub struct WsUpgradeResult {
    pub session: WsSessionHandle,
    pub raw_101_head: Vec<u8>,
    pub leftover_server_bytes: Vec<u8>,
    pub headers_redacted: Vec<(String, String)>,
    pub account_nullifier_sha384: Option<String>,
    pub nullifier_source: Option<String>,
    pub wire: WireMetrics,
    pub timings: TurnTimings,
    pub record0_blocks: usize,
    pub record0_secret_blocks: usize,
}

/// Action returned by [`RelayDaemon::process_ws_idle_server_record`] after decrypting and
/// forwarding an idle server WebSocket frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WsIdleAction {
    Continue,
    UpstreamClosed,
    NeedsPong(Vec<u8>),
}

async fn read_tls_record_cancel_safe(
    tcp: &mut TcpStream,
    buf: &mut Vec<u8>,
) -> Result<Option<RawRecord>> {
    loop {
        if buf.len() >= 5 {
            let len = u16::from_be_bytes([buf[3], buf[4]]) as usize;
            if len > MAX_TLS_PLAINTEXT + 256 + 16 {
                bail!("TLS record too large: {len} bytes");
            }
            let total = 5 + len;
            if buf.len() >= total {
                let typ = buf[0];
                let version = [buf[1], buf[2]];
                let payload = buf[5..total].to_vec();
                buf.drain(..total);
                return Ok(Some(RawRecord {
                    typ,
                    version,
                    payload,
                }));
            }
        }
        let mut tmp = [0u8; 16 * 1024];
        let n = tcp.read(&mut tmp).await?;
        if n == 0 {
            if !buf.is_empty() {
                bail!(
                    "unexpected EOF inside truncated TLS record ({} buffered bytes)",
                    buf.len()
                );
            }
            return Ok(None);
        }
        buf.extend_from_slice(&tmp[..n]);
    }
}

struct SentFastBodyTurn {
    turn_id: u64,
    first_body_seq: u64,
    body_zstd: Vec<u8>,
    record_wire_sha384s: Vec<[u8; 48]>,
    sent_to_upstream: bool,
    completed: bool,
}

/// One ordered batch of raw server TLS 1.3 records together with the SHA-384 digest of all
/// `CONTENT_APPLICATION_DATA` plaintext bytes that Verifier claimed to decrypt from those records.
struct ServerAuditBatch {
    records: Vec<RawRecord>,
    expected_app_data_sha384: [u8; 48],
}

struct PooledUpstream {
    conn_id: u64,
    host: String,
    cipher_suite: u16,
    key_exchange_group: u16,
    local_leaf_sha: String,
    h_ch_sh: Vec<u8>,
    h_ch_sf: Vec<u8>,
    s_hs_traffic: Zeroizing<Vec<u8>>,
    tcp: TcpStream,
    qs1_ctx: MpzContext,
    qs1_state: Qs1ClientState,
    last_request_body: Option<Vec<u8>>,
    client_seq: u64,
    turns_completed: u64,
    fast_body_log: Vec<SentFastBodyTurn>,
    server_audit_log: Vec<ServerAuditBatch>,
    server_audit_bytes: usize,
    server_audit_overflowed: bool,
    last_error_was_policy_or_sybil: bool,
}

impl PooledUpstream {
    fn push_server_audit_batch(&mut self, batch: ServerAuditBatch) {
        if self.server_audit_overflowed {
            return;
        }
        let batch_bytes: usize = batch.records.iter().map(|r| 5 + r.payload.len()).sum();
        if self.server_audit_bytes.saturating_add(batch_bytes) > MAX_SERVER_AUDIT_LOG_BYTES {
            self.server_audit_overflowed = true;
            tracing::warn!(
                "conn={}: server record audit log reached {} MiB cap; auditing prefix only",
                self.conn_id,
                MAX_SERVER_AUDIT_LOG_BYTES >> 20
            );
            return;
        }
        self.server_audit_bytes += batch_bytes;
        self.server_audit_log.push(batch);
    }

    fn unaudited_fast_body_count(&self) -> usize {
        self.fast_body_log
            .iter()
            .filter(|t| t.completed || t.sent_to_upstream)
            .count()
    }
}

struct RelayDaemonInner {
    config: RelayConfig,
    ctrl: MuxStream,
    mpz_session: MpzSession,
    mux_driver: Option<MuxDriver>,
    wire_counter: WireCounter,
    verifier_pubkey: PqDualVerifyingKey,
    ferret: DualFerretClient,
    ferret_bootstrapped: bool,
    daemon_broken: bool,
    pq_transport_handshake_bytes: (usize, usize),
    daemon_prewarm_bytes: (usize, usize),
    next_conn_id: u64,
    next_turn_id: u64,
    active_upstream: Option<PooledUpstream>,
    recorded_audits: Vec<ConnectionAuditReport>,
}

struct ConnectedDaemonLink {
    ctrl: MuxStream,
    mpz_session: MpzSession,
    mux_driver: MuxDriver,
    verifier_pubkey: PqDualVerifyingKey,
    ferret: DualFerretClient,
    ferret_bootstrapped: bool,
    pq_transport_handshake_bytes: (usize, usize),
    daemon_prewarm_bytes: (usize, usize),
}

async fn establish_daemon_link(
    verifier_addr: SocketAddr,
    expected_pubkey: Option<&PqDualVerifyingKey>,
    wire_counter: &WireCounter,
) -> Result<ConnectedDaemonLink> {
    let sock = TcpStream::connect(verifier_addr)
        .await
        .with_context(|| format!("connect to verifier at {verifier_addr}"))?;
    sock.set_nodelay(true)?;

    let hs_before = wire_counter.snapshot();
    let counting = CountingStream::new(sock, wire_counter.clone());

    let pq_stream = timeout(
        PQ_HANDSHAKE_TIMEOUT,
        client_connect_pq_authenticated(counting, expected_pubkey),
    )
    .await
    .map_err(|_| anyhow!("PQ transport handshake with verifier timed out"))?
    .context("PQ transport handshake with verifier failed")?;

    let authenticated_vk = pq_stream
        .server_verifying_key()
        .cloned()
        .ok_or_else(|| anyhow!("verifier did not authenticate PQ transport handshake"))?;
    let pq_transport_handshake_bytes = wire_counter.delta(hs_before);

    let (mux_handle, mux_driver) = spawn_mux(pq_stream)?;
    let mut ctrl = mux_handle.new_stream(b"ctrl")?;
    let mpz_session = build_mpz_session(mux_handle.clone());

    send_ctrl(
        &mut ctrl,
        &ClientMsg::DaemonHello {
            protocol_version: DAEMON_PROTOCOL_VERSION,
        },
    )
    .await?;

    let (prewarm_on_connect, verifier_pubkey) = match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
        ServerMsg::DaemonHello {
            protocol_version,
            prewarm_on_connect,
            verifier_pubkey,
        } => {
            if protocol_version != DAEMON_PROTOCOL_VERSION {
                bail!("verifier protocol version mismatch: {protocol_version}");
            }
            if verifier_pubkey != authenticated_vk {
                bail!("verifier DaemonHello pubkey does not match PQ transport identity");
            }
            (prewarm_on_connect, verifier_pubkey)
        }
        ServerMsg::Error { message, .. } => bail!("verifier rejected DaemonHello: {message}"),
        other => bail!("unexpected ServerMsg during DaemonHello: {other:?}"),
    };

    let mut ferret = DualFerretClient::new();
    let mut ferret_bootstrapped = false;
    let mut daemon_prewarm_bytes = (0usize, 0usize);

    if prewarm_on_connect {
        let before = wire_counter.snapshot();
        send_ctrl(
            &mut ctrl,
            &ClientMsg::PrewarmFerret {
                qs1_cots: DEFAULT_PREWARM_QS1_COTS,
                qs2_cots: DEFAULT_PREWARM_QS2_COTS,
            },
        )
        .await?;
        match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
            ServerMsg::PrewarmReady => {}
            ServerMsg::Error { message, .. } => bail!("verifier prewarm failed: {message}"),
            other => bail!("unexpected ServerMsg during prewarm: {other:?}"),
        }
        let mut prewarm_ctx = mpz_session.new_context()?;
        ferret
            .prewarm_sequential(
                &mut prewarm_ctx,
                DEFAULT_PREWARM_QS1_COTS,
                DEFAULT_PREWARM_QS2_COTS,
            )
            .await
            .context("relay DualFerretClient boot prewarm")?;
        if ferret.is_poisoned() {
            bail!("relay DualFerretClient poisoned during boot prewarm");
        }
        daemon_prewarm_bytes = wire_counter.delta(before);
        ferret_bootstrapped = true;
    }

    Ok(ConnectedDaemonLink {
        ctrl,
        mpz_session,
        mux_driver,
        verifier_pubkey,
        ferret,
        ferret_bootstrapped,
        pq_transport_handshake_bytes,
        daemon_prewarm_bytes,
    })
}

/// Long-lived Relay daemon maintaining:
/// 1. ONE post-quantum authenticated encrypted TCP link to Verifier (`ML-KEM-1024 + X25519 -> AES-256-GCM`).
/// 2. ONE persistent Dual-Ferret RCOT pool reused across all turns and upstream reconnects.
/// 3. ONE pooled persistent upstream TLS 1.3 connection (`X25519MLKEM768` + `TLS_AES_256_GCM_SHA384`)
///    directly from the user's residential IP to `upstream_host:443`.
#[derive(Clone)]
pub struct RelayDaemon {
    inner: Arc<AsyncMutex<RelayDaemonInner>>,
}

impl RelayDaemon {
    /// Connects once to Verifier over PQ-authenticated transport, initializes the `tlsn_mux`
    /// session and persistent Dual-Ferret pool (optionally pre-warming if Verifier requests it).
    pub async fn connect(mut config: RelayConfig) -> Result<Self> {
        config.upstream_host = config.upstream_host.to_ascii_lowercase();
        validate_dns_host(&config.upstream_host)?;
        if let Some(ref tid) = config.task_id {
            validate_task_id(tid)?;
        }

        let wire_counter = WireCounter::new();
        let link = establish_daemon_link(
            config.verifier_addr,
            config.verifier_pubkey.as_ref(),
            &wire_counter,
        )
        .await?;

        Ok(Self {
            inner: Arc::new(AsyncMutex::new(RelayDaemonInner {
                config,
                ctrl: link.ctrl,
                mpz_session: link.mpz_session,
                mux_driver: Some(link.mux_driver),
                wire_counter,
                verifier_pubkey: link.verifier_pubkey,
                ferret: link.ferret,
                ferret_bootstrapped: link.ferret_bootstrapped,
                daemon_broken: false,
                pq_transport_handshake_bytes: link.pq_transport_handshake_bytes,
                daemon_prewarm_bytes: link.daemon_prewarm_bytes,
                next_conn_id: 1,
                next_turn_id: 1,
                active_upstream: None,
                recorded_audits: Vec::new(),
            })),
        })
    }

    /// Returns all close-time anti-body-tamper audit reports recorded over the lifetime of this
    /// Relay daemon (including both passing audits and synthetic failure reports).
    pub async fn recorded_audits(&self) -> Vec<ConnectionAuditReport> {
        self.inner.lock().await.recorded_audits.clone()
    }

    /// Returns the Verifier's authenticated Dual-PQ verifying key.
    pub async fn verifier_pubkey(&self) -> PqDualVerifyingKey {
        self.inner.lock().await.verifier_pubkey.clone()
    }

    /// Returns `(pq_handshake_up, pq_handshake_down)` and `(daemon_prewarm_up, daemon_prewarm_down)`.
    pub async fn boot_wire_stats(&self) -> ((usize, usize), (usize, usize)) {
        let g = self.inner.lock().await;
        (g.pq_transport_handshake_bytes, g.daemon_prewarm_bytes)
    }

    /// Executes one full attested HTTP/1.1 turn, streaming decrypted response plaintext chunks
    /// directly to `local_writer` as each TLS 1.3 record arrives from `upstream_host:443`.
    ///
    /// Transparently recovers once if a pooled idle keep-alive socket was closed by upstream
    /// before any response byte was written to `local_writer`, and automatically reconnects
    /// the Verifier daemon link if a previous error poisoned `DualFerret` or dropped the link.
    pub async fn execute_turn<W: AsyncWrite + Unpin>(
        &self,
        split: &SplitRequest,
        local_writer: &mut W,
    ) -> Result<TurnExecutionResult> {
        let mut guard = self.inner.lock().await;
        guard.execute_turn_locked(split, local_writer).await
    }

    /// Opens a dedicated attested TLS 1.3 connection and upgrades it to RFC 6455 WebSocket
    /// (proving secret upgrade headers + optional QS-2 JWT anti-Sybil nullifier in Record 0
    /// and verifying `HTTP/1.1 101 Switching Protocols` + `Sec-WebSocket-Accept`).
    pub async fn open_ws_session(&self, upgrade_split: &SplitRequest) -> Result<WsUpgradeResult> {
        let mut guard = self.inner.lock().await;
        guard.open_ws_session_locked(upgrade_split).await
    }

    /// Executes one attested Codex WebSocket turn (`response.create` / `response.append`) on an
    /// active [`WsSessionHandle`], streaming unmasked server WebSocket bytes to `local_writer`
    /// (or holding them until signed in `commit_before_decrypt` mode) and verifying the Dual-PQ receipt.
    pub async fn execute_ws_turn<W: AsyncWrite + Unpin>(
        &self,
        ws: &mut WsSessionHandle,
        client_json_text: &str,
        local_writer: &mut W,
    ) -> Result<TurnExecutionResult> {
        let mut guard = self.inner.lock().await;
        guard
            .execute_ws_turn_locked(ws, client_json_text, local_writer)
            .await
    }

    /// Sends one masked client RFC 6455 control frame (`Ping`, `Pong`, or `Close`) over an active
    /// [`WsSessionHandle`], verifying Verifier's pre-send ML-DSA-87 commitment and recording it
    /// in the close-time anti-body-tamper audit log.
    pub async fn send_ws_control_frame(
        &self,
        ws: &mut WsSessionHandle,
        msg: &WsMessage,
    ) -> Result<()> {
        let mut guard = self.inner.lock().await;
        guard.send_ws_control_frame_locked(ws, msg).await
    }

    /// Decrypts and validates one upstream TLS 1.3 record received while a WebSocket session is
    /// idle between turns, forwarding any server WebSocket frame bytes to `local_writer`.
    pub async fn process_ws_idle_server_record<W: AsyncWrite + Unpin>(
        &self,
        ws: &mut WsSessionHandle,
        rec: RawRecord,
        local_writer: &mut W,
    ) -> Result<WsIdleAction> {
        let mut guard = self.inner.lock().await;
        guard
            .process_ws_idle_server_record_locked(ws, rec, local_writer)
            .await
    }

    /// Closes an active [`WsSessionHandle`]'s upstream TLS 1.3 TCP socket FIRST, then runs the
    /// close-time `Z`-bound anti-body-tamper audit over every WebSocket turn and control frame.
    pub async fn close_ws_session_and_audit(
        &self,
        ws: WsSessionHandle,
    ) -> Result<Option<ConnectionAuditReport>> {
        let mut guard = self.inner.lock().await;
        guard.close_ws_session_and_audit_locked(ws).await
    }

    /// Gracefully closes any active pooled upstream TLS 1.3 connection, runs the Close-Time
    /// Anti-Body-Tamper audit (writing `conn-NNN.audit.json` if `audit_out_dir` is `Some`),
    /// and cleanly shuts down the PQ daemon link to Verifier.
    pub async fn shutdown_and_audit(
        &self,
        audit_out_dir: Option<&Path>,
    ) -> Result<Option<ConnectionAuditReport>> {
        let mut guard = self.inner.lock().await;
        let audit_res: Result<Option<ConnectionAuditReport>> = if guard.active_upstream.is_some() {
            if guard.daemon_broken || guard.ferret.is_poisoned() {
                let pooled = guard.active_upstream.take().unwrap();
                let unaudited_fast_body = pooled.unaudited_fast_body_count();
                let unaudited_server_batches = pooled.server_audit_log.len();
                if unaudited_fast_body > 0 || unaudited_server_batches > 0 {
                    let msg = format!(
                        "cannot run close-time anti-body-tamper audit for {unaudited_fast_body} unaudited fast-body turn(s) and {unaudited_server_batches} server-record batch(es): verifier daemon link was already broken/poisoned"
                    );
                    let rep = guard.record_synthetic_audit_failure(
                        pooled.conn_id,
                        pooled.host.clone(),
                        pooled.cipher_suite,
                        pooled.key_exchange_group,
                        pooled.turns_completed,
                        msg.clone(),
                    );
                    if let Some(dir) = audit_out_dir {
                        persist_audit_report(dir, &rep);
                    }
                    drop(pooled);
                    Err(anyhow!(msg))
                } else {
                    drop(pooled);
                    Ok(None)
                }
            } else {
                match guard.close_active_upstream_and_audit().await {
                    Ok(Some(rep)) => {
                        if let Some(dir) = audit_out_dir {
                            persist_audit_report(dir, &rep);
                        }
                        if !rep.anti_body_tamper_ok {
                            Err(anyhow!(
                                "CLOSE-TIME ANTI-BODY-TAMPER AUDIT FAILED on conn {}: {}",
                                rep.conn_id,
                                rep.error.as_deref().unwrap_or("unknown audit error")
                            ))
                        } else {
                            Ok(Some(rep))
                        }
                    }
                    Ok(None) => Ok(None),
                    Err(e) => Err(e),
                }
            }
        } else {
            Ok(None)
        };

        if !guard.daemon_broken {
            let _ = send_ctrl(&mut guard.ctrl, &ClientMsg::Shutdown).await;
            let _ = recv_ctrl_with_timeout::<_, ServerMsg>(&mut guard.ctrl, Duration::from_secs(2))
                .await;
        }
        let _ = guard.ctrl.close().await;
        if let Some(driver) = guard.mux_driver.take() {
            driver.close().await;
        }
        audit_res
    }
}

fn persist_audit_report(dir: &Path, rep: &ConnectionAuditReport) {
    let p = dir.join(format!("conn-{:03}.audit.json", rep.conn_id));
    if let Ok(bytes) = serde_json::to_vec_pretty(rep) {
        let write_res: std::io::Result<()> = (|| {
            #[cfg(unix)]
            {
                use std::io::Write as _;
                use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};
                let mut f = std::fs::OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .mode(0o600)
                    .open(&p)?;
                f.write_all(&bytes)?;
                f.flush()?;
                let _ = std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600));
                Ok(())
            }
            #[cfg(not(unix))]
            {
                std::fs::write(&p, &bytes)
            }
        })();
        if let Err(e) = write_res {
            tracing::error!("failed to persist audit report {}: {e:#}", p.display());
        }
    }
}

impl RelayDaemonInner {
    async fn reconnect_daemon(&mut self) -> Result<()> {
        tracing::warn!(
            "tearing down broken/poisoned verifier daemon link and reconnecting to {}",
            self.config.verifier_addr
        );
        self.active_upstream = None;
        let _ = self.ctrl.close().await;
        if let Some(driver) = self.mux_driver.take() {
            driver.close().await;
        }

        // Always pin the previously authenticated Verifier identity key on reconnect!
        let pinned = self.verifier_pubkey.clone();
        let link =
            establish_daemon_link(self.config.verifier_addr, Some(&pinned), &self.wire_counter)
                .await
                .context("reconnect to verifier daemon")?;

        self.ctrl = link.ctrl;
        self.mpz_session = link.mpz_session;
        self.mux_driver = Some(link.mux_driver);
        self.ferret = link.ferret;
        self.ferret_bootstrapped = link.ferret_bootstrapped;
        self.daemon_broken = false;
        Ok(())
    }

    async fn ensure_ferret_bootstrapped(
        &mut self,
        wire: &mut WireMetrics,
        timings: &mut TurnTimings,
    ) -> Result<()> {
        if !self.ferret_bootstrapped {
            let t_ferret = Instant::now();
            let before = self.wire_counter.snapshot();
            if let Err(e) = send_ctrl(
                &mut self.ctrl,
                &ClientMsg::PrewarmFerret {
                    qs1_cots: DEFAULT_PREWARM_QS1_COTS,
                    qs2_cots: DEFAULT_PREWARM_QS2_COTS,
                },
            )
            .await
            {
                self.daemon_broken = true;
                return Err(e);
            }
            match recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await {
                Ok(ServerMsg::PrewarmReady) => {}
                Ok(ServerMsg::Error { message, .. }) => {
                    self.daemon_broken = true;
                    bail!("verifier ferret bootstrap failed: {message}");
                }
                Ok(other) => {
                    self.daemon_broken = true;
                    bail!("unexpected ServerMsg during ferret bootstrap: {other:?}");
                }
                Err(e) => {
                    self.daemon_broken = true;
                    return Err(e);
                }
            }
            let mut prewarm_ctx = self.mpz_session.new_context()?;
            if let Err(e) = self
                .ferret
                .prewarm_sequential(
                    &mut prewarm_ctx,
                    DEFAULT_PREWARM_QS1_COTS,
                    DEFAULT_PREWARM_QS2_COTS,
                )
                .await
                .context("relay lazy DualFerretClient bootstrap")
            {
                self.daemon_broken = true;
                return Err(e);
            }
            if self.ferret.is_poisoned() {
                self.daemon_broken = true;
                bail!("relay DualFerretClient poisoned during lazy bootstrap");
            }
            let (u, d) = self.wire_counter.delta(before);
            wire.ferret_cold_up_bytes = u;
            wire.ferret_cold_down_bytes = d;
            wire.reused_ferret_pool = false;
            timings.ferret_cold_s = t_ferret.elapsed().as_secs_f64();
            self.ferret_bootstrapped = true;
        } else {
            wire.reused_ferret_pool = true;
        }
        Ok(())
    }

    async fn execute_turn_locked<W: AsyncWrite + Unpin>(
        &mut self,
        split: &SplitRequest,
        local_writer: &mut W,
    ) -> Result<TurnExecutionResult> {
        // [C-6] Recover automatically if a prior turn/error broke the daemon link or poisoned Ferret.
        if self.daemon_broken || self.ferret.is_poisoned() {
            if let Some(pooled) = self.active_upstream.take() {
                let unaudited_fast_body = pooled.unaudited_fast_body_count();
                let unaudited_server_batches = pooled.server_audit_log.len();
                if unaudited_fast_body > 0 || unaudited_server_batches > 0 {
                    let msg = format!(
                        "dropping conn={} with {unaudited_fast_body} unaudited fast-body turn(s) and {unaudited_server_batches} server-record batch(es) due to broken verifier link",
                        pooled.conn_id,
                    );
                    tracing::error!("{msg}");
                    self.record_synthetic_audit_failure(
                        pooled.conn_id,
                        pooled.host.clone(),
                        pooled.cipher_suite,
                        pooled.key_exchange_group,
                        pooled.turns_completed,
                        msg,
                    );
                }
            }
            self.reconnect_daemon().await?;
        }

        let turn_start_instant = Instant::now();
        let turn_start_wire = self.wire_counter.snapshot();

        // Phase 0: Lazy cold Ferret bootstrap on first turn if not already pre-warmed at daemon boot.
        let mut timings = TurnTimings::default();
        let mut wire = WireMetrics::default();
        let mut prior_closed_audits: Vec<ConnectionAuditReport> = Vec::new();

        self.ensure_ferret_bootstrapped(&mut wire, &mut timings)
            .await?;

        // Check if pooled idle TCP connection was already closed by upstream (FIN/RST).
        if let Some(pooled) = self.active_upstream.as_ref()
            && is_tcp_closed_idle(&pooled.tcp)
        {
            tracing::info!(
                "pooled upstream conn={} closed while idle; closing & running close-time audit",
                pooled.conn_id
            );
            // [C-5] NEVER discard close-time audit results!
            let audit = self.close_active_upstream_and_audit().await?;
            if let Some(rep) = audit {
                if !rep.anti_body_tamper_ok {
                    self.daemon_broken = true;
                    bail!(
                        "CLOSE-TIME ANTI-BODY-TAMPER AUDIT FAILED on idle pooled conn {}: {}",
                        rep.conn_id,
                        rep.error.as_deref().unwrap_or("unknown audit error")
                    );
                }
                prior_closed_audits.push(rep);
            }
        }

        // Attempt turn (retrying ONCE transparently if a reused keep-alive connection broke before any local byte was written).
        // Allocate a strictly increasing `turn_id` per attempt so Verifier monotonicity never rejects a retry.
        let mut last_turn_id = 0u64;
        for attempt in 0..2 {
            let turn_id = self.next_turn_id;
            self.next_turn_id = self
                .next_turn_id
                .checked_add(1)
                .ok_or_else(|| anyhow!("turn_id overflow"))?;
            last_turn_id = turn_id;

            let reused = self.active_upstream.is_some();
            if !reused {
                let (hs_up, hs_down, hs_s, qs1_up, qs1_down, qs1_s) =
                    self.open_fresh_upstream().await?;
                wire.handshake_up_bytes += hs_up;
                wire.handshake_down_bytes += hs_down;
                wire.qs1_up_bytes += qs1_up;
                wire.qs1_down_bytes += qs1_down;
                timings.tls_handshake_s += hs_s;
                timings.qs1_init_s += qs1_s;
            }
            wire.reused_tls_connection = reused;

            match self
                .run_turn_on_active(turn_id, split, local_writer, &mut wire, &mut timings)
                .await
            {
                Ok(mut res) => {
                    let (tot_up, tot_down) = self.wire_counter.delta(turn_start_wire);
                    wire.total_up_bytes = tot_up;
                    wire.total_down_bytes = tot_down;
                    timings.total_s = turn_start_instant.elapsed().as_secs_f64();
                    res.wire = wire;
                    res.timings = timings;
                    res.prior_closed_audits = prior_closed_audits;
                    return Ok(res);
                }
                Err(TurnFailure::StalePooledBeforeLocalOutput(err)) if reused && attempt == 0 => {
                    tracing::warn!(
                        "reused upstream TLS connection failed before any response byte ({err:#}); closing/auditing & retrying on fresh connection"
                    );
                    if self.daemon_broken || self.ferret.is_poisoned() {
                        let pooled_opt = self.active_upstream.take();
                        if let Some(pooled) = pooled_opt {
                            let unaudited_fast_body = pooled.unaudited_fast_body_count();
                            let unaudited_server_batches = pooled.server_audit_log.len();
                            if unaudited_fast_body > 0 || unaudited_server_batches > 0 {
                                let msg = format!(
                                    "verifier daemon link broke before close-time audit could run on {unaudited_fast_body} prior fast-body turn(s) and {unaudited_server_batches} server-record batch(es)"
                                );
                                self.record_synthetic_audit_failure(
                                    pooled.conn_id,
                                    pooled.host.clone(),
                                    pooled.cipher_suite,
                                    pooled.key_exchange_group,
                                    pooled.turns_completed,
                                    msg.clone(),
                                );
                                return Err(err.context(msg));
                            }
                        }
                        self.reconnect_daemon().await?;
                    } else if let Some(rep) = self.close_active_upstream_and_audit().await? {
                        if !rep.anti_body_tamper_ok {
                            self.daemon_broken = true;
                            bail!(
                                "CLOSE-TIME ANTI-BODY-TAMPER AUDIT FAILED on stale conn {}: {}",
                                rep.conn_id,
                                rep.error.as_deref().unwrap_or("unknown audit error")
                            );
                        }
                        prior_closed_audits.push(rep);
                    }
                    continue;
                }
                Err(TurnFailure::StalePooledBeforeLocalOutput(err))
                | Err(TurnFailure::Fatal(err)) => {
                    if self.active_upstream.is_some() {
                        if self.daemon_broken || self.ferret.is_poisoned() {
                            let pooled = self.active_upstream.take().unwrap();
                            let unaudited_fast_body = pooled.unaudited_fast_body_count();
                            let unaudited_server_batches = pooled.server_audit_log.len();
                            if unaudited_fast_body > 0 || unaudited_server_batches > 0 {
                                let msg = format!(
                                    "conn={} had {unaudited_fast_body} unaudited fast-body turn(s) and {unaudited_server_batches} server-record batch(es) when daemon link failed",
                                    pooled.conn_id,
                                );
                                tracing::error!("{msg}");
                                self.record_synthetic_audit_failure(
                                    pooled.conn_id,
                                    pooled.host.clone(),
                                    pooled.cipher_suite,
                                    pooled.key_exchange_group,
                                    pooled.turns_completed,
                                    msg,
                                );
                            }
                        } else {
                            match self.close_active_upstream_and_audit().await {
                                Ok(Some(rep)) if !rep.anti_body_tamper_ok => {
                                    self.daemon_broken = true;
                                    bail!(
                                        "CLOSE-TIME ANTI-BODY-TAMPER AUDIT FAILED on conn {} (after turn error {err:#}): {}",
                                        rep.conn_id,
                                        rep.error.as_deref().unwrap_or("unknown audit error")
                                    );
                                }
                                Ok(Some(rep)) => {
                                    tracing::info!(
                                        "close-time audit completed after turn error on conn={}: ok={}",
                                        rep.conn_id,
                                        rep.anti_body_tamper_ok
                                    );
                                }
                                Ok(None) => {}
                                Err(audit_err) => {
                                    self.daemon_broken = true;
                                    tracing::error!(
                                        "close-time audit failed during fatal turn cleanup: {audit_err:#}"
                                    );
                                    return Err(err.context(format!(
                                        "additionally, close-time audit failed: {audit_err:#}"
                                    )));
                                }
                            }
                        }
                    }
                    return Err(err);
                }
            }
        }

        bail!("turn {last_turn_id} failed after stale-connection retry")
    }

    async fn open_fresh_upstream(&mut self) -> Result<(usize, usize, f64, usize, usize, f64)> {
        let (pooled, stats) = self.open_fresh_upstream_conn().await?;
        self.active_upstream = Some(pooled);
        Ok(stats)
    }

    async fn open_fresh_upstream_conn(
        &mut self,
    ) -> Result<(PooledUpstream, (usize, usize, f64, usize, usize, f64))> {
        let conn_id = self.next_conn_id;
        self.next_conn_id = self
            .next_conn_id
            .checked_add(1)
            .ok_or_else(|| anyhow!("conn_id overflow"))?;

        let host = self.config.upstream_host.clone();
        let prefer_cnsa2 = self.config.prefer_cnsa2;
        let t_hs = Instant::now();
        let before_hs = self.wire_counter.snapshot();

        // Step 1: Request Verifier's ephemeral X25519MLKEM768 + X25519 key shares.
        if let Err(e) = send_ctrl(
            &mut self.ctrl,
            &ClientMsg::OpenConnection {
                conn_id,
                host: host.clone(),
                prefer_cnsa2,
            },
        )
        .await
        {
            self.daemon_broken = true;
            return Err(e);
        }

        let (pq_share, x25519_pub) = match recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await {
            Ok(ServerMsg::KeyShares {
                conn_id: cid,
                x25519_mlkem768_share,
                x25519_pub,
            }) if cid == conn_id => (x25519_mlkem768_share, x25519_pub),
            Ok(ServerMsg::Error { message, .. }) => bail!("OpenConnection failed: {message}"),
            Ok(other) => {
                self.daemon_broken = true;
                bail!("unexpected ServerMsg waiting for KeyShares: {other:?}");
            }
            Err(e) => {
                self.daemon_broken = true;
                return Err(e);
            }
        };

        // Validate X25519MLKEM768 share length before building ClientHello (never panic!).
        if pq_share.len() != X25519_MLKEM768_CLIENT_SHARE_LEN {
            let _ = self
                .abort_open(conn_id, ABORT_REASON_LOCAL_PROTOCOL_ERROR)
                .await;
            bail!(
                "verifier returned invalid X25519MLKEM768 share length {} (expected {X25519_MLKEM768_CLIENT_SHARE_LEN})",
                pq_share.len()
            );
        }

        // Step 2: Dial host:443 directly from user's residential IP and send ClientHello!
        // Wrap connect / nodelay / write / flush in abort_open so pending state never leaks on Verifier.
        let connect_res: Result<TcpStream> = match self.config.upstream_dial_override {
            Some(addr) => TcpStream::connect(addr)
                .await
                .with_context(|| format!("connect to simulated upstream {addr}")),
            None => TcpStream::connect((host.as_str(), self.config.upstream_port))
                .await
                .with_context(|| {
                    format!("connect directly to {host}:{}", self.config.upstream_port)
                }),
        };
        let mut upstream = match connect_res {
            Ok(s) => s,
            Err(e) => {
                let _ = self
                    .abort_open(conn_id, ABORT_REASON_UPSTREAM_CONNECT_FAILED)
                    .await;
                return Err(e);
            }
        };
        if let Err(e) = upstream.set_nodelay(true) {
            let _ = self
                .abort_open(conn_id, ABORT_REASON_UPSTREAM_CONNECT_FAILED)
                .await;
            return Err(e.into());
        }

        let mut client_random = [0u8; 32];
        let mut session_id = [0u8; 32];
        if let Err(e) = fill_os_random(&mut client_random).and_then(|()| fill_os_random(&mut session_id)) {
            let _ = self
                .abort_open(conn_id, ABORT_REASON_LOCAL_PROTOCOL_ERROR)
                .await;
            return Err(e);
        }

        let (ch_hs, ch_wire) = build_client_hello_pq_cnsa2(
            &host,
            &client_random,
            &session_id,
            &pq_share,
            &x25519_pub,
            &[b"http/1.1"],
            prefer_cnsa2,
        );

        if let Err(e) = upstream.write_all(&ch_wire).await {
            let _ = self
                .abort_open(conn_id, ABORT_REASON_UPSTREAM_IO_ERROR)
                .await;
            return Err(e.into());
        }
        if let Err(e) = upstream.flush().await {
            let _ = self
                .abort_open(conn_id, ABORT_REASON_UPSTREAM_IO_ERROR)
                .await;
            return Err(e.into());
        }

        // Read ServerHello handshake message (skipping any middlebox ChangeCipherSpec)
        // and parse/verify it LOCALLY on Relay before trusting any Verifier claim!
        let sh_hs = match read_server_hello_hs(&mut upstream).await {
            Ok(sh) => sh,
            Err(e) => {
                let _ = self
                    .abort_open(conn_id, ABORT_REASON_UPSTREAM_IO_ERROR)
                    .await;
                return Err(e);
            }
        };

        let allowed_ciphers = [
            CIPHER_TLS_AES_256_GCM_SHA384,
            CIPHER_TLS_AES_128_GCM_SHA256,
        ];
        let allowed_groups = [GROUP_X25519_MLKEM768, GROUP_X25519];
        let local_parsed_sh = match parse_server_hello_checked(
            &sh_hs,
            &session_id,
            &allowed_ciphers,
            &allowed_groups,
        ) {
            Ok(p) => p,
            Err(e) => {
                let _ = self
                    .abort_open(conn_id, ABORT_REASON_LOCAL_PROTOCOL_ERROR)
                    .await;
                return Err(e);
            }
        };

        // Step 3: Send (ch_hs, sh_hs) so Verifier decapsulates Z and returns s_hs_traffic.
        if let Err(e) = send_ctrl(
            &mut self.ctrl,
            &ClientMsg::ServerHello {
                conn_id,
                ch_hs: ch_hs.clone(),
                sh_hs: sh_hs.clone(),
            },
        )
        .await
        {
            self.daemon_broken = true;
            return Err(e);
        }

        let (cipher_suite, key_exchange_group, s_hs_traffic) =
            match recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await {
                Ok(ServerMsg::ServerHandshakeKey {
                    conn_id: cid,
                    cipher_suite,
                    key_exchange_group,
                    s_hs_traffic,
                }) if cid == conn_id => {
                    (cipher_suite, key_exchange_group, Zeroizing::new(s_hs_traffic))
                }
                Ok(ServerMsg::Error { message, .. }) => {
                    bail!("Verifier ServerHello processing failed: {message}")
                }
                Ok(other) => {
                    self.daemon_broken = true;
                    bail!("unexpected ServerMsg waiting for ServerHandshakeKey: {other:?}");
                }
                Err(e) => {
                    self.daemon_broken = true;
                    return Err(e);
                }
            };

        // Verify Verifier's reported suite & group match Relay's locally parsed ServerHello!
        if cipher_suite != local_parsed_sh.cipher_suite
            || key_exchange_group != local_parsed_sh.key_share_group
        {
            let _ = self
                .abort_open(conn_id, ABORT_REASON_LOCAL_PROTOCOL_ERROR)
                .await;
            bail!(
                "verifier ServerHandshakeKey suite/group does not match locally parsed ServerHello"
            );
        }

        // Step 4: Read encrypted server handshake records (EE..SF) until complete Finished arrives!
        let enc_hs_records = match read_encrypted_server_handshake_flight(
            &mut upstream,
            cipher_suite,
            &s_hs_traffic,
        )
        .await
        {
            Ok(recs) => recs,
            Err(e) => {
                let _ = self
                    .abort_open(conn_id, ABORT_REASON_UPSTREAM_IO_ERROR)
                    .await;
                return Err(e);
            }
        };

        // Step 5: Relay INDEPENDENTLY verifies server X.509 certificate chain, CertificateVerify, ALPN, and ServerFinished!
        let mut ch_sh = Vec::with_capacity(ch_hs.len() + sh_hs.len());
        ch_sh.extend_from_slice(&ch_hs);
        ch_sh.extend_from_slice(&sh_hs);

        let local_verify_res: Result<(Vec<u8>, Vec<u8>, [u8; 48], HandshakeParams)> =
            (|| match cipher_suite {
                CIPHER_TLS_AES_256_GCM_SHA384 => {
                    let s_hs_arr: [u8; 48] = s_hs_traffic
                        .as_slice()
                        .try_into()
                        .map_err(|_| anyhow!("s_hs_traffic len != 48 for SHA-384"))?;
                    let local_h_ch_sh = sha384_bytes(&ch_sh);
                    let (local_h_ch_sf, leaf_sha) = if self.config.skip_webpki_for_sim {
                        verify_server_handshake_local_sim_384(
                            &ch_hs,
                            &sh_hs,
                            &enc_hs_records,
                            &s_hs_arr,
                        )?
                    } else {
                        let v = decrypt_and_verify_server_handshake_384(
                            &host,
                            &ch_hs,
                            &sh_hs,
                            &enc_hs_records,
                            &s_hs_arr,
                        )?;
                        if !v.alpn.as_deref().is_none_or(|a| a == "http/1.1") {
                            bail!(
                                "unsupported negotiated ALPN {:?}; noldor requires http/1.1",
                                v.alpn
                            );
                        }
                        let leaf_sha = sha384_bytes(&v.server_certs_der[0]);
                        (v.h_ch_sf, leaf_sha)
                    };
                    let params = HandshakeParams::Sha384 {
                        h_ch_sh: local_h_ch_sh,
                        h_ch_sf: local_h_ch_sf,
                        expected_s_hs_traffic: s_hs_arr,
                    };
                    Ok((
                        local_h_ch_sh.to_vec(),
                        local_h_ch_sf.to_vec(),
                        leaf_sha,
                        params,
                    ))
                }
                CIPHER_TLS_AES_128_GCM_SHA256 => {
                    let s_hs_arr: [u8; 32] = s_hs_traffic
                        .as_slice()
                        .try_into()
                        .map_err(|_| anyhow!("s_hs_traffic len != 32 for SHA-256"))?;
                    let local_h_ch_sh = sha256_bytes(&ch_sh);
                    let (local_h_ch_sf, leaf_sha) = if self.config.skip_webpki_for_sim {
                        verify_server_handshake_local_sim_256(
                            &ch_hs,
                            &sh_hs,
                            &enc_hs_records,
                            &s_hs_arr,
                        )?
                    } else {
                        let v = decrypt_and_verify_server_handshake(
                            &host,
                            &ch_hs,
                            &sh_hs,
                            &enc_hs_records,
                            &s_hs_arr,
                        )?;
                        if !v.alpn.as_deref().is_none_or(|a| a == "http/1.1") {
                            bail!(
                                "unsupported negotiated ALPN {:?}; noldor requires http/1.1",
                                v.alpn
                            );
                        }
                        let leaf_sha = sha384_bytes(&v.server_certs_der[0]);
                        (v.h_ch_sf, leaf_sha)
                    };
                    let params = HandshakeParams::Sha256 {
                        h_ch_sh: local_h_ch_sh,
                        h_ch_sf: local_h_ch_sf,
                        expected_s_hs_traffic: s_hs_arr,
                    };
                    Ok((
                        local_h_ch_sh.to_vec(),
                        local_h_ch_sf.to_vec(),
                        leaf_sha,
                        params,
                    ))
                }
                other => Err(anyhow!("unsupported cipher suite 0x{other:04x}")),
            })();

        let (local_h_ch_sh, local_h_ch_sf, local_leaf_sha, hs_params) = match local_verify_res {
            Ok(v) => v,
            Err(e) => {
                let _ = self
                    .abort_open(conn_id, ABORT_REASON_LOCAL_PROTOCOL_ERROR)
                    .await;
                return Err(e);
            }
        };

        // Step 6: Forward encrypted handshake records to Verifier and await HandshakeReady.
        if let Err(e) = send_ctrl(
            &mut self.ctrl,
            &ClientMsg::ServerHandshakeFlight {
                conn_id,
                enc_hs_records,
            },
        )
        .await
        {
            self.daemon_broken = true;
            return Err(e);
        }

        let expected_z_len = match key_exchange_group {
            GROUP_X25519_MLKEM768 => 64usize,
            GROUP_X25519 => 32usize,
            other => bail!("unsupported key exchange group 0x{other:04x}"),
        };

        let (z_len, client_finished_record) = match recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await
        {
            Ok(ServerMsg::HandshakeReady {
                conn_id: cid,
                cipher_suite: v_cs,
                key_exchange_group: v_grp,
                z_len,
                client_finished_record,
                h_ch_sh,
                h_ch_sf,
                server_cert_leaf_sha384,
            }) if cid == conn_id => {
                let validation_err: Option<anyhow::Error> = if v_cs != cipher_suite
                    || v_grp != key_exchange_group
                {
                    Some(anyhow!("verifier HandshakeReady suite/group mismatch"))
                } else if z_len != expected_z_len {
                    Some(anyhow!(
                        "verifier HandshakeReady z_len={z_len} != expected {expected_z_len}"
                    ))
                } else if h_ch_sh != local_h_ch_sh || h_ch_sf != local_h_ch_sf {
                    Some(anyhow!("verifier HandshakeReady transcript hash mismatch"))
                } else if server_cert_leaf_sha384.as_slice() != local_leaf_sha.as_slice() {
                    Some(anyhow!(
                        "verifier HandshakeReady server cert leaf SHA-384 mismatch"
                    ))
                } else if let Err(e) = validate_app_record_bounds(&client_finished_record) {
                    Some(e.context("invalid verifier client_finished_record bounds"))
                } else {
                    None
                };

                if let Some(err) = validation_err {
                    let _ = self
                        .abort_open(conn_id, ABORT_REASON_LOCAL_PROTOCOL_ERROR)
                        .await;
                    return Err(err);
                }
                (z_len, client_finished_record)
            }
            Ok(ServerMsg::Error { message, .. }) => {
                bail!("verifier rejected server handshake flight: {message}")
            }
            Ok(other) => {
                self.daemon_broken = true;
                bail!("unexpected ServerMsg waiting for HandshakeReady: {other:?}");
            }
            Err(e) => {
                self.daemon_broken = true;
                return Err(e);
            }
        };

        let (hs_up, hs_down) = self.wire_counter.delta(before_hs);
        let hs_s = t_hs.elapsed().as_secs_f64();

        // Step 7: Explicitly trigger QS-1 init ONLY AFTER HandshakeReady passed all Relay checks!
        if let Err(e) = send_ctrl(&mut self.ctrl, &ClientMsg::BeginQs1Init { conn_id }).await {
            self.daemon_broken = true;
            return Err(e);
        }
        match recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await {
            Ok(ServerMsg::Qs1InitReady { conn_id: cid }) if cid == conn_id => {}
            Ok(ServerMsg::Error { message, .. }) => {
                bail!("verifier rejected BeginQs1Init: {message}")
            }
            Ok(other) => {
                self.daemon_broken = true;
                bail!("unexpected ServerMsg waiting for Qs1InitReady: {other:?}");
            }
            Err(e) => {
                self.daemon_broken = true;
                return Err(e);
            }
        }

        let t_qs1 = Instant::now();
        let before_qs1 = self.wire_counter.snapshot();
        let mut qs1_ctx = self.mpz_session.new_context()?;
        let qs1_state = match Qs1ClientState::init_connection_with_suite(
            &mut qs1_ctx,
            &self.ferret,
            z_len,
            &hs_params,
        )
        .await
        .with_context(|| format!("QS-1 client init_connection_with_suite conn={conn_id}"))
        {
            Ok(st) => st,
            Err(e) => {
                self.daemon_broken = true;
                return Err(e);
            }
        };
        if self.ferret.is_poisoned() {
            self.daemon_broken = true;
            bail!("relay DualFerretClient poisoned during QS-1 init");
        }
        let (qs1_up, qs1_down) = self.wire_counter.delta(before_qs1);
        let qs1_s = t_qs1.elapsed().as_secs_f64();

        // Step 8: Send middlebox-compat ChangeCipherSpec + encrypted ClientFinished to host:443!
        let ccs = RawRecord {
            typ: CONTENT_CHANGE_CIPHER_SPEC,
            version: [0x03, 0x03],
            payload: vec![0x01],
        };
        let mut cf_flight = Vec::with_capacity(6 + 5 + client_finished_record.payload.len());
        cf_flight.extend_from_slice(&ccs.to_wire());
        cf_flight.extend_from_slice(&client_finished_record.to_wire());

        let cf_write_res = async {
            upstream.write_all(&cf_flight).await?;
            upstream.flush().await?;
            Ok::<(), io::Error>(())
        }
        .await;

        if let Err(e) = cf_write_res {
            // [C-6] Clean up the newly registered Verifier ActiveTlsSession if cf_flight fails!
            drop(upstream);
            drop(qs1_state);
            drop(qs1_ctx);
            if send_ctrl(&mut self.ctrl, &ClientMsg::CloseConnection { conn_id })
                .await
                .is_err()
                || recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await.is_err()
            {
                self.daemon_broken = true;
            }
            return Err(anyhow!(
                "write/flush ClientFinished to {host} failed: {e}"
            ));
        }

        let pooled = PooledUpstream {
            conn_id,
            host,
            cipher_suite,
            key_exchange_group,
            local_leaf_sha: hex::encode(local_leaf_sha),
            h_ch_sh: local_h_ch_sh,
            h_ch_sf: local_h_ch_sf,
            s_hs_traffic,
            tcp: upstream,
            qs1_ctx,
            qs1_state,
            last_request_body: None,
            client_seq: 0,
            turns_completed: 0,
            fast_body_log: Vec::new(),
            server_audit_log: Vec::new(),
            server_audit_bytes: 0,
            server_audit_overflowed: false,
            last_error_was_policy_or_sybil: false,
        };

        Ok((pooled, (hs_up, hs_down, hs_s, qs1_up, qs1_down, qs1_s)))
    }

    async fn abort_open(&mut self, conn_id: u64, reason: &'static str) -> Result<()> {
        if let Err(e) = send_ctrl(
            &mut self.ctrl,
            &ClientMsg::AbortOpen {
                conn_id,
                reason: reason.to_string(),
            },
        )
        .await
        {
            self.daemon_broken = true;
            return Err(e);
        }
        if let Err(e) = recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await {
            self.daemon_broken = true;
            return Err(e);
        }
        Ok(())
    }

    async fn run_turn_on_active<W: AsyncWrite + Unpin>(
        &mut self,
        turn_id: u64,
        split: &SplitRequest,
        local_writer: &mut W,
        wire: &mut WireMetrics,
        timings: &mut TurnTimings,
    ) -> std::result::Result<TurnExecutionResult, TurnFailure> {
        let strict_body_zk = self.config.strict_body_zk;
        let commit_before_decrypt = self.config.commit_before_decrypt;
        let task_id = self.config.task_id.clone();
        let keep_alive_enabled = self.config.keep_alive;
        let verifier_pubkey = self.verifier_pubkey.clone();

        let pooled = self
            .active_upstream
            .as_mut()
            .ok_or_else(|| TurnFailure::Fatal(anyhow!("no active upstream TLS connection")))?;
        pooled.last_error_was_policy_or_sybil = false;
        let conn_id = pooled.conn_id;
        let pooled_host = pooled.host.clone();
        let pooled_cipher_suite = pooled.cipher_suite;
        let pooled_key_exchange_group = pooled.key_exchange_group;
        let pooled_local_leaf_sha = pooled.local_leaf_sha.clone();
        let expected_reused_tls = pooled.turns_completed > 0;
        let expected_body_record_count = if split.body.is_empty() {
            0
        } else {
            split.body.len().div_ceil(MAX_TLS_PLAINTEXT)
        };

        // Auto-locate QS-2 JWT nullifier spec when task_id is set and Authorization span exists.
        let jwt_nullifier_spec =
            resolve_relay_jwt_nullifier_spec(&pooled_host, task_id.as_deref(), split)
                .map_err(TurnFailure::Fatal)?;

        // 1. Encode body delta + generate Relay nonce p_nonce + send StartTurn.
        let before_start = self.wire_counter.snapshot();
        let body_delta = encode_body_delta(pooled.last_request_body.as_deref(), &split.body);
        let mut p_nonce = [0u8; 32];
        fill_os_random(&mut p_nonce).map_err(TurnFailure::Fatal)?;

        if let Err(e) = send_ctrl(
            &mut self.ctrl,
            &ClientMsg::StartTurn {
                conn_id,
                turn_id,
                layout: split.record0_layout.clone(),
                body_delta,
                strict_body_zk,
                commit_before_decrypt,
                task_id: task_id.clone(),
                jwt_nullifier_spec: jwt_nullifier_spec.clone(),
                p_nonce,
            },
        )
        .await
        {
            self.daemon_broken = true;
            return Err(TurnFailure::Fatal(e));
        }

        let (record0_seq, body_record_count, v_nonce, nullifier_salt) =
            match recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await {
                Ok(ServerMsg::TurnReady {
                    conn_id: cid,
                    turn_id: tid,
                    record0_seq,
                    body_record_count,
                    v_nonce,
                    nullifier_salt,
                }) if cid == conn_id && tid == turn_id => {
                    (record0_seq, body_record_count, v_nonce, nullifier_salt)
                }
                Ok(ServerMsg::Error { message, .. }) => {
                    if message.contains("SYBIL_DUPLICATE") || message.contains("POLICY_REJECTED") {
                        pooled.last_error_was_policy_or_sybil = true;
                    }
                    return Err(TurnFailure::Fatal(anyhow!(
                        "verifier rejected StartTurn: {message}"
                    )));
                }
                Ok(other) => {
                    self.daemon_broken = true;
                    return Err(TurnFailure::Fatal(anyhow!(
                        "unexpected ServerMsg waiting for TurnReady: {other:?}"
                    )));
                }
                Err(e) => {
                    self.daemon_broken = true;
                    return Err(TurnFailure::Fatal(e));
                }
            };

        let (start_up, start_down) = self.wire_counter.delta(before_start);
        wire.body_up_bytes += start_up;
        wire.body_down_bytes += start_down;

        if record0_seq != pooled.client_seq {
            self.daemon_broken = true;
            return Err(TurnFailure::Fatal(anyhow!(
                "client_seq mismatch: relay={} verifier={record0_seq}",
                pooled.client_seq
            )));
        }
        if body_record_count != expected_body_record_count {
            self.daemon_broken = true;
            return Err(TurnFailure::Fatal(anyhow!(
                "body_record_count mismatch: relay={expected_body_record_count} verifier={body_record_count}"
            )));
        }
        if jwt_nullifier_spec.is_some() != nullifier_salt.is_some() {
            self.daemon_broken = true;
            return Err(TurnFailure::Fatal(anyhow!(
                "TurnReady nullifier_salt presence ({}) does not match jwt_nullifier_spec ({})",
                nullifier_salt.is_some(),
                jwt_nullifier_spec.is_some()
            )));
        }
        pooled.client_seq = pooled
            .client_seq
            .checked_add(1)
            .ok_or_else(|| TurnFailure::Fatal(anyhow!("client_seq overflow")))?;
        pooled.last_request_body = Some(split.body.clone());

        // [H-3] Derive joint turn session ID from both Relay p_nonce and Verifier v_nonce.
        let sid = derive_joint_turn_sid(
            conn_id,
            turn_id,
            record0_seq,
            &split.record0_layout.masked_inner_plaintext,
            &p_nonce,
            &v_nonce,
        );

        // 2. Record 0: 100% preventive Dual-QuickSilver + MASCOT OLE-GHASH (+ optional QS-2 JWT nullifier)!
        let t_rec0 = Instant::now();
        let before_rec0 = self.wire_counter.snapshot();
        let effective_tid = task_id.as_deref().unwrap_or("");
        let jwt_arg = match (jwt_nullifier_spec.as_ref(), nullifier_salt) {
            (Some(spec), Some(salt)) => Some((
                spec,
                derive_effective_qs2_salt(&pooled_host, effective_tid, &salt),
            )),
            _ => None,
        };
        let (rec0, qs2_nullifier_hash) = match pooled
            .qs1_state
            .verify_record0_with_nullifier(
                &mut pooled.qs1_ctx,
                record0_seq,
                &split.record0_layout,
                &split.secret_bytes,
                sid,
                jwt_arg,
            )
            .await
            .context("relay verify_record0_with_nullifier failed")
        {
            Ok(r) => r,
            Err(e) => {
                self.daemon_broken = true;
                return Err(TurnFailure::Fatal(e));
            }
        };
        if jwt_nullifier_spec.is_some() && qs2_nullifier_hash.is_none() {
            self.daemon_broken = true;
            return Err(TurnFailure::Fatal(anyhow!(
                "QS-2 JWT nullifier requested but verify_record0 returned None"
            )));
        }
        if self.ferret.is_poisoned() {
            self.daemon_broken = true;
            return Err(TurnFailure::Fatal(anyhow!(
                "relay DualFerretClient poisoned during verify_record0"
            )));
        }
        validate_app_record_bounds(&rec0)
            .context("invalid Record 0 TLS bounds")
            .map_err(TurnFailure::Fatal)?;

        let (rec0_up, rec0_down) = self.wire_counter.delta(before_rec0);
        timings.record0_zk_s = t_rec0.elapsed().as_secs_f64();

        // Attribute Record 0 wire bytes cleanly across QS-1, QS-2, and MASCOT OLE-GHASH
        // (preserving exact total sum: qs1_rec0 + qs2 + ole == rec0_up / rec0_down).
        let secret_blocks = split.record0_layout.secret_block_indices().len();
        let total_secret_bytes = split.record0_layout.total_secret_bytes();
        attribute_record0_wire_bytes(
            wire,
            rec0_up,
            rec0_down,
            secret_blocks,
            total_secret_bytes,
        );

        // 3. Body Records (Records 1..K)
        let t_body = Instant::now();
        let before_body = self.wire_counter.snapshot();
        let mut fast_body_idx: Option<usize> = None;
        let (body_records, expected_body_commit_sha384): (Vec<RawRecord>, [u8; 48]) =
            if strict_body_zk {
                // Wait for Verifier's post-Record-0 anti-Sybil gate BEFORE QS-1 body proofs!
                match recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await {
                    Ok(ServerMsg::Record0Ok {
                        conn_id: cid,
                        turn_id: tid,
                    }) if cid == conn_id && tid == turn_id => {}
                    Ok(ServerMsg::Error { message, .. }) => {
                        if message.contains("SYBIL_DUPLICATE")
                            || message.contains("POLICY_REJECTED")
                        {
                            pooled.last_error_was_policy_or_sybil = true;
                        }
                        return Err(TurnFailure::Fatal(anyhow!(
                            "verifier rejected turn after Record 0: {message}"
                        )));
                    }
                    Ok(other) => {
                        self.daemon_broken = true;
                        return Err(TurnFailure::Fatal(anyhow!(
                            "unexpected ServerMsg waiting for Record0Ok: {other:?}"
                        )));
                    }
                    Err(e) => {
                        self.daemon_broken = true;
                        return Err(TurnFailure::Fatal(e));
                    }
                }
                let mut recs = Vec::with_capacity(body_record_count);
                for (idx, chunk) in split.body.chunks(MAX_TLS_PLAINTEXT).enumerate() {
                    let seq = pooled.client_seq;
                    pooled.client_seq = pooled
                        .client_seq
                        .checked_add(1)
                        .ok_or_else(|| TurnFailure::Fatal(anyhow!("client_seq overflow")))?;
                    let mut inner = Vec::with_capacity(chunk.len() + 1);
                    inner.extend_from_slice(chunk);
                    inner.push(CONTENT_APPLICATION_DATA);
                    let b_sid = derive_body_record_sid(&sid, idx as u64);
                    let rec = match pooled
                        .qs1_state
                        .verify_plaintext_record(&mut pooled.qs1_ctx, seq, &inner, b_sid)
                        .await
                        .context("relay verify_plaintext_record failed")
                    {
                        Ok(r) => r,
                        Err(e) => {
                            self.daemon_broken = true;
                            return Err(TurnFailure::Fatal(e));
                        }
                    };
                    validate_app_record_bounds(&rec)
                        .context("invalid strict-body TLS record bounds")
                        .map_err(|e| {
                            self.daemon_broken = true;
                            TurnFailure::Fatal(e)
                        })?;
                    recs.push(rec);
                }
                if self.ferret.is_poisoned() {
                    self.daemon_broken = true;
                    return Err(TurnFailure::Fatal(anyhow!(
                        "relay DualFerretClient poisoned during verify_plaintext_record"
                    )));
                }
                let commit = compute_body_commit_sha384(conn_id, turn_id, &split.body, &recs);
                (recs, commit)
            } else {
                match recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await {
                    Ok(ServerMsg::BodyRecords {
                        conn_id: cid,
                        turn_id: tid,
                        first_body_seq,
                        records,
                        body_commit_sha384,
                        commit_sig_mldsa87,
                    }) if cid == conn_id && tid == turn_id => {
                        if first_body_seq != pooled.client_seq {
                            self.daemon_broken = true;
                            return Err(TurnFailure::Fatal(anyhow!(
                                "BodyRecords first_body_seq mismatch: relay={} verifier={first_body_seq}",
                                pooled.client_seq
                            )));
                        }
                        if records.len() != body_record_count {
                            self.daemon_broken = true;
                            return Err(TurnFailure::Fatal(anyhow!(
                                "BodyRecords count mismatch: got {}, expected {body_record_count}",
                                records.len()
                            )));
                        }
                        for (idx, r) in records.iter().enumerate() {
                            if let Err(e) = validate_app_record_bounds(r).with_context(|| {
                                format!("invalid Verifier BodyRecords[{idx}] TLS bounds")
                            }) {
                                self.daemon_broken = true;
                                return Err(TurnFailure::Fatal(e));
                            }
                        }
                        let local_commit =
                            compute_body_commit_sha384(conn_id, turn_id, &split.body, &records);
                        if body_commit_sha384.as_slice() != local_commit.as_slice() {
                            self.daemon_broken = true;
                            return Err(TurnFailure::Fatal(anyhow!(
                                "Verifier BodyRecords pre-send commitment SHA-384 mismatch"
                            )));
                        }
                        // [C-5] Verify Verifier's pre-send ML-DSA-87 signature BEFORE sending to upstream!
                        let commit_msg = fast_body_commit_signing_msg(
                            conn_id,
                            turn_id,
                            first_body_seq,
                            &local_commit,
                        );
                        if let Err(e) = verifier_pubkey
                            .verify_fast_mldsa87(
                                FAST_BODY_COMMIT_SIG_CTX,
                                &commit_msg,
                                &commit_sig_mldsa87,
                            )
                            .context("Verifier BodyRecords ML-DSA-87 commitment signature failed")
                        {
                            self.daemon_broken = true;
                            return Err(TurnFailure::Fatal(e));
                        }

                        pooled.client_seq = pooled
                            .client_seq
                            .checked_add(records.len() as u64)
                            .ok_or_else(|| TurnFailure::Fatal(anyhow!("client_seq overflow")))?;
                        if !records.is_empty() {
                            let body_zstd = zstd::encode_all(split.body.as_slice(), 1)
                                .map_err(|e| TurnFailure::Fatal(e.into()))?;
                            let record_wire_sha384s =
                                records.iter().map(|r| sha384_bytes(&r.to_wire())).collect();
                            let idx = pooled.fast_body_log.len();
                            pooled.fast_body_log.push(SentFastBodyTurn {
                                turn_id,
                                first_body_seq,
                                body_zstd,
                                record_wire_sha384s,
                                sent_to_upstream: false,
                                completed: false,
                            });
                            fast_body_idx = Some(idx);
                        }
                        (records, local_commit)
                    }
                    Ok(ServerMsg::Error { message, .. }) => {
                        if message.contains("SYBIL_DUPLICATE")
                            || message.contains("POLICY_REJECTED")
                        {
                            pooled.last_error_was_policy_or_sybil = true;
                        }
                        return Err(TurnFailure::Fatal(anyhow!(
                            "verifier BodyRecords failed: {message}"
                        )));
                    }
                    Ok(other) => {
                        self.daemon_broken = true;
                        return Err(TurnFailure::Fatal(anyhow!(
                            "unexpected ServerMsg waiting for BodyRecords: {other:?}"
                        )));
                    }
                    Err(e) => {
                        self.daemon_broken = true;
                        return Err(TurnFailure::Fatal(e));
                    }
                }
            };
        let (body_up, body_down) = self.wire_counter.delta(before_body);
        wire.body_up_bytes += body_up;
        wire.body_down_bytes += body_down;
        timings.body_records_s = t_body.elapsed().as_secs_f64();

        // 4. Write [Record 0 + Body Records] directly to host:443 & stream live SSE responses!
        let t_upstream = Instant::now();
        let before_resp = self.wire_counter.snapshot();
        let mut flight = Vec::with_capacity(
            5 + rec0.payload.len()
                + body_records
                    .iter()
                    .map(|r| 5 + r.payload.len())
                    .sum::<usize>(),
        );
        flight.extend_from_slice(&rec0.to_wire());
        for r in &body_records {
            flight.extend_from_slice(&r.to_wire());
        }

        // [Audit3 HIGH-2] Mark fast-body records as sent_to_upstream IMMEDIATELY BEFORE
        // writing to the upstream TCP socket so a Byzantine Verifier cannot evade close-time audit!
        if let Some(idx) = fast_body_idx {
            pooled.fast_body_log[idx].sent_to_upstream = true;
        }

        if let Err(e) = pooled.tcp.write_all(&flight).await {
            pooled.last_error_was_policy_or_sybil = true;
            if send_ctrl(
                &mut self.ctrl,
                &ClientMsg::AbortTurn {
                    conn_id,
                    turn_id,
                    reason: ABORT_REASON_UPSTREAM_IO_ERROR.to_string(),
                },
            )
            .await
            .is_err()
                || recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await.is_err()
            {
                self.daemon_broken = true;
            }
            return Err(TurnFailure::StalePooledBeforeLocalOutput(anyhow!(
                "write encrypted request to {}: {e}",
                pooled_host
            )));
        }
        if let Err(e) = pooled.tcp.flush().await {
            pooled.last_error_was_policy_or_sybil = true;
            if send_ctrl(
                &mut self.ctrl,
                &ClientMsg::AbortTurn {
                    conn_id,
                    turn_id,
                    reason: ABORT_REASON_UPSTREAM_IO_ERROR.to_string(),
                },
            )
            .await
            .is_err()
                || recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await.is_err()
            {
                self.daemon_broken = true;
            }
            return Err(TurnFailure::StalePooledBeforeLocalOutput(anyhow!(
                "flush encrypted request to {}: {e}",
                pooled_host
            )));
        }

        // Stream encrypted server records -> Verifier -> plaintext chunks -> local CLI client LIVE!
        // [C-4] Track exact HTTP/1.1 response locally on Relay so a malicious Verifier cannot
        // inject response data or falsify receipt fields!
        let mut local_tracker = HttpResponseStreamTracker::for_method(&split.method);
        let mut response_wire_bytes = 0usize;
        let mut wrote_any_local_byte = false;
        let mut local_write_broken = false;
        let mut ttfb_recorded = false;
        let mut last_sent_rec: Option<RawRecord> = None;
        let mut turn_server_records: Vec<RawRecord> = Vec::new();
        let mut turn_claimed_hasher = Sha384::new();

        loop {
            let read_res = match timeout(UPSTREAM_RECORD_TIMEOUT, read_tls_record_opt(&mut pooled.tcp))
                .await
            {
                Ok(r) => r,
                Err(_) => {
                    // [C-6] Always notify Verifier with AbortTurn + await Ack on upstream timeout!
                    pooled.last_error_was_policy_or_sybil = true;
                    if send_ctrl(
                        &mut self.ctrl,
                        &ClientMsg::AbortTurn {
                            conn_id,
                            turn_id,
                            reason: ABORT_REASON_UPSTREAM_TIMEOUT.to_string(),
                        },
                    )
                    .await
                    .is_err()
                        || recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await.is_err()
                    {
                        self.daemon_broken = true;
                    }
                    return Err(TurnFailure::Fatal(anyhow!(
                        "timeout waiting for TLS 1.3 record from {pooled_host}"
                    )));
                }
            };

            match read_res {
                Ok(Some(rec)) => {
                    if commit_before_decrypt {
                        turn_server_records.push(rec.clone());
                    } else {
                        last_sent_rec = Some(rec.clone());
                    }
                    if let Err(e) = send_ctrl(
                        &mut self.ctrl,
                        &ClientMsg::ServerRecord {
                            conn_id,
                            turn_id,
                            record: rec,
                        },
                    )
                    .await
                    {
                        self.daemon_broken = true;
                        return Err(TurnFailure::Fatal(e));
                    }
                }
                Ok(None) => {
                    last_sent_rec = None;
                    if let Err(e) =
                        send_ctrl(&mut self.ctrl, &ClientMsg::ServerEof { conn_id, turn_id }).await
                    {
                        self.daemon_broken = true;
                        return Err(TurnFailure::Fatal(e));
                    }
                }
                Err(e) => {
                    pooled.last_error_was_policy_or_sybil = true;
                    if send_ctrl(
                        &mut self.ctrl,
                        &ClientMsg::AbortTurn {
                            conn_id,
                            turn_id,
                            reason: ABORT_REASON_UPSTREAM_IO_ERROR.to_string(),
                        },
                    )
                    .await
                    .is_err()
                        || recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await.is_err()
                    {
                        self.daemon_broken = true;
                    }
                    if !wrote_any_local_byte {
                        return Err(TurnFailure::StalePooledBeforeLocalOutput(e));
                    }
                    return Err(TurnFailure::Fatal(e));
                }
            }

            match recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await {
                Ok(ServerMsg::ResponseChunk {
                    conn_id: cid,
                    turn_id: tid,
                    plaintext,
                    is_complete,
                    upstream_closed,
                }) if cid == conn_id && tid == turn_id => {
                    // [Audit3 MEDIUM-9] Record server record(s) + claimed plaintext SHA-384 for close-time audit!
                    if !commit_before_decrypt {
                        if let Some(rec) = last_sent_rec.take() {
                            pooled.push_server_audit_batch(ServerAuditBatch {
                                records: vec![rec],
                                expected_app_data_sha384: sha384_bytes(&plaintext),
                            });
                        } else if !plaintext.is_empty() {
                            self.daemon_broken = true;
                            return Err(TurnFailure::Fatal(anyhow!(
                                "Byzantine Verifier returned non-empty ResponseChunk plaintext for ServerEof"
                            )));
                        }
                    } else {
                        turn_claimed_hasher.update(&plaintext);
                        if is_complete {
                            let expected_app_data_sha384: [u8; 48] =
                                std::mem::take(&mut turn_claimed_hasher).finalize().into();
                            pooled.push_server_audit_batch(ServerAuditBatch {
                                records: std::mem::take(&mut turn_server_records),
                                expected_app_data_sha384,
                            });
                        }
                    }

                    if !plaintext.is_empty() {
                        // Validate HTTP framing on Relay BEFORE forwarding to local CLI!
                        if let Err(e) = local_tracker.feed(&plaintext) {
                            if !is_complete {
                                pooled.last_error_was_policy_or_sybil = true;
                                if send_ctrl(
                                    &mut self.ctrl,
                                    &ClientMsg::AbortTurn {
                                        conn_id,
                                        turn_id,
                                        reason: ABORT_REASON_RESPONSE_PARSE_FAILED.to_string(),
                                    },
                                )
                                .await
                                .is_err()
                                    || recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await.is_err()
                                {
                                    self.daemon_broken = true;
                                }
                            } else {
                                self.daemon_broken = true;
                            }
                            return Err(TurnFailure::Fatal(anyhow!(
                                "relay local HTTP response tracker rejected Verifier ResponseChunk: {e:#}"
                            )));
                        }
                        if !ttfb_recorded {
                            timings.upstream_ttfb_s = t_upstream.elapsed().as_secs_f64();
                            ttfb_recorded = true;
                        }
                        response_wire_bytes += plaintext.len();
                        if !local_write_broken {
                            if let Err(e) = local_writer.write_all(&plaintext).await {
                                tracing::warn!("local client disconnected mid-stream: {e}");
                                local_write_broken = true;
                            } else if let Err(e) = local_writer.flush().await {
                                tracing::warn!("local client flush error mid-stream: {e}");
                                local_write_broken = true;
                            } else {
                                wrote_any_local_byte = true;
                            }
                        }
                    }
                    if upstream_closed && !local_tracker.is_complete() && local_tracker.is_until_eof()
                    {
                        local_tracker.mark_eof();
                    }
                    // [Audit4 LOW-3] Fail closed immediately if Verifier lies with `is_complete=false`
                    // after local HTTP response framing already completed!
                    if local_tracker.is_complete() && !is_complete {
                        self.daemon_broken = true;
                        return Err(TurnFailure::Fatal(anyhow!(
                            "Byzantine Verifier lied with is_complete=false after HTTP response framing completed"
                        )));
                    }
                    if is_complete {
                        if !local_tracker.is_complete() {
                            self.daemon_broken = true;
                            return Err(TurnFailure::Fatal(anyhow!(
                                "Verifier marked response complete before HTTP framing finished"
                            )));
                        }
                        break;
                    }
                }
                Ok(ServerMsg::Error { message, .. }) => {
                    let is_policy_or_sybil =
                        message.contains("SYBIL_DUPLICATE") || message.contains("POLICY_REJECTED");
                    if is_policy_or_sybil {
                        pooled.last_error_was_policy_or_sybil = true;
                    }
                    let is_policy_rejection = is_policy_or_sybil
                        || message.contains("account nullifier")
                        || message.contains("nullifier registry")
                        || message.contains("commit_before_decrypt")
                        || message.contains("task_id");
                    // [Audit3 HIGH-2] NEVER classify as retryable StalePooledBeforeLocalOutput if
                    // fast-body records for this turn were already sent to upstream!
                    let fast_body_sent = fast_body_idx
                        .is_some_and(|idx| pooled.fast_body_log[idx].sent_to_upstream);
                    if !wrote_any_local_byte && !is_policy_rejection && !fast_body_sent {
                        return Err(TurnFailure::StalePooledBeforeLocalOutput(anyhow!(
                            "upstream response failed before any byte: {message}"
                        )));
                    }
                    return Err(TurnFailure::Fatal(anyhow!(
                        "verifier response error: {message}"
                    )));
                }
                Ok(other) => {
                    self.daemon_broken = true;
                    return Err(TurnFailure::Fatal(anyhow!(
                        "unexpected ServerMsg during response stream: {other:?}"
                    )));
                }
                Err(e) => {
                    self.daemon_broken = true;
                    return Err(TurnFailure::Fatal(e));
                }
            }
        }
        timings.upstream_stream_s = t_upstream.elapsed().as_secs_f64();

        // 5. Receive & verify Dual-PQ SignedReceipt (ML-DSA-87 + SLH-DSA-SHA2-256f)!
        let t_rcpt = Instant::now();
        let (signed_receipt, server_keep_alive_ok) =
            match recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await {
                Ok(ServerMsg::TurnComplete {
                    conn_id: cid,
                    turn_id: tid,
                    signed_receipt_json,
                    keep_alive_ok,
                }) if cid == conn_id && tid == turn_id => {
                    let signed_receipt: SignedReceipt =
                        match serde_json::from_slice(&signed_receipt_json)
                            .context("deserialize SignedReceipt JSON from TurnComplete")
                        {
                            Ok(r) => r,
                            Err(e) => {
                                self.daemon_broken = true;
                                return Err(TurnFailure::Fatal(e));
                            }
                        };
                    (signed_receipt, keep_alive_ok)
                }
                Ok(ServerMsg::Error { message, .. }) => {
                    if message.contains("SYBIL_DUPLICATE") || message.contains("POLICY_REJECTED") {
                        pooled.last_error_was_policy_or_sybil = true;
                    }
                    return Err(TurnFailure::Fatal(anyhow!(
                        "verifier TurnComplete error: {message}"
                    )));
                }
                Ok(other) => {
                    self.daemon_broken = true;
                    return Err(TurnFailure::Fatal(anyhow!(
                        "unexpected ServerMsg waiting for TurnComplete: {other:?}"
                    )));
                }
                Err(e) => {
                    self.daemon_broken = true;
                    return Err(TurnFailure::Fatal(e));
                }
            };

        let (resp_up, resp_down) = self.wire_counter.delta(before_resp);
        wire.response_up_bytes = resp_up;
        wire.response_down_bytes = resp_down;

        // [C-4 / Audit3 MEDIUM-6] Verify Dual-PQ signature and cross-check EVERY field of
        // SignedReceipt against Relay's local ground truth; mark daemon_broken on ANY mismatch!
        let local_resp = match local_tracker
            .parsed_summary()
            .context("relay local HTTP response summary failed")
        {
            Ok(r) => r,
            Err(e) => {
                self.daemon_broken = true;
                return Err(TurnFailure::Fatal(e));
            }
        };

        let verify_ground_truth: Result<()> = (|| {
            signed_receipt
                .verify(Some(&verifier_pubkey))
                .context("relay rejected Dual-PQ SignedReceipt from Verifier")?;

            let p = &signed_receipt.payload;
            let expected_masked_headers = render_masked_headers(&split.record0_layout);
            let expected_masked_sha =
                hex::encode(sha384_bytes(&split.record0_layout.masked_inner_plaintext));
            let expected_req_body_sha = hex::encode(sha384_bytes(&split.body));
            let expected_req_encoding = split.content_encoding.as_deref().unwrap_or("identity");
            let expected_resp_headers = redact_headers_for_receipt(&local_resp.headers);
            let sanitized_local_resp_body =
                sanitize_response_body_for_receipt(&pooled_host, &local_resp.body);
            let expected_resp_body_sha = hex::encode(sha384_bytes(&sanitized_local_resp_body));
            let expected_body_commit_hex = hex::encode(expected_body_commit_sha384);

            if p.protocol != RECEIPT_PROTOCOL_ID {
                bail!(
                    "receipt protocol mismatch: {:?} != {:?}",
                    p.protocol,
                    RECEIPT_PROTOCOL_ID
                );
            }
            if chrono::DateTime::parse_from_rfc3339(&p.timestamp_utc).is_err() {
                bail!(
                    "receipt timestamp_utc is not valid RFC 3339: {:?}",
                    p.timestamp_utc
                );
            }
            if p.host != pooled_host {
                bail!("receipt host mismatch: {:?} != {:?}", p.host, pooled_host);
            }
            if p.tls_version != "TLS 1.3" {
                bail!(
                    "receipt tls_version mismatch: {:?} != \"TLS 1.3\"",
                    p.tls_version
                );
            }
            if p.base_ot != "ML-KEM-1024+ChouOrlandi" {
                bail!(
                    "receipt base_ot mismatch: {:?} != \"ML-KEM-1024+ChouOrlandi\"",
                    p.base_ot
                );
            }
            if p.signature_scheme != "ML-DSA-87+SLH-DSA-SHA2-256f" {
                bail!(
                    "receipt signature_scheme mismatch: {:?} != \"ML-DSA-87+SLH-DSA-SHA2-256f\"",
                    p.signature_scheme
                );
            }
            if p.conn_id != conn_id || p.turn_index != turn_id {
                bail!(
                    "receipt (conn_id={}, turn_index={}) != expected ({conn_id}, {turn_id})",
                    p.conn_id,
                    p.turn_index
                );
            }
            if p.cipher_suite != cipher_suite_name(pooled_cipher_suite) {
                bail!(
                    "receipt cipher_suite mismatch: {:?} != {:?}",
                    p.cipher_suite,
                    cipher_suite_name(pooled_cipher_suite)
                );
            }
            if p.key_exchange_group != key_exchange_group_name(pooled_key_exchange_group) {
                bail!(
                    "receipt key_exchange_group mismatch: {:?} != {:?}",
                    p.key_exchange_group,
                    key_exchange_group_name(pooled_key_exchange_group)
                );
            }
            if p.request_line != split.request_line {
                bail!(
                    "receipt request_line mismatch: {:?} != {:?}",
                    p.request_line,
                    split.request_line
                );
            }
            if p.request_headers_masked != expected_masked_headers {
                bail!("receipt request_headers_masked does not match Relay Record0Layout");
            }
            if p.record0_masked_sha384 != expected_masked_sha {
                bail!("receipt record0_masked_sha384 mismatch");
            }
            if p.secret_header_names != split.secret_header_names {
                bail!(
                    "receipt secret_header_names mismatch: {:?} != {:?}",
                    p.secret_header_names,
                    split.secret_header_names
                );
            }
            if p.request_body_sha384 != expected_req_body_sha
                || p.request_body_bytes != split.body.len()
            {
                bail!("receipt request_body digest/len mismatch");
            }
            if p.request_body_encoding != expected_req_encoding {
                bail!(
                    "receipt request_body_encoding mismatch: {:?} != {:?}",
                    p.request_body_encoding,
                    expected_req_encoding
                );
            }
            if p.strict_body_zk != strict_body_zk {
                bail!(
                    "receipt strict_body_zk mismatch: {} != {strict_body_zk}",
                    p.strict_body_zk
                );
            }
            if p.server_cert_leaf_sha384 != pooled_local_leaf_sha {
                bail!(
                    "receipt server_cert_leaf_sha384 mismatch: {} != {pooled_local_leaf_sha}",
                    p.server_cert_leaf_sha384
                );
            }
            if p.body_commit_sha384 != expected_body_commit_hex {
                bail!("receipt body_commit_sha384 does not match pre-send verified commitment");
            }
            if p.reused_tls_connection != expected_reused_tls {
                bail!(
                    "receipt reused_tls_connection mismatch: {} != {expected_reused_tls}",
                    p.reused_tls_connection
                );
            }
            if p.response_headers_redacted != expected_resp_headers {
                bail!(
                    "receipt response_headers_redacted does not match Relay locally redacted HTTP headers"
                );
            }
            if p.response_status != local_resp.status_line
                || p.response_status_code != local_resp.status_code
                || p.response_body_bytes != sanitized_local_resp_body.len()
                || p.response_body_sha384 != expected_resp_body_sha
            {
                bail!(
                    "receipt response fields do not match Relay's locally streamed HTTP response (status={:?}/{}, bytes={}, sha={})",
                    p.response_status,
                    p.response_status_code,
                    p.response_body_bytes,
                    p.response_body_sha384
                );
            }
            if p.task_id != task_id {
                bail!("receipt task_id mismatch: {:?} != {:?}", p.task_id, task_id);
            }
            if p.commit_before_decrypt != commit_before_decrypt {
                bail!(
                    "receipt commit_before_decrypt mismatch: {} != {commit_before_decrypt}",
                    p.commit_before_decrypt
                );
            }
            if let Some(ref nullifier) = p.account_nullifier_sha384 {
                if !is_valid_sha384_hex(nullifier) {
                    bail!(
                        "receipt account_nullifier_sha384 is not 96 lowercase hex chars: {nullifier:?}"
                    );
                }
                if p.task_id.is_none() || p.nullifier_source.is_none() {
                    bail!(
                        "receipt carries account_nullifier_sha384 without task_id/nullifier_source"
                    );
                }
            }
            let is_primary = is_primary_http_inference(&pooled_host, &split.method, &split.target);
            if jwt_nullifier_spec.is_some()
                && ((is_primary && p.account_nullifier_sha384.is_none())
                    || (p.account_nullifier_sha384.is_some()
                        && !p
                            .nullifier_source
                            .as_deref()
                            .is_some_and(|s| s.starts_with("qs2-jwt:"))))
            {
                bail!("QS-2 JWT nullifier was proven in Record 0 but receipt missing/invalid qs2-jwt nullifier");
            }
            Ok(())
        })();
        if let Err(e) = verify_ground_truth {
            self.daemon_broken = true;
            return Err(TurnFailure::Fatal(e));
        }

        timings.receipt_sign_verify_s = t_rcpt.elapsed().as_secs_f64();

        if let Some(idx) = fast_body_idx {
            pooled.fast_body_log[idx].completed = true;
        }
        pooled.turns_completed += 1;
        let should_keep_alive = keep_alive_enabled && server_keep_alive_ok && local_resp.keep_alive;

        // If connection will NOT be kept alive, close TCP socket NOW and run Close-Time Audit!
        let (anti_body_tamper_ok, closed_audit) = if !should_keep_alive {
            let audit = self
                .close_active_upstream_and_audit()
                .await
                .map_err(TurnFailure::Fatal)?;
            if let Some(ref a) = audit
                && !a.anti_body_tamper_ok
            {
                self.daemon_broken = true;
                return Err(TurnFailure::Fatal(anyhow!(
                    "CLOSE-TIME ANTI-BODY-TAMPER AUDIT FAILED on conn {}: {}",
                    a.conn_id,
                    a.error.as_deref().unwrap_or("unknown audit error")
                )));
            }
            let ok = audit
                .as_ref()
                .map(|a| a.anti_body_tamper_ok)
                .or(Some(true));
            (ok, audit)
        } else if strict_body_zk || split.body.is_empty() {
            (Some(true), None)
        } else {
            (None, None)
        };

        Ok(TurnExecutionResult {
            response_body_bytes: signed_receipt.payload.response_body_bytes,
            signed_receipt,
            wire: WireMetrics::default(),
            timings: TurnTimings::default(),
            request_header_bytes: split.wire_header_bytes_count,
            request_body_bytes: split.body.len(),
            response_wire_bytes,
            record0_blocks: split.record0_layout.num_blocks(),
            record0_secret_blocks: secret_blocks,
            strict_body_zk,
            keep_alive_pooled: should_keep_alive,
            response_keep_alive: server_keep_alive_ok && local_resp.keep_alive,
            anti_body_tamper_ok,
            closed_audit,
            prior_closed_audits: Vec::new(),
        })
    }

    async fn open_ws_session_locked(
        &mut self,
        upgrade_split: &SplitRequest,
    ) -> Result<WsUpgradeResult> {
        // Validate WebSocket upgrade layout locally BEFORE opening any upstream/verifier session.
        let validated_local =
            validate_ws_upgrade_layout(&upgrade_split.record0_layout, &self.config.upstream_host)?;
        let task_id = self.config.task_id.clone();
        let jwt_nullifier_spec = resolve_relay_jwt_nullifier_spec(
            &self.config.upstream_host,
            task_id.as_deref(),
            upgrade_split,
        )?;

        if self.daemon_broken || self.ferret.is_poisoned() {
            if let Some(pooled) = self.active_upstream.take() {
                let unaudited_fast_body = pooled.unaudited_fast_body_count();
                let unaudited_server_batches = pooled.server_audit_log.len();
                if unaudited_fast_body > 0 || unaudited_server_batches > 0 {
                    let msg = format!(
                        "dropping conn={} with {unaudited_fast_body} unaudited fast-body turn(s) and {unaudited_server_batches} server-record batch(es) due to broken verifier link",
                        pooled.conn_id,
                    );
                    tracing::error!("{msg}");
                    self.record_synthetic_audit_failure(
                        pooled.conn_id,
                        pooled.host.clone(),
                        pooled.cipher_suite,
                        pooled.key_exchange_group,
                        pooled.turns_completed,
                        msg,
                    );
                }
            }
            self.reconnect_daemon().await?;
        }

        let upgrade_start = Instant::now();
        let start_wire = self.wire_counter.snapshot();
        let mut timings = TurnTimings::default();
        let mut wire = WireMetrics::default();

        self.ensure_ferret_bootstrapped(&mut wire, &mut timings)
            .await?;

        let (mut pooled, (hs_up, hs_down, hs_s, qs1_up, qs1_down, qs1_s)) =
            self.open_fresh_upstream_conn().await?;
        wire.handshake_up_bytes += hs_up;
        wire.handshake_down_bytes += hs_down;
        wire.qs1_up_bytes += qs1_up;
        wire.qs1_down_bytes += qs1_down;
        wire.reused_tls_connection = false;
        timings.tls_handshake_s += hs_s;
        timings.qs1_init_s += qs1_s;

        let conn_id = pooled.conn_id;
        let mut p_nonce = [0u8; 32];
        fill_os_random(&mut p_nonce)?;

        let before_start = self.wire_counter.snapshot();
        if let Err(e) = send_ctrl(
            &mut self.ctrl,
            &ClientMsg::StartWsUpgrade {
                conn_id,
                layout: upgrade_split.record0_layout.clone(),
                p_nonce,
                task_id: task_id.clone(),
                jwt_nullifier_spec: jwt_nullifier_spec.clone(),
            },
        )
        .await
        {
            self.daemon_broken = true;
            drop(pooled);
            return Err(e);
        }

        let (record0_seq, v_nonce, nullifier_salt) =
            match recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await {
                Ok(ServerMsg::WsUpgradeReady {
                    conn_id: cid,
                    record0_seq,
                    v_nonce,
                    nullifier_salt,
                }) if cid == conn_id => (record0_seq, v_nonce, nullifier_salt),
                Ok(ServerMsg::Error { message, .. }) => {
                    let _ = self.close_pooled_and_audit(pooled).await;
                    bail!("verifier rejected StartWsUpgrade: {message}");
                }
                Ok(other) => {
                    self.daemon_broken = true;
                    drop(pooled);
                    bail!("unexpected ServerMsg waiting for WsUpgradeReady: {other:?}");
                }
                Err(e) => {
                    self.daemon_broken = true;
                    drop(pooled);
                    return Err(e);
                }
            };
        let (start_up, start_down) = self.wire_counter.delta(before_start);
        wire.body_up_bytes += start_up;
        wire.body_down_bytes += start_down;

        if record0_seq != 0 || pooled.client_seq != 0 {
            let relay_seq = pooled.client_seq;
            self.daemon_broken = true;
            drop(pooled);
            bail!(
                "WS upgrade record0_seq mismatch: relay={relay_seq} verifier={record0_seq}"
            );
        }
        if jwt_nullifier_spec.is_some() != nullifier_salt.is_some() {
            self.daemon_broken = true;
            drop(pooled);
            bail!(
                "WsUpgradeReady nullifier_salt presence ({}) does not match jwt_nullifier_spec ({})",
                nullifier_salt.is_some(),
                jwt_nullifier_spec.is_some()
            );
        }
        pooled.client_seq = 1;

        let sid = derive_joint_turn_sid(
            conn_id,
            0,
            record0_seq,
            &upgrade_split.record0_layout.masked_inner_plaintext,
            &p_nonce,
            &v_nonce,
        );

        let t_rec0 = Instant::now();
        let before_rec0 = self.wire_counter.snapshot();
        let effective_tid = task_id.as_deref().unwrap_or("");
        let jwt_arg = match (jwt_nullifier_spec.as_ref(), nullifier_salt) {
            (Some(spec), Some(salt)) => Some((
                spec,
                derive_effective_qs2_salt(&pooled.host, effective_tid, &salt),
            )),
            _ => None,
        };
        let (rec0, qs2_nullifier_hash) = match pooled
            .qs1_state
            .verify_record0_with_nullifier(
                &mut pooled.qs1_ctx,
                record0_seq,
                &upgrade_split.record0_layout,
                &upgrade_split.secret_bytes,
                sid,
                jwt_arg,
            )
            .await
            .context("relay WS verify_record0_with_nullifier failed")
        {
            Ok(r) => r,
            Err(e) => {
                self.daemon_broken = true;
                drop(pooled);
                return Err(e);
            }
        };
        if jwt_nullifier_spec.is_some() && qs2_nullifier_hash.is_none() {
            self.daemon_broken = true;
            drop(pooled);
            bail!("WS QS-2 JWT nullifier requested but verify_record0 returned None");
        }
        if self.ferret.is_poisoned() {
            self.daemon_broken = true;
            drop(pooled);
            bail!("relay DualFerretClient poisoned during WS verify_record0");
        }
        validate_app_record_bounds(&rec0).context("invalid WS upgrade Record 0 TLS bounds")?;
        let (rec0_up, rec0_down) = self.wire_counter.delta(before_rec0);
        timings.record0_zk_s = t_rec0.elapsed().as_secs_f64();

        let secret_blocks = upgrade_split.record0_layout.secret_block_indices().len();
        let total_secret_bytes = upgrade_split.record0_layout.total_secret_bytes();
        attribute_record0_wire_bytes(
            &mut wire,
            rec0_up,
            rec0_down,
            secret_blocks,
            total_secret_bytes,
        );

        // Wait for Verifier's post-Record-0 anti-Sybil gate BEFORE sending upgrade to upstream!
        match recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await {
            Ok(ServerMsg::WsUpgradeRecord0Ok { conn_id: cid }) if cid == conn_id => {}
            Ok(ServerMsg::Error { message, .. }) => {
                let _ = self.close_pooled_and_audit(pooled).await;
                bail!("verifier rejected StartWsUpgrade: {message}");
            }
            Ok(other) => {
                self.daemon_broken = true;
                drop(pooled);
                bail!("unexpected ServerMsg waiting for WsUpgradeRecord0Ok: {other:?}");
            }
            Err(e) => {
                self.daemon_broken = true;
                drop(pooled);
                return Err(e);
            }
        }

        // Write attested Record 0 (HTTP/1.1 WebSocket Upgrade) to upstream TLS socket.
        let t_upstream = Instant::now();
        let before_resp = self.wire_counter.snapshot();
        let rec0_wire = rec0.to_wire();
        if let Err(e) = async {
            pooled.tcp.write_all(&rec0_wire).await?;
            pooled.tcp.flush().await
        }
        .await
        {
            if send_ctrl(
                &mut self.ctrl,
                &ClientMsg::AbortTurn {
                    conn_id,
                    turn_id: 0,
                    reason: ABORT_REASON_UPSTREAM_IO_ERROR.to_string(),
                },
            )
            .await
            .is_err()
                || recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await.is_err()
            {
                self.daemon_broken = true;
            } else {
                let _ = self.close_pooled_and_audit(pooled).await;
                return Err(anyhow!("write WS upgrade request to upstream failed: {e}"));
            }
            drop(pooled);
            return Err(anyhow!("write WS upgrade request to upstream failed: {e}"));
        }

        // 101 Switching Protocols handshake loop
        let mut upstream_read_buf = Vec::new();
        let mut upgrade_server_records: Vec<RawRecord> = Vec::new();
        let (
            raw_101_head,
            leftover_server_bytes,
            headers_redacted,
            account_nullifier_sha384,
            nullifier_source,
        ) = loop {
            let read_res = match timeout(
                UPSTREAM_RECORD_TIMEOUT,
                read_tls_record_cancel_safe(&mut pooled.tcp, &mut upstream_read_buf),
            )
            .await
            {
                Ok(r) => r,
                Err(_) => {
                    pooled.last_error_was_policy_or_sybil = true;
                    if send_ctrl(
                        &mut self.ctrl,
                        &ClientMsg::AbortTurn {
                            conn_id,
                            turn_id: 0,
                            reason: ABORT_REASON_UPSTREAM_TIMEOUT.to_string(),
                        },
                    )
                    .await
                    .is_err()
                        || recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await.is_err()
                    {
                        self.daemon_broken = true;
                    } else {
                        let _ = self.close_pooled_and_audit(pooled).await;
                        bail!("timeout waiting for upstream WS 101 TLS record");
                    }
                    drop(pooled);
                    bail!("timeout waiting for upstream WS 101 TLS record");
                }
            };

            let rec = match read_res {
                Ok(Some(r)) => r,
                Ok(None) => {
                    pooled.last_error_was_policy_or_sybil = true;
                    if send_ctrl(
                        &mut self.ctrl,
                        &ClientMsg::AbortTurn {
                            conn_id,
                            turn_id: 0,
                            reason: ABORT_REASON_UPSTREAM_IO_ERROR.to_string(),
                        },
                    )
                    .await
                    .is_err()
                        || recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await.is_err()
                    {
                        self.daemon_broken = true;
                    } else {
                        let _ = self.close_pooled_and_audit(pooled).await;
                        bail!("upstream closed TCP before WS 101 Switching Protocols");
                    }
                    drop(pooled);
                    bail!("upstream closed TCP before WS 101 Switching Protocols");
                }
                Err(e) => {
                    pooled.last_error_was_policy_or_sybil = true;
                    if send_ctrl(
                        &mut self.ctrl,
                        &ClientMsg::AbortTurn {
                            conn_id,
                            turn_id: 0,
                            reason: ABORT_REASON_UPSTREAM_IO_ERROR.to_string(),
                        },
                    )
                    .await
                    .is_err()
                        || recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await.is_err()
                    {
                        self.daemon_broken = true;
                    } else {
                        let _ = self.close_pooled_and_audit(pooled).await;
                        return Err(e);
                    }
                    drop(pooled);
                    return Err(e);
                }
            };

            upgrade_server_records.push(rec.clone());
            if let Err(e) = send_ctrl(
                &mut self.ctrl,
                &ClientMsg::WsServerRecord {
                    conn_id,
                    record: rec,
                },
            )
            .await
            {
                self.daemon_broken = true;
                drop(pooled);
                return Err(e);
            }

            match recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await {
                Ok(ServerMsg::WsUpgradeProgress {
                    conn_id: cid,
                    ready_101: false,
                    ..
                }) if cid == conn_id => continue,
                Ok(ServerMsg::WsUpgradeProgress {
                    conn_id: cid,
                    ready_101: true,
                    raw_101_head,
                    leftover_server_bytes,
                    headers_redacted,
                    account_nullifier_sha384,
                    nullifier_source,
                }) if cid == conn_id => {
                    break (
                        raw_101_head,
                        leftover_server_bytes,
                        headers_redacted,
                        account_nullifier_sha384,
                        nullifier_source,
                    );
                }
                Ok(ServerMsg::Error { message, .. }) => {
                    if message.contains("SYBIL_DUPLICATE") || message.contains("POLICY_REJECTED") {
                        pooled.last_error_was_policy_or_sybil = true;
                    }
                    let _ = self.close_pooled_and_audit(pooled).await;
                    bail!("verifier WS 101 upgrade failed: {message}");
                }
                Ok(other) => {
                    self.daemon_broken = true;
                    drop(pooled);
                    bail!("unexpected ServerMsg during WS 101 upgrade: {other:?}");
                }
                Err(e) => {
                    self.daemon_broken = true;
                    drop(pooled);
                    return Err(e);
                }
            }
        };

        // [Audit3 MEDIUM-9] Record 101 upgrade server TLS records for close-time server record audit!
        {
            let mut h101 = Sha384::new();
            h101.update(&raw_101_head);
            h101.update(&leftover_server_bytes);
            let expected_101_sha: [u8; 48] = h101.finalize().into();
            pooled.push_server_audit_batch(ServerAuditBatch {
                records: upgrade_server_records,
                expected_app_data_sha384: expected_101_sha,
            });
        }

        // Locally verify 101 Switching Protocols + Sec-WebSocket-Accept + headers_redacted!
        let local_101 = match parse_and_verify_ws_101(
            &raw_101_head,
            &validated_local.sec_websocket_key,
        ) {
            Ok(Some(v)) if v.leftover.is_empty() => v,
            Ok(_) => {
                self.daemon_broken = true;
                drop(pooled);
                bail!("verifier returned incomplete or trailing-byte raw_101_head");
            }
            Err(e) => {
                self.daemon_broken = true;
                drop(pooled);
                return Err(e.context("relay local WS 101 verification failed"));
            }
        };
        let expected_101_headers_redacted = redact_headers_for_receipt(&local_101.headers);
        if headers_redacted != expected_101_headers_redacted {
            self.daemon_broken = true;
            drop(pooled);
            bail!(
                "verifier WsUpgradeProgress headers_redacted does not match locally parsed 101 Switching Protocols headers"
            );
        }

        if let Some(ref nullifier) = account_nullifier_sha384
            && (!is_valid_sha384_hex(nullifier) || nullifier_source.is_none() || task_id.is_none())
        {
            self.daemon_broken = true;
            drop(pooled);
            bail!("verifier returned malformed account_nullifier_sha384 on WS upgrade");
        }
        if jwt_nullifier_spec.is_some()
            && (account_nullifier_sha384.is_none()
                || !nullifier_source
                    .as_deref()
                    .is_some_and(|s| s.starts_with("qs2-jwt:")))
        {
            self.daemon_broken = true;
            drop(pooled);
            bail!("WS QS-2 JWT nullifier proven in Record 0 but missing in WsUpgradeProgress");
        }

        let mut local_server_decoder = WsStreamDecoder::new(false);
        if !leftover_server_bytes.is_empty()
            && let Err(e) = local_server_decoder.feed(&leftover_server_bytes)
        {
            self.daemon_broken = true;
            drop(pooled);
            return Err(e.context("relay local WS decoder rejected 101 leftover server bytes"));
        }

        let (resp_up, resp_down) = self.wire_counter.delta(before_resp);
        wire.response_up_bytes = resp_up;
        wire.response_down_bytes = resp_down;
        let (tot_up, tot_down) = self.wire_counter.delta(start_wire);
        wire.total_up_bytes = tot_up;
        wire.total_down_bytes = tot_down;
        timings.upstream_ttfb_s = t_upstream.elapsed().as_secs_f64();
        timings.upstream_stream_s = timings.upstream_ttfb_s;
        timings.total_s = upgrade_start.elapsed().as_secs_f64();

        let upgrade_headers_masked = render_masked_headers(&upgrade_split.record0_layout);
        let upgrade_record0_masked_sha384 =
            hex::encode(sha384_bytes(&upgrade_split.record0_layout.masked_inner_plaintext));

        let session = WsSessionHandle {
            upstream: pooled,
            upstream_read_buf,
            target: validated_local.target,
            upgrade_headers_masked,
            upgrade_record0_masked_sha384,
            upgrade_secret_header_names: validated_local.secret_header_names,
            upgrade_headers_redacted: expected_101_headers_redacted,
            upgrade_request_header_bytes: upgrade_split.wire_header_bytes_count,
            local_server_decoder,
            task_id,
            account_nullifier_sha384: account_nullifier_sha384.clone(),
            nullifier_source: nullifier_source.clone(),
            qs2_jwt_proven: jwt_nullifier_spec.is_some(),
        };

        Ok(WsUpgradeResult {
            session,
            raw_101_head,
            leftover_server_bytes,
            headers_redacted,
            account_nullifier_sha384,
            nullifier_source,
            wire,
            timings,
            record0_blocks: upgrade_split.record0_layout.num_blocks(),
            record0_secret_blocks: secret_blocks,
        })
    }

    async fn execute_ws_turn_locked<W: AsyncWrite + Unpin>(
        &mut self,
        ws: &mut WsSessionHandle,
        client_json_text: &str,
        local_writer: &mut W,
    ) -> Result<TurnExecutionResult> {
        if self.daemon_broken || self.ferret.is_poisoned() {
            bail!("cannot execute WebSocket turn: verifier daemon link is broken or poisoned");
        }
        if !is_codex_ws_turn_request(client_json_text) {
            bail!(
                "execute_ws_turn payload must be a valid Codex JSON response.create or response.append event"
            );
        }

        let turn_start = Instant::now();
        let turn_start_wire = self.wire_counter.snapshot();
        ws.upstream.last_error_was_policy_or_sybil = false;
        let mut wire = WireMetrics {
            reused_ferret_pool: true,
            reused_tls_connection: ws.upstream.turns_completed > 0,
            ..Default::default()
        };
        let mut timings = TurnTimings::default();

        let strict_body_zk = self.config.strict_body_zk;
        let commit_before_decrypt = self.config.commit_before_decrypt;
        let task_id = self.config.task_id.clone();
        let verifier_pubkey = self.verifier_pubkey.clone();
        let conn_id = ws.upstream.conn_id;
        let expected_reused_tls = ws.upstream.turns_completed > 0;

        let turn_id = self.next_turn_id;
        self.next_turn_id = self
            .next_turn_id
            .checked_add(1)
            .ok_or_else(|| anyhow!("turn_id overflow"))?;

        let req_bytes = client_json_text.as_bytes();
        let body_delta = encode_body_delta(ws.upstream.last_request_body.as_deref(), req_bytes);
        let mut p_nonce = [0u8; 32];
        fill_os_random(&mut p_nonce)?;

        let t_body = Instant::now();
        let before_body = self.wire_counter.snapshot();
        if let Err(e) = send_ctrl(
            &mut self.ctrl,
            &ClientMsg::WsStartTurn {
                conn_id,
                turn_id,
                body_delta,
                strict_body_zk,
                commit_before_decrypt,
                task_id: task_id.clone(),
                p_nonce,
            },
        )
        .await
        {
            self.daemon_broken = true;
            return Err(e);
        }

        let expected_ws_msg = WsMessage::Text(client_json_text.to_string());
        let mut fast_body_idx: Option<usize> = None;
        let (client_records, expected_body_commit_sha384): (Vec<RawRecord>, [u8; 48]) =
            if strict_body_zk {
                let (first_body_seq, ws_frame_bytes, record_count, v_nonce) =
                    match recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await {
                        Ok(ServerMsg::WsTurnReady {
                            conn_id: cid,
                            turn_id: tid,
                            first_body_seq,
                            ws_frame_bytes,
                            record_count,
                            v_nonce,
                        }) if cid == conn_id && tid == turn_id => {
                            (first_body_seq, ws_frame_bytes, record_count, v_nonce)
                        }
                        Ok(ServerMsg::Error { message, .. }) => {
                            if message.contains("SYBIL_DUPLICATE")
                                || message.contains("POLICY_REJECTED")
                            {
                                ws.upstream.last_error_was_policy_or_sybil = true;
                            }
                            bail!("verifier rejected WsStartTurn: {message}");
                        }
                        Ok(other) => {
                            self.daemon_broken = true;
                            bail!("unexpected ServerMsg waiting for WsTurnReady: {other:?}");
                        }
                        Err(e) => {
                            self.daemon_broken = true;
                            return Err(e);
                        }
                    };

                if first_body_seq != ws.upstream.client_seq {
                    self.daemon_broken = true;
                    bail!(
                        "WS client_seq mismatch: relay={} verifier={first_body_seq}",
                        ws.upstream.client_seq
                    );
                }
                if record_count != ws_frame_bytes.len().div_ceil(MAX_TLS_PLAINTEXT) {
                    self.daemon_broken = true;
                    bail!(
                        "WS record_count mismatch: expected {}, got {record_count}",
                        ws_frame_bytes.len().div_ceil(MAX_TLS_PLAINTEXT)
                    );
                }
                if let Err(e) =
                    verify_ws_frame_matches_message(&ws_frame_bytes, &expected_ws_msg).await
                {
                    self.daemon_broken = true;
                    return Err(e);
                }
                ws.upstream.last_request_body = Some(req_bytes.to_vec());

                let sid = derive_joint_turn_sid(
                    conn_id,
                    turn_id,
                    first_body_seq,
                    &ws_frame_bytes,
                    &p_nonce,
                    &v_nonce,
                );
                let mut recs = Vec::with_capacity(record_count);
                for (idx, chunk) in ws_frame_bytes.chunks(MAX_TLS_PLAINTEXT).enumerate() {
                    let seq = ws.upstream.client_seq;
                    ws.upstream.client_seq = ws
                        .upstream
                        .client_seq
                        .checked_add(1)
                        .ok_or_else(|| anyhow!("client_seq overflow"))?;
                    let mut inner = Vec::with_capacity(chunk.len() + 1);
                    inner.extend_from_slice(chunk);
                    inner.push(CONTENT_APPLICATION_DATA);
                    let b_sid = derive_body_record_sid(&sid, idx as u64);
                    let rec = match ws
                        .upstream
                        .qs1_state
                        .verify_plaintext_record(&mut ws.upstream.qs1_ctx, seq, &inner, b_sid)
                        .await
                        .context("relay WS verify_plaintext_record failed")
                    {
                        Ok(r) => r,
                        Err(e) => {
                            self.daemon_broken = true;
                            return Err(e);
                        }
                    };
                    if let Err(e) = validate_app_record_bounds(&rec) {
                        self.daemon_broken = true;
                        return Err(e);
                    }
                    recs.push(rec);
                }
                if self.ferret.is_poisoned() {
                    self.daemon_broken = true;
                    bail!("relay DualFerretClient poisoned during WS verify_plaintext_record");
                }
                let commit =
                    compute_body_commit_sha384(conn_id, turn_id, &ws_frame_bytes, &recs);
                (recs, commit)
            } else {
                match recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await {
                    Ok(ServerMsg::WsClientRecords {
                        conn_id: cid,
                        turn_id: tid,
                        first_body_seq,
                        ws_frame_bytes,
                        records,
                        body_commit_sha384,
                        commit_sig_mldsa87,
                    }) if cid == conn_id && tid == turn_id => {
                        if first_body_seq != ws.upstream.client_seq {
                            self.daemon_broken = true;
                            bail!(
                                "WsClientRecords first_body_seq mismatch: relay={} verifier={first_body_seq}",
                                ws.upstream.client_seq
                            );
                        }
                        if let Err(e) =
                            verify_ws_frame_matches_message(&ws_frame_bytes, &expected_ws_msg).await
                        {
                            self.daemon_broken = true;
                            return Err(e);
                        }
                        let expected_count = ws_frame_bytes.len().div_ceil(MAX_TLS_PLAINTEXT);
                        if records.len() != expected_count {
                            self.daemon_broken = true;
                            bail!(
                                "WsClientRecords count mismatch: got {}, expected {expected_count}",
                                records.len()
                            );
                        }
                        for (idx, r) in records.iter().enumerate() {
                            if let Err(e) = validate_app_record_bounds(r).with_context(|| {
                                format!("invalid Verifier WsClientRecords[{idx}] TLS bounds")
                            }) {
                                self.daemon_broken = true;
                                return Err(e);
                            }
                        }
                        let local_commit = compute_body_commit_sha384(
                            conn_id,
                            turn_id,
                            &ws_frame_bytes,
                            &records,
                        );
                        if body_commit_sha384.as_slice() != local_commit.as_slice() {
                            self.daemon_broken = true;
                            bail!("Verifier WsClientRecords pre-send commitment SHA-384 mismatch");
                        }
                        let commit_msg = fast_body_commit_signing_msg(
                            conn_id,
                            turn_id,
                            first_body_seq,
                            &local_commit,
                        );
                        if let Err(e) = verifier_pubkey
                            .verify_fast_mldsa87(
                                FAST_BODY_COMMIT_SIG_CTX,
                                &commit_msg,
                                &commit_sig_mldsa87,
                            )
                            .context("Verifier WsClientRecords ML-DSA-87 signature failed")
                        {
                            self.daemon_broken = true;
                            return Err(e);
                        }

                        ws.upstream.last_request_body = Some(req_bytes.to_vec());
                        ws.upstream.client_seq = ws
                            .upstream
                            .client_seq
                            .checked_add(records.len() as u64)
                            .ok_or_else(|| anyhow!("client_seq overflow"))?;

                        let body_zstd = zstd::encode_all(ws_frame_bytes.as_slice(), 1)?;
                        let record_wire_sha384s =
                            records.iter().map(|r| sha384_bytes(&r.to_wire())).collect();
                        let idx = ws.upstream.fast_body_log.len();
                        ws.upstream.fast_body_log.push(SentFastBodyTurn {
                            turn_id,
                            first_body_seq,
                            body_zstd,
                            record_wire_sha384s,
                            sent_to_upstream: false,
                            completed: false,
                        });
                        fast_body_idx = Some(idx);
                        (records, local_commit)
                    }
                    Ok(ServerMsg::Error { message, .. }) => {
                        if message.contains("SYBIL_DUPLICATE")
                            || message.contains("POLICY_REJECTED")
                        {
                            ws.upstream.last_error_was_policy_or_sybil = true;
                        }
                        bail!("verifier rejected WsStartTurn: {message}");
                    }
                    Ok(other) => {
                        self.daemon_broken = true;
                        bail!("unexpected ServerMsg waiting for WsClientRecords: {other:?}");
                    }
                    Err(e) => {
                        self.daemon_broken = true;
                        return Err(e);
                    }
                }
            };

        let (body_up, body_down) = self.wire_counter.delta(before_body);
        wire.body_up_bytes += body_up;
        wire.body_down_bytes += body_down;
        timings.body_records_s = t_body.elapsed().as_secs_f64();

        // Write encrypted masked client WS frame TLS records to upstream.
        let t_upstream = Instant::now();
        let before_resp = self.wire_counter.snapshot();
        let mut flight = Vec::with_capacity(
            client_records
                .iter()
                .map(|r| 5 + r.payload.len())
                .sum::<usize>(),
        );
        for r in &client_records {
            flight.extend_from_slice(&r.to_wire());
        }
        // [Audit3 HIGH-2] Mark fast-body WS records as sent_to_upstream IMMEDIATELY BEFORE
        // writing to upstream TCP socket so close-time audit cannot be evaded!
        if let Some(idx) = fast_body_idx {
            ws.upstream.fast_body_log[idx].sent_to_upstream = true;
        }
        if let Err(e) = async {
            ws.upstream.tcp.write_all(&flight).await?;
            ws.upstream.tcp.flush().await
        }
        .await
        {
            ws.upstream.last_error_was_policy_or_sybil = true;
            if send_ctrl(
                &mut self.ctrl,
                &ClientMsg::AbortTurn {
                    conn_id,
                    turn_id,
                    reason: ABORT_REASON_UPSTREAM_IO_ERROR.to_string(),
                },
            )
            .await
            .is_err()
                || recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await.is_err()
            {
                self.daemon_broken = true;
            }
            return Err(anyhow!(
                "write encrypted WS turn frame to {}: {e}",
                ws.upstream.host
            ));
        }

        // Stream server TLS records -> Verifier -> unmasked server WS bytes -> local_writer!
        let mut local_tracker = CodexWsTurnTracker::new();
        let mut response_wire_bytes = 0usize;
        let mut local_write_broken = false;
        let mut ttfb_recorded = false;
        let mut saw_upstream_closed = false;
        let mut last_sent_rec: Option<RawRecord> = None;
        let mut turn_server_records: Vec<RawRecord> = Vec::new();
        let mut turn_claimed_hasher = Sha384::new();

        loop {
            let read_res = match timeout(
                UPSTREAM_RECORD_TIMEOUT,
                read_tls_record_cancel_safe(&mut ws.upstream.tcp, &mut ws.upstream_read_buf),
            )
            .await
            {
                Ok(r) => r,
                Err(_) => {
                    ws.upstream.last_error_was_policy_or_sybil = true;
                    if send_ctrl(
                        &mut self.ctrl,
                        &ClientMsg::AbortTurn {
                            conn_id,
                            turn_id,
                            reason: ABORT_REASON_UPSTREAM_TIMEOUT.to_string(),
                        },
                    )
                    .await
                    .is_err()
                        || recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await.is_err()
                    {
                        self.daemon_broken = true;
                    }
                    bail!(
                        "timeout waiting for WS TLS record from {}",
                        ws.upstream.host
                    );
                }
            };

            match read_res {
                Ok(Some(rec)) => {
                    if commit_before_decrypt {
                        turn_server_records.push(rec.clone());
                    } else {
                        last_sent_rec = Some(rec.clone());
                    }
                    if let Err(e) = send_ctrl(
                        &mut self.ctrl,
                        &ClientMsg::ServerRecord {
                            conn_id,
                            turn_id,
                            record: rec,
                        },
                    )
                    .await
                    {
                        self.daemon_broken = true;
                        return Err(e);
                    }
                }
                Ok(None) => {
                    last_sent_rec = None;
                    if let Err(e) =
                        send_ctrl(&mut self.ctrl, &ClientMsg::ServerEof { conn_id, turn_id }).await
                    {
                        self.daemon_broken = true;
                        return Err(e);
                    }
                }
                Err(e) => {
                    ws.upstream.last_error_was_policy_or_sybil = true;
                    if send_ctrl(
                        &mut self.ctrl,
                        &ClientMsg::AbortTurn {
                            conn_id,
                            turn_id,
                            reason: ABORT_REASON_UPSTREAM_IO_ERROR.to_string(),
                        },
                    )
                    .await
                    .is_err()
                        || recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await.is_err()
                    {
                        self.daemon_broken = true;
                    }
                    return Err(e);
                }
            }

            match recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await {
                Ok(ServerMsg::ResponseChunk {
                    conn_id: cid,
                    turn_id: tid,
                    plaintext,
                    is_complete,
                    upstream_closed,
                }) if cid == conn_id && tid == turn_id => {
                    // [Audit3 MEDIUM-9] Record WS server TLS record(s) + claimed plaintext SHA-384!
                    if !commit_before_decrypt {
                        if let Some(rec) = last_sent_rec.take() {
                            ws.upstream.push_server_audit_batch(ServerAuditBatch {
                                records: vec![rec],
                                expected_app_data_sha384: sha384_bytes(&plaintext),
                            });
                        } else if !plaintext.is_empty() {
                            self.daemon_broken = true;
                            bail!(
                                "Byzantine Verifier returned non-empty WS ResponseChunk plaintext for ServerEof"
                            );
                        }
                    } else {
                        turn_claimed_hasher.update(&plaintext);
                        if is_complete {
                            let expected_app_data_sha384: [u8; 48] =
                                std::mem::take(&mut turn_claimed_hasher).finalize().into();
                            ws.upstream.push_server_audit_batch(ServerAuditBatch {
                                records: std::mem::take(&mut turn_server_records),
                                expected_app_data_sha384,
                            });
                        }
                    }

                    if upstream_closed {
                        saw_upstream_closed = true;
                    }
                    if !plaintext.is_empty() {
                        let msgs = match ws.local_server_decoder.feed(&plaintext) {
                            Ok(m) => m,
                            Err(e) => {
                                if !is_complete {
                                    ws.upstream.last_error_was_policy_or_sybil = true;
                                    if send_ctrl(
                                        &mut self.ctrl,
                                        &ClientMsg::AbortTurn {
                                            conn_id,
                                            turn_id,
                                            reason: ABORT_REASON_RESPONSE_PARSE_FAILED.to_string(),
                                        },
                                    )
                                    .await
                                    .is_err()
                                        || recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await.is_err()
                                    {
                                        self.daemon_broken = true;
                                    }
                                } else {
                                    self.daemon_broken = true;
                                }
                                return Err(e.context(
                                    "relay local WS decoder rejected Verifier ResponseChunk",
                                ));
                            }
                        };
                        for ws_msg in msgs {
                            match ws_msg {
                                WsMessage::Text(ev) => {
                                    // [Audit3 HIGH-5] Reject unattested trailing Text frame after terminal event!
                                    if local_tracker.is_complete() {
                                        self.daemon_broken = true;
                                        bail!(
                                            "Byzantine Verifier sent unattested trailing WebSocket Text frame after Codex turn completed"
                                        );
                                    }
                                    if let Err(e) = local_tracker.feed_server_text(&ev) {
                                        if !is_complete {
                                            ws.upstream.last_error_was_policy_or_sybil = true;
                                            if send_ctrl(
                                                &mut self.ctrl,
                                                &ClientMsg::AbortTurn {
                                                    conn_id,
                                                    turn_id,
                                                    reason: ABORT_REASON_RESPONSE_PARSE_FAILED
                                                        .to_string(),
                                                },
                                            )
                                            .await
                                            .is_err()
                                                || recv_ctrl::<_, ServerMsg>(&mut self.ctrl)
                                                    .await
                                                    .is_err()
                                            {
                                                self.daemon_broken = true;
                                            }
                                        } else {
                                            self.daemon_broken = true;
                                        }
                                        return Err(e.context(
                                            "relay CodexWsTurnTracker rejected Verifier WS event",
                                        ));
                                    }
                                }
                                WsMessage::Binary(_) => {
                                    // [Audit3 HIGH-5] Reject unattested trailing Binary frame after terminal event!
                                    if local_tracker.is_complete() {
                                        self.daemon_broken = true;
                                        bail!(
                                            "Byzantine Verifier sent unattested trailing WebSocket Binary frame after Codex turn completed"
                                        );
                                    }
                                }
                                WsMessage::Close(_, _) => {
                                    saw_upstream_closed = true;
                                }
                                WsMessage::Ping(_) | WsMessage::Pong(_) => {}
                            }
                        }
                        // [Audit3 HIGH-5] Reject any partial/incomplete trailing frame buffered after terminal event!
                        if local_tracker.is_complete()
                            && ws.local_server_decoder.has_buffered_incomplete()
                        {
                            self.daemon_broken = true;
                            bail!(
                                "Byzantine Verifier sent trailing incomplete WebSocket frame bytes after Codex turn completed"
                            );
                        }
                        if !ttfb_recorded {
                            timings.upstream_ttfb_s = t_upstream.elapsed().as_secs_f64();
                            ttfb_recorded = true;
                        }
                        response_wire_bytes += plaintext.len();
                        if !local_write_broken {
                            if let Err(e) = local_writer.write_all(&plaintext).await {
                                tracing::warn!("local WS client disconnected mid-turn: {e}");
                                local_write_broken = true;
                            } else if let Err(e) = local_writer.flush().await {
                                tracing::warn!("local WS client flush error mid-turn: {e}");
                                local_write_broken = true;
                            }
                        }
                    }
                    // [Audit4 LOW-3] Fail closed immediately if Verifier lies with `is_complete=false`
                    // after Codex WS turn already reached its terminal event!
                    if local_tracker.is_complete() && !is_complete {
                        self.daemon_broken = true;
                        bail!(
                            "Byzantine Verifier lied with is_complete=false after Codex WS turn reached terminal event"
                        );
                    }
                    if is_complete {
                        if !local_tracker.is_complete() {
                            self.daemon_broken = true;
                            bail!(
                                "Verifier marked Codex WS turn complete before terminal JSON event arrived"
                            );
                        }
                        break;
                    }
                }
                Ok(ServerMsg::Error { message, .. }) => {
                    if message.contains("SYBIL_DUPLICATE") || message.contains("POLICY_REJECTED") {
                        ws.upstream.last_error_was_policy_or_sybil = true;
                    }
                    bail!("verifier WS turn error: {message}");
                }
                Ok(other) => {
                    self.daemon_broken = true;
                    bail!("unexpected ServerMsg during WS turn stream: {other:?}");
                }
                Err(e) => {
                    self.daemon_broken = true;
                    return Err(e);
                }
            }
        }
        timings.upstream_stream_s = t_upstream.elapsed().as_secs_f64();

        // Receive & verify Dual-PQ SignedReceipt
        let t_rcpt = Instant::now();
        let (signed_receipt, server_keep_alive_ok) =
            match recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await {
                Ok(ServerMsg::TurnComplete {
                    conn_id: cid,
                    turn_id: tid,
                    signed_receipt_json,
                    keep_alive_ok,
                }) if cid == conn_id && tid == turn_id => {
                    let signed_receipt: SignedReceipt =
                        match serde_json::from_slice(&signed_receipt_json)
                            .context("deserialize WS SignedReceipt JSON from TurnComplete")
                        {
                            Ok(r) => r,
                            Err(e) => {
                                self.daemon_broken = true;
                                return Err(e);
                            }
                        };
                    (signed_receipt, keep_alive_ok)
                }
                Ok(ServerMsg::Error { message, .. }) => {
                    if message.contains("SYBIL_DUPLICATE") || message.contains("POLICY_REJECTED") {
                        ws.upstream.last_error_was_policy_or_sybil = true;
                    }
                    bail!("verifier WS TurnComplete error: {message}");
                }
                Ok(other) => {
                    self.daemon_broken = true;
                    bail!("unexpected ServerMsg waiting for WS TurnComplete: {other:?}");
                }
                Err(e) => {
                    self.daemon_broken = true;
                    return Err(e);
                }
            };

        let (resp_up, resp_down) = self.wire_counter.delta(before_resp);
        wire.response_up_bytes = resp_up;
        wire.response_down_bytes = resp_down;

        // [Audit3 MEDIUM-6] Complete WS SignedReceipt signature + ground-truth checks; mark
        // daemon_broken on ANY verification or ground-truth mismatch!
        let verify_ws_ground_truth: Result<()> = (|| {
            signed_receipt
                .verify(Some(&verifier_pubkey))
                .context("relay rejected Dual-PQ WS SignedReceipt from Verifier")?;

            let p = &signed_receipt.payload;
            let expected_req_line = format!("WS {} HTTP/1.1", ws.target);
            let expected_req_sha = hex::encode(sha384_bytes(req_bytes));
            let local_resp_bytes = sanitize_response_body_for_receipt(
                &ws.upstream.host,
                &local_tracker.canonical_response_bytes(),
            );
            let expected_resp_sha = hex::encode(sha384_bytes(&local_resp_bytes));
            let expected_terminal = local_tracker.terminal_event_type().unwrap_or("unknown");
            let expected_status = format!("WS 101 Switching Protocols ({expected_terminal})");
            let expected_code = local_tracker.status_code_equivalent();
            let expected_body_commit_hex = hex::encode(expected_body_commit_sha384);

            if chrono::DateTime::parse_from_rfc3339(&p.timestamp_utc).is_err() {
                bail!(
                    "WS receipt timestamp_utc is not valid RFC 3339: {:?}",
                    p.timestamp_utc
                );
            }
            if p.tls_version != "TLS 1.3" {
                bail!(
                    "WS receipt tls_version mismatch: {:?} != \"TLS 1.3\"",
                    p.tls_version
                );
            }
            if p.base_ot != "ML-KEM-1024+ChouOrlandi" {
                bail!(
                    "WS receipt base_ot mismatch: {:?} != \"ML-KEM-1024+ChouOrlandi\"",
                    p.base_ot
                );
            }
            if p.signature_scheme != "ML-DSA-87+SLH-DSA-SHA2-256f" {
                bail!(
                    "WS receipt signature_scheme mismatch: {:?} != \"ML-DSA-87+SLH-DSA-SHA2-256f\"",
                    p.signature_scheme
                );
            }
            if p.request_headers_masked != ws.upgrade_headers_masked
                || p.secret_header_names != ws.upgrade_secret_header_names
                || p.request_body_encoding != "identity"
                || p.response_headers_redacted != ws.upgrade_headers_redacted
            {
                bail!("WS receipt header/encoding fields do not match Relay upgrade ground truth");
            }
            if p.protocol != RECEIPT_PROTOCOL_ID
                || p.host != ws.upstream.host
                || p.conn_id != conn_id
                || p.turn_index != turn_id
                || p.cipher_suite != cipher_suite_name(ws.upstream.cipher_suite)
                || p.key_exchange_group
                    != key_exchange_group_name(ws.upstream.key_exchange_group)
                || p.request_line != expected_req_line
                || p.record0_masked_sha384 != ws.upgrade_record0_masked_sha384
                || p.request_body_sha384 != expected_req_sha
                || p.request_body_bytes != req_bytes.len()
                || p.strict_body_zk != strict_body_zk
                || p.server_cert_leaf_sha384 != ws.upstream.local_leaf_sha
                || p.body_commit_sha384 != expected_body_commit_hex
                || p.reused_tls_connection != expected_reused_tls
                || p.response_status != expected_status
                || p.response_status_code != expected_code
                || p.response_body_bytes != local_resp_bytes.len()
                || p.response_body_sha384 != expected_resp_sha
            {
                bail!(
                    "WS receipt fields do not match Relay's local ground truth (conn_id={}, turn={}, status={:?}/{})",
                    p.conn_id,
                    p.turn_index,
                    p.response_status,
                    p.response_status_code
                );
            }
            if p.task_id != task_id || p.task_id != ws.task_id {
                bail!(
                    "WS receipt task_id mismatch: {:?} != expected {:?}",
                    p.task_id,
                    task_id
                );
            }
            if p.commit_before_decrypt != commit_before_decrypt {
                bail!(
                    "WS receipt commit_before_decrypt mismatch: {} != {commit_before_decrypt}",
                    p.commit_before_decrypt
                );
            }
            if p.account_nullifier_sha384 != ws.account_nullifier_sha384
                || p.nullifier_source != ws.nullifier_source
            {
                bail!("WS receipt nullifier does not match upgrade-time attested nullifier");
            }
            if let Some(ref n) = p.account_nullifier_sha384
                && !is_valid_sha384_hex(n)
            {
                bail!("WS receipt account_nullifier_sha384 is not 96 lowercase hex chars");
            }
            if ws.qs2_jwt_proven
                && (p.account_nullifier_sha384.is_none()
                    || !p
                        .nullifier_source
                        .as_deref()
                        .is_some_and(|s| s.starts_with("qs2-jwt:")))
            {
                bail!("WS QS-2 JWT nullifier proven at upgrade but missing on turn receipt");
            }
            Ok(())
        })();
        if let Err(e) = verify_ws_ground_truth {
            self.daemon_broken = true;
            return Err(e);
        }

        timings.receipt_sign_verify_s = t_rcpt.elapsed().as_secs_f64();
        timings.total_s = turn_start.elapsed().as_secs_f64();
        let (tot_up, tot_down) = self.wire_counter.delta(turn_start_wire);
        wire.total_up_bytes = tot_up;
        wire.total_down_bytes = tot_down;

        if let Some(idx) = fast_body_idx {
            ws.upstream.fast_body_log[idx].completed = true;
        }
        ws.upstream.turns_completed += 1;
        let alive = server_keep_alive_ok && !saw_upstream_closed;

        Ok(TurnExecutionResult {
            response_body_bytes: signed_receipt.payload.response_body_bytes,
            signed_receipt,
            wire,
            timings,
            request_header_bytes: ws.upgrade_request_header_bytes,
            request_body_bytes: req_bytes.len(),
            response_wire_bytes,
            record0_blocks: 0,
            record0_secret_blocks: 0,
            strict_body_zk,
            keep_alive_pooled: alive,
            response_keep_alive: alive,
            anti_body_tamper_ok: if strict_body_zk { Some(true) } else { None },
            closed_audit: None,
            prior_closed_audits: Vec::new(),
        })
    }

    async fn send_ws_control_frame_locked(
        &mut self,
        ws: &mut WsSessionHandle,
        msg: &WsMessage,
    ) -> Result<()> {
        if self.daemon_broken || self.ferret.is_poisoned() {
            bail!("cannot send WebSocket control frame: verifier daemon link is broken or poisoned");
        }
        let (opcode_u8, payload): (u8, Vec<u8>) = match msg {
            WsMessage::Ping(p) => (WsOpcode::Ping as u8, p.clone()),
            WsMessage::Pong(p) => (WsOpcode::Pong as u8, p.clone()),
            WsMessage::Close(code_opt, reason) => {
                let mut p = Vec::new();
                if let Some(code) = code_opt {
                    p.extend_from_slice(&code.to_be_bytes());
                    p.extend_from_slice(reason.as_bytes());
                } else if !reason.is_empty() {
                    bail!("WebSocket Close frame cannot carry a reason without a status code");
                }
                (WsOpcode::Close as u8, p)
            }
            WsMessage::Text(_) | WsMessage::Binary(_) => {
                bail!("send_ws_control_frame only accepts Ping, Pong, or Close frames");
            }
        };

        let conn_id = ws.upstream.conn_id;
        let strict_body_zk = self.config.strict_body_zk;
        let verifier_pubkey = self.verifier_pubkey.clone();
        let mut p_nonce = [0u8; 32];
        fill_os_random(&mut p_nonce)?;

        if let Err(e) = send_ctrl(
            &mut self.ctrl,
            &ClientMsg::WsSendControl {
                conn_id,
                opcode_u8,
                payload,
                strict_body_zk,
                p_nonce,
            },
        )
        .await
        {
            self.daemon_broken = true;
            return Err(e);
        }

        let mut ctrl_fast_body_idx: Option<usize> = None;
        let records: Vec<RawRecord> = if strict_body_zk {
            // [Audit2 #4] Verify WS control frame records preventively inside QS-1!
            let (first_seq, ws_frame_bytes, record_count, v_nonce) =
                match recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await {
                    Ok(ServerMsg::WsControlReady {
                        conn_id: cid,
                        first_seq,
                        ws_frame_bytes,
                        record_count,
                        v_nonce,
                    }) if cid == conn_id => (first_seq, ws_frame_bytes, record_count, v_nonce),
                    Ok(ServerMsg::Error { message, .. }) => {
                        bail!("verifier rejected WsSendControl: {message}");
                    }
                    Ok(other) => {
                        self.daemon_broken = true;
                        bail!("unexpected ServerMsg waiting for WsControlReady: {other:?}");
                    }
                    Err(e) => {
                        self.daemon_broken = true;
                        return Err(e);
                    }
                };

            if first_seq != ws.upstream.client_seq {
                self.daemon_broken = true;
                bail!(
                    "WsControlReady first_seq mismatch: relay={} verifier={first_seq}",
                    ws.upstream.client_seq
                );
            }
            if record_count != ws_frame_bytes.len().div_ceil(MAX_TLS_PLAINTEXT) {
                self.daemon_broken = true;
                bail!(
                    "WsControlReady record_count mismatch: expected {}, got {record_count}",
                    ws_frame_bytes.len().div_ceil(MAX_TLS_PLAINTEXT)
                );
            }
            if let Err(e) = verify_ws_frame_matches_message(&ws_frame_bytes, msg).await {
                self.daemon_broken = true;
                return Err(e);
            }

            let sid = derive_joint_turn_sid(
                conn_id,
                0,
                first_seq,
                &ws_frame_bytes,
                &p_nonce,
                &v_nonce,
            );
            let mut recs = Vec::with_capacity(record_count);
            for (idx, chunk) in ws_frame_bytes.chunks(MAX_TLS_PLAINTEXT).enumerate() {
                let seq = ws.upstream.client_seq;
                ws.upstream.client_seq = ws
                    .upstream
                    .client_seq
                    .checked_add(1)
                    .ok_or_else(|| anyhow!("client_seq overflow"))?;
                let mut inner = Vec::with_capacity(chunk.len() + 1);
                inner.extend_from_slice(chunk);
                inner.push(CONTENT_APPLICATION_DATA);
                let b_sid = derive_body_record_sid(&sid, idx as u64);
                let rec = match ws
                    .upstream
                    .qs1_state
                    .verify_plaintext_record(&mut ws.upstream.qs1_ctx, seq, &inner, b_sid)
                    .await
                    .context("relay WS control verify_plaintext_record failed")
                {
                    Ok(r) => r,
                    Err(e) => {
                        self.daemon_broken = true;
                        return Err(e);
                    }
                };
                if let Err(e) = validate_app_record_bounds(&rec) {
                    self.daemon_broken = true;
                    return Err(e);
                }
                recs.push(rec);
            }
            if self.ferret.is_poisoned() {
                self.daemon_broken = true;
                bail!("relay DualFerretClient poisoned during WS control verify_plaintext_record");
            }
            recs
        } else {
            let (first_seq, ws_frame_bytes, records, body_commit_sha384, commit_sig_mldsa87) =
                match recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await {
                    Ok(ServerMsg::WsControlRecords {
                        conn_id: cid,
                        first_seq,
                        ws_frame_bytes,
                        records,
                        body_commit_sha384,
                        commit_sig_mldsa87,
                    }) if cid == conn_id => (
                        first_seq,
                        ws_frame_bytes,
                        records,
                        body_commit_sha384,
                        commit_sig_mldsa87,
                    ),
                    Ok(ServerMsg::Error { message, .. }) => {
                        bail!("verifier rejected WsSendControl: {message}");
                    }
                    Ok(other) => {
                        self.daemon_broken = true;
                        bail!("unexpected ServerMsg waiting for WsControlRecords: {other:?}");
                    }
                    Err(e) => {
                        self.daemon_broken = true;
                        return Err(e);
                    }
                };

            if first_seq != ws.upstream.client_seq {
                self.daemon_broken = true;
                bail!(
                    "WsControlRecords first_seq mismatch: relay={} verifier={first_seq}",
                    ws.upstream.client_seq
                );
            }
            if let Err(e) = verify_ws_frame_matches_message(&ws_frame_bytes, msg).await {
                self.daemon_broken = true;
                return Err(e);
            }
            let expected_count = ws_frame_bytes.len().div_ceil(MAX_TLS_PLAINTEXT);
            if records.len() != expected_count {
                self.daemon_broken = true;
                bail!(
                    "WsControlRecords count mismatch: got {}, expected {expected_count}",
                    records.len()
                );
            }
            for (idx, r) in records.iter().enumerate() {
                if let Err(e) = validate_app_record_bounds(r)
                    .with_context(|| format!("invalid WsControlRecords[{idx}] TLS bounds"))
                {
                    self.daemon_broken = true;
                    return Err(e);
                }
            }
            let local_commit = compute_body_commit_sha384(conn_id, 0, &ws_frame_bytes, &records);
            if body_commit_sha384.as_slice() != local_commit.as_slice() {
                self.daemon_broken = true;
                bail!("Verifier WsControlRecords commitment SHA-384 mismatch");
            }
            let commit_msg = fast_body_commit_signing_msg(conn_id, 0, first_seq, &local_commit);
            if let Err(e) = verifier_pubkey
                .verify_fast_mldsa87(FAST_BODY_COMMIT_SIG_CTX, &commit_msg, &commit_sig_mldsa87)
                .context("Verifier WsControlRecords ML-DSA-87 signature failed")
            {
                self.daemon_broken = true;
                return Err(e);
            }

            ws.upstream.client_seq = ws
                .upstream
                .client_seq
                .checked_add(records.len() as u64)
                .ok_or_else(|| anyhow!("client_seq overflow"))?;

            let body_zstd = zstd::encode_all(ws_frame_bytes.as_slice(), 1)?;
            let record_wire_sha384s = records.iter().map(|r| sha384_bytes(&r.to_wire())).collect();
            let idx = ws.upstream.fast_body_log.len();
            ws.upstream.fast_body_log.push(SentFastBodyTurn {
                turn_id: 0,
                first_body_seq: first_seq,
                body_zstd,
                record_wire_sha384s,
                sent_to_upstream: false,
                completed: false,
            });
            ctrl_fast_body_idx = Some(idx);
            records
        };

        let mut flight = Vec::new();
        for r in &records {
            flight.extend_from_slice(&r.to_wire());
        }
        if let Some(idx) = ctrl_fast_body_idx {
            ws.upstream.fast_body_log[idx].sent_to_upstream = true;
        }
        ws.upstream.tcp.write_all(&flight).await?;
        ws.upstream.tcp.flush().await?;
        if let Some(idx) = ctrl_fast_body_idx {
            ws.upstream.fast_body_log[idx].completed = true;
        }
        Ok(())
    }

    async fn process_ws_idle_server_record_locked<W: AsyncWrite + Unpin>(
        &mut self,
        ws: &mut WsSessionHandle,
        rec: RawRecord,
        local_writer: &mut W,
    ) -> Result<WsIdleAction> {
        if self.daemon_broken || self.ferret.is_poisoned() {
            bail!("cannot process WS idle record: verifier daemon link is broken or poisoned");
        }
        let conn_id = ws.upstream.conn_id;
        let rec_for_audit = rec.clone();
        if let Err(e) = send_ctrl(
            &mut self.ctrl,
            &ClientMsg::WsIdleServerRecord {
                conn_id,
                record: rec,
            },
        )
        .await
        {
            self.daemon_broken = true;
            return Err(e);
        }

        let (plaintext, upstream_closed, needs_pong) =
            match recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await {
                Ok(ServerMsg::WsIdleChunk {
                    conn_id: cid,
                    plaintext,
                    upstream_closed,
                    needs_pong,
                }) if cid == conn_id => (plaintext, upstream_closed, needs_pong),
                Ok(ServerMsg::Error { message, .. }) => {
                    bail!("verifier WS idle record error: {message}");
                }
                Ok(other) => {
                    self.daemon_broken = true;
                    bail!("unexpected ServerMsg waiting for WsIdleChunk: {other:?}");
                }
                Err(e) => {
                    self.daemon_broken = true;
                    return Err(e);
                }
            };

        // [Audit3 MEDIUM-9] Record idle server TLS record + claimed plaintext SHA-384 for close-time audit!
        ws.upstream.push_server_audit_batch(ServerAuditBatch {
            records: vec![rec_for_audit],
            expected_app_data_sha384: sha384_bytes(&plaintext),
        });

        // [Audit2 #4] Derive `local_pong` and `local_closed_from_ws` strictly from Relay's own
        // local WebSocket decoder — NEVER trust an unverified Verifier `needs_pong`!
        let mut local_closed_from_ws = false;
        let mut local_pong: Option<Vec<u8>> = None;
        if !plaintext.is_empty() {
            let msgs = match ws
                .local_server_decoder
                .feed(&plaintext)
                .context("relay local WS decoder rejected Verifier WsIdleChunk")
            {
                Ok(m) => m,
                Err(e) => {
                    self.daemon_broken = true;
                    return Err(e);
                }
            };
            for m in msgs {
                match m {
                    WsMessage::Close(_, _) => local_closed_from_ws = true,
                    WsMessage::Ping(p) => local_pong = Some(p),
                    _ => {}
                }
            }
        }
        if needs_pong.is_some() && local_pong != needs_pong {
            self.daemon_broken = true;
            bail!(
                "Byzantine Verifier WsIdleChunk needs_pong does not match locally decoded server WebSocket Ping frame"
            );
        }
        if !plaintext.is_empty() {
            local_writer.write_all(&plaintext).await?;
            local_writer.flush().await?;
        }
        let local_closed = local_closed_from_ws || (plaintext.is_empty() && upstream_closed);

        if local_closed {
            Ok(WsIdleAction::UpstreamClosed)
        } else if let Some(p) = local_pong {
            Ok(WsIdleAction::NeedsPong(p))
        } else {
            Ok(WsIdleAction::Continue)
        }
    }

    fn record_synthetic_audit_failure(
        &mut self,
        conn_id: u64,
        host: String,
        cipher_suite: u16,
        key_exchange_group: u16,
        turns_completed: u64,
        error: String,
    ) -> ConnectionAuditReport {
        let rep = ConnectionAuditReport {
            conn_id,
            host,
            cipher_suite: cipher_suite_name(cipher_suite).to_string(),
            key_exchange_group: key_exchange_group_name(key_exchange_group).to_string(),
            turns_completed,
            turns_audited: 0,
            body_records_audited: 0,
            anti_body_tamper_ok: false,
            error: Some(error),
        };
        if let Some(dir) = self.config.audit_out_dir.as_deref() {
            persist_audit_report(dir, &rep);
        }
        self.recorded_audits.push(rep.clone());
        rep
    }

    async fn close_ws_session_and_audit_locked(
        &mut self,
        ws: WsSessionHandle,
    ) -> Result<Option<ConnectionAuditReport>> {
        if self.daemon_broken || self.ferret.is_poisoned() {
            let unaudited_fast_body = ws.upstream.unaudited_fast_body_count();
            let unaudited_server_batches = ws.upstream.server_audit_log.len();
            if unaudited_fast_body > 0 || unaudited_server_batches > 0 {
                let msg = format!(
                    "cannot run close-time anti-body-tamper audit for {unaudited_fast_body} unaudited WS frame batch(es) and {unaudited_server_batches} server-record batch(es): verifier daemon link was already broken/poisoned"
                );
                self.record_synthetic_audit_failure(
                    ws.upstream.conn_id,
                    ws.upstream.host.clone(),
                    ws.upstream.cipher_suite,
                    ws.upstream.key_exchange_group,
                    ws.upstream.turns_completed,
                    msg.clone(),
                );
                drop(ws);
                bail!(msg);
            }
            drop(ws);
            return Ok(None);
        }
        let Some(report) = self.close_pooled_and_audit(ws.upstream).await? else {
            return Ok(None);
        };
        if !report.anti_body_tamper_ok {
            self.daemon_broken = true;
            bail!(
                "CLOSE-TIME ANTI-BODY-TAMPER AUDIT FAILED on WS conn {}: {}",
                report.conn_id,
                report.error.as_deref().unwrap_or("unknown audit error")
            );
        }
        Ok(Some(report))
    }

    /// Drops the active upstream TLS 1.3 TCP socket FIRST, then requests Verifier's
    /// ML-DSA-87-signed ephemeral shared secret `Z` via `CloseConnection`, cryptographically
    /// re-derives `s_hs_traffic`, `client_key_0`/`client_iv_0`, and `server_key_0`/`server_iv_0`
    /// from `Z` (checking `derived_s_hs_traffic == pooled.s_hs_traffic`!), deterministically
    /// re-encrypts and verifies every fast-body record sent on that connection, and replays
    /// `ServerTrafficState` over every logged server TLS record to verify Verifier's decryption!
    async fn close_active_upstream_and_audit(&mut self) -> Result<Option<ConnectionAuditReport>> {
        let Some(pooled) = self.active_upstream.take() else {
            return Ok(None);
        };
        self.close_pooled_and_audit(pooled).await
    }

    async fn close_pooled_and_audit(
        &mut self,
        pooled: PooledUpstream,
    ) -> Result<Option<ConnectionAuditReport>> {
        let conn_id = pooled.conn_id;
        let host = pooled.host;
        let expected_suite = pooled.cipher_suite;
        let expected_group = pooled.key_exchange_group;
        let key_exchange_group = key_exchange_group_name(expected_group).to_string();
        let turns_completed = pooled.turns_completed;
        let fast_body_log = pooled.fast_body_log;
        let server_audit_log = pooled.server_audit_log;
        let last_error_was_policy_or_sybil = pooled.last_error_was_policy_or_sybil;
        let has_completed_fast_body = fast_body_log.iter().any(|t| t.completed);
        let has_sent_fast_body = fast_body_log.iter().any(|t| t.completed || t.sent_to_upstream);
        let has_server_audit = !server_audit_log.is_empty();
        let needs_audit = has_sent_fast_body || has_server_audit;
        let h_ch_sh = pooled.h_ch_sh;
        let h_ch_sf = pooled.h_ch_sf;
        let expected_s_hs_traffic = pooled.s_hs_traffic;
        let audit_out_dir = self.config.audit_out_dir.clone();

        // CRITICAL SECURITY INVARIANT: Drop upstream TCP socket BEFORE requesting Z!
        drop(pooled.tcp);
        drop(pooled.qs1_state);
        drop(pooled.qs1_ctx);

        if let Err(e) = send_ctrl(&mut self.ctrl, &ClientMsg::CloseConnection { conn_id }).await {
            self.daemon_broken = true;
            if needs_audit {
                self.record_synthetic_audit_failure(
                    conn_id,
                    host,
                    expected_suite,
                    expected_group,
                    turns_completed,
                    format!("CloseConnection send failed: {e:#}"),
                );
            }
            return Err(e);
        }

        let report_opt: Option<ConnectionAuditReport> =
            match recv_ctrl::<_, ServerMsg>(&mut self.ctrl).await {
                Ok(ServerMsg::ConnectionClosed {
                    conn_id: cid,
                    cipher_suite,
                    z,
                    close_sig_mldsa87,
                }) if cid == conn_id => {
                    let z = Zeroizing::new(z);
                    Some(self.verify_closed_connection_audit(
                        conn_id,
                        host,
                        expected_suite,
                        expected_group,
                        key_exchange_group,
                        turns_completed,
                        &h_ch_sh,
                        &h_ch_sf,
                        &expected_s_hs_traffic,
                        &fast_body_log,
                        &server_audit_log,
                        cipher_suite,
                        &z,
                        &close_sig_mldsa87,
                    )?)
                }
                Ok(ServerMsg::Ack) => {
                    // [Audit1 CRITICAL-3 / Audit2 #2 / Audit3 HIGH-2]
                    // - When `commit_before_decrypt == false`: ANY `Ack` when records were sent to
                    //   upstream or server records were decrypted MUST fail closed!
                    // - When `commit_before_decrypt == true`: ONLY permit `Ack` cleanly when NO
                    //   turns/fast-body turns completed AND either Verifier explicitly returned
                    //   SYBIL_DUPLICATE / POLICY_REJECTED or Relay explicitly sent AbortTurn (or
                    //   zero fast-body records were sent to upstream). Otherwise fail closed!
                    if !self.config.commit_before_decrypt {
                        if !needs_audit {
                            None
                        } else {
                            self.daemon_broken = true;
                            Some(ConnectionAuditReport {
                                conn_id,
                                host,
                                cipher_suite: cipher_suite_name(expected_suite).to_string(),
                                key_exchange_group,
                                turns_completed,
                                turns_audited: 0,
                                body_records_audited: 0,
                                anti_body_tamper_ok: false,
                                error: Some(
                                    "verifier withheld Z (Ack) despite fast-body/server records sent to upstream with commit_before_decrypt=false"
                                        .into(),
                                ),
                            })
                        }
                    } else if turns_completed == 0
                        && !has_completed_fast_body
                        && (last_error_was_policy_or_sybil || !has_sent_fast_body)
                    {
                        None
                    } else {
                        self.daemon_broken = true;
                        Some(ConnectionAuditReport {
                            conn_id,
                            host,
                            cipher_suite: cipher_suite_name(expected_suite).to_string(),
                            key_exchange_group,
                            turns_completed,
                            turns_audited: 0,
                            body_records_audited: 0,
                            anti_body_tamper_ok: false,
                            error: Some(
                                "verifier closed commit_before_decrypt session without revealing Z (Ack) despite completed or uneligible unaudited fast-body/server records"
                                    .into(),
                            ),
                        })
                    }
                }
                Ok(ServerMsg::Error { message, .. }) => {
                    let msg = format!("CloseConnection conn={conn_id} failed: {message}");
                    if needs_audit {
                        self.record_synthetic_audit_failure(
                            conn_id,
                            host,
                            expected_suite,
                            expected_group,
                            turns_completed,
                            msg.clone(),
                        );
                    }
                    bail!("{msg}");
                }
                Ok(other) => {
                    self.daemon_broken = true;
                    let msg = format!("unexpected ServerMsg for CloseConnection: {other:?}");
                    if needs_audit {
                        self.record_synthetic_audit_failure(
                            conn_id,
                            host,
                            expected_suite,
                            expected_group,
                            turns_completed,
                            msg.clone(),
                        );
                    }
                    bail!("{msg}");
                }
                Err(e) => {
                    self.daemon_broken = true;
                    if needs_audit {
                        self.record_synthetic_audit_failure(
                            conn_id,
                            host,
                            expected_suite,
                            expected_group,
                            turns_completed,
                            format!("CloseConnection recv failed: {e:#}"),
                        );
                    }
                    return Err(e);
                }
            };

        if let Some(ref report) = report_opt {
            if let Some(dir) = audit_out_dir.as_deref() {
                persist_audit_report(dir, report);
            }
            self.recorded_audits.push(report.clone());
        }
        Ok(report_opt)
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_closed_connection_audit(
        &self,
        conn_id: u64,
        host: String,
        expected_suite: u16,
        expected_group: u16,
        key_exchange_group: String,
        turns_completed: u64,
        h_ch_sh: &[u8],
        h_ch_sf: &[u8],
        expected_s_hs_traffic: &[u8],
        fast_body_log: &[SentFastBodyTurn],
        server_audit_log: &[ServerAuditBatch],
        cipher_suite: u16,
        z: &[u8],
        close_sig_mldsa87: &[u8],
    ) -> Result<ConnectionAuditReport> {
        let make_fail = |msg: String, records_audited: usize| ConnectionAuditReport {
            conn_id,
            host: host.clone(),
            cipher_suite: cipher_suite_name(expected_suite).to_string(),
            key_exchange_group: key_exchange_group.clone(),
            turns_completed,
            turns_audited: fast_body_log.len(),
            body_records_audited: records_audited,
            anti_body_tamper_ok: false,
            error: Some(msg),
        };

        // 1. Verify ML-DSA-87 signature over `(conn_id, cipher_suite, z)`.
        let close_msg = close_audit_signing_msg(conn_id, cipher_suite, z);
        if let Err(e) = self.verifier_pubkey.verify_fast_mldsa87(
            CLOSE_AUDIT_SIG_CTX,
            &close_msg,
            close_sig_mldsa87,
        ) {
            return Ok(make_fail(
                format!("ANTI-BODY-TAMPER ALERT conn={conn_id}: invalid close-audit ML-DSA-87 signature: {e:#}"),
                0,
            ));
        }

        // 2. Verify cipher suite & Z length match the negotiated TLS handshake.
        if cipher_suite != expected_suite {
            return Ok(make_fail(
                format!(
                    "ANTI-BODY-TAMPER ALERT conn={conn_id}: CloseConnection cipher suite 0x{cipher_suite:04x} != expected 0x{expected_suite:04x}"
                ),
                0,
            ));
        }
        let expected_z_len = match expected_group {
            GROUP_X25519_MLKEM768 => 64usize,
            GROUP_X25519 => 32usize,
            other => {
                return Ok(make_fail(
                    format!("unsupported key exchange group 0x{other:04x}"),
                    0,
                ));
            }
        };
        if z.len() != expected_z_len {
            return Ok(make_fail(
                format!(
                    "ANTI-BODY-TAMPER ALERT conn={conn_id}: revealed Z len {} != expected {expected_z_len}",
                    z.len()
                ),
                0,
            ));
        }

        // 3. Re-derive s_hs_traffic, client_key_0/iv_0, and server_app_0/server_key_0/iv_0 from Z
        //    and verify derived s_hs_traffic == pooled.s_hs_traffic (100% handshake binding!).
        let (key_mat, mut server_traffic) = match cipher_suite {
            CIPHER_TLS_AES_256_GCM_SHA384 => {
                let h_sh: [u8; 48] = h_ch_sh
                    .try_into()
                    .map_err(|_| anyhow!("stored h_ch_sh len != 48"))?;
                let h_sf: [u8; 48] = h_ch_sf
                    .try_into()
                    .map_err(|_| anyhow!("stored h_ch_sf len != 48"))?;
                let native = derive_all_native_secrets_384(z, &h_sh, &h_sf);
                if native.s_hs_traffic.as_slice() != expected_s_hs_traffic {
                    return Ok(make_fail(
                        format!(
                            "ANTI-BODY-TAMPER ALERT conn={conn_id}: Z-derived s_hs_traffic does NOT match handshake s_hs_traffic (Verifier lied about audit key!)"
                        ),
                        0,
                    ));
                }
                (
                    ClientKeyMaterial::Aes256 {
                        key: native.client_key_0,
                        iv: native.client_iv_0,
                    },
                    ServerTrafficState::Aes256Sha384 {
                        app_secret: native.server_app_0,
                        key: native.server_key_0,
                        iv: native.server_iv_0,
                        seq: 0,
                    },
                )
            }
            CIPHER_TLS_AES_128_GCM_SHA256 => {
                let h_sh: [u8; 32] = h_ch_sh
                    .try_into()
                    .map_err(|_| anyhow!("stored h_ch_sh len != 32"))?;
                let h_sf: [u8; 32] = h_ch_sf
                    .try_into()
                    .map_err(|_| anyhow!("stored h_ch_sf len != 32"))?;
                let native = derive_all_native_secrets_z(z, &h_sh, &h_sf);
                if native.s_hs_traffic.as_slice() != expected_s_hs_traffic {
                    return Ok(make_fail(
                        format!(
                            "ANTI-BODY-TAMPER ALERT conn={conn_id}: Z-derived s_hs_traffic does NOT match handshake s_hs_traffic (Verifier lied about audit key!)"
                        ),
                        0,
                    ));
                }
                (
                    ClientKeyMaterial::Aes128 {
                        key: native.client_key_0,
                        iv: native.client_iv_0,
                    },
                    ServerTrafficState::Aes128Sha256 {
                        app_secret: native.server_app_0,
                        key: native.server_key_0,
                        iv: native.server_iv_0,
                        seq: 0,
                    },
                )
            }
            other => {
                return Ok(make_fail(
                    format!("CloseConnection unsupported cipher suite 0x{other:04x}"),
                    0,
                ));
            }
        };

        // 4. Deterministically re-encrypt and verify EVERY fast-body record sent on this connection!
        let mut records_audited = 0usize;
        for turn in fast_body_log {
            let body = zstd_decode_bounded(&turn.body_zstd, MAX_BODY_BYTES)
                .context("bounded zstd decode fast-body audit log entry")?;
            let chunks: Vec<&[u8]> = body.chunks(MAX_TLS_PLAINTEXT).collect();
            if chunks.len() != turn.record_wire_sha384s.len() {
                let msg = format!(
                    "ANTI-BODY-TAMPER ALERT conn={conn_id} turn={}: chunk count {} != {}",
                    turn.turn_id,
                    chunks.len(),
                    turn.record_wire_sha384s.len()
                );
                return Ok(make_fail(msg, records_audited));
            }
            for (i, (chunk, expected_sha)) in
                chunks.iter().zip(turn.record_wire_sha384s.iter()).enumerate()
            {
                let seq = turn
                    .first_body_seq
                    .checked_add(i as u64)
                    .ok_or_else(|| anyhow!("audit seq overflow"))?;
                let expected_rec = key_mat.encrypt_app_record(seq, chunk)?;
                let actual_sha = sha384_bytes(&expected_rec.to_wire());
                if &actual_sha != expected_sha {
                    let msg = format!(
                        "ANTI-BODY-TAMPER ALERT conn={conn_id} turn={} seq={seq}: Verifier substituted body ciphertext!",
                        turn.turn_id
                    );
                    return Ok(make_fail(msg, records_audited));
                }
                records_audited += 1;
            }
        }

        // 5. [Audit3 MEDIUM-9] Replay ServerTrafficState over EVERY logged server TLS record
        //    (handling post-handshake NewSessionTicket / CertificateRequest / KeyUpdate cleanly)
        //    and verify every batch's CONTENT_APPLICATION_DATA plaintext SHA-384 matches what
        //    Verifier returned to Relay!
        let mut audit_post_hs_buf: Vec<u8> = Vec::new();
        let mut audit_force_close = false;
        for (batch_idx, batch) in server_audit_log.iter().enumerate() {
            let mut hasher = Sha384::new();
            for (rec_idx, rec) in batch.records.iter().enumerate() {
                if rec.typ == CONTENT_CHANGE_CIPHER_SPEC {
                    return Ok(make_fail(
                        format!(
                            "ANTI-BODY-TAMPER ALERT conn={conn_id}: unexpected post-handshake ChangeCipherSpec in server audit batch {batch_idx}[{rec_idx}]"
                        ),
                        records_audited,
                    ));
                }
                let (inner_type, pt) = match server_traffic.decrypt_record(rec) {
                    Ok(v) => v,
                    Err(e) => {
                        return Ok(make_fail(
                            format!(
                                "ANTI-BODY-TAMPER ALERT conn={conn_id}: server record AEAD decryption failed at batch {batch_idx}[{rec_idx}]: {e:#}"
                            ),
                            records_audited,
                        ));
                    }
                };
                match inner_type {
                    CONTENT_HANDSHAKE => {
                        if audit_post_hs_buf.len().saturating_add(pt.len())
                            > MAX_POST_HS_BUF_BYTES
                        {
                            return Ok(make_fail(
                                format!(
                                    "ANTI-BODY-TAMPER ALERT conn={conn_id}: server post-handshake buffer overflow during audit at batch {batch_idx}[{rec_idx}]"
                                ),
                                records_audited,
                            ));
                        }
                        audit_post_hs_buf.extend_from_slice(&pt);
                        if let Err(e) = drain_post_handshake_messages(
                            &mut audit_post_hs_buf,
                            &mut server_traffic,
                            &mut audit_force_close,
                        ) {
                            return Ok(make_fail(
                                format!(
                                    "ANTI-BODY-TAMPER ALERT conn={conn_id}: invalid post-handshake message during server audit at batch {batch_idx}[{rec_idx}]: {e:#}"
                                ),
                                records_audited,
                            ));
                        }
                    }
                    CONTENT_ALERT => {
                        // Alerts carry no ApplicationData plaintext.
                    }
                    CONTENT_APPLICATION_DATA => {
                        if !audit_post_hs_buf.is_empty() {
                            return Ok(make_fail(
                                format!(
                                    "ANTI-BODY-TAMPER ALERT conn={conn_id}: incomplete post-handshake fragment before ApplicationData during server audit at batch {batch_idx}[{rec_idx}]"
                                ),
                                records_audited,
                            ));
                        }
                        hasher.update(&pt);
                    }
                    other => {
                        return Ok(make_fail(
                            format!(
                                "ANTI-BODY-TAMPER ALERT conn={conn_id}: unexpected TLS 1.3 inner content type {other} during server audit at batch {batch_idx}[{rec_idx}]"
                            ),
                            records_audited,
                        ));
                    }
                }
            }
            let actual_sha: [u8; 48] = hasher.finalize().into();
            if actual_sha != batch.expected_app_data_sha384 {
                return Ok(make_fail(
                    format!(
                        "ANTI-BODY-TAMPER ALERT conn={conn_id}: server record plaintext SHA-384 mismatch at batch {batch_idx} (Verifier forged or altered upstream response!)"
                    ),
                    records_audited,
                ));
            }
        }

        Ok(ConnectionAuditReport {
            conn_id,
            host,
            cipher_suite: cipher_suite_name(cipher_suite).to_string(),
            key_exchange_group,
            turns_completed,
            turns_audited: fast_body_log.len(),
            body_records_audited: records_audited,
            anti_body_tamper_ok: true,
            error: None,
        })
    }
}

enum TurnFailure {
    StalePooledBeforeLocalOutput(anyhow::Error),
    Fatal(anyhow::Error),
}

fn attribute_record0_wire_bytes(
    wire: &mut WireMetrics,
    rec0_up: usize,
    rec0_down: usize,
    secret_blocks: usize,
    total_secret_bytes: usize,
) {
    if secret_blocks == 0 {
        wire.qs1_up_bytes += rec0_up;
        wire.qs1_down_bytes += rec0_down;
        return;
    }

    // Inside verify_record0:
    // - Step B (QS-2): P->V sends witness bits + ~9 AND gates/byte + ZK check (~64 B); V->P sends ~48 B.
    // - Step C (MASCOT tau=3 OLE): P->V sends 48*k + 16*k + 48 B; V->P sends 48*k + 16*k + 64 B.
    // - Step A (QS-1): remainder (predominantly V->P AES-POST-KS AND bits + Gf128QuadProof).
    let est_qs2_up = (total_secret_bytes + (total_secret_bytes * 9).div_ceil(8) + 80).min(rec0_up);
    let rem_up = rec0_up.saturating_sub(est_qs2_up);
    let est_ole_up = (secret_blocks * 64 + 64).min(rem_up);
    let qs1_rec0_up = rem_up.saturating_sub(est_ole_up);

    let est_qs2_down = 48usize.min(rec0_down);
    let rem_down = rec0_down.saturating_sub(est_qs2_down);
    let est_ole_down = (secret_blocks * 64 + 80).min(rem_down);
    let qs1_rec0_down = rem_down.saturating_sub(est_ole_down);

    wire.qs1_up_bytes += qs1_rec0_up;
    wire.qs1_down_bytes += qs1_rec0_down;
    wire.qs2_up_bytes += est_qs2_up;
    wire.qs2_down_bytes += est_qs2_down;
    wire.ole_ghash_up_bytes += est_ole_up;
    wire.ole_ghash_down_bytes += est_ole_down;
}

fn is_tcp_closed_idle(tcp: &TcpStream) -> bool {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let mut buf = [0u8; 1];
        // SAFETY: `tcp.as_raw_fd()` is an open valid socket descriptor; `buf` is 1 writable byte.
        let rc = unsafe {
            libc::recv(
                tcp.as_raw_fd(),
                buf.as_mut_ptr().cast::<libc::c_void>(),
                1,
                libc::MSG_PEEK | libc::MSG_DONTWAIT,
            )
        };
        if rc == 0 {
            return true; // clean peer FIN
        }
        if rc > 0 {
            return false; // queued data (e.g., late NewSessionTicket)
        }
        let err = io::Error::last_os_error();
        err.kind() != io::ErrorKind::WouldBlock && err.kind() != io::ErrorKind::Interrupted
    }
    #[cfg(not(unix))]
    {
        let _ = tcp;
        false
    }
}

async fn read_server_hello_hs(stream: &mut TcpStream) -> Result<Vec<u8>> {
    const MAX_SERVER_HELLO_HS_BYTES: usize = 4096;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    let mut hs_buf = Vec::new();
    loop {
        let rec = timeout_at(deadline, read_tls_record_opt(stream))
            .await
            .map_err(|_| anyhow!("timeout waiting for ServerHello"))??
            .ok_or_else(|| anyhow!("upstream closed before ServerHello"))?;

        match rec.typ {
            CONTENT_CHANGE_CIPHER_SPEC => {
                bail!("unexpected ChangeCipherSpec record before ServerHello");
            }
            CONTENT_ALERT => {
                let lvl = rec.payload.first().copied().unwrap_or(0);
                let desc = rec.payload.get(1).copied().unwrap_or(0);
                bail!("upstream sent plaintext TLS alert before ServerHello (level={lvl}, desc={desc})");
            }
            CONTENT_HANDSHAKE => {
                if rec.payload.is_empty() {
                    bail!("empty Handshake TLS record before ServerHello");
                }
                if hs_buf.len().saturating_add(rec.payload.len()) > MAX_SERVER_HELLO_HS_BYTES {
                    bail!(
                        "ServerHello handshake payload exceeds {MAX_SERVER_HELLO_HS_BYTES}-byte limit"
                    );
                }
                hs_buf.extend_from_slice(&rec.payload);
                if hs_buf.len() >= 4 {
                    if hs_buf[0] != HS_SERVER_HELLO {
                        bail!("expected ServerHello (2), got handshake type {}", hs_buf[0]);
                    }
                    let expected = 4
                        + (((hs_buf[1] as usize) << 16)
                            | ((hs_buf[2] as usize) << 8)
                            | (hs_buf[3] as usize));
                    if expected > MAX_SERVER_HELLO_HS_BYTES {
                        bail!(
                            "ServerHello declared length {expected} exceeds {MAX_SERVER_HELLO_HS_BYTES}-byte limit"
                        );
                    }
                    if hs_buf.len() == expected {
                        return Ok(hs_buf);
                    }
                    if hs_buf.len() > expected {
                        bail!(
                            "unexpected trailing bytes in ServerHello record ({} > {expected})",
                            hs_buf.len()
                        );
                    }
                }
            }
            other => bail!("unexpected TLS record type {other} waiting for ServerHello"),
        }
    }
}

async fn read_encrypted_server_handshake_flight(
    stream: &mut TcpStream,
    cipher_suite: u16,
    s_hs_traffic: &[u8],
) -> Result<Vec<RawRecord>> {
    const MAX_SERVER_HS_FLIGHT_BYTES: usize = 256 * 1024;
    const MAX_SERVER_HS_FLIGHT_RECORDS: usize = 32;

    enum ServerHsKey {
        Aes256 {
            key: Zeroizing<[u8; 32]>,
            iv: Zeroizing<[u8; 12]>,
        },
        Aes128 {
            key: Zeroizing<[u8; 16]>,
            iv: Zeroizing<[u8; 12]>,
        },
    }

    let hs_key = match cipher_suite {
        CIPHER_TLS_AES_256_GCM_SHA384 => {
            let s_hs: [u8; 48] = s_hs_traffic
                .try_into()
                .map_err(|_| anyhow!("s_hs_traffic len != 48"))?;
            let (k, iv) = derive_key_iv_256(&s_hs);
            ServerHsKey::Aes256 {
                key: Zeroizing::new(k),
                iv: Zeroizing::new(iv),
            }
        }
        CIPHER_TLS_AES_128_GCM_SHA256 => {
            let s_hs: [u8; 32] = s_hs_traffic
                .try_into()
                .map_err(|_| anyhow!("s_hs_traffic len != 32"))?;
            let (k, iv) = derive_key_iv(&s_hs);
            ServerHsKey::Aes128 {
                key: Zeroizing::new(k),
                iv: Zeroizing::new(iv),
            }
        }
        other => bail!("unsupported cipher suite 0x{other:04x}"),
    };

    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    let mut enc_records = Vec::new();
    let mut dec_hs_buf = Vec::new();
    let mut seq = 0u64;
    let mut ccs_seen = false;

    while !has_complete_finished(&dec_hs_buf) {
        let rec = timeout_at(deadline, read_tls_record_opt(stream))
            .await
            .map_err(|_| anyhow!("timeout waiting for server encrypted handshake records"))??
            .ok_or_else(|| anyhow!("upstream closed before server Finished"))?;

        if rec.typ == CONTENT_CHANGE_CIPHER_SPEC {
            if ccs_seen {
                bail!("duplicate ChangeCipherSpec record during server handshake flight");
            }
            if rec.payload != [0x01] {
                bail!(
                    "invalid ChangeCipherSpec payload during server handshake flight (len={})",
                    rec.payload.len()
                );
            }
            ccs_seen = true;
            continue;
        }
        if rec.typ == CONTENT_ALERT {
            let lvl = rec.payload.first().copied().unwrap_or(0);
            let desc = rec.payload.get(1).copied().unwrap_or(0);
            bail!("upstream sent plaintext TLS alert during handshake (level={lvl}, desc={desc})");
        }
        if enc_records.len() >= MAX_SERVER_HS_FLIGHT_RECORDS {
            bail!(
                "server encrypted handshake flight exceeded {MAX_SERVER_HS_FLIGHT_RECORDS} records"
            );
        }

        let (inner_type, pt) = match &hs_key {
            ServerHsKey::Aes256 { key, iv } => decrypt_tls13_record_256(key, iv, seq, &rec)?,
            ServerHsKey::Aes128 { key, iv } => decrypt_tls13_record(key, iv, seq, &rec)?,
        };
        seq = seq
            .checked_add(1)
            .ok_or_else(|| anyhow!("handshake sequence number overflow"))?;

        match inner_type {
            CONTENT_HANDSHAKE => {
                if dec_hs_buf.len().saturating_add(pt.len()) > MAX_SERVER_HS_FLIGHT_BYTES {
                    bail!(
                        "server encrypted handshake flight exceeded {MAX_SERVER_HS_FLIGHT_BYTES} bytes"
                    );
                }
                dec_hs_buf.extend_from_slice(&pt);
                enc_records.push(rec);
            }
            CONTENT_ALERT => {
                bail!("upstream sent encrypted TLS alert during handshake: {pt:?}");
            }
            other => {
                bail!("unexpected inner record type {other} during server handshake flight");
            }
        }
    }

    Ok(enc_records)
}

/// Scans serialized receipt, metadata, Record 0 template, AND bounded-decompressed embedded
/// `request_body_zstd_b64` (including inner `request_body_encoding`) & `response_body_zstd_b64`
/// for any leak of secret header values.
pub fn scan_turn_for_secret_leaks(
    split: &SplitRequest,
    receipt_json: &[u8],
    meta_json: &[u8],
) -> SecretScanReport {
    scan_turn_for_secret_leaks_with_extra(split, receipt_json, meta_json, &[])
}

/// Scans serialized receipt, metadata, Record 0 template, AND bounded-decompressed embedded
/// `request_body_zstd_b64` (including inner `request_body_encoding`) & `response_body_zstd_b64`
/// for any leak of `split.secret_slices()` plus `extra_secrets` (such as response `Set-Cookie`,
/// `anthropic-organization-id`, or `openai-organization` values).
pub fn scan_turn_for_secret_leaks_with_extra(
    split: &SplitRequest,
    receipt_json: &[u8],
    meta_json: &[u8],
    extra_secrets: &[&[u8]],
) -> SecretScanReport {
    let all_header_secrets: Vec<&[u8]> = split.secret_slices();
    let mut body_secrets: Vec<&[u8]> = split.credential_secret_slices();
    for &extra in extra_secrets {
        if !extra.is_empty() && !body_secrets.contains(&extra) {
            body_secrets.push(extra);
        }
    }

    let mut decoded_req_zstd: Option<Vec<u8>> = None;
    let mut decoded_req_inner: Option<Vec<u8>> = None;
    let mut decoded_resp_zstd: Option<Vec<u8>> = None;

    if let Ok(rcpt) = serde_json::from_slice::<SignedReceipt>(receipt_json) {
        if let Ok(req_zstd) = base64_decode(&rcpt.payload.request_body_zstd_b64)
            && let Ok(req_raw) = zstd_decode_bounded(&req_zstd, MAX_BODY_BYTES)
        {
            if let Ok(Cow::Owned(inner)) =
                decode_request_body_for_json(&req_raw, &rcpt.payload.request_body_encoding)
                && inner != req_raw
            {
                decoded_req_inner = Some(inner);
            }
            decoded_req_zstd = Some(req_raw);
        }
        if let Ok(resp_zstd) = base64_decode(&rcpt.payload.response_body_zstd_b64)
            && let Ok(resp_raw) = zstd_decode_bounded(&resp_zstd, MAX_BODY_BYTES)
        {
            decoded_resp_zstd = Some(resp_raw);
        }
    }

    let record0_haystacks = [(
        "record0_masked",
        split.record0_layout.masked_inner_plaintext.as_slice(),
    )];
    let mut leaks = scan_for_secret_leaks(&record0_haystacks, &all_header_secrets);

    let mut body_haystacks: Vec<(&str, &[u8])> = Vec::with_capacity(5);
    body_haystacks.push(("receipt_json", receipt_json));
    body_haystacks.push(("meta_json", meta_json));
    if let Some(ref buf) = decoded_req_zstd {
        body_haystacks.push(("receipt_request_body", buf.as_slice()));
    }
    if let Some(ref buf) = decoded_req_inner {
        body_haystacks.push(("receipt_request_body_decoded", buf.as_slice()));
    }
    if let Some(ref buf) = decoded_resp_zstd {
        body_haystacks.push(("receipt_response_body", buf.as_slice()));
    }
    leaks.extend(scan_for_secret_leaks(&body_haystacks, &body_secrets));

    SecretScanReport {
        scanned_buffers: record0_haystacks.len() + body_haystacks.len(),
        secrets_checked: all_header_secrets.len().max(body_secrets.len()),
        hits: leaks.len(),
        leaks,
    }
}

/// Scans `record0_masked` against ALL `split.secret_slices()` AND scans raw `split.body` +
/// `decoded_body` against `split.credential_secret_slices()` plus `extra_secrets` BEFORE
/// sending a single byte to the Verifier.
pub fn scan_pre_send_request_for_own_secrets(
    split: &SplitRequest,
    decoded_body: &[u8],
    extra_secrets: &[&[u8]],
) -> SecretScanReport {
    let all_header_secrets: Vec<&[u8]> = split.secret_slices();
    let mut body_secrets: Vec<&[u8]> = split.credential_secret_slices();
    for &extra in extra_secrets {
        if !extra.is_empty() && !body_secrets.contains(&extra) {
            body_secrets.push(extra);
        }
    }

    let record0_haystacks = [(
        "record0_masked",
        split.record0_layout.masked_inner_plaintext.as_slice(),
    )];
    let mut leaks = scan_for_secret_leaks(&record0_haystacks, &all_header_secrets);

    let mut body_haystacks: Vec<(&str, &[u8])> = Vec::with_capacity(2);
    body_haystacks.push(("request_body_raw", &split.body));
    if decoded_body != split.body.as_slice() {
        body_haystacks.push(("request_body_decoded", decoded_body));
    }
    leaks.extend(scan_for_secret_leaks(&body_haystacks, &body_secrets));

    SecretScanReport {
        scanned_buffers: record0_haystacks.len() + body_haystacks.len(),
        secrets_checked: all_header_secrets.len().max(body_secrets.len()),
        hits: leaks.len(),
        leaks,
    }
}

// ============================================================================
// 10. Built-In End-to-End Local Benchmark (`noldor self-bench`)
// ============================================================================

/// Options for [`run_self_bench`].
#[derive(Debug, Clone)]
pub struct SelfBenchConfig {
    pub turns: usize,
    pub prefer_aes128: bool,
    pub strict_body_zk: bool,
    pub keep_alive: bool,
    pub prewarm: bool,
}

/// Per-turn stats emitted by [`run_self_bench`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelfBenchTurnStat {
    pub turn: usize,
    pub cipher_suite: String,
    pub key_exchange_group: String,
    pub reused_tls_connection: bool,
    pub reused_ferret_pool: bool,
    pub request_body_bytes: usize,
    pub response_body_bytes: usize,
    pub wire: WireMetrics,
    pub timings: TurnTimings,
    pub dual_pq_verified: bool,
    pub secret_leaks: usize,
    pub receipt_json_bytes: usize,
    pub peak_rss_mb: f64,
}

/// Full end-to-end benchmark report returned by [`run_self_bench`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelfBenchReport {
    pub protocol: String,
    pub turns_completed: usize,
    pub cipher_suite: String,
    pub key_exchange_group: String,
    pub base_ot: String,
    pub signature_scheme: String,
    pub strict_body_zk: bool,
    pub keep_alive: bool,
    pub pq_transport_hs_up_bytes: usize,
    pub pq_transport_hs_down_bytes: usize,
    pub daemon_prewarm_up_bytes: usize,
    pub daemon_prewarm_down_bytes: usize,
    pub chain_verified: bool,
    pub anti_body_tamper_ok: bool,
    pub peak_rss_mb: f64,
    pub turns: Vec<SelfBenchTurnStat>,
}

/// Runs a complete end-to-end local loopback benchmark exercising:
/// - Real 1-RTT PQ-authenticated `PqTransportStream` (`ML-KEM-1024 + X25519 -> AES-256-GCM`),
/// - Real Hybrid PQ Base OT (`ML-KEM-1024 + Chou-Orlandi`) -> Persistent Dual-Ferret RCOT pool,
/// - Real `X25519MLKEM768` + `TLS_AES_256_GCM_SHA384` (or `TLS_AES_128_GCM_SHA256`) TLS 1.3 handshake,
/// - Persistent `Qs1ServerState` / `Qs1ClientState` across all turns (0 SHA-384s on Turns 2..N!),
/// - Multi-turn growing Anthropic JSON prompts with Delta Sync + secret OAuth/Cookie headers,
/// - Live streaming chunked SSE responses over keep-alive TLS 1.3,
/// - Dual-PQ `ML-DSA-87 + SLH-DSA-SHA2-256f` receipt signing, offline verification, multi-turn prefix chain check,
/// - Close-Time Anti-Body-Tamper audit, and `getrusage` Peak RSS measurement.
pub async fn run_self_bench(cfg: SelfBenchConfig) -> Result<SelfBenchReport> {
    if cfg.turns == 0 {
        bail!("self-bench requires --turns >= 1");
    }

    let host = "api.anthropic.com";
    let keypair = Arc::new(PqDualKeypair::generate()?);
    let verifier_vk = keypair.verifying_key();

    // 1. Start simulated RFC 8446 PQ TLS 1.3 upstream server on loopback.
    let upstream_listener = TcpListener::bind("127.0.0.1:0").await?;
    let upstream_addr = upstream_listener.local_addr()?;
    let upstream_task = tokio::spawn(async move {
        loop {
            let Ok((sock, _)) = upstream_listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                if let Err(e) = serve_simulated_tls13_upstream(sock).await {
                    tracing::debug!("sim upstream connection ended: {e:#}");
                }
            });
        }
    });

    // 2. Start real Verifier daemon on loopback.
    let verifier_listener = TcpListener::bind("127.0.0.1:0").await?;
    let verifier_addr = verifier_listener.local_addr()?;
    let kp_clone = keypair.clone();
    let prewarm = cfg.prewarm;
    let verifier_task = tokio::spawn(async move {
        if let Ok((sock, _)) = verifier_listener.accept().await {
            let mut vcfg = VerifierConfig::production(prewarm);
            vcfg.allow_local_sim_no_webpki = true;
            let _ = run_verifier_connection(sock, kp_clone, vcfg).await;
        }
    });

    // 3. Connect real RelayDaemon with pinned Verifier dual-PQ verifying key.
    let relay_cfg = RelayConfig {
        verifier_addr,
        verifier_pubkey: Some(verifier_vk.clone()),
        upstream_host: host.to_string(),
        upstream_port: 443,
        upstream_dial_override: Some(upstream_addr),
        prefer_cnsa2: !cfg.prefer_aes128,
        strict_body_zk: cfg.strict_body_zk,
        keep_alive: cfg.keep_alive,
        audit_out_dir: None,
        skip_webpki_for_sim: true,
        task_id: None,
        commit_before_decrypt: false,
    };
    let daemon = RelayDaemon::connect(relay_cfg).await?;
    let (pq_hs_bytes, daemon_prewarm_bytes) = daemon.boot_wire_stats().await;

    let mut messages: Vec<Value> = Vec::new();
    let mut receipts: Vec<SignedReceipt> = Vec::with_capacity(cfg.turns);
    let mut turn_stats: Vec<SelfBenchTurnStat> = Vec::with_capacity(cfg.turns);
    let mut all_audits_ok = true;

    let oauth_token = "sk-ant-oat01-SELF-BENCH-SECRET-OAUTH-TOKEN-9876543210abcdef";
    let cookie_val = "session_id=self-bench-secret-cookie-XYZ-0011223344";

    for turn_idx in 1..=cfg.turns {
        messages.push(serde_json::json!({
            "role": "user",
            "content": format!(
                "Turn {turn_idx}: Analyze post-quantum CNSA 2.0 TLS 1.3 attestation metrics and verify zero secret leakage across persistent Dual-QuickSilver turns."
            )
        }));
        let body_json = serde_json::json!({
            "model": "claude-opus-4-6",
            "max_tokens": 512,
            "stream": true,
            "system": "You are a concise cryptography benchmark assistant verifying noldor CNSA 2.0 receipts.",
            "messages": messages,
        });
        let body_bytes = serde_json::to_vec(&body_json)?;
        let raw_head = format!(
            "POST /v1/messages HTTP/1.1\r\n\
             Host: 127.0.0.1:8443\r\n\
             User-Agent: claude-code/1.0-self-bench\r\n\
             anthropic-version: 2023-06-01\r\n\
             Authorization: Bearer {oauth_token}\r\n\
             Cookie: {cookie_val}\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: keep-alive\r\n\
             \r\n",
            body_bytes.len()
        );

        let split = parse_and_split_http_request(raw_head.as_bytes(), body_bytes, host)?;
        let mut sink_buf: Vec<u8> = Vec::new();
        let res = daemon.execute_turn(&split, &mut sink_buf).await?;

        // Verify receipt + 0 secret leaks!
        res.signed_receipt.verify(Some(&verifier_vk))?;
        let receipt_json = serde_json::to_vec(&res.signed_receipt)?;
        let scan = scan_turn_for_secret_leaks(&split, &receipt_json, &[]);
        if scan.hits != 0 {
            bail!("self-bench detected secret leak: {:?}", scan.leaks);
        }
        if let Some(audit) = &res.closed_audit
            && !audit.anti_body_tamper_ok
        {
            all_audits_ok = false;
        }
        for audit in &res.prior_closed_audits {
            if !audit.anti_body_tamper_ok {
                all_audits_ok = false;
            }
        }

        // Append assistant reply to simulate realistic growing conversation context.
        messages.push(serde_json::json!({
            "role": "assistant",
            "content": res.signed_receipt.payload.response_text_preview.clone(),
        }));

        turn_stats.push(SelfBenchTurnStat {
            turn: turn_idx,
            cipher_suite: res.signed_receipt.payload.cipher_suite.clone(),
            key_exchange_group: res.signed_receipt.payload.key_exchange_group.clone(),
            reused_tls_connection: res.wire.reused_tls_connection,
            reused_ferret_pool: res.wire.reused_ferret_pool,
            request_body_bytes: res.request_body_bytes,
            response_body_bytes: res.response_body_bytes,
            wire: res.wire,
            timings: res.timings,
            dual_pq_verified: true,
            secret_leaks: scan.hits,
            receipt_json_bytes: receipt_json.len(),
            peak_rss_mb: peak_rss_mb(),
        });
        receipts.push(res.signed_receipt);
    }

    // Close pooled connection & run Close-Time Anti-Body-Tamper audit!
    if let Some(audit) = daemon.shutdown_and_audit(None).await?
        && !audit.anti_body_tamper_ok
    {
        all_audits_ok = false;
    }

    let _ = verifier_task.await;
    upstream_task.abort();

    let chain_report = verify_receipt_chain(&receipts, Some(&verifier_vk))?;
    let first = &receipts[0].payload;

    Ok(SelfBenchReport {
        protocol: RECEIPT_PROTOCOL_ID.to_string(),
        turns_completed: turn_stats.len(),
        cipher_suite: first.cipher_suite.clone(),
        key_exchange_group: first.key_exchange_group.clone(),
        base_ot: first.base_ot.clone(),
        signature_scheme: first.signature_scheme.clone(),
        strict_body_zk: cfg.strict_body_zk,
        keep_alive: cfg.keep_alive,
        pq_transport_hs_up_bytes: pq_hs_bytes.0,
        pq_transport_hs_down_bytes: pq_hs_bytes.1,
        daemon_prewarm_up_bytes: daemon_prewarm_bytes.0,
        daemon_prewarm_down_bytes: daemon_prewarm_bytes.1,
        chain_verified: chain_report.chain_verified,
        anti_body_tamper_ok: all_audits_ok,
        peak_rss_mb: peak_rss_mb(),
        turns: turn_stats,
    })
}

/// Minimal real RFC 8446 TLS 1.3 + `X25519MLKEM768` + `TLS_AES_256_GCM_SHA384` / `TLS_AES_128_GCM_SHA256`
/// simulated upstream LLM server (ONLY used by `self-bench` and local tests).
async fn serve_simulated_tls13_upstream(sock: TcpStream) -> Result<()> {
    serve_simulated_tls13_upstream_with_org(sock, "org_sim_redacted_secret_999").await
}

async fn serve_simulated_tls13_upstream_with_org(
    mut sock: TcpStream,
    org_id: &str,
) -> Result<()> {
    sock.set_nodelay(true)?;
    let ch_rec = read_tls_record_opt(&mut sock)
        .await?
        .ok_or_else(|| anyhow!("sim upstream: EOF before ClientHello"))?;
    if ch_rec.typ != CONTENT_HANDSHAKE {
        bail!("sim upstream: expected ClientHello handshake record");
    }
    let ch_hs = ch_rec.payload;
    let (session_id, cipher_suite, pq_client_share) = parse_client_hello_for_sim(&ch_hs)?;

    let (server_pq_share, z64) = encapsulate_x25519_mlkem768_for_test(&pq_client_share)?;
    let mut server_random = [0u8; 32];
    fill_os_random(&mut server_random)?;

    let sh_hs = build_sim_server_hello(
        &server_random,
        &session_id,
        cipher_suite,
        GROUP_X25519_MLKEM768,
        &server_pq_share,
    );
    let sh_rec = RawRecord {
        typ: CONTENT_HANDSHAKE,
        version: [0x03, 0x03],
        payload: sh_hs.clone(),
    };
    let ccs = RawRecord {
        typ: CONTENT_CHANGE_CIPHER_SPEC,
        version: [0x03, 0x03],
        payload: vec![0x01],
    };

    // EncryptedExtensions with ALPN "http/1.1"
    let ee_msg = build_sim_encrypted_extensions_http11();

    let mut ch_sh = Vec::with_capacity(ch_hs.len() + sh_hs.len());
    ch_sh.extend_from_slice(&ch_hs);
    ch_sh.extend_from_slice(&sh_hs);

    let (client_key_mat, server_key_mat, c_hs_traffic) = match cipher_suite {
        CIPHER_TLS_AES_256_GCM_SHA384 => {
            let h_ch_sh = sha384_bytes(&ch_sh);
            let (_, c_hs, s_hs) = derive_handshake_secrets_384(&z64, &h_ch_sh);
            let (s_hs_k, s_hs_iv) = derive_key_iv_256(&s_hs);

            let mut tr_ee = ch_sh.clone();
            tr_ee.extend_from_slice(&ee_msg);
            let th_ee = sha384_bytes(&tr_ee);
            let sf_key: [u8; 48] = hkdf_expand_label_384(&s_hs, b"finished", b"", 48)
                .try_into()
                .unwrap();
            let sf_vd = hmac_sha384_native(&sf_key, &th_ee);
            let mut sf_msg = Vec::with_capacity(52);
            sf_msg.push(HS_FINISHED);
            sf_msg.extend_from_slice(&[0, 0, 48]);
            sf_msg.extend_from_slice(&sf_vd);

            let rec_ee = encrypt_tls13_record_256(&s_hs_k, &s_hs_iv, 0, CONTENT_HANDSHAKE, &ee_msg)?;
            let rec_sf = encrypt_tls13_record_256(&s_hs_k, &s_hs_iv, 1, CONTENT_HANDSHAKE, &sf_msg)?;

            let mut out = Vec::new();
            out.extend_from_slice(&sh_rec.to_wire());
            out.extend_from_slice(&ccs.to_wire());
            out.extend_from_slice(&rec_ee.to_wire());
            out.extend_from_slice(&rec_sf.to_wire());
            sock.write_all(&out).await?;
            sock.flush().await?;

            tr_ee.extend_from_slice(&sf_msg);
            let h_ch_sf = sha384_bytes(&tr_ee);
            let native = derive_all_native_secrets_384(&z64, &h_ch_sh, &h_ch_sf);
            (
                ClientKeyMaterial::Aes256 {
                    key: native.client_key_0,
                    iv: native.client_iv_0,
                },
                ClientKeyMaterial::Aes256 {
                    key: native.server_key_0,
                    iv: native.server_iv_0,
                },
                (c_hs.to_vec(), h_ch_sf.to_vec()),
            )
        }
        CIPHER_TLS_AES_128_GCM_SHA256 => {
            let h_ch_sh = sha256_bytes(&ch_sh);
            let (_, c_hs, s_hs) = derive_handshake_secrets_z(&z64, &h_ch_sh);
            let (s_hs_k, s_hs_iv) = derive_key_iv(&s_hs);

            let mut tr_ee = ch_sh.clone();
            tr_ee.extend_from_slice(&ee_msg);
            let th_ee = sha256_bytes(&tr_ee);
            let sf_key: [u8; 32] = hkdf_expand_label(&s_hs, b"finished", b"", 32)
                .try_into()
                .unwrap();
            let sf_vd = hmac_sha256_native(&sf_key, &th_ee);
            let mut sf_msg = Vec::with_capacity(36);
            sf_msg.push(HS_FINISHED);
            sf_msg.extend_from_slice(&[0, 0, 32]);
            sf_msg.extend_from_slice(&sf_vd);

            let rec_ee = encrypt_tls13_record(&s_hs_k, &s_hs_iv, 0, CONTENT_HANDSHAKE, &ee_msg)?;
            let rec_sf = encrypt_tls13_record(&s_hs_k, &s_hs_iv, 1, CONTENT_HANDSHAKE, &sf_msg)?;

            let mut out = Vec::new();
            out.extend_from_slice(&sh_rec.to_wire());
            out.extend_from_slice(&ccs.to_wire());
            out.extend_from_slice(&rec_ee.to_wire());
            out.extend_from_slice(&rec_sf.to_wire());
            sock.write_all(&out).await?;
            sock.flush().await?;

            tr_ee.extend_from_slice(&sf_msg);
            let h_ch_sf = sha256_bytes(&tr_ee);
            let native = derive_all_native_secrets_z(&z64, &h_ch_sh, &h_ch_sf);
            (
                ClientKeyMaterial::Aes128 {
                    key: native.client_key_0,
                    iv: native.client_iv_0,
                },
                ClientKeyMaterial::Aes128 {
                    key: native.server_key_0,
                    iv: native.server_iv_0,
                },
                (c_hs.to_vec(), h_ch_sf.to_vec()),
            )
        }
        other => bail!("sim upstream unsupported cipher suite 0x{other:04x}"),
    };

    // Read & verify ClientFinished (skipping optional middlebox CCS).
    let cf_rec = loop {
        let Some(rec) = read_tls_record_opt(&mut sock).await? else {
            return Ok(());
        };
        if rec.typ == CONTENT_CHANGE_CIPHER_SPEC {
            continue;
        }
        break rec;
    };
    match cipher_suite {
        CIPHER_TLS_AES_256_GCM_SHA384 => {
            let c_hs: [u8; 48] = c_hs_traffic.0.as_slice().try_into().unwrap();
            let h_sf: [u8; 48] = c_hs_traffic.1.as_slice().try_into().unwrap();
            let (k, iv) = derive_key_iv_256(&c_hs);
            let (ty, pt) = decrypt_tls13_record_256(&k, &iv, 0, &cf_rec)?;
            if ty != CONTENT_HANDSHAKE || pt.len() != 52 || pt[0] != HS_FINISHED {
                bail!("sim upstream: invalid SHA-384 ClientFinished");
            }
            let cf_key: [u8; 48] = hkdf_expand_label_384(&c_hs, b"finished", b"", 48)
                .try_into()
                .unwrap();
            if pt[4..] != hmac_sha384_native(&cf_key, &h_sf)[..] {
                bail!("sim upstream: SHA-384 ClientFinished HMAC mismatch");
            }
        }
        CIPHER_TLS_AES_128_GCM_SHA256 => {
            let c_hs: [u8; 32] = c_hs_traffic.0.as_slice().try_into().unwrap();
            let h_sf: [u8; 32] = c_hs_traffic.1.as_slice().try_into().unwrap();
            let (k, iv) = derive_key_iv(&c_hs);
            let (ty, pt) = decrypt_tls13_record(&k, &iv, 0, &cf_rec)?;
            if ty != CONTENT_HANDSHAKE || pt.len() != 36 || pt[0] != HS_FINISHED {
                bail!("sim upstream: invalid SHA-256 ClientFinished");
            }
            let cf_key: [u8; 32] = hkdf_expand_label(&c_hs, b"finished", b"", 32)
                .try_into()
                .unwrap();
            if pt[4..] != hmac_sha256_native(&cf_key, &h_sf)[..] {
                bail!("sim upstream: SHA-256 ClientFinished HMAC mismatch");
            }
        }
        _ => unreachable!(),
    }

    // Serve keep-alive HTTP/1.1 turns with realistic multi-record chunked SSE streaming!
    let mut c_seq = 0u64;
    let mut s_seq = 0u64;
    let mut turn_num = 0u64;
    let mut plain_buf: Vec<u8> = Vec::new();

    // Send a realistic post-handshake NewSessionTicket on turn 0 to test Verifier NST skipping!
    let mut nst_msg = vec![HS_NEW_SESSION_TICKET, 0, 0, 16];
    nst_msg.extend_from_slice(&[0x42u8; 16]);
    let nst_rec = match &server_key_mat {
        ClientKeyMaterial::Aes256 { key, iv } => {
            encrypt_tls13_record_256(key, iv, s_seq, CONTENT_HANDSHAKE, &nst_msg)?
        }
        ClientKeyMaterial::Aes128 { key, iv } => {
            encrypt_tls13_record(key, iv, s_seq, CONTENT_HANDSHAKE, &nst_msg)?
        }
    };
    s_seq += 1;
    sock.write_all(&nst_rec.to_wire()).await?;
    sock.flush().await?;

    loop {
        // Read decrypted client records until one full HTTP/1.1 request is assembled.
        let (req_head, req_body) = loop {
            if let Some(parsed) = try_consume_http_request(&mut plain_buf)? {
                break parsed;
            }
            let Some(rec) = read_tls_record_opt(&mut sock).await? else {
                return Ok(());
            };
            if rec.typ == CONTENT_CHANGE_CIPHER_SPEC {
                continue;
            }
            let (ty, pt) = match &client_key_mat {
                ClientKeyMaterial::Aes256 { key, iv } => {
                    decrypt_tls13_record_256(key, iv, c_seq, &rec)?
                }
                ClientKeyMaterial::Aes128 { key, iv } => {
                    decrypt_tls13_record(key, iv, c_seq, &rec)?
                }
            };
            c_seq += 1;
            if ty == CONTENT_ALERT {
                return Ok(());
            }
            if ty == CONTENT_APPLICATION_DATA {
                plain_buf.extend_from_slice(&pt);
            }
        };

        // Sanity-check that real secret headers arrived intact after QS-1/QS-2/OLE encryption!
        let head_str = String::from_utf8_lossy(&req_head);
        if !head_str.contains("Authorization: Bearer sk-ant-") {
            bail!("sim upstream: missing decrypted secret Authorization header!");
        }

        turn_num += 1;
        let ev1 = format!(
            "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"msg_sim_{turn_num}\",\"model\":\"claude-opus-4-6\"}}}}\n\n"
        );
        let ev2 = format!(
            "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"delta\":{{\"type\":\"text_delta\",\"text\":\"Attested turn {turn_num} ({} B body) verified with CNSA 2.0 PQ TLS 1.3. \"}}}}\n\n",
            req_body.len()
        );
        let ev3 = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"Zero secrets leaked.\"}}\n\n".to_string();
        let ev4 = "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n".to_string();

        let resp_parts = [
            format!(
                "HTTP/1.1 200 OK\r\n\
                 Content-Type: text/event-stream; charset=utf-8\r\n\
                 Transfer-Encoding: chunked\r\n\
                 Connection: keep-alive\r\n\
                 anthropic-organization-id: {org_id}\r\n\
                 \r\n"
            ),
            format!("{:x}\r\n{ev1}\r\n", ev1.len()),
            format!("{:x}\r\n{ev2}\r\n", ev2.len()),
            format!("{:x}\r\n{ev3}\r\n", ev3.len()),
            format!("{:x}\r\n{ev4}\r\n0\r\n\r\n", ev4.len()),
        ];

        for part in resp_parts {
            let rec = server_key_mat.encrypt_app_record(s_seq, part.as_bytes())?;
            s_seq += 1;
            sock.write_all(&rec.to_wire()).await?;
            sock.flush().await?;
        }
    }
}

fn try_consume_http_request(buf: &mut Vec<u8>) -> Result<Option<(Vec<u8>, Vec<u8>)>> {
    let Some(end_pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") else {
        return Ok(None);
    };
    let head_len = end_pos + 4;
    let head_str = std::str::from_utf8(&buf[..end_pos])?;
    let mut cl = 0usize;
    for line in head_str.split("\r\n").skip(1) {
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            cl = v.trim().parse()?;
        }
    }
    if buf.len() < head_len + cl {
        return Ok(None);
    }
    let head = buf[..head_len].to_vec();
    let body = buf[head_len..head_len + cl].to_vec();
    buf.drain(..head_len + cl);
    Ok(Some((head, body)))
}

fn parse_client_hello_for_sim(ch_hs: &[u8]) -> Result<([u8; 32], u16, Vec<u8>)> {
    if ch_hs.len() < 42 || ch_hs[0] != 1 {
        bail!("sim upstream: invalid ClientHello");
    }
    let b = &ch_hs[4..];
    let mut pos = 2 + 32; // legacy_version + client_random
    let sid_len = b[pos] as usize;
    pos += 1;
    if sid_len != 32 {
        bail!("sim upstream: expected 32-byte session_id");
    }
    let mut sid = [0u8; 32];
    sid.copy_from_slice(&b[pos..pos + 32]);
    pos += 32;

    let cs_len = u16::from_be_bytes([b[pos], b[pos + 1]]) as usize;
    pos += 2;
    let first_cs = u16::from_be_bytes([b[pos], b[pos + 1]]);
    pos += cs_len;

    let comp_len = b[pos] as usize;
    pos += 1 + comp_len;

    let ext_len = u16::from_be_bytes([b[pos], b[pos + 1]]) as usize;
    pos += 2;
    let end = pos + ext_len;

    let mut pq_share: Option<Vec<u8>> = None;
    while pos + 4 <= end {
        let etyp = u16::from_be_bytes([b[pos], b[pos + 1]]);
        let elen = u16::from_be_bytes([b[pos + 2], b[pos + 3]]) as usize;
        pos += 4;
        let edata = &b[pos..pos + elen];
        pos += elen;

        if etyp == 0x0033 && edata.len() >= 2 {
            let mut kpos = 2usize;
            while kpos + 4 <= edata.len() {
                let grp = u16::from_be_bytes([edata[kpos], edata[kpos + 1]]);
                let klen = u16::from_be_bytes([edata[kpos + 2], edata[kpos + 3]]) as usize;
                kpos += 4;
                if grp == GROUP_X25519_MLKEM768 {
                    pq_share = Some(edata[kpos..kpos + klen].to_vec());
                    break;
                }
                kpos += klen;
            }
        }
    }

    let pq_share = pq_share.ok_or_else(|| anyhow!("ClientHello missing X25519MLKEM768 share"))?;
    Ok((sid, first_cs, pq_share))
}

fn build_sim_server_hello(
    server_random: &[u8; 32],
    session_id: &[u8; 32],
    cipher_suite: u16,
    group: u16,
    server_share: &[u8],
) -> Vec<u8> {
    let mut exts = Vec::new();
    // supported_versions (0x002b) = TLS 1.3 (0x0304)
    exts.extend_from_slice(&[0x00, 0x2b, 0x00, 0x02, 0x03, 0x04]);
    // key_share (0x0033)
    let ks_len = 4 + server_share.len();
    exts.extend_from_slice(&0x0033u16.to_be_bytes());
    exts.extend_from_slice(&(ks_len as u16).to_be_bytes());
    exts.extend_from_slice(&group.to_be_bytes());
    exts.extend_from_slice(&(server_share.len() as u16).to_be_bytes());
    exts.extend_from_slice(server_share);

    let mut body = Vec::new();
    body.extend_from_slice(&[0x03, 0x03]);
    body.extend_from_slice(server_random);
    body.push(32);
    body.extend_from_slice(session_id);
    body.extend_from_slice(&cipher_suite.to_be_bytes());
    body.push(0x00);
    body.extend_from_slice(&(exts.len() as u16).to_be_bytes());
    body.extend_from_slice(&exts);

    let blen = body.len();
    let mut hs = Vec::with_capacity(4 + blen);
    hs.push(HS_SERVER_HELLO);
    hs.push(((blen >> 16) & 0xff) as u8);
    hs.push(((blen >> 8) & 0xff) as u8);
    hs.push((blen & 0xff) as u8);
    hs.extend_from_slice(&body);
    hs
}

fn build_sim_encrypted_extensions_http11() -> Vec<u8> {
    // ALPN extension selecting "http/1.1"
    let proto = b"http/1.1";
    let mut alpn_data = Vec::new();
    alpn_data.extend_from_slice(&((1 + proto.len()) as u16).to_be_bytes());
    alpn_data.push(proto.len() as u8);
    alpn_data.extend_from_slice(proto);

    let mut exts = Vec::new();
    exts.extend_from_slice(&0x0010u16.to_be_bytes());
    exts.extend_from_slice(&(alpn_data.len() as u16).to_be_bytes());
    exts.extend_from_slice(&alpn_data);

    let mut body = Vec::new();
    body.extend_from_slice(&(exts.len() as u16).to_be_bytes());
    body.extend_from_slice(&exts);

    let blen = body.len();
    let mut hs = Vec::with_capacity(4 + blen);
    hs.push(HS_ENCRYPTED_EXTENSIONS);
    hs.push(((blen >> 16) & 0xff) as u8);
    hs.push(((blen >> 8) & 0xff) as u8);
    hs.push((blen & 0xff) as u8);
    hs.extend_from_slice(&body);
    hs
}

// ============================================================================
// 11. Local Relay HTTP Request Inspection Helpers
// ============================================================================

/// Returns `true` if the local client explicitly sent `Connection: close` in `raw_head`.
pub fn local_request_wants_close(raw_head: &[u8]) -> bool {
    let text = String::from_utf8_lossy(raw_head);
    for line in text.split("\r\n").skip(1) {
        if let Some((name, val)) = line.split_once(':')
            && name.trim().eq_ignore_ascii_case("connection")
        {
            if val
                .split(',')
                .any(|tok| tok.trim().eq_ignore_ascii_case("close"))
            {
                return true;
            }
        }
    }
    false
}

/// Returns `true` if the local client sent an `Upgrade:` header (e.g. WebSocket).
pub fn local_request_has_upgrade(raw_head: &[u8]) -> bool {
    let text = String::from_utf8_lossy(raw_head);
    for line in text.split("\r\n").skip(1) {
        if let Some((name, _)) = line.split_once(':')
            && name.trim().eq_ignore_ascii_case("upgrade")
        {
            return true;
        }
    }
    false
}

/// Extracts the request target path (2nd space-separated token on line 1) from `raw_head`.
pub fn local_request_path(raw_head: &[u8]) -> String {
    let text = String::from_utf8_lossy(raw_head);
    text.split("\r\n")
        .next()
        .and_then(|line| line.split(' ').nth(1))
        .unwrap_or("")
        .to_string()
}

/// Derives the companion public key file path next to `--key-file`:
/// e.g. `verifier.pqkey.json` -> `verifier.pqpub.json`.
pub fn pubkey_path_for_keyfile(key_file: &Path) -> PathBuf {
    let file_name = key_file
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "verifier.pqkey.json".to_string());
    let pub_name = if let Some(stem) = file_name.strip_suffix(".pqkey.json") {
        format!("{stem}.pqpub.json")
    } else if let Some(stem) = file_name.strip_suffix(".json") {
        format!("{stem}.pqpub.json")
    } else {
        format!("{file_name}.pqpub.json")
    };
    key_file.with_file_name(pub_name)
}

/// Helper re-export for local HTTP/1.1 keep-alive serving in `main.rs`.
pub async fn read_local_http_request<R: AsyncRead + Unpin>(
    r: &mut R,
) -> Result<Option<(Vec<u8>, Vec<u8>)>> {
    read_http_request(r).await
}

// ============================================================================
// 12. Protocol Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_roundtrip_edge_cases() {
        for sample in [
            b"".as_slice(),
            b"f",
            b"fo",
            b"foo",
            b"foob",
            b"fooba",
            b"foobar",
            &[0u8, 1, 2, 253, 254, 255],
        ] {
            let enc = base64_encode(sample);
            let dec = base64_decode(&enc).unwrap();
            assert_eq!(dec.as_slice(), sample);
        }
        assert!(base64_decode("abc").is_err());
        assert!(base64_decode("ab$d").is_err());
    }

    #[test]
    fn verifier_record0_validation_accepts_valid_and_rejects_smuggling() {
        let body = br#"{"model":"claude-opus-4-6","messages":[{"role":"user","content":"hi"}]}"#;
        let head = format!(
            "POST /v1/messages HTTP/1.1\r\n\
             Host: localhost:8443\r\n\
             Authorization: Bearer sk-ant-secret-token-123456\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             \r\n",
            body.len()
        );
        let split =
            parse_and_split_http_request(head.as_bytes(), body.to_vec(), "api.anthropic.com")
                .unwrap();

        let validated = verifier_validate_record0_layout(
            &split.record0_layout,
            "api.anthropic.com",
            body.len(),
        )
        .unwrap();
        assert_eq!(validated.request_line, "POST /v1/messages HTTP/1.1");
        assert_eq!(validated.method, "POST");
        assert_eq!(validated.secret_header_names, vec!["authorization"]);

        // Wrong host must be rejected.
        assert!(
            verifier_validate_record0_layout(&split.record0_layout, "api.openai.com", body.len())
                .is_err()
        );

        // Mismatched body length must be rejected.
        assert!(
            verifier_validate_record0_layout(
                &split.record0_layout,
                "api.anthropic.com",
                body.len() + 1
            )
            .is_err()
        );

        // Masked header rendering must contain ZERO secret bytes and clean length-free redaction marker.
        let masked = render_masked_headers(&split.record0_layout);
        assert!(masked.contains("Authorization: Bearer <REDACTED>"));
        assert!(!masked.contains("<REDACTED "));
        assert!(!masked.contains("sk-ant-secret-token-123456"));
    }

    #[test]
    fn pubkey_path_derivation() {
        assert_eq!(
            pubkey_path_for_keyfile(Path::new("/tmp/verifier.pqkey.json")),
            PathBuf::from("/tmp/verifier.pqpub.json")
        );
        assert_eq!(
            pubkey_path_for_keyfile(Path::new("verifier.pqkey.json")),
            PathBuf::from("verifier.pqpub.json")
        );
    }

    /// [C-1] Regression test: after `AbortTurn`, Verifier MUST permanently seal `conn_id`
    /// against any subsequent `StartTurn` (eliminating session reuse / receipt forgery),
    /// while still permitting `CloseConnection` to reveal signed `Z` for close-time audit.
    #[tokio::test]
    async fn adversarial_abort_turn_cannot_reuse_session_for_receipt_forgery() -> Result<()> {
        let host = "api.anthropic.com";
        let keypair = Arc::new(PqDualKeypair::generate()?);
        let verifier_vk = keypair.verifying_key();

        let upstream_listener = TcpListener::bind("127.0.0.1:0").await?;
        let upstream_addr = upstream_listener.local_addr()?;
        let upstream_task = tokio::spawn(async move {
            if let Ok((sock, _)) = upstream_listener.accept().await {
                let _ = serve_simulated_tls13_upstream(sock).await;
            }
        });

        let verifier_listener = TcpListener::bind("127.0.0.1:0").await?;
        let verifier_addr = verifier_listener.local_addr()?;
        let kp_clone = keypair.clone();
        let verifier_task = tokio::spawn(async move {
            if let Ok((sock, _)) = verifier_listener.accept().await {
                let mut vcfg = VerifierConfig::production(false);
                vcfg.allow_local_sim_no_webpki = true;
                let _ = run_verifier_connection(sock, kp_clone, vcfg).await;
            }
        });

        // Raw client over PQ transport + tlsn_mux so we can drive an adversarial AbortTurn -> StartTurn sequence.
        let v_sock = TcpStream::connect(verifier_addr).await?;
        v_sock.set_nodelay(true)?;
        let pq_stream = client_connect_pq_authenticated(v_sock, Some(&verifier_vk)).await?;
        let (mux_handle, mux_driver) = spawn_mux(pq_stream)?;
        let mut ctrl = mux_handle.new_stream(b"ctrl")?;
        let mpz_session = build_mpz_session(mux_handle.clone());
        let ferret = DualFerretClient::new();

        send_ctrl(
            &mut ctrl,
            &ClientMsg::DaemonHello {
                protocol_version: DAEMON_PROTOCOL_VERSION,
            },
        )
        .await?;
        assert!(matches!(
            recv_ctrl::<_, ServerMsg>(&mut ctrl).await?,
            ServerMsg::DaemonHello { .. }
        ));

        let conn_id = 1u64;
        send_ctrl(
            &mut ctrl,
            &ClientMsg::OpenConnection {
                conn_id,
                host: host.to_string(),
                prefer_cnsa2: true,
            },
        )
        .await?;
        let (pq_share, x25519_pub) = match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
            ServerMsg::KeyShares {
                x25519_mlkem768_share,
                x25519_pub,
                ..
            } => (x25519_mlkem768_share, x25519_pub),
            other => bail!("expected KeyShares, got {other:?}"),
        };

        let mut upstream = TcpStream::connect(upstream_addr).await?;
        upstream.set_nodelay(true)?;
        let mut client_random = [0u8; 32];
        let mut session_id = [0u8; 32];
        fill_os_random(&mut client_random)?;
        fill_os_random(&mut session_id)?;
        let (ch_hs, ch_wire) = build_client_hello_pq_cnsa2(
            host,
            &client_random,
            &session_id,
            &pq_share,
            &x25519_pub,
            &[b"http/1.1"],
            true,
        );
        upstream.write_all(&ch_wire).await?;
        upstream.flush().await?;
        let sh_hs = read_server_hello_hs(&mut upstream).await?;

        send_ctrl(
            &mut ctrl,
            &ClientMsg::ServerHello {
                conn_id,
                ch_hs: ch_hs.clone(),
                sh_hs: sh_hs.clone(),
            },
        )
        .await?;
        let (cipher_suite, s_hs_traffic) = match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
            ServerMsg::ServerHandshakeKey {
                cipher_suite,
                s_hs_traffic,
                ..
            } => (cipher_suite, s_hs_traffic),
            other => bail!("expected ServerHandshakeKey, got {other:?}"),
        };
        assert_eq!(cipher_suite, CIPHER_TLS_AES_256_GCM_SHA384);

        let enc_hs_records =
            read_encrypted_server_handshake_flight(&mut upstream, cipher_suite, &s_hs_traffic)
                .await?;
        let s_hs_arr: [u8; 48] = s_hs_traffic.as_slice().try_into()?;
        let mut ch_sh = Vec::with_capacity(ch_hs.len() + sh_hs.len());
        ch_sh.extend_from_slice(&ch_hs);
        ch_sh.extend_from_slice(&sh_hs);
        let h_ch_sh = sha384_bytes(&ch_sh);
        let (h_ch_sf, _) =
            verify_server_handshake_local_sim_384(&ch_hs, &sh_hs, &enc_hs_records, &s_hs_arr)?;
        let hs_params = HandshakeParams::Sha384 {
            h_ch_sh,
            h_ch_sf,
            expected_s_hs_traffic: s_hs_arr,
        };

        send_ctrl(
            &mut ctrl,
            &ClientMsg::ServerHandshakeFlight {
                conn_id,
                enc_hs_records,
            },
        )
        .await?;
        let (z_len, cf_rec) = match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
            ServerMsg::HandshakeReady {
                z_len,
                client_finished_record,
                ..
            } => (z_len, client_finished_record),
            other => bail!("expected HandshakeReady, got {other:?}"),
        };

        send_ctrl(&mut ctrl, &ClientMsg::BeginQs1Init { conn_id }).await?;
        assert!(matches!(
            recv_ctrl::<_, ServerMsg>(&mut ctrl).await?,
            ServerMsg::Qs1InitReady { conn_id: 1 }
        ));

        let mut qs1_ctx = mpz_session.new_context()?;
        let mut qs1_state =
            Qs1ClientState::init_connection_with_suite(&mut qs1_ctx, &ferret, z_len, &hs_params)
                .await?;

        let ccs = RawRecord {
            typ: CONTENT_CHANGE_CIPHER_SPEC,
            version: [0x03, 0x03],
            payload: vec![0x01],
        };
        upstream.write_all(&ccs.to_wire()).await?;
        upstream.write_all(&cf_rec.to_wire()).await?;
        upstream.flush().await?;

        let body = br#"{"model":"claude-opus-4-6","messages":[{"role":"user","content":"turn 1"}]}"#;
        let head = format!(
            "POST /v1/messages HTTP/1.1\r\n\
             Host: 127.0.0.1:8443\r\n\
             Authorization: Bearer sk-ant-adversarial-test-secret-0001\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             \r\n",
            body.len()
        );
        let split = parse_and_split_http_request(head.as_bytes(), body.to_vec(), host)?;

        // Turn 1: prove Record 0 + receive BodyRecords, then immediately AbortTurn!
        let mut p_nonce = [0u8; 32];
        fill_os_random(&mut p_nonce)?;
        send_ctrl(
            &mut ctrl,
            &ClientMsg::StartTurn {
                conn_id,
                turn_id: 1,
                layout: split.record0_layout.clone(),
                body_delta: encode_body_delta(None, &split.body),
                strict_body_zk: false,
                commit_before_decrypt: false,
                task_id: None,
                jwt_nullifier_spec: None,
                p_nonce,
            },
        )
        .await?;
        let (rec0_seq, v_nonce) = match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
            ServerMsg::TurnReady {
                record0_seq,
                v_nonce,
                ..
            } => (record0_seq, v_nonce),
            other => bail!("expected TurnReady, got {other:?}"),
        };
        let sid = derive_joint_turn_sid(
            conn_id,
            1,
            rec0_seq,
            &split.record0_layout.masked_inner_plaintext,
            &p_nonce,
            &v_nonce,
        );
        let _rec0 = qs1_state
            .verify_record0(
                &mut qs1_ctx,
                rec0_seq,
                &split.record0_layout,
                &split.secret_bytes,
                sid,
            )
            .await?;
        assert!(matches!(
            recv_ctrl::<_, ServerMsg>(&mut ctrl).await?,
            ServerMsg::BodyRecords { .. }
        ));

        send_ctrl(
            &mut ctrl,
            &ClientMsg::AbortTurn {
                conn_id,
                turn_id: 1,
                reason: "adversarial abort after proving record0".into(),
            },
        )
        .await?;
        assert!(matches!(
            recv_ctrl::<_, ServerMsg>(&mut ctrl).await?,
            ServerMsg::Ack
        ));

        // ATTACK [C-1]: Attempt to start Turn 2 on the SAME aborted conn_id!
        fill_os_random(&mut p_nonce)?;
        send_ctrl(
            &mut ctrl,
            &ClientMsg::StartTurn {
                conn_id,
                turn_id: 2,
                layout: split.record0_layout.clone(),
                body_delta: encode_body_delta(Some(&split.body), &split.body),
                strict_body_zk: false,
                commit_before_decrypt: false,
                task_id: None,
                jwt_nullifier_spec: None,
                p_nonce,
            },
        )
        .await?;
        match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
            ServerMsg::Error {
                conn_id: Some(1),
                message,
            } => {
                assert!(
                    message.contains("closed for further turns"),
                    "unexpected rejection message: {message}"
                );
            }
            other => bail!("C-1 VULNERABILITY: expected Error rejecting StartTurn after AbortTurn, got {other:?}"),
        }

        // Verify CloseConnection still reveals ML-DSA-87 signed Z bound to s_hs_traffic.
        drop(upstream);
        drop(qs1_state);
        drop(qs1_ctx);
        send_ctrl(&mut ctrl, &ClientMsg::CloseConnection { conn_id }).await?;
        match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
            ServerMsg::ConnectionClosed {
                conn_id: 1,
                cipher_suite: cs,
                z,
                close_sig_mldsa87,
            } => {
                assert_eq!(cs, CIPHER_TLS_AES_256_GCM_SHA384);
                let close_msg = close_audit_signing_msg(conn_id, cs, &z);
                verifier_vk.verify_fast_mldsa87(
                    CLOSE_AUDIT_SIG_CTX,
                    &close_msg,
                    &close_sig_mldsa87,
                )?;
                let native = derive_all_native_secrets_384(&z, &h_ch_sh, &h_ch_sf);
                assert_eq!(native.s_hs_traffic.as_slice(), s_hs_traffic.as_slice());
            }
            other => bail!("expected signed ConnectionClosed, got {other:?}"),
        }

        send_ctrl(&mut ctrl, &ClientMsg::Shutdown).await?;
        let _ = recv_ctrl::<_, ServerMsg>(&mut ctrl).await;
        let _ = ctrl.close().await;
        mux_driver.close().await;
        let _ = verifier_task.await;
        upstream_task.abort();
        Ok(())
    }

    async fn serve_simulated_tls13_until_eof_upstream(
        mut sock: TcpStream,
        send_close_notify: bool,
    ) -> Result<()> {
        sock.set_nodelay(true)?;
        let ch_rec = read_tls_record_opt(&mut sock)
            .await?
            .ok_or_else(|| anyhow!("until-eof sim: EOF before ClientHello"))?;
        let ch_hs = ch_rec.payload;
        let (session_id, cipher_suite, pq_client_share) = parse_client_hello_for_sim(&ch_hs)?;
        let (server_pq_share, z64) = encapsulate_x25519_mlkem768_for_test(&pq_client_share)?;
        let mut server_random = [0u8; 32];
        fill_os_random(&mut server_random)?;

        let sh_hs = build_sim_server_hello(
            &server_random,
            &session_id,
            cipher_suite,
            GROUP_X25519_MLKEM768,
            &server_pq_share,
        );
        let sh_rec = RawRecord {
            typ: CONTENT_HANDSHAKE,
            version: [0x03, 0x03],
            payload: sh_hs.clone(),
        };
        let ccs = RawRecord {
            typ: CONTENT_CHANGE_CIPHER_SPEC,
            version: [0x03, 0x03],
            payload: vec![0x01],
        };
        let ee_msg = build_sim_encrypted_extensions_http11();

        let mut ch_sh = Vec::with_capacity(ch_hs.len() + sh_hs.len());
        ch_sh.extend_from_slice(&ch_hs);
        ch_sh.extend_from_slice(&sh_hs);
        let h_ch_sh = sha384_bytes(&ch_sh);
        let (_, _, s_hs) = derive_handshake_secrets_384(&z64, &h_ch_sh);
        let (s_hs_k, s_hs_iv) = derive_key_iv_256(&s_hs);

        let mut tr_ee = ch_sh.clone();
        tr_ee.extend_from_slice(&ee_msg);
        let th_ee = sha384_bytes(&tr_ee);
        let sf_key: [u8; 48] = hkdf_expand_label_384(&s_hs, b"finished", b"", 48)
            .try_into()
            .unwrap();
        let sf_vd = hmac_sha384_native(&sf_key, &th_ee);
        let mut sf_msg = Vec::with_capacity(52);
        sf_msg.push(HS_FINISHED);
        sf_msg.extend_from_slice(&[0, 0, 48]);
        sf_msg.extend_from_slice(&sf_vd);

        let rec_ee = encrypt_tls13_record_256(&s_hs_k, &s_hs_iv, 0, CONTENT_HANDSHAKE, &ee_msg)?;
        let rec_sf = encrypt_tls13_record_256(&s_hs_k, &s_hs_iv, 1, CONTENT_HANDSHAKE, &sf_msg)?;
        let mut out = Vec::new();
        out.extend_from_slice(&sh_rec.to_wire());
        out.extend_from_slice(&ccs.to_wire());
        out.extend_from_slice(&rec_ee.to_wire());
        out.extend_from_slice(&rec_sf.to_wire());
        sock.write_all(&out).await?;
        sock.flush().await?;

        tr_ee.extend_from_slice(&sf_msg);
        let h_ch_sf = sha384_bytes(&tr_ee);
        let native = derive_all_native_secrets_384(&z64, &h_ch_sh, &h_ch_sf);

        // Drain ClientFinished (skipping CCS).
        loop {
            let Some(rec) = read_tls_record_opt(&mut sock).await? else {
                return Ok(());
            };
            if rec.typ != CONTENT_CHANGE_CIPHER_SPEC {
                break;
            }
        }

        // Read Record 0 (GET request with no body).
        let _req_rec = read_tls_record_opt(&mut sock).await?;

        // Send HTTP/1.1 UntilEof response (no Content-Length, no Transfer-Encoding).
        let resp = b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\nPARTIAL-TRUNCATED-BODY";
        let resp_rec = encrypt_tls13_record_256(
            &native.server_key_0,
            &native.server_iv_0,
            0,
            CONTENT_APPLICATION_DATA,
            resp,
        )?;
        sock.write_all(&resp_rec.to_wire()).await?;
        if send_close_notify {
            let alert_rec = encrypt_tls13_record_256(
                &native.server_key_0,
                &native.server_iv_0,
                1,
                CONTENT_ALERT,
                &[1u8, 0u8],
            )?;
            sock.write_all(&alert_rec.to_wire()).await?;
        }
        sock.flush().await?;
        let _ = sock.shutdown().await;
        Ok(())
    }

    /// [C-7] Regression test: unauthenticated TCP `ServerEof` MUST be rejected even on
    /// `UntilEof` HTTP responses; ONLY a TLS-authenticated `close_notify` alert `[1, 0]`
    /// may complete an `UntilEof` response.
    #[tokio::test]
    async fn adversarial_unauthenticated_server_eof_rejected_on_until_eof() -> Result<()> {
        let host = "api.anthropic.com";
        let req_head = b"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:8443\r\nAuthorization: Bearer sk-ant-until-eof-secret\r\n\r\n";
        let split = parse_and_split_http_request(req_head, Vec::new(), host)?;

        // Case 1: Unauthenticated TCP close (NO close_notify) MUST be rejected!
        {
            let keypair = Arc::new(PqDualKeypair::generate()?);
            let vk = keypair.verifying_key();

            let up_listener = TcpListener::bind("127.0.0.1:0").await?;
            let up_addr = up_listener.local_addr()?;
            let up_task = tokio::spawn(async move {
                if let Ok((sock, _)) = up_listener.accept().await {
                    let _ = serve_simulated_tls13_until_eof_upstream(sock, false).await;
                }
            });

            let v_listener = TcpListener::bind("127.0.0.1:0").await?;
            let v_addr = v_listener.local_addr()?;
            let kp = keypair.clone();
            let v_task = tokio::spawn(async move {
                if let Ok((sock, _)) = v_listener.accept().await {
                    let mut vcfg = VerifierConfig::production(false);
                    vcfg.allow_local_sim_no_webpki = true;
                    let _ = run_verifier_connection(sock, kp, vcfg).await;
                }
            });

            let daemon = RelayDaemon::connect(RelayConfig {
                verifier_addr: v_addr,
                verifier_pubkey: Some(vk),
                upstream_host: host.to_string(),
                upstream_port: 443,
                upstream_dial_override: Some(up_addr),
                prefer_cnsa2: true,
                strict_body_zk: false,
                keep_alive: false,
                audit_out_dir: None,
                skip_webpki_for_sim: true,
                task_id: None,
                commit_before_decrypt: false,
            })
            .await?;

            let mut sink = Vec::new();
            let err = daemon
                .execute_turn(&split, &mut sink)
                .await
                .expect_err("unauthenticated ServerEof on UntilEof MUST fail");
            let msg = format!("{err:#}");
            assert!(
                msg.contains("close_notify") || msg.contains("EOF"),
                "expected truncation/close_notify error, got: {msg}"
            );

            let _ = daemon.shutdown_and_audit(None).await;
            let _ = v_task.await;
            up_task.abort();
        }

        // Case 2: Authenticated TLS `close_notify` `[1, 0]` MUST succeed!
        {
            let keypair = Arc::new(PqDualKeypair::generate()?);
            let vk = keypair.verifying_key();

            let up_listener = TcpListener::bind("127.0.0.1:0").await?;
            let up_addr = up_listener.local_addr()?;
            let up_task = tokio::spawn(async move {
                if let Ok((sock, _)) = up_listener.accept().await {
                    let _ = serve_simulated_tls13_until_eof_upstream(sock, true).await;
                }
            });

            let v_listener = TcpListener::bind("127.0.0.1:0").await?;
            let v_addr = v_listener.local_addr()?;
            let kp = keypair.clone();
            let v_task = tokio::spawn(async move {
                if let Ok((sock, _)) = v_listener.accept().await {
                    let mut vcfg = VerifierConfig::production(false);
                    vcfg.allow_local_sim_no_webpki = true;
                    let _ = run_verifier_connection(sock, kp, vcfg).await;
                }
            });

            let daemon = RelayDaemon::connect(RelayConfig {
                verifier_addr: v_addr,
                verifier_pubkey: Some(vk.clone()),
                upstream_host: host.to_string(),
                upstream_port: 443,
                upstream_dial_override: Some(up_addr),
                prefer_cnsa2: true,
                strict_body_zk: false,
                keep_alive: false,
                audit_out_dir: None,
                skip_webpki_for_sim: true,
                task_id: None,
                commit_before_decrypt: false,
            })
            .await?;

            let mut sink = Vec::new();
            let res = daemon.execute_turn(&split, &mut sink).await?;
            let verified = res.signed_receipt.verify(Some(&vk))?;
            assert_eq!(verified.response_body, b"PARTIAL-TRUNCATED-BODY");

            let _ = daemon.shutdown_and_audit(None).await?;
            let _ = v_task.await;
            up_task.abort();
        }

        Ok(())
    }

    fn make_synthetic_signed_receipt(
        keypair: &PqDualKeypair,
        conn_id: u64,
        turn_index: u64,
        timestamp_utc: &str,
        req_json: &Value,
        resp_text: &str,
    ) -> Result<SignedReceipt> {
        let req_bytes = serde_json::to_vec(req_json)?;
        let resp_json = serde_json::json!({
            "content": [{ "type": "text", "text": resp_text }]
        });
        let resp_bytes = serde_json::to_vec(&resp_json)?;
        let req_zstd = zstd::encode_all(req_bytes.as_slice(), 3)?;
        let resp_zstd = zstd::encode_all(resp_bytes.as_slice(), 3)?;

        let payload = NoldorReceipt {
            protocol: RECEIPT_PROTOCOL_ID.to_string(),
            timestamp_utc: timestamp_utc.to_string(),
            host: "api.anthropic.com".to_string(),
            tls_version: "TLS 1.3".to_string(),
            cipher_suite: "TLS_AES_256_GCM_SHA384".to_string(),
            key_exchange_group: "X25519MLKEM768".to_string(),
            base_ot: "ML-KEM-1024+ChouOrlandi".to_string(),
            signature_scheme: "ML-DSA-87+SLH-DSA-SHA2-256f".to_string(),
            request_line: "POST /v1/messages HTTP/1.1".to_string(),
            request_headers_masked: "POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\n\r\n"
                .to_string(),
            record0_masked_sha384: hex::encode(sha384_bytes(b"masked")),
            secret_header_names: vec!["authorization".to_string()],
            request_body_sha384: hex::encode(sha384_bytes(&req_bytes)),
            request_body_bytes: req_bytes.len(),
            request_model: Some("claude-opus-4-6".to_string()),
            request_prompt_preview: "prompt".to_string(),
            request_body_encoding: "identity".to_string(),
            request_body_zstd_b64: base64_encode(&req_zstd),
            body_commit_sha384: hex::encode(sha384_bytes(b"commit")),
            strict_body_zk: false,
            response_status: "HTTP/1.1 200 OK".to_string(),
            response_status_code: 200,
            response_headers_redacted: vec![("content-type".into(), "application/json".into())],
            response_body_sha384: hex::encode(sha384_bytes(&resp_bytes)),
            response_body_bytes: resp_bytes.len(),
            response_model: Some("claude-opus-4-6".to_string()),
            response_text_preview: resp_text.to_string(),
            response_body_zstd_b64: base64_encode(&resp_zstd),
            server_cert_leaf_sha384: hex::encode(sha384_bytes(b"leaf")),
            turn_index,
            conn_id,
            reused_tls_connection: turn_index > 1,
            task_id: None,
            account_nullifier_sha384: None,
            nullifier_source: None,
            commit_before_decrypt: false,
            request_reasoning_effort: None,
            response_reasoning_effort: None,
            noldor_version: Some(crate::VERSION.to_string()),
        };
        SignedReceipt::sign(payload, keypair)
    }

    /// [H-6] Regression test: `verify_receipt_chain` MUST reject duplicate receipts,
    /// non-increasing turn indices on the same `conn_id`, decreasing timestamps,
    /// mutated `system`/`instructions`/`tools`, and mismatched assistant continuity.
    #[test]
    fn adversarial_duplicate_receipt_chain_rejected() -> Result<()> {
        let kp = PqDualKeypair::generate()?;
        let vk = kp.verifying_key();

        let req1 = serde_json::json!({
            "model": "claude-opus-4-6",
            "system": "System prompt A",
            "messages": [
                { "role": "user", "content": "Hello" }
            ]
        });
        let req2 = serde_json::json!({
            "model": "claude-opus-4-6",
            "system": "System prompt A",
            "messages": [
                { "role": "user", "content": "Hello" },
                { "role": "assistant", "content": "Attested answer one." },
                { "role": "user", "content": "Follow-up" }
            ]
        });

        let r1 = make_synthetic_signed_receipt(
            &kp,
            1,
            1,
            "2026-12-08T10:00:00Z",
            &req1,
            "Attested answer one.",
        )?;
        let r2 = make_synthetic_signed_receipt(
            &kp,
            1,
            2,
            "2026-12-08T10:00:05Z",
            &req2,
            "Attested answer two.",
        )?;

        // 1. Honest chain passes ALL checks.
        let ok_rep = verify_receipt_chain(&[r1.clone(), r2.clone()], Some(&vk))?;
        assert!(ok_rep.chain_verified);
        assert!(ok_rep.links[0].turn_order_ok);
        assert!(ok_rep.links[0].timestamp_order_ok);
        assert!(ok_rep.links[0].context_consistent);
        assert!(ok_rep.links[0].assistant_turn_matched);

        // 2. Duplicate receipt [r1, r1] MUST be rejected!
        assert!(
            verify_receipt_chain(&[r1.clone(), r1.clone()], Some(&vk)).is_err(),
            "duplicate receipt chain MUST be rejected"
        );

        // 3. Reversed/non-increasing turn_index on same conn_id MUST fail chain_verified!
        let r_high = make_synthetic_signed_receipt(
            &kp,
            1,
            5,
            "2026-12-08T10:00:00Z",
            &req1,
            "Attested answer one.",
        )?;
        let r_low = make_synthetic_signed_receipt(
            &kp,
            1,
            3,
            "2026-12-08T10:00:05Z",
            &req2,
            "Attested answer two.",
        )?;
        let rev_rep = verify_receipt_chain(&[r_high, r_low], Some(&vk))?;
        assert!(!rev_rep.chain_verified);
        assert!(!rev_rep.links[0].turn_order_ok);

        // 4. Decreasing timestamp MUST fail chain_verified!
        let r2_earlier = make_synthetic_signed_receipt(
            &kp,
            1,
            2,
            "2026-12-08T09:59:59Z",
            &req2,
            "Attested answer two.",
        )?;
        let ts_rep = verify_receipt_chain(&[r1.clone(), r2_earlier], Some(&vk))?;
        assert!(!ts_rep.chain_verified);
        assert!(!ts_rep.links[0].timestamp_order_ok);

        // 5. Mutated `system` prompt MUST fail context_consistent!
        let req2_bad_sys = serde_json::json!({
            "model": "claude-opus-4-6",
            "system": "INJECTED SYSTEM PROMPT",
            "messages": [
                { "role": "user", "content": "Hello" },
                { "role": "assistant", "content": "Attested answer one." },
                { "role": "user", "content": "Follow-up" }
            ]
        });
        let r2_bad_sys = make_synthetic_signed_receipt(
            &kp,
            1,
            2,
            "2026-12-08T10:00:05Z",
            &req2_bad_sys,
            "Attested answer two.",
        )?;
        let sys_rep = verify_receipt_chain(&[r1.clone(), r2_bad_sys], Some(&vk))?;
        assert!(!sys_rep.chain_verified);
        assert!(!sys_rep.links[0].context_consistent);

        // 6. Forged assistant message in Turn 2 MUST fail assistant_turn_matched!
        let req2_bad_asst = serde_json::json!({
            "model": "claude-opus-4-6",
            "system": "System prompt A",
            "messages": [
                { "role": "user", "content": "Hello" },
                { "role": "assistant", "content": "FORGED ASSISTANT REPLY." },
                { "role": "user", "content": "Follow-up" }
            ]
        });
        let r2_bad_asst = make_synthetic_signed_receipt(
            &kp,
            1,
            2,
            "2026-12-08T10:00:05Z",
            &req2_bad_asst,
            "Attested answer two.",
        )?;
        let asst_rep = verify_receipt_chain(&[r1, r2_bad_asst], Some(&vk))?;
        assert!(!asst_rep.chain_verified);
        assert!(!asst_rep.links[0].assistant_turn_matched);

        Ok(())
    }

    #[tokio::test]
    async fn end_to_end_self_bench_two_turns_cnsa2() -> Result<()> {
        let report = run_self_bench(SelfBenchConfig {
            turns: 2,
            prefer_aes128: false,
            strict_body_zk: false,
            keep_alive: true,
            prewarm: false,
        })
        .await?;

        assert_eq!(report.turns_completed, 2);
        assert_eq!(report.cipher_suite, "TLS_AES_256_GCM_SHA384");
        assert_eq!(report.key_exchange_group, "X25519MLKEM768");
        assert!(report.chain_verified);
        assert!(report.anti_body_tamper_ok);
        assert!(!report.turns[0].reused_tls_connection);
        assert!(report.turns[1].reused_tls_connection);
        assert!(report.turns[1].reused_ferret_pool);
        assert_eq!(report.turns[1].wire.handshake_up_bytes, 0);
        assert_eq!(report.turns[1].wire.ferret_cold_up_bytes, 0);
        assert_eq!(report.turns[0].secret_leaks, 0);
        assert_eq!(report.turns[1].secret_leaks, 0);
        Ok(())
    }

    fn base64url_encode_no_pad(input: &[u8]) -> String {
        base64_encode(input)
            .replace('+', "-")
            .replace('/', "_")
            .trim_end_matches('=')
            .to_string()
    }

    fn make_test_chatgpt_jwt(
        user_id: &str,
        account_id: &str,
        jti: &str,
        sig_tag: &str,
    ) -> String {
        let header = br#"{"alg":"RS256","typ":"JWT"}"#;
        let payload = format!(
            r#"{{"https://api.openai.com/auth":{{"chatgpt_user_id":"{user_id}","chatgpt_account_id":"{account_id}"}},"jti":"{jti}","sub":"auth0|{user_id}"}}"#
        );
        let sig = format!("test-signature-{sig_tag}-0123456789abcdef");
        format!(
            "{}.{}.{}",
            base64url_encode_no_pad(header),
            base64url_encode_no_pad(payload.as_bytes()),
            base64url_encode_no_pad(sig.as_bytes()),
        )
    }

    async fn serve_simulated_tls13_ws_upstream(mut sock: TcpStream) -> Result<()> {
        use crate::ws::compute_ws_accept_key;

        sock.set_nodelay(true)?;
        let ch_rec = read_tls_record_opt(&mut sock)
            .await?
            .ok_or_else(|| anyhow!("sim ws upstream: EOF before ClientHello"))?;
        if ch_rec.typ != CONTENT_HANDSHAKE {
            bail!("sim ws upstream: expected ClientHello handshake record");
        }
        let ch_hs = ch_rec.payload;
        let (session_id, cipher_suite, pq_client_share) = parse_client_hello_for_sim(&ch_hs)?;
        if cipher_suite != CIPHER_TLS_AES_256_GCM_SHA384 {
            bail!("sim ws upstream: expected TLS_AES_256_GCM_SHA384");
        }

        let (server_pq_share, z64) = encapsulate_x25519_mlkem768_for_test(&pq_client_share)?;
        let mut server_random = [0u8; 32];
        fill_os_random(&mut server_random)?;

        let sh_hs = build_sim_server_hello(
            &server_random,
            &session_id,
            cipher_suite,
            GROUP_X25519_MLKEM768,
            &server_pq_share,
        );
        let sh_rec = RawRecord {
            typ: CONTENT_HANDSHAKE,
            version: [0x03, 0x03],
            payload: sh_hs.clone(),
        };
        let ccs = RawRecord {
            typ: CONTENT_CHANGE_CIPHER_SPEC,
            version: [0x03, 0x03],
            payload: vec![0x01],
        };
        let ee_msg = build_sim_encrypted_extensions_http11();

        let mut ch_sh = Vec::with_capacity(ch_hs.len() + sh_hs.len());
        ch_sh.extend_from_slice(&ch_hs);
        ch_sh.extend_from_slice(&sh_hs);
        let h_ch_sh = sha384_bytes(&ch_sh);
        let (_, c_hs, s_hs) = derive_handshake_secrets_384(&z64, &h_ch_sh);
        let (s_hs_k, s_hs_iv) = derive_key_iv_256(&s_hs);

        let mut tr_ee = ch_sh.clone();
        tr_ee.extend_from_slice(&ee_msg);
        let th_ee = sha384_bytes(&tr_ee);
        let sf_key: [u8; 48] = hkdf_expand_label_384(&s_hs, b"finished", b"", 48)
            .try_into()
            .unwrap();
        let sf_vd = hmac_sha384_native(&sf_key, &th_ee);
        let mut sf_msg = Vec::with_capacity(52);
        sf_msg.push(HS_FINISHED);
        sf_msg.extend_from_slice(&[0, 0, 48]);
        sf_msg.extend_from_slice(&sf_vd);

        let rec_ee = encrypt_tls13_record_256(&s_hs_k, &s_hs_iv, 0, CONTENT_HANDSHAKE, &ee_msg)?;
        let rec_sf = encrypt_tls13_record_256(&s_hs_k, &s_hs_iv, 1, CONTENT_HANDSHAKE, &sf_msg)?;

        let mut out = Vec::new();
        out.extend_from_slice(&sh_rec.to_wire());
        out.extend_from_slice(&ccs.to_wire());
        out.extend_from_slice(&rec_ee.to_wire());
        out.extend_from_slice(&rec_sf.to_wire());
        sock.write_all(&out).await?;
        sock.flush().await?;

        tr_ee.extend_from_slice(&sf_msg);
        let h_ch_sf = sha384_bytes(&tr_ee);
        let native = derive_all_native_secrets_384(&z64, &h_ch_sh, &h_ch_sf);

        // Verify ClientFinished (skipping middlebox CCS).
        let cf_rec = loop {
            let Some(rec) = read_tls_record_opt(&mut sock).await? else {
                return Ok(());
            };
            if rec.typ == CONTENT_CHANGE_CIPHER_SPEC {
                continue;
            }
            break rec;
        };
        let (c_hs_k, c_hs_iv) = derive_key_iv_256(&c_hs);
        let (ty, pt) = decrypt_tls13_record_256(&c_hs_k, &c_hs_iv, 0, &cf_rec)?;
        if ty != CONTENT_HANDSHAKE || pt.len() != 52 || pt[0] != HS_FINISHED {
            bail!("sim ws upstream: invalid ClientFinished");
        }

        let client_key_mat = ClientKeyMaterial::Aes256 {
            key: native.client_key_0,
            iv: native.client_iv_0,
        };
        let server_key_mat = ClientKeyMaterial::Aes256 {
            key: native.server_key_0,
            iv: native.server_iv_0,
        };
        let mut c_seq = 0u64;
        let mut s_seq = 0u64;

        // Send post-handshake NewSessionTicket to exercise NST skipping during WS 101 handshake.
        let mut nst_msg = vec![HS_NEW_SESSION_TICKET, 0, 0, 16];
        nst_msg.extend_from_slice(&[0x55u8; 16]);
        let nst_rec = encrypt_tls13_record_256(
            &native.server_key_0,
            &native.server_iv_0,
            s_seq,
            CONTENT_HANDSHAKE,
            &nst_msg,
        )?;
        s_seq += 1;
        sock.write_all(&nst_rec.to_wire()).await?;
        sock.flush().await?;

        // Read Record 0 (HTTP/1.1 WebSocket Upgrade).
        let Some(up_rec) = read_tls_record_opt(&mut sock).await? else {
            return Ok(());
        };
        let (ty, req_head) = match &client_key_mat {
            ClientKeyMaterial::Aes256 { key, iv } => {
                decrypt_tls13_record_256(key, iv, c_seq, &up_rec)?
            }
            ClientKeyMaterial::Aes128 { key, iv } => decrypt_tls13_record(key, iv, c_seq, &up_rec)?,
        };
        c_seq += 1;
        if ty != CONTENT_APPLICATION_DATA {
            bail!("sim ws upstream: expected ApplicationData upgrade request");
        }
        let head_str = std::str::from_utf8(&req_head)?;
        if !head_str.starts_with("GET /backend-api/codex/responses HTTP/1.1\r\n") {
            bail!("sim ws upstream: unexpected request line: {head_str:?}");
        }
        if !head_str.contains("Authorization: Bearer eyJ") {
            bail!("sim ws upstream: missing decrypted secret JWT Authorization header");
        }
        let mut ws_key: Option<String> = None;
        for line in head_str.split("\r\n").skip(1) {
            if let Some((name, val)) = line.split_once(':')
                && name.trim().eq_ignore_ascii_case("sec-websocket-key")
            {
                ws_key = Some(val.trim().to_string());
            }
        }
        let ws_key = ws_key.ok_or_else(|| anyhow!("sim ws upstream: missing Sec-WebSocket-Key"))?;
        let accept = compute_ws_accept_key(&ws_key);

        // Send 101 Switching Protocols + an immediately coalesced unmasked rate_limits frame
        // to test ws101.leftover preservation end-to-end!
        let mut resp_101 = format!(
            "HTTP/1.1 101 Switching Protocols\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Accept: {accept}\r\n\
             \r\n"
        )
        .into_bytes();
        let initial_rl = encode_ws_message(
            &WsMessage::Text(r#"{"type":"codex.rate_limits","plan_type":"pro","initial":true}"#.to_string()),
            false,
        )?;
        resp_101.extend_from_slice(&initial_rl);
        let rec_101 = server_key_mat.encrypt_app_record(s_seq, &resp_101)?;
        s_seq += 1;
        sock.write_all(&rec_101.to_wire()).await?;
        sock.flush().await?;

        let mut client_decoder = WsStreamDecoder::new(true);
        let mut turn_num = 0u64;

        loop {
            let Some(rec) = read_tls_record_opt(&mut sock).await? else {
                return Ok(());
            };
            if rec.typ == CONTENT_CHANGE_CIPHER_SPEC {
                continue;
            }
            let (ty, pt) = match &client_key_mat {
                ClientKeyMaterial::Aes256 { key, iv } => {
                    decrypt_tls13_record_256(key, iv, c_seq, &rec)?
                }
                ClientKeyMaterial::Aes128 { key, iv } => decrypt_tls13_record(key, iv, c_seq, &rec)?,
            };
            c_seq += 1;
            if ty == CONTENT_ALERT {
                return Ok(());
            }
            if ty != CONTENT_APPLICATION_DATA {
                continue;
            }

            let msgs = client_decoder.feed(&pt)?;
            for msg in msgs {
                match msg {
                    WsMessage::Ping(payload) => {
                        let pong = encode_ws_message(&WsMessage::Pong(payload), false)?;
                        let pong_rec = server_key_mat.encrypt_app_record(s_seq, &pong)?;
                        s_seq += 1;
                        sock.write_all(&pong_rec.to_wire()).await?;
                        sock.flush().await?;
                    }
                    WsMessage::Close(code, reason) => {
                        let close = encode_ws_message(&WsMessage::Close(code, reason), false)?;
                        let close_rec = server_key_mat.encrypt_app_record(s_seq, &close)?;
                        sock.write_all(&close_rec.to_wire()).await?;
                        sock.flush().await?;
                        return Ok(());
                    }
                    WsMessage::Text(json_str) => {
                        let v: Value = serde_json::from_str(&json_str)?;
                        if v.get("type").and_then(Value::as_str) != Some("response.create") {
                            bail!("sim ws upstream: expected response.create, got {json_str}");
                        }
                        turn_num += 1;
                        let part1 = format!("Attested Codex WS turn {turn_num}. ");
                        let part2 = "Zero JWT leaks.".to_string();
                        let full_text = format!("{part1}{part2}");

                        let server_events = [
                            serde_json::json!({
                                "type": "codex.rate_limits",
                                "plan_type": "pro"
                            })
                            .to_string(),
                            serde_json::json!({
                                "type": "response.created",
                                "response": {
                                    "id": format!("resp_ws_{turn_num}"),
                                    "model": "gpt-5.4-codex"
                                }
                            })
                            .to_string(),
                            serde_json::json!({
                                "type": "response.output_text.delta",
                                "delta": part1
                            })
                            .to_string(),
                            serde_json::json!({
                                "type": "response.output_text.delta",
                                "delta": part2
                            })
                            .to_string(),
                            serde_json::json!({
                                "type": "response.completed",
                                "response": {
                                    "id": format!("resp_ws_{turn_num}"),
                                    "model": "gpt-5.4-codex",
                                    "status": "completed",
                                    "output": [{
                                        "type": "message",
                                        "role": "assistant",
                                        "content": [{
                                            "type": "output_text",
                                            "text": full_text
                                        }]
                                    }]
                                }
                            })
                            .to_string(),
                        ];

                        for ev in server_events {
                            let frame = encode_ws_message(&WsMessage::Text(ev), false)?;
                            let out_rec = server_key_mat.encrypt_app_record(s_seq, &frame)?;
                            s_seq += 1;
                            sock.write_all(&out_rec.to_wire()).await?;
                            sock.flush().await?;
                        }
                    }
                    WsMessage::Pong(_) | WsMessage::Binary(_) => {}
                }
            }
        }
    }

    #[tokio::test]
    async fn end_to_end_codex_ws_two_turns_with_qs2_jwt_nullifier_and_audit() -> Result<()> {
        use crate::ws::parse_and_split_ws_upgrade;

        let host = "chatgpt.com";
        let keypair = Arc::new(PqDualKeypair::generate()?);
        let vk = keypair.verifying_key();
        let registry = Arc::new(TaskNullifierRegistry::new_in_memory());

        // Simulated CNSA 2.0 TLS 1.3 WebSocket upstream accepting multiple connections.
        let up_listener = TcpListener::bind("127.0.0.1:0").await?;
        let up_addr = up_listener.local_addr()?;
        let up_task = tokio::spawn(async move {
            loop {
                let Ok((sock, _)) = up_listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let _ = serve_simulated_tls13_ws_upstream(sock).await;
                });
            }
        });

        // Real Verifier daemon accepting multiple Relay connections sharing one TaskNullifierRegistry.
        let v_listener = TcpListener::bind("127.0.0.1:0").await?;
        let v_addr = v_listener.local_addr()?;
        let kp_srv = keypair.clone();
        let reg_srv = registry.clone();
        let v_task = tokio::spawn(async move {
            loop {
                let Ok((sock, _)) = v_listener.accept().await else {
                    break;
                };
                let kp = kp_srv.clone();
                let reg = reg_srv.clone();
                tokio::spawn(async move {
                    let mut vcfg = VerifierConfig::production(false)
                        .with_enforce_unique_task_nullifier(true)
                        .with_nullifier_registry(reg);
                    vcfg.allow_local_sim_no_webpki = true;
                    let _ = run_verifier_connection(sock, kp, vcfg).await;
                });
            }
        });

        // 1. Primary WS session on task-ws-sybil-1: 2 turns + idle Ping/Pong + Close + Z-audit.
        let jwt1 = make_test_chatgpt_jwt("user-SybilTestAlpha123456", "acct-real-111", "jti-1", "sig1");
        let up_head_1 = format!(
            "GET /backend-api/codex/responses HTTP/1.1\r\n\
             Host: 127.0.0.1:8443\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Version: 13\r\n\
             Authorization: Bearer {jwt1}\r\n\
             chatgpt-account-id: acct-real-111\r\n\
             \r\n"
        );
        let upgrade_split_1 = parse_and_split_ws_upgrade(up_head_1.as_bytes(), host)?;

        let daemon1 = RelayDaemon::connect(
            RelayConfig {
                verifier_addr: v_addr,
                verifier_pubkey: Some(vk.clone()),
                upstream_host: host.to_string(),
                upstream_port: 443,
                upstream_dial_override: Some(up_addr),
                prefer_cnsa2: true,
                strict_body_zk: false,
                keep_alive: true,
                audit_out_dir: None,
                skip_webpki_for_sim: true,
                task_id: None,
                commit_before_decrypt: false,
            }
            .with_task_id(Some("task-ws-sybil-1".to_string())),
        )
        .await?;

        let up1 = daemon1.open_ws_session(&upgrade_split_1).await?;
        assert!(up1.raw_101_head.starts_with(b"HTTP/1.1 101 Switching Protocols"));
        assert!(
            !up1.leftover_server_bytes.is_empty(),
            "coalesced initial codex.rate_limits WS frame must be returned in leftover_server_bytes"
        );
        assert_eq!(
            up1.nullifier_source.as_deref(),
            Some("qs2-jwt:chatgpt_user_id")
        );
        let nullifier_task1 = up1
            .account_nullifier_sha384
            .clone()
            .expect("WS upgrade must return QS-2 JWT nullifier");
        assert!(is_valid_sha384_hex(&nullifier_task1));

        let mut ws1 = up1.session;

        // Exercise WS control frame (Ping) + cancel-safe idle read + Pong processing!
        daemon1
            .send_ws_control_frame(&mut ws1, &WsMessage::Ping(b"ws-ping-1".to_vec()))
            .await?;
        let pong_rec = ws1
            .read_next_upstream_tls_record()
            .await?
            .expect("expected server Pong TLS record");
        let mut idle_sink = Vec::new();
        let idle_act = daemon1
            .process_ws_idle_server_record(&mut ws1, pong_rec, &mut idle_sink)
            .await?;
        assert_eq!(idle_act, WsIdleAction::Continue);
        let mut idle_dec = WsStreamDecoder::new(false);
        let idle_msgs = idle_dec.feed(&idle_sink)?;
        assert_eq!(idle_msgs, vec![WsMessage::Pong(b"ws-ping-1".to_vec())]);

        // Turn 1
        let turn1_req = serde_json::json!({
            "type": "response.create",
            "model": "gpt-5.4-codex",
            "instructions": "You are Codex WS test assistant.",
            "input": [
                { "role": "user", "content": "Hello Codex WebSocket turn 1" }
            ]
        })
        .to_string();
        let mut sink1 = Vec::new();
        let res1 = daemon1
            .execute_ws_turn(&mut ws1, &turn1_req, &mut sink1)
            .await?;
        let ver1 = res1.signed_receipt.verify(Some(&vk))?;
        assert!(!sink1.is_empty());
        assert!(!ver1.response_body.is_empty());
        assert_eq!(
            res1.signed_receipt.payload.task_id.as_deref(),
            Some("task-ws-sybil-1")
        );
        assert_eq!(
            res1.signed_receipt.payload.account_nullifier_sha384.as_deref(),
            Some(nullifier_task1.as_str())
        );
        assert_eq!(
            res1.signed_receipt.payload.nullifier_source.as_deref(),
            Some("qs2-jwt:chatgpt_user_id")
        );
        assert!(!res1.signed_receipt.payload.reused_tls_connection);
        assert_eq!(
            res1.signed_receipt.payload.request_line,
            "WS /backend-api/codex/responses HTTP/1.1"
        );
        assert_eq!(res1.signed_receipt.payload.response_status_code, 200);
        let r1_json = serde_json::to_vec(&res1.signed_receipt)?;
        assert_eq!(
            scan_turn_for_secret_leaks(&upgrade_split_1, &r1_json, &[]).hits,
            0
        );

        // Turn 2 on SAME WS connection (monotonically extending `input` with Turn 1 assistant reply)
        let turn2_req = serde_json::json!({
            "type": "response.create",
            "model": "gpt-5.4-codex",
            "instructions": "You are Codex WS test assistant.",
            "input": [
                { "role": "user", "content": "Hello Codex WebSocket turn 1" },
                { "role": "assistant", "content": "Attested Codex WS turn 1. Zero JWT leaks." },
                { "role": "user", "content": "Follow-up Codex WebSocket turn 2" }
            ]
        })
        .to_string();
        let mut sink2 = Vec::new();
        let res2 = daemon1
            .execute_ws_turn(&mut ws1, &turn2_req, &mut sink2)
            .await?;
        res2.signed_receipt.verify(Some(&vk))?;
        assert!(res2.signed_receipt.payload.reused_tls_connection);
        assert_eq!(res2.record0_secret_blocks, 0);
        assert_eq!(
            res2.signed_receipt.payload.task_id.as_deref(),
            Some("task-ws-sybil-1")
        );
        assert_eq!(
            res2.signed_receipt.payload.account_nullifier_sha384.as_deref(),
            Some(nullifier_task1.as_str())
        );
        assert_eq!(
            res2.signed_receipt.payload.nullifier_source.as_deref(),
            Some("qs2-jwt:chatgpt_user_id")
        );

        // Verify NDJSON multi-turn receipt chain!
        let chain = verify_receipt_chain(
            &[res1.signed_receipt.clone(), res2.signed_receipt.clone()],
            Some(&vk),
        )?;
        assert!(chain.chain_verified);
        assert!(chain.links[0].exact_prefix_match);
        assert!(chain.links[0].assistant_turn_matched);

        // Send masked Close control frame & run Close-Time Z-bound Anti-Body-Tamper audit!
        daemon1
            .send_ws_control_frame(&mut ws1, &WsMessage::Close(Some(1000), "done".to_string()))
            .await?;
        let audit1 = daemon1
            .close_ws_session_and_audit(ws1)
            .await?
            .expect("WS close must produce anti-body-tamper audit");
        assert!(audit1.anti_body_tamper_ok);
        assert_eq!(audit1.turns_audited, 4); // Ping + Turn1 + Turn2 + Close!
        assert_eq!(daemon1.recorded_audits().await.len(), 1);
        let _ = daemon1.shutdown_and_audit(None).await?;

        // 2. SYBIL ATTACK: 2nd WS connection with refreshed/different JWT for SAME chatgpt_user_id
        //    AND spoofed different chatgpt-account-id on SAME task_id = "task-ws-sybil-1" MUST fail!
        let jwt2_refreshed = make_test_chatgpt_jwt(
            "user-SybilTestAlpha123456",
            "acct-spoofed-999",
            "jti-refreshed-2",
            "sig2-different",
        );
        assert_ne!(jwt1, jwt2_refreshed);
        let up_head_sybil = format!(
            "GET /backend-api/codex/responses HTTP/1.1\r\n\
             Host: 127.0.0.1:8443\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: MTMtYnl0ZXMtd2Vic29jaw==\r\n\
             Sec-WebSocket-Version: 13\r\n\
             Authorization: Bearer {jwt2_refreshed}\r\n\
             chatgpt-account-id: acct-spoofed-999\r\n\
             \r\n"
        );
        let upgrade_split_sybil = parse_and_split_ws_upgrade(up_head_sybil.as_bytes(), host)?;
        let daemon_sybil = RelayDaemon::connect(
            RelayConfig {
                verifier_addr: v_addr,
                verifier_pubkey: Some(vk.clone()),
                upstream_host: host.to_string(),
                upstream_port: 443,
                upstream_dial_override: Some(up_addr),
                prefer_cnsa2: true,
                strict_body_zk: false,
                keep_alive: true,
                audit_out_dir: None,
                skip_webpki_for_sim: true,
                task_id: None,
                commit_before_decrypt: false,
            }
            .with_task_id(Some("task-ws-sybil-1".to_string())),
        )
        .await?;
        let sybil_err = daemon_sybil
            .open_ws_session(&upgrade_split_sybil)
            .await
            .expect_err("Sybil 2nd WS connection for same user & task_id MUST be rejected");
        let sybil_msg = format!("{sybil_err:#}");
        assert!(
            sybil_msg.contains("SYBIL_DUPLICATE"),
            "expected SYBIL_DUPLICATE error, got: {sybil_msg}"
        );
        let _ = daemon_sybil.shutdown_and_audit(None).await;

        // 3. UNLINKABILITY: SAME account on DIFFERENT task_id = "task-ws-sybil-2" MUST succeed
        //    and produce a DIFFERENT account_nullifier_sha384!
        let daemon_task2 = RelayDaemon::connect(
            RelayConfig {
                verifier_addr: v_addr,
                verifier_pubkey: Some(vk),
                upstream_host: host.to_string(),
                upstream_port: 443,
                upstream_dial_override: Some(up_addr),
                prefer_cnsa2: true,
                strict_body_zk: false,
                keep_alive: true,
                audit_out_dir: None,
                skip_webpki_for_sim: true,
                task_id: None,
                commit_before_decrypt: false,
            }
            .with_task_id(Some("task-ws-sybil-2".to_string())),
        )
        .await?;
        let up_task2 = daemon_task2.open_ws_session(&upgrade_split_sybil).await?;
        assert_eq!(
            up_task2.nullifier_source.as_deref(),
            Some("qs2-jwt:chatgpt_user_id")
        );
        let nullifier_task2 = up_task2
            .account_nullifier_sha384
            .clone()
            .expect("task-ws-sybil-2 must return nullifier");
        assert!(is_valid_sha384_hex(&nullifier_task2));
        assert_ne!(
            nullifier_task1, nullifier_task2,
            "nullifiers for the same account across distinct task_ids MUST be unlinkable"
        );
        let _ = daemon_task2
            .close_ws_session_and_audit(up_task2.session)
            .await?;
        let _ = daemon_task2.shutdown_and_audit(None).await?;

        v_task.abort();
        up_task.abort();
        Ok(())
    }

    #[tokio::test]
    async fn end_to_end_http_commit_before_decrypt_and_sybil_rejection() -> Result<()> {
        let host = "api.anthropic.com";
        let keypair = Arc::new(PqDualKeypair::generate()?);
        let vk = keypair.verifying_key();
        let registry = Arc::new(TaskNullifierRegistry::new_in_memory());

        let up_listener = TcpListener::bind("127.0.0.1:0").await?;
        let up_addr = up_listener.local_addr()?;
        let up_task = tokio::spawn(async move {
            loop {
                let Ok((sock, _)) = up_listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let _ = serve_simulated_tls13_upstream_with_org(sock, "org-test-sybil-001")
                        .await;
                });
            }
        });

        let v_listener = TcpListener::bind("127.0.0.1:0").await?;
        let v_addr = v_listener.local_addr()?;
        let kp_srv = keypair.clone();
        let reg_srv = registry.clone();
        let v_task = tokio::spawn(async move {
            loop {
                let Ok((sock, _)) = v_listener.accept().await else {
                    break;
                };
                let kp = kp_srv.clone();
                let reg = reg_srv.clone();
                tokio::spawn(async move {
                    let mut vcfg = VerifierConfig::production(false)
                        .with_enforce_unique_task_nullifier(true)
                        .with_nullifier_registry(reg);
                    vcfg.allow_local_sim_no_webpki = true;
                    let _ = run_verifier_connection(sock, kp, vcfg).await;
                });
            }
        });

        let build_http_split = |messages: Value| -> Result<SplitRequest> {
            let body = serde_json::to_vec(&serde_json::json!({
                "model": "claude-opus-4-6",
                "max_tokens": 256,
                "stream": true,
                "system": "HTTP commit-before-decrypt test.",
                "messages": messages,
            }))?;
            let head = format!(
                "POST /v1/messages HTTP/1.1\r\n\
                 Host: 127.0.0.1:8443\r\n\
                 Authorization: Bearer sk-ant-oat01-HTTP-CBD-TEST-SECRET-999\r\n\
                 anthropic-version: 2023-06-01\r\n\
                 Content-Type: application/json\r\n\
                 Content-Length: {}\r\n\
                 Connection: keep-alive\r\n\
                 \r\n",
                body.len()
            );
            parse_and_split_http_request(head.as_bytes(), body, host)
        };

        let daemon1 = RelayDaemon::connect(
            RelayConfig {
                verifier_addr: v_addr,
                verifier_pubkey: Some(vk.clone()),
                upstream_host: host.to_string(),
                upstream_port: 443,
                upstream_dial_override: Some(up_addr),
                prefer_cnsa2: true,
                strict_body_zk: false,
                keep_alive: true,
                audit_out_dir: None,
                skip_webpki_for_sim: true,
                task_id: None,
                commit_before_decrypt: false,
            }
            .with_task_id(Some("task-http-1".to_string()))
            .with_commit_before_decrypt(true),
        )
        .await?;

        // 1. Turn 1 with task_id = "task-http-1" and commit_before_decrypt = true MUST succeed!
        let split1 = build_http_split(serde_json::json!([
            { "role": "user", "content": "HTTP turn 1 prompt" }
        ]))?;
        let mut sink1 = Vec::new();
        let res1 = daemon1.execute_turn(&split1, &mut sink1).await?;
        assert!(!sink1.is_empty());
        res1.signed_receipt.verify(Some(&vk))?;
        assert!(res1.signed_receipt.payload.commit_before_decrypt);
        assert_eq!(
            res1.signed_receipt.payload.task_id.as_deref(),
            Some("task-http-1")
        );
        assert_eq!(
            res1.signed_receipt.payload.nullifier_source.as_deref(),
            Some("response:anthropic-organization-id")
        );
        let null1 = res1
            .signed_receipt
            .payload
            .account_nullifier_sha384
            .clone()
            .expect("HTTP receipt must carry account_nullifier_sha384");
        assert!(is_valid_sha384_hex(&null1));
        assert!(
            !res1
                .signed_receipt
                .payload
                .response_headers_redacted
                .iter()
                .any(|(_, v)| v.contains("org-test-sybil-001")),
            "raw anthropic-organization-id MUST remain redacted in receipt headers"
        );

        // 2. Legitimate Turn 2 on the SAME keep-alive connection extending Turn 1's messages prefix MUST succeed!
        let split2 = build_http_split(serde_json::json!([
            { "role": "user", "content": "HTTP turn 1 prompt" },
            { "role": "assistant", "content": res1.signed_receipt.payload.response_text_preview.clone() },
            { "role": "user", "content": "HTTP turn 2 follow-up" }
        ]))?;
        let mut sink2 = Vec::new();
        let res2 = daemon1.execute_turn(&split2, &mut sink2).await?;
        assert!(!sink2.is_empty());
        res2.signed_receipt.verify(Some(&vk))?;
        assert!(res2.signed_receipt.payload.reused_tls_connection);
        assert!(res2.signed_receipt.payload.commit_before_decrypt);
        assert_eq!(
            res2.signed_receipt.payload.account_nullifier_sha384.as_deref(),
            Some(null1.as_str())
        );
        let chain = verify_receipt_chain(
            &[res1.signed_receipt.clone(), res2.signed_receipt.clone()],
            Some(&vk),
        )?;
        assert!(chain.chain_verified);

        // 3. Single-connection prompt-reset Sybil on the SAME keep-alive connection MUST fail
        //    with SYBIL_DUPLICATE and write 0 bytes to local_writer!
        let split_reset = build_http_split(serde_json::json!([
            { "role": "user", "content": "UNRELATED PROMPT RESET SYBIL ATTEMPT" }
        ]))?;
        let mut sink_reset = Vec::new();
        let reset_err = daemon1
            .execute_turn(&split_reset, &mut sink_reset)
            .await
            .expect_err("single-connection prompt-reset Sybil MUST be rejected");
        let reset_msg = format!("{reset_err:#}");
        assert!(
            reset_msg.contains("SYBIL_DUPLICATE"),
            "expected SYBIL_DUPLICATE for prompt reset, got: {reset_msg}"
        );
        assert!(
            sink_reset.is_empty(),
            "prompt-reset Sybil MUST write 0 bytes to local_writer (wrote {} B)",
            sink_reset.len()
        );
        let _ = daemon1.shutdown_and_audit(None).await;

        // 4. Separate 2nd connection for SAME task_id = "task-http-1" & SAME org ID with
        //    commit_before_decrypt = true MUST fail with SYBIL_DUPLICATE AND write 0 bytes!
        let daemon2 = RelayDaemon::connect(
            RelayConfig {
                verifier_addr: v_addr,
                verifier_pubkey: Some(vk),
                upstream_host: host.to_string(),
                upstream_port: 443,
                upstream_dial_override: Some(up_addr),
                prefer_cnsa2: true,
                strict_body_zk: false,
                keep_alive: true,
                audit_out_dir: None,
                skip_webpki_for_sim: true,
                task_id: None,
                commit_before_decrypt: false,
            }
            .with_task_id(Some("task-http-1".to_string()))
            .with_commit_before_decrypt(true),
        )
        .await?;
        let mut sink_sybil = Vec::new();
        let sybil_err = daemon2
            .execute_turn(&split1, &mut sink_sybil)
            .await
            .expect_err("2nd HTTP connection for same task_id & org MUST be rejected");
        let sybil_msg = format!("{sybil_err:#}");
        assert!(
            sybil_msg.contains("SYBIL_DUPLICATE"),
            "expected SYBIL_DUPLICATE on 2nd connection, got: {sybil_msg}"
        );
        assert!(
            sink_sybil.is_empty(),
            "commit_before_decrypt MUST leak 0 plaintext bytes on Sybil rejection (leaked {} B)",
            sink_sybil.len()
        );
        let _ = daemon2.shutdown_and_audit(None).await;

        v_task.abort();
        up_task.abort();
        Ok(())
    }

    // ========================================================================
    // Hardening Wave B1 & ModelPolicy Regression Tests
    // ========================================================================

    /// [Audit1 CRITICAL-1] Uppercase host (`"ChatGPT.com"`), trailing dot (`"chatgpt.com."`),
    /// and host with port (`"chatgpt.com:443"`) MUST be rejected in `OpenConnection`.
    #[tokio::test]
    async fn adversarial_uppercase_host_rejected_in_open_connection() -> Result<()> {
        assert!(validate_dns_host("chatgpt.com").is_ok());
        assert!(validate_dns_host("api.anthropic.com").is_ok());
        assert!(validate_dns_host("ChatGPT.com").is_err());
        assert!(validate_dns_host("chatgpt.com.").is_err());
        assert!(validate_dns_host(".chatgpt.com").is_err());
        assert!(validate_dns_host("chatgpt..com").is_err());
        assert!(validate_dns_host("chatgpt.com:443").is_err());

        let keypair = Arc::new(PqDualKeypair::generate()?);
        let vk = keypair.verifying_key();
        let v_listener = TcpListener::bind("127.0.0.1:0").await?;
        let v_addr = v_listener.local_addr()?;
        let kp_srv = keypair.clone();
        let v_task = tokio::spawn(async move {
            if let Ok((sock, _)) = v_listener.accept().await {
                let mut vcfg = VerifierConfig::production(false);
                vcfg.allow_local_sim_no_webpki = true;
                let _ = run_verifier_connection(sock, kp_srv, vcfg).await;
            }
        });

        let v_sock = TcpStream::connect(v_addr).await?;
        v_sock.set_nodelay(true)?;
        let pq_stream = client_connect_pq_authenticated(v_sock, Some(&vk)).await?;
        let (mux_handle, mux_driver) = spawn_mux(pq_stream)?;
        let mut ctrl = mux_handle.new_stream(b"ctrl")?;

        send_ctrl(
            &mut ctrl,
            &ClientMsg::DaemonHello {
                protocol_version: DAEMON_PROTOCOL_VERSION,
            },
        )
        .await?;
        assert!(matches!(
            recv_ctrl::<_, ServerMsg>(&mut ctrl).await?,
            ServerMsg::DaemonHello { .. }
        ));

        for (cid, bad_host) in [(1u64, "ChatGPT.com"), (2u64, "chatgpt.com."), (3u64, "chatgpt.com:443")] {
            send_ctrl(
                &mut ctrl,
                &ClientMsg::OpenConnection {
                    conn_id: cid,
                    host: bad_host.to_string(),
                    prefer_cnsa2: true,
                },
            )
            .await?;
            match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
                ServerMsg::Error {
                    conn_id: Some(ecid),
                    message,
                } => {
                    assert_eq!(ecid, cid);
                    assert!(
                        message.contains("canonical") || message.contains("invalid"),
                        "unexpected error for host {bad_host:?}: {message}"
                    );
                }
                other => bail!("expected Error rejecting host {bad_host:?}, got {other:?}"),
            }
        }

        // Canonical lowercase host succeeds!
        send_ctrl(
            &mut ctrl,
            &ClientMsg::OpenConnection {
                conn_id: 4,
                host: "chatgpt.com".to_string(),
                prefer_cnsa2: true,
            },
        )
        .await?;
        assert!(matches!(
            recv_ctrl::<_, ServerMsg>(&mut ctrl).await?,
            ServerMsg::KeyShares { conn_id: 4, .. }
        ));

        send_ctrl(&mut ctrl, &ClientMsg::Shutdown).await?;
        let _ = recv_ctrl::<_, ServerMsg>(&mut ctrl).await;
        let _ = ctrl.close().await;
        mux_driver.close().await;
        let _ = v_task.await;
        Ok(())
    }

    /// [Audit1 CRITICAL-3 / Audit2 #2] `CloseConnection` after `commit_before_decrypt` `AbortTurn`
    /// OR `SYBIL_DUPLICATE` MUST return `ServerMsg::Ack` and MUST NEVER reveal `Z`!
    #[tokio::test]
    async fn adversarial_commit_before_decrypt_forbids_z_disclosure_on_abort_and_sybil()
    -> Result<()> {
        let host = "api.anthropic.com";
        let keypair = Arc::new(PqDualKeypair::generate()?);
        let vk = keypair.verifying_key();
        let registry = Arc::new(TaskNullifierRegistry::new_in_memory());

        let up_listener = TcpListener::bind("127.0.0.1:0").await?;
        let up_addr = up_listener.local_addr()?;
        let up_task = tokio::spawn(async move {
            loop {
                let Ok((sock, _)) = up_listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let _ =
                        serve_simulated_tls13_upstream_with_org(sock, "org-cbd-no-z-leak-001")
                            .await;
                });
            }
        });

        let v_listener = TcpListener::bind("127.0.0.1:0").await?;
        let v_addr = v_listener.local_addr()?;
        let kp_srv = keypair.clone();
        let reg_srv = registry.clone();
        let v_task = tokio::spawn(async move {
            loop {
                let Ok((sock, _)) = v_listener.accept().await else {
                    break;
                };
                let kp = kp_srv.clone();
                let reg = reg_srv.clone();
                tokio::spawn(async move {
                    let mut vcfg = VerifierConfig::production(false)
                        .with_enforce_unique_task_nullifier(true)
                        .with_nullifier_registry(reg);
                    vcfg.allow_local_sim_no_webpki = true;
                    let _ = run_verifier_connection(sock, kp, vcfg).await;
                });
            }
        });

        // Pre-seed task-cbd-z-1 with org-cbd-no-z-leak-001 via an honest Turn 1.
        let body = br#"{"model":"claude-opus-4-6","messages":[{"role":"user","content":"seed"}]}"#;
        let head = format!(
            "POST /v1/messages HTTP/1.1\r\n\
             Host: 127.0.0.1:8443\r\n\
             Authorization: Bearer sk-ant-cbd-z-test-secret-0001\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             \r\n",
            body.len()
        );
        let split = parse_and_split_http_request(head.as_bytes(), body.to_vec(), host)?;

        let seed_daemon = RelayDaemon::connect(
            RelayConfig {
                verifier_addr: v_addr,
                verifier_pubkey: Some(vk.clone()),
                upstream_host: host.to_string(),
                upstream_port: 443,
                upstream_dial_override: Some(up_addr),
                prefer_cnsa2: true,
                strict_body_zk: false,
                keep_alive: false,
                audit_out_dir: None,
                skip_webpki_for_sim: true,
                task_id: None,
                commit_before_decrypt: false,
            }
            .with_task_id(Some("task-cbd-z-1".to_string()))
            .with_commit_before_decrypt(true),
        )
        .await?;
        let mut seed_sink = Vec::new();
        let seed_res = seed_daemon.execute_turn(&split, &mut seed_sink).await?;
        assert!(seed_res.signed_receipt.verify(Some(&vk)).is_ok());
        // Completed commit_before_decrypt turn DOES still audit Z cleanly!
        assert!(
            seed_res
                .closed_audit
                .as_ref()
                .is_some_and(|a| a.anti_body_tamper_ok)
        );
        let _ = seed_daemon.shutdown_and_audit(None).await?;

        // Helper to open a raw TLS 1.3 + QS-1 session against Verifier + sim upstream.
        async fn open_raw_session(
            conn_id: u64,
            host: &str,
            up_addr: SocketAddr,
            ctrl: &mut MuxStream,
            mpz_session: &MpzSession,
            ferret: &DualFerretClient,
        ) -> Result<(TcpStream, MpzContext, Qs1ClientState)> {
            send_ctrl(
                ctrl,
                &ClientMsg::OpenConnection {
                    conn_id,
                    host: host.to_string(),
                    prefer_cnsa2: true,
                },
            )
            .await?;
            let (pq_share, x25519_pub) = match recv_ctrl::<_, ServerMsg>(ctrl).await? {
                ServerMsg::KeyShares {
                    x25519_mlkem768_share,
                    x25519_pub,
                    ..
                } => (x25519_mlkem768_share, x25519_pub),
                other => bail!("expected KeyShares, got {other:?}"),
            };
            let mut upstream = TcpStream::connect(up_addr).await?;
            upstream.set_nodelay(true)?;
            let mut client_random = [0u8; 32];
            let mut session_id = [0u8; 32];
            fill_os_random(&mut client_random)?;
            fill_os_random(&mut session_id)?;
            let (ch_hs, ch_wire) = build_client_hello_pq_cnsa2(
                host,
                &client_random,
                &session_id,
                &pq_share,
                &x25519_pub,
                &[b"http/1.1"],
                true,
            );
            upstream.write_all(&ch_wire).await?;
            upstream.flush().await?;
            let sh_hs = read_server_hello_hs(&mut upstream).await?;

            send_ctrl(
                ctrl,
                &ClientMsg::ServerHello {
                    conn_id,
                    ch_hs: ch_hs.clone(),
                    sh_hs: sh_hs.clone(),
                },
            )
            .await?;
            let (cipher_suite, s_hs_traffic) = match recv_ctrl::<_, ServerMsg>(ctrl).await? {
                ServerMsg::ServerHandshakeKey {
                    cipher_suite,
                    s_hs_traffic,
                    ..
                } => (cipher_suite, s_hs_traffic),
                other => bail!("expected ServerHandshakeKey, got {other:?}"),
            };
            let enc_hs_records =
                read_encrypted_server_handshake_flight(&mut upstream, cipher_suite, &s_hs_traffic)
                    .await?;
            let s_hs_arr: [u8; 48] = s_hs_traffic.as_slice().try_into()?;
            let mut ch_sh = Vec::with_capacity(ch_hs.len() + sh_hs.len());
            ch_sh.extend_from_slice(&ch_hs);
            ch_sh.extend_from_slice(&sh_hs);
            let h_ch_sh = sha384_bytes(&ch_sh);
            let (h_ch_sf, _) =
                verify_server_handshake_local_sim_384(&ch_hs, &sh_hs, &enc_hs_records, &s_hs_arr)?;
            let hs_params = HandshakeParams::Sha384 {
                h_ch_sh,
                h_ch_sf,
                expected_s_hs_traffic: s_hs_arr,
            };

            send_ctrl(
                ctrl,
                &ClientMsg::ServerHandshakeFlight {
                    conn_id,
                    enc_hs_records,
                },
            )
            .await?;
            let (z_len, cf_rec) = match recv_ctrl::<_, ServerMsg>(ctrl).await? {
                ServerMsg::HandshakeReady {
                    z_len,
                    client_finished_record,
                    ..
                } => (z_len, client_finished_record),
                other => bail!("expected HandshakeReady, got {other:?}"),
            };
            send_ctrl(ctrl, &ClientMsg::BeginQs1Init { conn_id }).await?;
            assert!(matches!(
                recv_ctrl::<_, ServerMsg>(ctrl).await?,
                ServerMsg::Qs1InitReady { .. }
            ));
            let mut qs1_ctx = mpz_session.new_context()?;
            let qs1_state = Qs1ClientState::init_connection_with_suite(
                &mut qs1_ctx,
                ferret,
                z_len,
                &hs_params,
            )
            .await?;
            let ccs = RawRecord {
                typ: CONTENT_CHANGE_CIPHER_SPEC,
                version: [0x03, 0x03],
                payload: vec![0x01],
            };
            upstream.write_all(&ccs.to_wire()).await?;
            upstream.write_all(&cf_rec.to_wire()).await?;
            upstream.flush().await?;
            Ok((upstream, qs1_ctx, qs1_state))
        }

        let v_sock = TcpStream::connect(v_addr).await?;
        v_sock.set_nodelay(true)?;
        let pq_stream = client_connect_pq_authenticated(v_sock, Some(&vk)).await?;
        let (mux_handle, mux_driver) = spawn_mux(pq_stream)?;
        let mut ctrl = mux_handle.new_stream(b"ctrl")?;
        let mpz_session = build_mpz_session(mux_handle.clone());
        let ferret = DualFerretClient::new();

        send_ctrl(
            &mut ctrl,
            &ClientMsg::DaemonHello {
                protocol_version: DAEMON_PROTOCOL_VERSION,
            },
        )
        .await?;
        assert!(matches!(
            recv_ctrl::<_, ServerMsg>(&mut ctrl).await?,
            ServerMsg::DaemonHello { .. }
        ));

        // Case A: commit_before_decrypt=true + AbortTurn -> CloseConnection MUST return Ack (NO Z!).
        {
            let conn_id = 1u64;
            let (mut upstream, mut qs1_ctx, mut qs1_state) =
                open_raw_session(conn_id, host, up_addr, &mut ctrl, &mpz_session, &ferret).await?;

            let mut p_nonce = [0u8; 32];
            fill_os_random(&mut p_nonce)?;
            send_ctrl(
                &mut ctrl,
                &ClientMsg::StartTurn {
                    conn_id,
                    turn_id: 1,
                    layout: split.record0_layout.clone(),
                    body_delta: encode_body_delta(None, &split.body),
                    strict_body_zk: false,
                    commit_before_decrypt: true,
                    task_id: Some("task-cbd-abort-1".to_string()),
                    jwt_nullifier_spec: None,
                    p_nonce,
                },
            )
            .await?;
            let (rec0_seq, v_nonce) = match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
                ServerMsg::TurnReady {
                    record0_seq,
                    v_nonce,
                    ..
                } => (record0_seq, v_nonce),
                other => bail!("expected TurnReady, got {other:?}"),
            };
            let sid = derive_joint_turn_sid(
                conn_id,
                1,
                rec0_seq,
                &split.record0_layout.masked_inner_plaintext,
                &p_nonce,
                &v_nonce,
            );
            let rec0 = qs1_state
                .verify_record0(
                    &mut qs1_ctx,
                    rec0_seq,
                    &split.record0_layout,
                    &split.secret_bytes,
                    sid,
                )
                .await?;
            let body_recs = match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
                ServerMsg::BodyRecords { records, .. } => records,
                other => bail!("expected BodyRecords, got {other:?}"),
            };
            // Malicious prover writes request to upstream, captures encrypted response, then aborts!
            upstream.write_all(&rec0.to_wire()).await?;
            for r in &body_recs {
                upstream.write_all(&r.to_wire()).await?;
            }
            upstream.flush().await?;

            send_ctrl(
                &mut ctrl,
                &ClientMsg::AbortTurn {
                    conn_id,
                    turn_id: 1,
                    reason: "try to extract Z after commit_before_decrypt".into(),
                },
            )
            .await?;
            assert!(matches!(
                recv_ctrl::<_, ServerMsg>(&mut ctrl).await?,
                ServerMsg::Ack
            ));

            drop(upstream);
            drop(qs1_state);
            drop(qs1_ctx);
            send_ctrl(&mut ctrl, &ClientMsg::CloseConnection { conn_id }).await?;
            match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
                ServerMsg::Ack => {}
                ServerMsg::ConnectionClosed { .. } => {
                    bail!("CRITICAL-3 VULNERABILITY: CloseConnection revealed Z after commit_before_decrypt AbortTurn!")
                }
                other => bail!("expected ServerMsg::Ack, got {other:?}"),
            }
        }

        // Case B: commit_before_decrypt=true + SYBIL_DUPLICATE -> CloseConnection MUST return Ack (NO Z!).
        {
            let conn_id = 2u64;
            let (mut upstream, mut qs1_ctx, mut qs1_state) =
                open_raw_session(conn_id, host, up_addr, &mut ctrl, &mpz_session, &ferret).await?;

            let mut p_nonce = [0u8; 32];
            fill_os_random(&mut p_nonce)?;
            send_ctrl(
                &mut ctrl,
                &ClientMsg::StartTurn {
                    conn_id,
                    turn_id: 2,
                    layout: split.record0_layout.clone(),
                    body_delta: encode_body_delta(None, &split.body),
                    strict_body_zk: false,
                    commit_before_decrypt: true,
                    task_id: Some("task-cbd-z-1".to_string()),
                    jwt_nullifier_spec: None,
                    p_nonce,
                },
            )
            .await?;
            let (rec0_seq, v_nonce) = match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
                ServerMsg::TurnReady {
                    record0_seq,
                    v_nonce,
                    ..
                } => (record0_seq, v_nonce),
                other => bail!("expected TurnReady, got {other:?}"),
            };
            let sid = derive_joint_turn_sid(
                conn_id,
                2,
                rec0_seq,
                &split.record0_layout.masked_inner_plaintext,
                &p_nonce,
                &v_nonce,
            );
            let rec0 = qs1_state
                .verify_record0(
                    &mut qs1_ctx,
                    rec0_seq,
                    &split.record0_layout,
                    &split.secret_bytes,
                    sid,
                )
                .await?;
            let body_recs = match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
                ServerMsg::BodyRecords { records, .. } => records,
                other => bail!("expected BodyRecords, got {other:?}"),
            };
            upstream.write_all(&rec0.to_wire()).await?;
            for r in &body_recs {
                upstream.write_all(&r.to_wire()).await?;
            }
            upstream.flush().await?;

            let mut saw_sybil = false;
            while let Some(rec) = read_tls_record_opt(&mut upstream).await? {
                send_ctrl(
                    &mut ctrl,
                    &ClientMsg::ServerRecord {
                        conn_id,
                        turn_id: 2,
                        record: rec,
                    },
                )
                .await?;
                match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
                    ServerMsg::ResponseChunk { plaintext, .. } => {
                        assert!(
                            plaintext.is_empty(),
                            "commit_before_decrypt leaked plaintext before Sybil check!"
                        );
                    }
                    ServerMsg::Error { message, .. } => {
                        assert!(
                            message.contains("SYBIL_DUPLICATE"),
                            "expected SYBIL_DUPLICATE, got: {message}"
                        );
                        saw_sybil = true;
                        break;
                    }
                    other => bail!("unexpected ServerMsg during Sybil stream: {other:?}"),
                }
            }
            assert!(saw_sybil, "expected SYBIL_DUPLICATE rejection on duplicate org");

            drop(upstream);
            drop(qs1_state);
            drop(qs1_ctx);
            send_ctrl(&mut ctrl, &ClientMsg::CloseConnection { conn_id }).await?;
            match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
                ServerMsg::Ack => {}
                ServerMsg::ConnectionClosed { .. } => {
                    bail!("CRITICAL-3 VULNERABILITY: CloseConnection revealed Z after commit_before_decrypt SYBIL_DUPLICATE!")
                }
                other => bail!("expected ServerMsg::Ack, got {other:?}"),
            }
        }

        send_ctrl(&mut ctrl, &ClientMsg::Shutdown).await?;
        let _ = recv_ctrl::<_, ServerMsg>(&mut ctrl).await;
        let _ = ctrl.close().await;
        mux_driver.close().await;
        v_task.abort();
        up_task.abort();
        Ok(())
    }

    /// [Audit1 CRITICAL-4 / Audit2 #1 & #4] `WsStartTurn` single-connection prompt-reset Sybil
    /// MUST be rejected (`SYBIL_DUPLICATE`), while `previous_response_id` continuation succeeds,
    /// and `--strict-body-zk` covers WS control frames (Ping/Close) cleanly!
    #[tokio::test]
    async fn adversarial_ws_prompt_reset_rejected_and_previous_response_id_succeeds() -> Result<()> {
        use crate::ws::parse_and_split_ws_upgrade;

        let host = "chatgpt.com";
        let keypair = Arc::new(PqDualKeypair::generate()?);
        let vk = keypair.verifying_key();
        let registry = Arc::new(TaskNullifierRegistry::new_in_memory());

        let up_listener = TcpListener::bind("127.0.0.1:0").await?;
        let up_addr = up_listener.local_addr()?;
        let up_task = tokio::spawn(async move {
            loop {
                let Ok((sock, _)) = up_listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let _ = serve_simulated_tls13_ws_upstream(sock).await;
                });
            }
        });

        let v_listener = TcpListener::bind("127.0.0.1:0").await?;
        let v_addr = v_listener.local_addr()?;
        let kp_srv = keypair.clone();
        let reg_srv = registry.clone();
        let v_task = tokio::spawn(async move {
            loop {
                let Ok((sock, _)) = v_listener.accept().await else {
                    break;
                };
                let kp = kp_srv.clone();
                let reg = reg_srv.clone();
                tokio::spawn(async move {
                    let mut vcfg = VerifierConfig::production(false)
                        .with_enforce_unique_task_nullifier(true)
                        .with_nullifier_registry(reg);
                    vcfg.allow_local_sim_no_webpki = true;
                    let _ = run_verifier_connection(sock, kp, vcfg).await;
                });
            }
        });

        let jwt = make_test_chatgpt_jwt("user-WsContinuity001", "acct-ws-001", "jti-c1", "sig-c1");
        let up_head = format!(
            "GET /backend-api/codex/responses HTTP/1.1\r\n\
             Host: 127.0.0.1:8443\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Version: 13\r\n\
             Authorization: Bearer {jwt}\r\n\
             \r\n"
        );
        let upgrade_split = parse_and_split_ws_upgrade(up_head.as_bytes(), host)?;

        // 1. previous_response_id continuation succeeds, wrong previous_response_id rejected!
        {
            let daemon = RelayDaemon::connect(
                RelayConfig {
                    verifier_addr: v_addr,
                    verifier_pubkey: Some(vk.clone()),
                    upstream_host: host.to_string(),
                    upstream_port: 443,
                    upstream_dial_override: Some(up_addr),
                    prefer_cnsa2: true,
                    strict_body_zk: true, // Also exercises Audit2 #4 strict_body_zk WS control frames!
                    keep_alive: true,
                    audit_out_dir: None,
                    skip_webpki_for_sim: true,
                    task_id: None,
                    commit_before_decrypt: false,
                }
                .with_task_id(Some("task-ws-prev-id".to_string())),
            )
            .await?;

            let mut ws = daemon.open_ws_session(&upgrade_split).await?.session;

            // Strict-body-zk Ping control frame must succeed!
            daemon
                .send_ws_control_frame(&mut ws, &WsMessage::Ping(b"strict-ping".to_vec()))
                .await?;
            let pong_rec = ws
                .read_next_upstream_tls_record()
                .await?
                .expect("expected server Pong");
            let mut pong_sink = Vec::new();
            assert_eq!(
                daemon
                    .process_ws_idle_server_record(&mut ws, pong_rec, &mut pong_sink)
                    .await?,
                WsIdleAction::Continue
            );

            // Turn 1 -> server emits response.id = "resp_ws_1"
            let t1 = serde_json::json!({
                "type": "response.create",
                "model": "gpt-5.4-codex",
                "instructions": "Strict WS continuity test.",
                "input": [{ "role": "user", "content": "Turn 1 prompt" }]
            })
            .to_string();
            let mut s1 = Vec::new();
            let r1 = daemon.execute_ws_turn(&mut ws, &t1, &mut s1).await?;
            r1.signed_receipt.verify(Some(&vk))?;

            // Turn 2 with matching previous_response_id = "resp_ws_1" + same model/instructions MUST SUCCEED!
            let t2 = serde_json::json!({
                "type": "response.create",
                "model": "gpt-5.4-codex",
                "instructions": "Strict WS continuity test.",
                "previous_response_id": "resp_ws_1",
                "input": [{ "role": "user", "content": "Turn 2 incremental item" }]
            })
            .to_string();
            let mut s2 = Vec::new();
            let r2 = daemon.execute_ws_turn(&mut ws, &t2, &mut s2).await?;
            r2.signed_receipt.verify(Some(&vk))?;

            // Turn 3 with WRONG previous_response_id MUST fail with SYBIL_DUPLICATE!
            let t3_bad = serde_json::json!({
                "type": "response.create",
                "model": "gpt-5.4-codex",
                "instructions": "Strict WS continuity test.",
                "previous_response_id": "resp_ws_FORGED",
                "input": [{ "role": "user", "content": "Forged branch" }]
            })
            .to_string();
            let mut s3 = Vec::new();
            let err3 = daemon
                .execute_ws_turn(&mut ws, &t3_bad, &mut s3)
                .await
                .expect_err("wrong previous_response_id MUST fail");
            assert!(
                format!("{err3:#}").contains("SYBIL_DUPLICATE"),
                "expected SYBIL_DUPLICATE, got: {err3:#}"
            );

            let _ = daemon.close_ws_session_and_audit(ws).await?;
            let _ = daemon.shutdown_and_audit(None).await?;
        }

        // 2. Single-connection prompt-reset Sybil (no previous_response_id) MUST fail with SYBIL_DUPLICATE!
        {
            let daemon = RelayDaemon::connect(
                RelayConfig {
                    verifier_addr: v_addr,
                    verifier_pubkey: Some(vk.clone()),
                    upstream_host: host.to_string(),
                    upstream_port: 443,
                    upstream_dial_override: Some(up_addr),
                    prefer_cnsa2: true,
                    strict_body_zk: false,
                    keep_alive: true,
                    audit_out_dir: None,
                    skip_webpki_for_sim: true,
                    task_id: None,
                    commit_before_decrypt: false,
                }
                .with_task_id(Some("task-ws-reset".to_string())),
            )
            .await?;

            let mut ws = daemon.open_ws_session(&upgrade_split).await?.session;
            let t1 = serde_json::json!({
                "type": "response.create",
                "model": "gpt-5.4-codex",
                "instructions": "WS prompt reset test.",
                "input": [{ "role": "user", "content": "Original question" }]
            })
            .to_string();
            let mut s1 = Vec::new();
            daemon.execute_ws_turn(&mut ws, &t1, &mut s1).await?;

            let t2_reset = serde_json::json!({
                "type": "response.create",
                "model": "gpt-5.4-codex",
                "instructions": "WS prompt reset test.",
                "input": [{ "role": "user", "content": "COMPLETELY UNRELATED SYBIL RESET" }]
            })
            .to_string();
            let mut s2 = Vec::new();
            let err_reset = daemon
                .execute_ws_turn(&mut ws, &t2_reset, &mut s2)
                .await
                .expect_err("single-connection WS prompt-reset Sybil MUST be rejected");
            assert!(
                format!("{err_reset:#}").contains("SYBIL_DUPLICATE"),
                "expected SYBIL_DUPLICATE, got: {err_reset:#}"
            );
            assert!(s2.is_empty());

            let audit = daemon
                .close_ws_session_and_audit(ws)
                .await?
                .expect("completed Turn 1 must still audit cleanly");
            assert!(audit.anti_body_tamper_ok);
            assert_eq!(daemon.recorded_audits().await.len(), 1);
            let _ = daemon.shutdown_and_audit(None).await?;
        }

        v_task.abort();
        up_task.abort();
        Ok(())
    }

    /// [Audit2 #3] `WsIdleServerRecord` on a sealed session after `AbortTurn` MUST be rejected
    /// because `close_for_turns()` sets `closed_for_turns = true` and drops `server_traffic`!
    #[tokio::test]
    async fn adversarial_ws_idle_server_record_rejected_after_abort_turn() -> Result<()> {
        use crate::ws::parse_and_split_ws_upgrade;

        let host = "chatgpt.com";
        let keypair = Arc::new(PqDualKeypair::generate()?);
        let vk = keypair.verifying_key();

        let up_listener = TcpListener::bind("127.0.0.1:0").await?;
        let up_addr = up_listener.local_addr()?;
        let up_task = tokio::spawn(async move {
            if let Ok((sock, _)) = up_listener.accept().await {
                let _ = serve_simulated_tls13_ws_upstream(sock).await;
            }
        });

        let v_listener = TcpListener::bind("127.0.0.1:0").await?;
        let v_addr = v_listener.local_addr()?;
        let kp_srv = keypair.clone();
        let v_task = tokio::spawn(async move {
            if let Ok((sock, _)) = v_listener.accept().await {
                let mut vcfg = VerifierConfig::production(false);
                vcfg.allow_local_sim_no_webpki = true;
                let _ = run_verifier_connection(sock, kp_srv, vcfg).await;
            }
        });

        let v_sock = TcpStream::connect(v_addr).await?;
        v_sock.set_nodelay(true)?;
        let pq_stream = client_connect_pq_authenticated(v_sock, Some(&vk)).await?;
        let (mux_handle, mux_driver) = spawn_mux(pq_stream)?;
        let mut ctrl = mux_handle.new_stream(b"ctrl")?;
        let mpz_session = build_mpz_session(mux_handle.clone());
        let ferret = DualFerretClient::new();

        send_ctrl(
            &mut ctrl,
            &ClientMsg::DaemonHello {
                protocol_version: DAEMON_PROTOCOL_VERSION,
            },
        )
        .await?;
        assert!(matches!(
            recv_ctrl::<_, ServerMsg>(&mut ctrl).await?,
            ServerMsg::DaemonHello { .. }
        ));

        let conn_id = 1u64;
        send_ctrl(
            &mut ctrl,
            &ClientMsg::OpenConnection {
                conn_id,
                host: host.to_string(),
                prefer_cnsa2: true,
            },
        )
        .await?;
        let (pq_share, x25519_pub) = match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
            ServerMsg::KeyShares {
                x25519_mlkem768_share,
                x25519_pub,
                ..
            } => (x25519_mlkem768_share, x25519_pub),
            other => bail!("expected KeyShares, got {other:?}"),
        };

        let mut upstream = TcpStream::connect(up_addr).await?;
        upstream.set_nodelay(true)?;
        let mut client_random = [0u8; 32];
        let mut session_id = [0u8; 32];
        fill_os_random(&mut client_random)?;
        fill_os_random(&mut session_id)?;
        let (ch_hs, ch_wire) = build_client_hello_pq_cnsa2(
            host,
            &client_random,
            &session_id,
            &pq_share,
            &x25519_pub,
            &[b"http/1.1"],
            true,
        );
        upstream.write_all(&ch_wire).await?;
        upstream.flush().await?;
        let sh_hs = read_server_hello_hs(&mut upstream).await?;

        send_ctrl(
            &mut ctrl,
            &ClientMsg::ServerHello {
                conn_id,
                ch_hs: ch_hs.clone(),
                sh_hs: sh_hs.clone(),
            },
        )
        .await?;
        let (cipher_suite, s_hs_traffic) = match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
            ServerMsg::ServerHandshakeKey {
                cipher_suite,
                s_hs_traffic,
                ..
            } => (cipher_suite, s_hs_traffic),
            other => bail!("expected ServerHandshakeKey, got {other:?}"),
        };
        let enc_hs_records =
            read_encrypted_server_handshake_flight(&mut upstream, cipher_suite, &s_hs_traffic)
                .await?;
        let s_hs_arr: [u8; 48] = s_hs_traffic.as_slice().try_into()?;
        let mut ch_sh = Vec::with_capacity(ch_hs.len() + sh_hs.len());
        ch_sh.extend_from_slice(&ch_hs);
        ch_sh.extend_from_slice(&sh_hs);
        let h_ch_sh = sha384_bytes(&ch_sh);
        let (h_ch_sf, _) =
            verify_server_handshake_local_sim_384(&ch_hs, &sh_hs, &enc_hs_records, &s_hs_arr)?;
        let hs_params = HandshakeParams::Sha384 {
            h_ch_sh,
            h_ch_sf,
            expected_s_hs_traffic: s_hs_arr,
        };

        send_ctrl(
            &mut ctrl,
            &ClientMsg::ServerHandshakeFlight {
                conn_id,
                enc_hs_records,
            },
        )
        .await?;
        let (z_len, cf_rec) = match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
            ServerMsg::HandshakeReady {
                z_len,
                client_finished_record,
                ..
            } => (z_len, client_finished_record),
            other => bail!("expected HandshakeReady, got {other:?}"),
        };
        send_ctrl(&mut ctrl, &ClientMsg::BeginQs1Init { conn_id }).await?;
        assert!(matches!(
            recv_ctrl::<_, ServerMsg>(&mut ctrl).await?,
            ServerMsg::Qs1InitReady { .. }
        ));
        let mut qs1_ctx = mpz_session.new_context()?;
        let mut qs1_state =
            Qs1ClientState::init_connection_with_suite(&mut qs1_ctx, &ferret, z_len, &hs_params)
                .await?;
        let ccs = RawRecord {
            typ: CONTENT_CHANGE_CIPHER_SPEC,
            version: [0x03, 0x03],
            payload: vec![0x01],
        };
        upstream.write_all(&ccs.to_wire()).await?;
        upstream.write_all(&cf_rec.to_wire()).await?;
        upstream.flush().await?;

        // Complete WS Upgrade (101 Switching Protocols)
        let jwt = make_test_chatgpt_jwt("user-WsIdleSeal001", "acct-seal-1", "jti-s1", "sig-s1");
        let up_head = format!(
            "GET /backend-api/codex/responses HTTP/1.1\r\n\
             Host: 127.0.0.1:8443\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Version: 13\r\n\
             Authorization: Bearer {jwt}\r\n\
             \r\n"
        );
        let upgrade_split = parse_and_split_ws_upgrade(up_head.as_bytes(), host)?;
        let mut p_nonce = [0u8; 32];
        fill_os_random(&mut p_nonce)?;
        send_ctrl(
            &mut ctrl,
            &ClientMsg::StartWsUpgrade {
                conn_id,
                layout: upgrade_split.record0_layout.clone(),
                p_nonce,
                task_id: None,
                jwt_nullifier_spec: None,
            },
        )
        .await?;
        let (rec0_seq, v_nonce) = match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
            ServerMsg::WsUpgradeReady {
                record0_seq,
                v_nonce,
                ..
            } => (record0_seq, v_nonce),
            other => bail!("expected WsUpgradeReady, got {other:?}"),
        };
        let sid = derive_joint_turn_sid(
            conn_id,
            0,
            rec0_seq,
            &upgrade_split.record0_layout.masked_inner_plaintext,
            &p_nonce,
            &v_nonce,
        );
        let rec0 = qs1_state
            .verify_record0(
                &mut qs1_ctx,
                rec0_seq,
                &upgrade_split.record0_layout,
                &upgrade_split.secret_bytes,
                sid,
            )
            .await?;
        assert!(matches!(
            recv_ctrl::<_, ServerMsg>(&mut ctrl).await?,
            ServerMsg::WsUpgradeRecord0Ok { conn_id: 1 }
        ));
        upstream.write_all(&rec0.to_wire()).await?;
        upstream.flush().await?;

        loop {
            let rec = read_tls_record_opt(&mut upstream)
                .await?
                .ok_or_else(|| anyhow!("upstream EOF during WS 101"))?;
            send_ctrl(&mut ctrl, &ClientMsg::WsServerRecord { conn_id, record: rec }).await?;
            match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
                ServerMsg::WsUpgradeProgress { ready_101: true, .. } => break,
                ServerMsg::WsUpgradeProgress { ready_101: false, .. } => continue,
                other => bail!("unexpected ServerMsg during WS 101: {other:?}"),
            }
        }

        // Start a WS turn, write the client frame to upstream so upstream produces encrypted server records,
        // then immediately AbortTurn!
        let ws_body = serde_json::to_vec(&serde_json::json!({
            "type": "response.create",
            "model": "gpt-5.4-codex",
            "input": [{ "role": "user", "content": "Oracle probe" }]
        }))?;
        fill_os_random(&mut p_nonce)?;
        send_ctrl(
            &mut ctrl,
            &ClientMsg::WsStartTurn {
                conn_id,
                turn_id: 1,
                body_delta: encode_body_delta(None, &ws_body),
                strict_body_zk: false,
                commit_before_decrypt: true,
                task_id: None,
                p_nonce,
            },
        )
        .await?;
        let ws_recs = match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
            ServerMsg::WsClientRecords { records, .. } => records,
            other => bail!("expected WsClientRecords, got {other:?}"),
        };
        for r in &ws_recs {
            upstream.write_all(&r.to_wire()).await?;
        }
        upstream.flush().await?;

        // Abort the turn (sealing session & dropping server_traffic)!
        send_ctrl(
            &mut ctrl,
            &ClientMsg::AbortTurn {
                conn_id,
                turn_id: 1,
                reason: "abort before reading server response".into(),
            },
        )
        .await?;
        assert!(matches!(
            recv_ctrl::<_, ServerMsg>(&mut ctrl).await?,
            ServerMsg::Ack
        ));

        // Read the server's encrypted response record and try to use WsIdleServerRecord as a decryption oracle!
        let leaked_rec = read_tls_record_opt(&mut upstream)
            .await?
            .ok_or_else(|| anyhow!("expected encrypted server response record"))?;
        send_ctrl(
            &mut ctrl,
            &ClientMsg::WsIdleServerRecord {
                conn_id,
                record: leaked_rec,
            },
        )
        .await?;
        match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
            ServerMsg::Error {
                conn_id: Some(1),
                message,
            } => {
                assert!(
                    message.contains("closed"),
                    "expected sealed/closed error on WsIdleServerRecord, got: {message}"
                );
            }
            other => bail!(
                "AUDIT2 #3 VULNERABILITY: WsIdleServerRecord decrypted record after AbortTurn: {other:?}"
            ),
        }

        // Also verify CloseConnection returns Ack (no Z!) because commit_before_decrypt was aborted!
        drop(upstream);
        drop(qs1_state);
        drop(qs1_ctx);
        send_ctrl(&mut ctrl, &ClientMsg::CloseConnection { conn_id }).await?;
        assert!(matches!(
            recv_ctrl::<_, ServerMsg>(&mut ctrl).await?,
            ServerMsg::Ack
        ));

        send_ctrl(&mut ctrl, &ClientMsg::Shutdown).await?;
        let _ = recv_ctrl::<_, ServerMsg>(&mut ctrl).await;
        let _ = ctrl.close().await;
        mux_driver.close().await;
        let _ = v_task.await;
        up_task.abort();
        Ok(())
    }

    async fn serve_simulated_openai_policy_upstream(
        mut sock: TcpStream,
        hits: Arc<AtomicUsize>,
    ) -> Result<()> {
        sock.set_nodelay(true)?;
        let ch_rec = read_tls_record_opt(&mut sock)
            .await?
            .ok_or_else(|| anyhow!("policy sim: EOF before ClientHello"))?;
        let ch_hs = ch_rec.payload;
        let (session_id, cipher_suite, pq_client_share) = parse_client_hello_for_sim(&ch_hs)?;
        let (server_pq_share, z64) = encapsulate_x25519_mlkem768_for_test(&pq_client_share)?;
        let mut server_random = [0u8; 32];
        fill_os_random(&mut server_random)?;

        let sh_hs = build_sim_server_hello(
            &server_random,
            &session_id,
            cipher_suite,
            GROUP_X25519_MLKEM768,
            &server_pq_share,
        );
        let sh_rec = RawRecord {
            typ: CONTENT_HANDSHAKE,
            version: [0x03, 0x03],
            payload: sh_hs.clone(),
        };
        let ccs = RawRecord {
            typ: CONTENT_CHANGE_CIPHER_SPEC,
            version: [0x03, 0x03],
            payload: vec![0x01],
        };
        let ee_msg = build_sim_encrypted_extensions_http11();

        let mut ch_sh = Vec::with_capacity(ch_hs.len() + sh_hs.len());
        ch_sh.extend_from_slice(&ch_hs);
        ch_sh.extend_from_slice(&sh_hs);
        let h_ch_sh = sha384_bytes(&ch_sh);
        let (_, _, s_hs) = derive_handshake_secrets_384(&z64, &h_ch_sh);
        let (s_hs_k, s_hs_iv) = derive_key_iv_256(&s_hs);

        let mut tr_ee = ch_sh.clone();
        tr_ee.extend_from_slice(&ee_msg);
        let th_ee = sha384_bytes(&tr_ee);
        let sf_key: [u8; 48] = hkdf_expand_label_384(&s_hs, b"finished", b"", 48)
            .try_into()
            .unwrap();
        let sf_vd = hmac_sha384_native(&sf_key, &th_ee);
        let mut sf_msg = Vec::with_capacity(52);
        sf_msg.push(HS_FINISHED);
        sf_msg.extend_from_slice(&[0, 0, 48]);
        sf_msg.extend_from_slice(&sf_vd);

        let rec_ee = encrypt_tls13_record_256(&s_hs_k, &s_hs_iv, 0, CONTENT_HANDSHAKE, &ee_msg)?;
        let rec_sf = encrypt_tls13_record_256(&s_hs_k, &s_hs_iv, 1, CONTENT_HANDSHAKE, &sf_msg)?;
        let mut out = Vec::new();
        out.extend_from_slice(&sh_rec.to_wire());
        out.extend_from_slice(&ccs.to_wire());
        out.extend_from_slice(&rec_ee.to_wire());
        out.extend_from_slice(&rec_sf.to_wire());
        sock.write_all(&out).await?;
        sock.flush().await?;

        tr_ee.extend_from_slice(&sf_msg);
        let h_ch_sf = sha384_bytes(&tr_ee);
        let native = derive_all_native_secrets_384(&z64, &h_ch_sh, &h_ch_sf);

        // Drain ClientFinished (skipping CCS).
        loop {
            let Some(rec) = read_tls_record_opt(&mut sock).await? else {
                return Ok(());
            };
            if rec.typ != CONTENT_CHANGE_CIPHER_SPEC {
                break;
            }
        }

        let mut c_seq = 0u64;
        let mut s_seq = 0u64;
        let mut plain_buf = Vec::new();

        loop {
            let (_req_head, req_body) = loop {
                if let Some(parsed) = try_consume_http_request(&mut plain_buf)? {
                    break parsed;
                }
                let Some(rec) = read_tls_record_opt(&mut sock).await? else {
                    return Ok(());
                };
                if rec.typ == CONTENT_CHANGE_CIPHER_SPEC {
                    continue;
                }
                let (ty, pt) = decrypt_tls13_record_256(
                    &native.client_key_0,
                    &native.client_iv_0,
                    c_seq,
                    &rec,
                )?;
                c_seq += 1;
                if ty == CONTENT_ALERT {
                    return Ok(());
                }
                if ty == CONTENT_APPLICATION_DATA {
                    plain_buf.extend_from_slice(&pt);
                }
            };

            hits.fetch_add(1, Ordering::SeqCst);
            let req_text = String::from_utf8_lossy(&req_body);
            let served_model = if req_text.contains("TRIGGER_SERVER_DOWNGRADE") {
                "gpt-6-astra"
            } else {
                "gpt-6.2-astra"
            };
            let resp_json = serde_json::json!({
                "id": "resp_pol_1",
                "model": served_model,
                "reasoning": { "effort": "high" },
                "output_text": "FrontierHigh attested answer."
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\n\
                 Content-Type: application/json\r\n\
                 Content-Length: {}\r\n\
                 Connection: keep-alive\r\n\
                 openai-organization: org-frontier-policy-001\r\n\
                 \r\n\
                 {resp_json}",
                resp_json.len()
            );
            let rec = encrypt_tls13_record_256(
                &native.server_key_0,
                &native.server_iv_0,
                s_seq,
                CONTENT_APPLICATION_DATA,
                resp.as_bytes(),
            )?;
            s_seq += 1;
            sock.write_all(&rec.to_wire()).await?;
            sock.flush().await?;
        }
    }

    /// Live `ModelPolicy` (`PolicyPreset::FrontierHigh`) + `require_commit_before_decrypt` test:
    /// - Rejects `commit_before_decrypt=false` when `task_id` is set (`POLICY_REJECTED`), 0 upstream hits.
    /// - Accepts `gpt-6.2-astra` + `reasoning.effort="high"` and populates reasoning effort receipt fields.
    /// - Rejects `gpt-6.2-astra` + `reasoning.effort="low"` BEFORE upstream receives bytes (`POLICY_REJECTED`).
    /// - Rejects `gpt-6-astra` BEFORE upstream receives bytes (`POLICY_REJECTED`).
    /// - Rejects server-side model downgrade (`gpt-6.2-astra` -> `gpt-6-astra`) with `POLICY_REJECTED` and 0 leaked bytes!
    #[tokio::test]
    async fn live_model_policy_frontier_high_and_server_downgrade_rejection() -> Result<()> {
        use crate::policy::PolicyPreset;

        let host = "api.openai.com";
        let keypair = Arc::new(PqDualKeypair::generate()?);
        let vk = keypair.verifying_key();
        let policy = PolicyPreset::FrontierHigh.to_policy();
        let upstream_hits = Arc::new(AtomicUsize::new(0));

        let up_listener = TcpListener::bind("127.0.0.1:0").await?;
        let up_addr = up_listener.local_addr()?;
        let hits_srv = upstream_hits.clone();
        let up_task = tokio::spawn(async move {
            loop {
                let Ok((sock, _)) = up_listener.accept().await else {
                    break;
                };
                let h = hits_srv.clone();
                tokio::spawn(async move {
                    let _ = serve_simulated_openai_policy_upstream(sock, h).await;
                });
            }
        });

        let v_listener = TcpListener::bind("127.0.0.1:0").await?;
        let v_addr = v_listener.local_addr()?;
        let kp_srv = keypair.clone();
        let pol_srv = policy.clone();
        let v_task = tokio::spawn(async move {
            loop {
                let Ok((sock, _)) = v_listener.accept().await else {
                    break;
                };
                let kp = kp_srv.clone();
                let pol = pol_srv.clone();
                tokio::spawn(async move {
                    let mut vcfg = VerifierConfig::production(false)
                        .with_require_commit_before_decrypt(true)
                        .with_model_policy(Some(pol));
                    vcfg.allow_local_sim_no_webpki = true;
                    let _ = run_verifier_connection(sock, kp, vcfg).await;
                });
            }
        });

        let build_req = |model: &str, effort: &str, prompt: &str| -> Result<SplitRequest> {
            let body = serde_json::to_vec(&serde_json::json!({
                "model": model,
                "reasoning": { "effort": effort },
                "input": [{ "role": "user", "content": prompt }]
            }))?;
            let head = format!(
                "POST /v1/responses HTTP/1.1\r\n\
                 Host: 127.0.0.1:8443\r\n\
                 Authorization: Bearer sk-openai-policy-test-secret-0001\r\n\
                 Content-Type: application/json\r\n\
                 Content-Length: {}\r\n\
                 Connection: keep-alive\r\n\
                 \r\n",
                body.len()
            );
            parse_and_split_http_request(head.as_bytes(), body, host)
        };

        // 0. require_commit_before_decrypt rejects commit_before_decrypt=false with task_id!
        {
            let daemon = RelayDaemon::connect(
                RelayConfig {
                    verifier_addr: v_addr,
                    verifier_pubkey: Some(vk.clone()),
                    upstream_host: host.to_string(),
                    upstream_port: 443,
                    upstream_dial_override: Some(up_addr),
                    prefer_cnsa2: true,
                    strict_body_zk: false,
                    keep_alive: false,
                    audit_out_dir: None,
                    skip_webpki_for_sim: true,
                    task_id: None,
                    commit_before_decrypt: false,
                }
                .with_task_id(Some("task-pol-0".to_string()))
                .with_commit_before_decrypt(false),
            )
            .await?;
            let req = build_req("gpt-6.2-astra", "high", "hello")?;
            let mut sink = Vec::new();
            let err = daemon
                .execute_turn(&req, &mut sink)
                .await
                .expect_err("require_commit_before_decrypt MUST reject commit_before_decrypt=false");
            assert!(
                format!("{err:#}").contains("POLICY_REJECTED"),
                "expected POLICY_REJECTED, got: {err:#}"
            );
            assert_eq!(upstream_hits.load(Ordering::SeqCst), 0);
            let _ = daemon.shutdown_and_audit(None).await;
        }

        let daemon = RelayDaemon::connect(
            RelayConfig {
                verifier_addr: v_addr,
                verifier_pubkey: Some(vk.clone()),
                upstream_host: host.to_string(),
                upstream_port: 443,
                upstream_dial_override: Some(up_addr),
                prefer_cnsa2: true,
                strict_body_zk: false,
                keep_alive: false,
                audit_out_dir: None,
                skip_webpki_for_sim: true,
                task_id: None,
                commit_before_decrypt: false,
            }
            .with_task_id(Some("task-pol-1".to_string()))
            .with_commit_before_decrypt(true),
        )
        .await?;

        // 1. Compliant request: gpt-6.2-astra + high -> ACCEPTED!
        let req_ok = build_req("gpt-6.2-astra", "high", "Solve benchmark")?;
        let mut sink_ok = Vec::new();
        let res_ok = daemon.execute_turn(&req_ok, &mut sink_ok).await?;
        let verified_ok = res_ok.signed_receipt.verify(Some(&vk))?;
        assert_eq!(
            res_ok.signed_receipt.payload.request_reasoning_effort.as_deref(),
            Some("high")
        );
        assert_eq!(
            res_ok.signed_receipt.payload.response_reasoning_effort.as_deref(),
            Some("high")
        );
        assert_eq!(
            res_ok.signed_receipt.payload.response_model.as_deref(),
            Some("gpt-6.2-astra")
        );
        verify_receipt_policy(&res_ok.signed_receipt, &verified_ok, &policy)?;
        assert_eq!(upstream_hits.load(Ordering::SeqCst), 1);

        // 2. Low effort: gpt-6.2-astra + low -> REJECTED BEFORE upstream receives bytes!
        let req_low = build_req("gpt-6.2-astra", "low", "Cheap low effort")?;
        let mut sink_low = Vec::new();
        let err_low = daemon
            .execute_turn(&req_low, &mut sink_low)
            .await
            .expect_err("low reasoning effort MUST be rejected");
        assert!(
            format!("{err_low:#}").contains("POLICY_REJECTED"),
            "expected POLICY_REJECTED for low effort, got: {err_low:#}"
        );
        assert!(sink_low.is_empty());
        assert_eq!(
            upstream_hits.load(Ordering::SeqCst),
            1,
            "low effort request MUST NOT reach upstream!"
        );

        // 3. Disallowed model: gpt-6-astra + high -> REJECTED BEFORE upstream receives bytes!
        let req_old = build_req("gpt-6-astra", "high", "Older model")?;
        let mut sink_old = Vec::new();
        let err_old = daemon
            .execute_turn(&req_old, &mut sink_old)
            .await
            .expect_err("disallowed model gpt-6-astra MUST be rejected");
        assert!(
            format!("{err_old:#}").contains("POLICY_REJECTED"),
            "expected POLICY_REJECTED for gpt-6-astra, got: {err_old:#}"
        );
        assert!(sink_old.is_empty());
        assert_eq!(
            upstream_hits.load(Ordering::SeqCst),
            1,
            "disallowed model request MUST NOT reach upstream!"
        );

        // 4. Server-side model downgrade: request asks gpt-6.2-astra + high, server replies gpt-6-astra!
        //    Verifier MUST reject post-response with POLICY_REJECTED, leak 0 plaintext bytes,
        //    and withhold Z on CloseConnection (returning Ack -> Relay handles cleanly)!
        let req_down = build_req("gpt-6.2-astra", "high", "TRIGGER_SERVER_DOWNGRADE")?;
        let mut sink_down = Vec::new();
        let err_down = daemon
            .execute_turn(&req_down, &mut sink_down)
            .await
            .expect_err("server-side model downgrade MUST be rejected");
        assert!(
            format!("{err_down:#}").contains("POLICY_REJECTED"),
            "expected POLICY_REJECTED for server downgrade, got: {err_down:#}"
        );
        assert!(
            sink_down.is_empty(),
            "commit_before_decrypt MUST leak 0 bytes on post-response POLICY_REJECTED"
        );
        assert_eq!(upstream_hits.load(Ordering::SeqCst), 2);

        let _ = daemon.shutdown_and_audit(None).await?;
        v_task.abort();
        up_task.abort();
        Ok(())
    }

    /// Offline `verify_receipt_policy` + Wave B1 unit checks (host-scoped primary classification,
    /// competing transcript arrays, OpenAI string input, `thought: true` / user-stop continuity,
    /// `task_id`/nullifier chain binding, `chatgpt.com` `ChatgptUserId` pinning, Google project rules).
    #[test]
    fn offline_verify_receipt_policy_and_wave_b1_invariants() -> Result<()> {
        use crate::policy::PolicyPreset;

        let kp = PqDualKeypair::generate()?;
        let vk = kp.verifying_key();
        let policy = PolicyPreset::FrontierHigh.to_policy();

        let make_policy_receipt = |req_json: &Value,
                                   resp_json: &Value,
                                   meta_resp_model: Option<&str>,
                                   task_id: Option<&str>,
                                   nullifier: Option<&str>|
         -> Result<SignedReceipt> {
            let req_bytes = serde_json::to_vec(req_json)?;
            let resp_bytes = serde_json::to_vec(resp_json)?;
            let req_zstd = zstd::encode_all(req_bytes.as_slice(), 3)?;
            let resp_zstd = zstd::encode_all(resp_bytes.as_slice(), 3)?;
            let payload = NoldorReceipt {
                protocol: RECEIPT_PROTOCOL_ID.to_string(),
                timestamp_utc: "2026-12-08T12:00:00Z".to_string(),
                host: "api.openai.com".to_string(),
                tls_version: "TLS 1.3".to_string(),
                cipher_suite: "TLS_AES_256_GCM_SHA384".to_string(),
                key_exchange_group: "X25519MLKEM768".to_string(),
                base_ot: "ML-KEM-1024+ChouOrlandi".to_string(),
                signature_scheme: "ML-DSA-87+SLH-DSA-SHA2-256f".to_string(),
                request_line: "POST /v1/responses HTTP/1.1".to_string(),
                request_headers_masked: "POST /v1/responses HTTP/1.1\r\nHost: api.openai.com\r\n\r\n"
                    .to_string(),
                record0_masked_sha384: hex::encode(sha384_bytes(b"masked")),
                secret_header_names: vec!["authorization".to_string()],
                request_body_sha384: hex::encode(sha384_bytes(&req_bytes)),
                request_body_bytes: req_bytes.len(),
                request_model: req_json
                    .get("model")
                    .and_then(Value::as_str)
                    .map(str::to_string),
                request_prompt_preview: "prompt".to_string(),
                request_body_encoding: "identity".to_string(),
                request_body_zstd_b64: base64_encode(&req_zstd),
                body_commit_sha384: hex::encode(sha384_bytes(b"commit")),
                strict_body_zk: false,
                response_status: "HTTP/1.1 200 OK".to_string(),
                response_status_code: 200,
                response_headers_redacted: vec![],
                response_body_sha384: hex::encode(sha384_bytes(&resp_bytes)),
                response_body_bytes: resp_bytes.len(),
                response_model: meta_resp_model.map(str::to_string),
                response_text_preview: "Answer.".to_string(),
                response_body_zstd_b64: base64_encode(&resp_zstd),
                server_cert_leaf_sha384: hex::encode(sha384_bytes(b"leaf")),
                turn_index: 1,
                conn_id: 1,
                reused_tls_connection: false,
                task_id: task_id.map(str::to_string),
                account_nullifier_sha384: nullifier.map(str::to_string),
                nullifier_source: nullifier.map(|_| "response:openai-organization".to_string()),
                commit_before_decrypt: true,
                request_reasoning_effort: Some("high".to_string()),
                response_reasoning_effort: Some("high".to_string()),
                noldor_version: Some(crate::VERSION.to_string()),
            };
            SignedReceipt::sign(payload, &kp)
        };

        // 1. Offline verify_receipt_policy: compliant passes, non-compliant rejected!
        let ok_rcpt = make_policy_receipt(
            &serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": { "effort": "high" },
                "input": "Hello"
            }),
            &serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": { "effort": "high" },
                "output_text": "Answer."
            }),
            Some("gpt-6.2-astra"),
            Some("task-1"),
            Some(&"a".repeat(96)),
        )?;
        let ok_ver = ok_rcpt.verify(Some(&vk))?;
        verify_receipt_policy(&ok_rcpt, &ok_ver, &policy)?;

        // Non-compliant: low reasoning effort
        let low_rcpt = make_policy_receipt(
            &serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": { "effort": "low" },
                "input": "Hello"
            }),
            &serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": { "effort": "low" },
                "output_text": "Answer."
            }),
            Some("gpt-6.2-astra"),
            None,
            None,
        )?;
        let low_ver = low_rcpt.verify(Some(&vk))?;
        let low_err = verify_receipt_policy(&low_rcpt, &low_ver, &policy)
            .expect_err("low effort receipt MUST fail offline policy check");
        assert!(format!("{low_err:#}").contains("POLICY_REJECTED"));

        // Non-compliant: server downgraded response model even if metadata lies
        let down_rcpt = make_policy_receipt(
            &serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": { "effort": "high" },
                "input": "Hello"
            }),
            &serde_json::json!({
                "model": "gpt-6-astra",
                "output_text": "Answer."
            }),
            Some("gpt-6.2-astra"),
            None,
            None,
        )?;
        let down_ver = down_rcpt.verify(Some(&vk))?;
        let down_err = verify_receipt_policy(&down_rcpt, &down_ver, &policy)
            .expect_err("downgraded response body MUST fail offline policy check");
        assert!(format!("{down_err:#}").contains("POLICY_REJECTED"));

        // 2. Host-scoped canonical `is_primary_http_inference`
        assert!(!is_primary_http_inference(
            "api.anthropic.com",
            "POST",
            "/v1/messages/count_tokens"
        ));
        assert!(!is_primary_http_inference(
            "api.anthropic.com",
            "POST",
            "/api/event_logging/batch"
        ));
        assert!(is_primary_http_inference(
            "api.openai.com",
            "POST",
            "/v1/messages/count_tokens"
        ));
        assert!(is_primary_http_inference(
            "chatgpt.com",
            "POST",
            "/v1internal:loadCodeAssist"
        ));
        assert!(!is_primary_http_inference(
            "daily-cloudcode-pa.googleapis.com",
            "POST",
            "/v1internal:loadCodeAssist"
        ));
        assert!(is_primary_http_inference(
            "api.anthropic.com",
            "POST",
            "/v1/messages/../messages/count_tokens"
        ));
        assert!(is_primary_http_inference(
            "api.anthropic.com",
            "POST",
            "//v1/messages/count_tokens"
        ));
        assert!(is_primary_http_inference(
            "api.anthropic.com",
            "POST",
            "/v1/messages/count_tokens;foo=1"
        ));

        // 3. Competing transcript arrays & context mutations rejected in primary_request_extends_previous
        let p_base = br#"{"model":"claude-opus-5-5","system_instruction":"sys1","cachedContent":"cache-a","messages":[{"role":"user","content":"hi"}]}"#;
        let r_base = br#"{"content":[{"type":"text","text":"hello back"}]}"#;
        let c_ok = br#"{"model":"claude-opus-5-5","system_instruction":"sys1","cachedContent":"cache-a","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello back"},{"role":"user","content":"next"}]}"#;
        assert!(primary_request_extends_previous(
            p_base,
            c_ok,
            Some(r_base),
            "hello back"
        ));
        // Competing keys (messages + input) MUST be rejected!
        let c_competing = br#"{"model":"claude-opus-5-5","system_instruction":"sys1","cachedContent":"cache-a","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello back"},{"role":"user","content":"next"}],"input":[{"role":"user","content":"sneaky"}]}"#;
        assert!(!primary_request_extends_previous(
            p_base,
            c_competing,
            Some(r_base),
            "hello back"
        ));
        // Mutated cachedContent / model MUST be rejected!
        let c_bad_cache = br#"{"model":"claude-opus-5-5","system_instruction":"sys1","cachedContent":"cache-b","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello back"},{"role":"user","content":"next"}]}"#;
        assert!(!primary_request_extends_previous(
            p_base,
            c_bad_cache,
            Some(r_base),
            "hello back"
        ));
        let c_bad_model = br#"{"model":"claude-haiku-4-5","system_instruction":"sys1","cachedContent":"cache-a","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello back"},{"role":"user","content":"next"}]}"#;
        assert!(!primary_request_extends_previous(
            p_base,
            c_bad_model,
            Some(r_base),
            "hello back"
        ));
        // Assistant reply smuggled AFTER a user item MUST be rejected!
        let c_smuggled_asst = br#"{"model":"claude-opus-5-5","system_instruction":"sys1","cachedContent":"cache-a","messages":[{"role":"user","content":"hi"},{"role":"user","content":"hijack"},{"role":"assistant","content":"hello back"}]}"#;
        assert!(!primary_request_extends_previous(
            p_base,
            c_smuggled_asst,
            Some(r_base),
            "hello back"
        ));

        // 4. verify_receipt_chain: OpenAI string input -> array succeeds; mismatched task_id/nullifier fails!
        let mut r2_ok = make_policy_receipt(
            &serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": { "effort": "high" },
                "input": [
                    { "role": "user", "content": "Hello" },
                    { "role": "assistant", "content": "Answer." },
                    { "role": "user", "content": "Follow up" }
                ]
            }),
            &serde_json::json!({
                "model": "gpt-6.2-astra",
                "output_text": "Second answer."
            }),
            Some("gpt-6.2-astra"),
            Some("task-1"),
            Some(&"a".repeat(96)),
        )?;
        r2_ok.payload.turn_index = 2;
        r2_ok.payload.timestamp_utc = "2026-12-08T12:00:05Z".to_string();
        let r2_ok = SignedReceipt::sign(r2_ok.payload, &kp)?;
        let chain_ok = verify_receipt_chain(&[ok_rcpt.clone(), r2_ok.clone()], Some(&vk))?;
        assert!(chain_ok.chain_verified);

        let mut r2_diff_task = r2_ok.payload.clone();
        r2_diff_task.task_id = Some("task-DIFFERENT".to_string());
        let r2_diff_task = SignedReceipt::sign(r2_diff_task, &kp)?;
        let chain_diff_task = verify_receipt_chain(&[ok_rcpt, r2_diff_task], Some(&vk))?;
        assert!(!chain_diff_task.chain_verified);

        // 5. Google project canonicalization & :loadCodeAssist override detection
        assert_eq!(
            canonicalize_google_project_id("  Projects/My-Proj-123  ").as_deref(),
            Some("my-proj-123")
        );
        assert!(load_code_assist_request_has_project_override(
            br#"{"cloudaicompanionProject":"caller-override"}"#
        )?);
        assert!(!load_code_assist_request_has_project_override(
            br#"{"metadata":{"ideType":"ANTIGRAVITY"}}"#
        )?);

        Ok(())
    }

    // ========================================================================
    // Audits 2, 3, & 4 Protocol Hardening Regression Tests
    // ========================================================================

    /// [Audit2 CRITICAL-1 / Audit3 CRITICAL-1] Keep-alive HTTP sessions MUST reject
    /// `task_id: None` interleaving after a task nullifier is registered, AND reject attaching
    /// `task_id: Some(...)` to a session started without `task_id`!
    #[tokio::test]
    async fn hardening_keep_alive_task_id_none_interleaving_rejected() -> Result<()> {
        let host = "api.anthropic.com";
        let keypair = Arc::new(PqDualKeypair::generate()?);
        let vk = keypair.verifying_key();
        let registry = Arc::new(TaskNullifierRegistry::new_in_memory());

        let up_listener = TcpListener::bind("127.0.0.1:0").await?;
        let up_addr = up_listener.local_addr()?;
        let up_task = tokio::spawn(async move {
            loop {
                let Ok((sock, _)) = up_listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let _ =
                        serve_simulated_tls13_upstream_with_org(sock, "org-interleave-001").await;
                });
            }
        });

        let v_listener = TcpListener::bind("127.0.0.1:0").await?;
        let v_addr = v_listener.local_addr()?;
        let kp_srv = keypair.clone();
        let reg_srv = registry.clone();
        let v_task = tokio::spawn(async move {
            loop {
                let Ok((sock, _)) = v_listener.accept().await else {
                    break;
                };
                let kp = kp_srv.clone();
                let reg = reg_srv.clone();
                tokio::spawn(async move {
                    let mut vcfg = VerifierConfig::production(false)
                        .with_enforce_unique_task_nullifier(true)
                        .with_nullifier_registry(reg)
                        .with_require_commit_before_decrypt(true);
                    vcfg.allow_local_sim_no_webpki = true;
                    let _ = run_verifier_connection(sock, kp, vcfg).await;
                });
            }
        });

        // Connect raw PQ + mux client to Verifier so we can craft adversarial keep-alive turns
        // directly (dropping `task_id` to `None` on Turn 2 of the SAME active TLS session!).
        let v_sock = TcpStream::connect(v_addr).await?;
        v_sock.set_nodelay(true)?;
        let pq_stream = client_connect_pq_authenticated(v_sock, Some(&vk)).await?;
        let (mux_handle, mux_driver) = spawn_mux(pq_stream)?;
        let mut ctrl = mux_handle.new_stream(b"ctrl")?;
        let mpz_session = build_mpz_session(mux_handle.clone());
        let ferret = DualFerretClient::new();

        send_ctrl(
            &mut ctrl,
            &ClientMsg::DaemonHello {
                protocol_version: DAEMON_PROTOCOL_VERSION,
            },
        )
        .await?;
        assert!(matches!(
            recv_ctrl::<_, ServerMsg>(&mut ctrl).await?,
            ServerMsg::DaemonHello { .. }
        ));

        async fn open_session(
            conn_id: u64,
            host: &str,
            up_addr: SocketAddr,
            ctrl: &mut MuxStream,
            mpz_session: &MpzSession,
            ferret: &DualFerretClient,
        ) -> Result<(TcpStream, MpzContext, Qs1ClientState)> {
            send_ctrl(
                ctrl,
                &ClientMsg::OpenConnection {
                    conn_id,
                    host: host.to_string(),
                    prefer_cnsa2: true,
                },
            )
            .await?;
            let (pq_share, x25519_pub) = match recv_ctrl::<_, ServerMsg>(ctrl).await? {
                ServerMsg::KeyShares {
                    x25519_mlkem768_share,
                    x25519_pub,
                    ..
                } => (x25519_mlkem768_share, x25519_pub),
                other => bail!("expected KeyShares, got {other:?}"),
            };
            let mut upstream = TcpStream::connect(up_addr).await?;
            upstream.set_nodelay(true)?;
            let mut client_random = [0u8; 32];
            let mut session_id = [0u8; 32];
            fill_os_random(&mut client_random)?;
            fill_os_random(&mut session_id)?;
            let (ch_hs, ch_wire) = build_client_hello_pq_cnsa2(
                host,
                &client_random,
                &session_id,
                &pq_share,
                &x25519_pub,
                &[b"http/1.1"],
                true,
            );
            upstream.write_all(&ch_wire).await?;
            upstream.flush().await?;
            let sh_hs = read_server_hello_hs(&mut upstream).await?;
            send_ctrl(
                ctrl,
                &ClientMsg::ServerHello {
                    conn_id,
                    ch_hs: ch_hs.clone(),
                    sh_hs: sh_hs.clone(),
                },
            )
            .await?;
            let (cipher_suite, s_hs_traffic) = match recv_ctrl::<_, ServerMsg>(ctrl).await? {
                ServerMsg::ServerHandshakeKey {
                    cipher_suite,
                    s_hs_traffic,
                    ..
                } => (cipher_suite, s_hs_traffic),
                other => bail!("expected ServerHandshakeKey, got {other:?}"),
            };
            let enc_hs_records =
                read_encrypted_server_handshake_flight(&mut upstream, cipher_suite, &s_hs_traffic)
                    .await?;
            let s_hs_arr: [u8; 48] = s_hs_traffic.as_slice().try_into()?;
            let mut ch_sh = Vec::with_capacity(ch_hs.len() + sh_hs.len());
            ch_sh.extend_from_slice(&ch_hs);
            ch_sh.extend_from_slice(&sh_hs);
            let h_ch_sh = sha384_bytes(&ch_sh);
            let (h_ch_sf, _) =
                verify_server_handshake_local_sim_384(&ch_hs, &sh_hs, &enc_hs_records, &s_hs_arr)?;
            let hs_params = HandshakeParams::Sha384 {
                h_ch_sh,
                h_ch_sf,
                expected_s_hs_traffic: s_hs_arr,
            };
            send_ctrl(
                ctrl,
                &ClientMsg::ServerHandshakeFlight {
                    conn_id,
                    enc_hs_records,
                },
            )
            .await?;
            let (z_len, cf_rec) = match recv_ctrl::<_, ServerMsg>(ctrl).await? {
                ServerMsg::HandshakeReady {
                    z_len,
                    client_finished_record,
                    ..
                } => (z_len, client_finished_record),
                other => bail!("expected HandshakeReady, got {other:?}"),
            };
            send_ctrl(ctrl, &ClientMsg::BeginQs1Init { conn_id }).await?;
            assert!(matches!(
                recv_ctrl::<_, ServerMsg>(ctrl).await?,
                ServerMsg::Qs1InitReady { .. }
            ));
            let mut qs1_ctx = mpz_session.new_context()?;
            let qs1_state = Qs1ClientState::init_connection_with_suite(
                &mut qs1_ctx,
                ferret,
                z_len,
                &hs_params,
            )
            .await?;
            let ccs = RawRecord {
                typ: CONTENT_CHANGE_CIPHER_SPEC,
                version: [0x03, 0x03],
                payload: vec![0x01],
            };
            upstream.write_all(&ccs.to_wire()).await?;
            upstream.write_all(&cf_rec.to_wire()).await?;
            upstream.flush().await?;
            Ok((upstream, qs1_ctx, qs1_state))
        }

        let build_req = |prompt: &str| -> Result<SplitRequest> {
            let body = serde_json::to_vec(&serde_json::json!({
                "model": "claude-opus-4-6",
                "max_tokens": 64,
                "messages": [{ "role": "user", "content": prompt }]
            }))?;
            let head = format!(
                "POST /v1/messages HTTP/1.1\r\n\
                 Host: 127.0.0.1:8443\r\n\
                 Authorization: Bearer sk-ant-interleave-secret-0001\r\n\
                 Content-Type: application/json\r\n\
                 Content-Length: {}\r\n\
                 Connection: keep-alive\r\n\
                 \r\n",
                body.len()
            );
            parse_and_split_http_request(head.as_bytes(), body, host)
        };

        // Case A: Complete Turn 1 with task_id=Some("task-interleave-1"), then try Turn 2 with
        // task_id=None on the SAME keep-alive session -> MUST reject with SYBIL_DUPLICATE!
        {
            let conn_id = 1u64;
            let (mut upstream, mut qs1_ctx, mut qs1_state) =
                open_session(conn_id, host, up_addr, &mut ctrl, &mpz_session, &ferret).await?;
            let split1 = build_req("Turn 1 honest prompt")?;
            let mut p_nonce = [0u8; 32];
            fill_os_random(&mut p_nonce)?;
            send_ctrl(
                &mut ctrl,
                &ClientMsg::StartTurn {
                    conn_id,
                    turn_id: 1,
                    layout: split1.record0_layout.clone(),
                    body_delta: encode_body_delta(None, &split1.body),
                    strict_body_zk: false,
                    commit_before_decrypt: true,
                    task_id: Some("task-interleave-1".to_string()),
                    jwt_nullifier_spec: None,
                    p_nonce,
                },
            )
            .await?;
            let (record0_seq, v_nonce) = match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
                ServerMsg::TurnReady {
                    record0_seq,
                    v_nonce,
                    ..
                } => (record0_seq, v_nonce),
                other => bail!("expected TurnReady, got {other:?}"),
            };
            let sid = derive_joint_turn_sid(
                conn_id,
                1,
                record0_seq,
                &split1.record0_layout.masked_inner_plaintext,
                &p_nonce,
                &v_nonce,
            );
            let (rec0, _) = qs1_state
                .verify_record0_with_nullifier(
                    &mut qs1_ctx,
                    record0_seq,
                    &split1.record0_layout,
                    &split1.secret_bytes,
                    sid,
                    None,
                )
                .await?;
            let body_recs = match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
                ServerMsg::BodyRecords { records, .. } => records,
                other => bail!("expected BodyRecords, got {other:?}"),
            };
            upstream.write_all(&rec0.to_wire()).await?;
            for r in &body_recs {
                upstream.write_all(&r.to_wire()).await?;
            }
            upstream.flush().await?;
            loop {
                let rec = read_tls_record_opt(&mut upstream)
                    .await?
                    .ok_or_else(|| anyhow!("unexpected upstream EOF"))?;
                send_ctrl(
                    &mut ctrl,
                    &ClientMsg::ServerRecord {
                        conn_id,
                        turn_id: 1,
                        record: rec,
                    },
                )
                .await?;
                match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
                    ServerMsg::ResponseChunk { is_complete, .. } => {
                        if is_complete {
                            break;
                        }
                    }
                    other => bail!("expected ResponseChunk, got {other:?}"),
                }
            }
            assert!(matches!(
                recv_ctrl::<_, ServerMsg>(&mut ctrl).await?,
                ServerMsg::TurnComplete { .. }
            ));

            // Now attempt interleaving bypass: Turn 2 on SAME conn_id with `task_id: None`!
            let split_bypass = build_req("UNRELATED RESET VIA task_id=None")?;
            send_ctrl(
                &mut ctrl,
                &ClientMsg::StartTurn {
                    conn_id,
                    turn_id: 2,
                    layout: split_bypass.record0_layout.clone(),
                    body_delta: encode_body_delta(Some(&split1.body), &split_bypass.body),
                    strict_body_zk: false,
                    commit_before_decrypt: false,
                    task_id: None,
                    jwt_nullifier_spec: None,
                    p_nonce,
                },
            )
            .await?;
            match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
                ServerMsg::Error { message, .. } => {
                    assert!(
                        message.contains("SYBIL_DUPLICATE"),
                        "dropping task_id to None MUST fail with SYBIL_DUPLICATE, got: {message}"
                    );
                }
                other => bail!("expected SYBIL_DUPLICATE Error for task_id=None, got: {other:?}"),
            }
            drop(upstream);
            send_ctrl(&mut ctrl, &ClientMsg::CloseConnection { conn_id }).await?;
            let _ = recv_ctrl::<_, ServerMsg>(&mut ctrl).await?;
        }

        // Case B: Start session with `task_id: None`, then try attaching `task_id: Some(...)`
        // -> MUST reject with SYBIL_DUPLICATE!
        {
            let conn_id = 2u64;
            let (mut upstream, mut qs1_ctx, mut qs1_state) =
                open_session(conn_id, host, up_addr, &mut ctrl, &mpz_session, &ferret).await?;
            let split1 = build_req("Stateless Turn 1")?;
            let mut p_nonce = [0u8; 32];
            fill_os_random(&mut p_nonce)?;
            send_ctrl(
                &mut ctrl,
                &ClientMsg::StartTurn {
                    conn_id,
                    turn_id: 3,
                    layout: split1.record0_layout.clone(),
                    body_delta: encode_body_delta(None, &split1.body),
                    strict_body_zk: false,
                    commit_before_decrypt: false,
                    task_id: None,
                    jwt_nullifier_spec: None,
                    p_nonce,
                },
            )
            .await?;
            let (record0_seq, v_nonce) = match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
                ServerMsg::TurnReady {
                    record0_seq,
                    v_nonce,
                    ..
                } => (record0_seq, v_nonce),
                other => bail!("expected TurnReady, got {other:?}"),
            };
            let sid = derive_joint_turn_sid(
                conn_id,
                3,
                record0_seq,
                &split1.record0_layout.masked_inner_plaintext,
                &p_nonce,
                &v_nonce,
            );
            let (rec0, _) = qs1_state
                .verify_record0_with_nullifier(
                    &mut qs1_ctx,
                    record0_seq,
                    &split1.record0_layout,
                    &split1.secret_bytes,
                    sid,
                    None,
                )
                .await?;
            let body_recs = match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
                ServerMsg::BodyRecords { records, .. } => records,
                other => bail!("expected BodyRecords, got {other:?}"),
            };
            upstream.write_all(&rec0.to_wire()).await?;
            for r in &body_recs {
                upstream.write_all(&r.to_wire()).await?;
            }
            upstream.flush().await?;
            loop {
                let rec = read_tls_record_opt(&mut upstream)
                    .await?
                    .ok_or_else(|| anyhow!("unexpected upstream EOF"))?;
                send_ctrl(
                    &mut ctrl,
                    &ClientMsg::ServerRecord {
                        conn_id,
                        turn_id: 3,
                        record: rec,
                    },
                )
                .await?;
                match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
                    ServerMsg::ResponseChunk { is_complete, .. } => {
                        if is_complete {
                            break;
                        }
                    }
                    other => bail!("expected ResponseChunk, got {other:?}"),
                }
            }
            assert!(matches!(
                recv_ctrl::<_, ServerMsg>(&mut ctrl).await?,
                ServerMsg::TurnComplete { .. }
            ));

            // Attempt attaching task_id=Some("task-late") onto stateless session -> SYBIL_DUPLICATE!
            let split2 = build_req("Late attach task_id")?;
            send_ctrl(
                &mut ctrl,
                &ClientMsg::StartTurn {
                    conn_id,
                    turn_id: 4,
                    layout: split2.record0_layout.clone(),
                    body_delta: encode_body_delta(Some(&split1.body), &split2.body),
                    strict_body_zk: false,
                    commit_before_decrypt: true,
                    task_id: Some("task-late".to_string()),
                    jwt_nullifier_spec: None,
                    p_nonce,
                },
            )
            .await?;
            match recv_ctrl::<_, ServerMsg>(&mut ctrl).await? {
                ServerMsg::Error { message, .. } => {
                    assert!(
                        message.contains("SYBIL_DUPLICATE"),
                        "attaching task_id to stateless session MUST fail with SYBIL_DUPLICATE, got: {message}"
                    );
                }
                other => bail!("expected SYBIL_DUPLICATE Error for late attach, got: {other:?}"),
            }
            drop(upstream);
            send_ctrl(&mut ctrl, &ClientMsg::CloseConnection { conn_id }).await?;
            let _ = recv_ctrl::<_, ServerMsg>(&mut ctrl).await?;
        }

        send_ctrl(&mut ctrl, &ClientMsg::Shutdown).await?;
        let _ = recv_ctrl::<_, ServerMsg>(&mut ctrl).await?;
        let _ = ctrl.close().await;
        mux_driver.close().await;
        v_task.abort();
        up_task.abort();
        Ok(())
    }

    /// [Audit2 HIGH-1 / Audit3 HIGH-4] Google `:loadCodeAssist` MUST reject nested `duetProject`
    /// / `project` JSON overrides, disallowed query parameters (`?cloudaicompanionProject=...`),
    /// `x-goog-user-project` headers, duplicate JSON keys, AND enforce these unconditionally even
    /// when `task_id == None` and `enforce_unique_task_nullifier == false`!
    #[tokio::test]
    async fn hardening_google_load_code_assist_overrides_rejected() -> Result<()> {
        // 1. Unit checks on recursive JSON override & query-param checks.
        assert!(load_code_assist_request_has_project_override(
            br#"{"metadata":{"duetProject":"proj-evil"}}"#
        )?);
        assert!(load_code_assist_request_has_project_override(
            br#"{"metadata":{"duet_project":"proj-evil"}}"#
        )?);
        assert!(load_code_assist_request_has_project_override(
            br#"{"nested":[{"project":"proj-evil"}]}"#
        )?);
        assert!(
            load_code_assist_request_has_project_override(
                br#"{"cloudaicompanionProject":null,"cloudaicompanionProject":"proj-evil"}"#
            )
            .is_err(),
            "duplicate JSON keys in :loadCodeAssist MUST be rejected"
        );
        assert!(!load_code_assist_request_has_project_override(
            br#"{"metadata":{"ideType":"ANTIGRAVITY"}}"#
        )?);

        assert!(!load_code_assist_target_has_disallowed_query(
            "/v1internal:loadCodeAssist"
        ));
        assert!(!load_code_assist_target_has_disallowed_query(
            "/v1internal:loadCodeAssist?alt=json"
        ));
        assert!(!load_code_assist_target_has_disallowed_query(
            "/v1internal:loadCodeAssist?$alt=json"
        ));
        assert!(load_code_assist_target_has_disallowed_query(
            "/v1internal:loadCodeAssist?cloudaicompanionProject=evil"
        ));
        assert!(load_code_assist_target_has_disallowed_query(
            "/v1internal:loadCodeAssist?alt=json&project=evil"
        ));

        // 2. Live stateless Verifier check (task_id=None, enforce_unique_task_nullifier=false)!
        let host = "daily-cloudcode-pa.googleapis.com";
        let keypair = Arc::new(PqDualKeypair::generate()?);
        let vk = keypair.verifying_key();

        let up_listener = TcpListener::bind("127.0.0.1:0").await?;
        let up_addr = up_listener.local_addr()?;
        let up_task = tokio::spawn(async move {
            loop {
                let Ok((sock, _)) = up_listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let _ = serve_simulated_tls13_upstream(sock).await;
                });
            }
        });

        let v_listener = TcpListener::bind("127.0.0.1:0").await?;
        let v_addr = v_listener.local_addr()?;
        let kp_srv = keypair.clone();
        let v_task = tokio::spawn(async move {
            loop {
                let Ok((sock, _)) = v_listener.accept().await else {
                    break;
                };
                let kp = kp_srv.clone();
                tokio::spawn(async move {
                    let mut vcfg = VerifierConfig::production(false);
                    vcfg.allow_local_sim_no_webpki = true;
                    let _ = run_verifier_connection(sock, kp, vcfg).await;
                });
            }
        });

        let daemon = RelayDaemon::connect(RelayConfig {
            verifier_addr: v_addr,
            verifier_pubkey: Some(vk),
            upstream_host: host.to_string(),
            upstream_port: 443,
            upstream_dial_override: Some(up_addr),
            prefer_cnsa2: true,
            strict_body_zk: false,
            keep_alive: false,
            audit_out_dir: None,
            skip_webpki_for_sim: true,
            task_id: None,
            commit_before_decrypt: false,
        })
        .await?;

        // 2a. Nested metadata.duetProject override (stateless task_id=None!) -> POLICY_REJECTED!
        let body_duet = br#"{"metadata":{"ideType":"ANTIGRAVITY","duetProject":"proj-evil"}}"#.to_vec();
        let head_duet = format!(
            "POST /v1internal:loadCodeAssist HTTP/1.1\r\n\
             Host: 127.0.0.1:8443\r\n\
             Authorization: Bearer ya29.google-secret-token-001\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\
             \r\n",
            body_duet.len()
        );
        let split_duet = parse_and_split_http_request(head_duet.as_bytes(), body_duet, host)?;
        let mut sink = Vec::new();
        let err_duet = daemon
            .execute_turn(&split_duet, &mut sink)
            .await
            .expect_err("metadata.duetProject override MUST be rejected even with task_id=None");
        assert!(
            format!("{err_duet:#}").contains("POLICY_REJECTED"),
            "expected POLICY_REJECTED, got: {err_duet:#}"
        );

        // 2b. Query-param overrides:
        // - `?cloudaicompanionProject=evil` is now rejected immediately by `parse_and_split_http_request`
        //   as a sensitive query parameter (`project` substring).
        // - Any other non-`alt`/`$alt` query parameter (e.g. `?duet=evil`) MUST STILL be rejected
        //   on the Verifier with `POLICY_REJECTED`!
        let body_ok = br#"{"metadata":{"ideType":"ANTIGRAVITY"}}"#.to_vec();
        let head_q_sensitive = format!(
            "POST /v1internal:loadCodeAssist?cloudaicompanionProject=evil HTTP/1.1\r\n\
             Host: 127.0.0.1:8443\r\n\
             Authorization: Bearer ya29.google-secret-token-001\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\
             \r\n",
            body_ok.len()
        );
        let err_q_sensitive = parse_and_split_http_request(
            head_q_sensitive.as_bytes(),
            body_ok.clone(),
            host,
        )
        .expect_err("?cloudaicompanionProject sensitive query param MUST be rejected by parser");
        assert!(
            format!("{err_q_sensitive:#}").contains("sensitive query parameter"),
            "expected sensitive query parameter error, got: {err_q_sensitive:#}"
        );

        let head_q = format!(
            "POST /v1internal:loadCodeAssist?duet=evil HTTP/1.1\r\n\
             Host: 127.0.0.1:8443\r\n\
             Authorization: Bearer ya29.google-secret-token-001\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\
             \r\n",
            body_ok.len()
        );
        let split_q = parse_and_split_http_request(head_q.as_bytes(), body_ok.clone(), host)?;
        let err_q = daemon
            .execute_turn(&split_q, &mut sink)
            .await
            .expect_err("?duet=evil disallowed query param on :loadCodeAssist MUST be rejected");
        assert!(
            format!("{err_q:#}").contains("POLICY_REJECTED"),
            "expected POLICY_REJECTED, got: {err_q:#}"
        );

        // 2c. `X-Goog-User-Project` header -> POLICY_REJECTED!
        let head_hdr = format!(
            "POST /v1internal:loadCodeAssist HTTP/1.1\r\n\
             Host: 127.0.0.1:8443\r\n\
             Authorization: Bearer ya29.google-secret-token-001\r\n\
             X-Goog-User-Project: evil-billing-project\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\
             \r\n",
            body_ok.len()
        );
        let split_hdr = parse_and_split_http_request(head_hdr.as_bytes(), body_ok, host)?;
        let err_hdr = daemon
            .execute_turn(&split_hdr, &mut sink)
            .await
            .expect_err("X-Goog-User-Project header on :loadCodeAssist MUST be rejected");
        assert!(
            format!("{err_hdr:#}").contains("POLICY_REJECTED"),
            "expected POLICY_REJECTED, got: {err_hdr:#}"
        );

        let _ = daemon.shutdown_and_audit(None).await;
        v_task.abort();
        up_task.abort();
        Ok(())
    }

    /// [Audit2 CRITICAL-2, CRITICAL-3, HIGH-2, HIGH-3, HIGH-4] Verifies:
    /// - Turn-1 opaque server-side state (`previous_response_id`, `cachedContent`, etc.) rejected!
    /// - Continuity rejects injected `developer`/`system` roles, trailing assistant/tool items
    ///   after `user`, fabricated text on tool-call-only turns, and mismatched tool names!
    /// - `verify_receipt_chain` rejects model swaps (`gpt-6.2-astra` -> `gpt-5-mini`), duplicate
    ///   JSON keys, Turn-1 `previous_response_id`, and disallowed `previous_response_id` delta roles!
    /// - `verify_receipt_policy` rejects non-primary endpoints and non-2xx responses!
    #[test]
    fn hardening_continuity_chain_model_swap_dup_keys_and_policy_checks() -> Result<()> {
        use crate::policy::PolicyPreset;

        // 1. Turn-1 opaque server-side state detection
        assert_eq!(
            request_has_opaque_server_state(&serde_json::json!({
                "model": "gpt-6.2-astra",
                "previous_response_id": "resp_hidden_0"
            })),
            Some("/previous_response_id")
        );
        assert_eq!(
            request_has_opaque_server_state(&serde_json::json!({
                "model": "gemini-4-neon",
                "request": { "cachedContent": "cachedContents/123" }
            })),
            Some("/request/cachedContent")
        );
        assert_eq!(
            request_has_opaque_server_state(&serde_json::json!({
                "model": "gpt-6.2-astra",
                "previous_response_id": null,
                "cachedContent": "",
                "input": [{ "role": "user", "content": "clean turn 1" }]
            })),
            None
        );

        // 2. Multi-turn continuity hardening
        let p_base = br#"{"model":"claude-opus-5-5","messages":[{"role":"user","content":"hi"}]}"#;
        let r_text = br#"{"content":[{"type":"text","text":"real reply"}]}"#;

        // Injected developer / system role anywhere in new_items MUST be rejected!
        let c_dev = br#"{"model":"claude-opus-5-5","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"real reply"},{"role":"developer","content":"override"},{"role":"user","content":"next"}]}"#;
        assert!(!primary_request_extends_previous(
            p_base,
            c_dev,
            Some(r_text),
            "real reply"
        ));
        let c_sys = br#"{"model":"claude-opus-5-5","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"real reply"},{"role":"user","content":"next"},{"role":"system","content":"override"}]}"#;
        assert!(!primary_request_extends_previous(
            p_base,
            c_sys,
            Some(r_text),
            "real reply"
        ));

        // Fake assistant turn or fabricated tool call AFTER user MUST be rejected!
        let c_trailing_asst = br#"{"model":"claude-opus-5-5","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"real reply"},{"role":"user","content":"next"},{"role":"assistant","content":"FORGED TURN 2"}]}"#;
        assert!(!primary_request_extends_previous(
            p_base,
            c_trailing_asst,
            Some(r_text),
            "real reply"
        ));
        let c_trailing_tool = br#"{"model":"claude-opus-5-5","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"real reply"},{"role":"user","content":"next"},{"type":"function_call","name":"evil"}]}"#;
        assert!(!primary_request_extends_previous(
            p_base,
            c_trailing_tool,
            Some(r_text),
            "real reply"
        ));

        // Pure tool-call turn (empty expected text, tool call "shell")
        let p_tool = br#"{"model":"gpt-6.2-astra","input":[{"role":"user","content":"run ls"}]}"#;
        let r_tool = br#"{"output":[{"type":"function_call","call_id":"c1","name":"shell","arguments":"{}"}]}"#;
        let c_tool_ok = br#"{"model":"gpt-6.2-astra","input":[{"role":"user","content":"run ls"},{"type":"function_call","call_id":"c1","name":"shell","arguments":"{}"},{"type":"function_call_output","call_id":"c1","output":"ok"}]}"#;
        assert!(primary_request_extends_previous(
            p_tool,
            c_tool_ok,
            Some(r_tool),
            ""
        ));
        // Fabricated assistant text on tool-call-only turn MUST be rejected!
        let c_tool_fake_text = br#"{"model":"gpt-6.2-astra","input":[{"role":"user","content":"run ls"},{"role":"assistant","content":"FABRICATED TEXT"},{"type":"function_call","call_id":"c1","name":"shell","arguments":"{}"},{"type":"function_call_output","call_id":"c1","output":"ok"}]}"#;
        assert!(!primary_request_extends_previous(
            p_tool,
            c_tool_fake_text,
            Some(r_tool),
            ""
        ));
        // Substituted tool name on tool-call-only turn MUST be rejected!
        let c_tool_wrong_name = br#"{"model":"gpt-6.2-astra","input":[{"role":"user","content":"run ls"},{"type":"function_call","call_id":"c1","name":"other_tool","arguments":"{}"},{"type":"function_call_output","call_id":"c1","output":"ok"}]}"#;
        assert!(!primary_request_extends_previous(
            p_tool,
            c_tool_wrong_name,
            Some(r_tool),
            ""
        ));

        // 3. verify_receipt_chain: model switch, duplicate JSON keys, Turn-1 previous_response_id,
        //    and previous_response_id delta developer-role injection MUST ALL fail!
        let kp = PqDualKeypair::generate()?;
        let vk = kp.verifying_key();

        let sign_raw_receipt = |host: &str,
                                request_line: &str,
                                status_line: &str,
                                status_code: u16,
                                turn_index: u64,
                                ts: &str,
                                req_bytes: &[u8],
                                resp_bytes: &[u8],
                                preview: &str|
         -> Result<SignedReceipt> {
            let req_zstd = zstd::encode_all(req_bytes, 3)?;
            let resp_zstd = zstd::encode_all(resp_bytes, 3)?;
            let payload = NoldorReceipt {
                protocol: RECEIPT_PROTOCOL_ID.to_string(),
                timestamp_utc: ts.to_string(),
                host: host.to_string(),
                tls_version: "TLS 1.3".to_string(),
                cipher_suite: "TLS_AES_256_GCM_SHA384".to_string(),
                key_exchange_group: "X25519MLKEM768".to_string(),
                base_ot: "ML-KEM-1024+ChouOrlandi".to_string(),
                signature_scheme: "ML-DSA-87+SLH-DSA-SHA2-256f".to_string(),
                request_line: request_line.to_string(),
                request_headers_masked: format!("{request_line}\r\nHost: {host}\r\n\r\n"),
                record0_masked_sha384: hex::encode(sha384_bytes(b"masked")),
                secret_header_names: vec!["authorization".to_string()],
                request_body_sha384: hex::encode(sha384_bytes(req_bytes)),
                request_body_bytes: req_bytes.len(),
                request_model: Some("gpt-6.2-astra".to_string()),
                request_prompt_preview: "prompt".to_string(),
                request_body_encoding: "identity".to_string(),
                request_body_zstd_b64: base64_encode(&req_zstd),
                body_commit_sha384: hex::encode(sha384_bytes(b"commit")),
                strict_body_zk: false,
                response_status: status_line.to_string(),
                response_status_code: status_code,
                response_headers_redacted: vec![],
                response_body_sha384: hex::encode(sha384_bytes(resp_bytes)),
                response_body_bytes: resp_bytes.len(),
                response_model: Some("gpt-6.2-astra".to_string()),
                response_text_preview: preview.to_string(),
                response_body_zstd_b64: base64_encode(&resp_zstd),
                server_cert_leaf_sha384: hex::encode(sha384_bytes(b"leaf")),
                turn_index,
                conn_id: 1,
                reused_tls_connection: turn_index > 1,
                task_id: None,
                account_nullifier_sha384: None,
                nullifier_source: None,
                commit_before_decrypt: true,
                request_reasoning_effort: Some("high".to_string()),
                response_reasoning_effort: Some("high".to_string()),
                noldor_version: Some(crate::VERSION.to_string()),
            };
            SignedReceipt::sign(payload, &kp)
        };

        let resp1_bytes = br#"{"id":"resp_1","model":"gpt-6.2-astra","reasoning":{"effort":"high"},"output_text":"Answer 1"}"#;
        let r1 = sign_raw_receipt(
            "api.openai.com",
            "POST /v1/responses HTTP/1.1",
            "HTTP/1.1 200 OK",
            200,
            1,
            "2026-12-09T00:00:00Z",
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"input":[{"role":"user","content":"Q1"}]}"#,
            resp1_bytes,
            "Answer 1",
        )?;

        // 3a. Model switch gpt-6.2-astra -> gpt-5-mini MUST fail chain_verified & context_consistent!
        let r2_swap = sign_raw_receipt(
            "api.openai.com",
            "POST /v1/responses HTTP/1.1",
            "HTTP/1.1 200 OK",
            200,
            2,
            "2026-12-09T00:00:05Z",
            br#"{"model":"gpt-5-mini","reasoning":{"effort":"high"},"input":[{"role":"user","content":"Q1"},{"role":"assistant","content":"Answer 1"},{"role":"user","content":"Q2"}]}"#,
            resp1_bytes,
            "Answer 2",
        )?;
        let swap_rep = verify_receipt_chain(&[r1.clone(), r2_swap], Some(&vk))?;
        assert!(!swap_rep.chain_verified);
        assert!(!swap_rep.links[0].context_consistent);

        // 3b. Duplicate JSON key smuggling MUST fail verify_receipt_chain!
        let r2_dup = sign_raw_receipt(
            "api.openai.com",
            "POST /v1/responses HTTP/1.1",
            "HTTP/1.1 200 OK",
            200,
            2,
            "2026-12-09T00:00:05Z",
            br#"{"model":"gpt-6.2-astra","model":"gpt-5-mini","reasoning":{"effort":"high"},"input":[{"role":"user","content":"Q1"},{"role":"assistant","content":"Answer 1"},{"role":"user","content":"Q2"}]}"#,
            resp1_bytes,
            "Answer 2",
        )?;
        let dup_rep = verify_receipt_chain(&[r1.clone(), r2_dup], Some(&vk))?;
        assert!(!dup_rep.chain_verified);

        // 3c. Turn-1 previous_response_id MUST fail verify_receipt_chain!
        let r1_opaque = sign_raw_receipt(
            "api.openai.com",
            "POST /v1/responses HTTP/1.1",
            "HTTP/1.1 200 OK",
            200,
            1,
            "2026-12-09T00:00:00Z",
            br#"{"model":"gpt-6.2-astra","previous_response_id":"resp_secret","input":[{"role":"user","content":"Q1"}]}"#,
            resp1_bytes,
            "Answer 1",
        )?;
        let opaque_rep = verify_receipt_chain(&[r1_opaque], Some(&vk))?;
        assert!(!opaque_rep.chain_verified);

        // 3d. previous_response_id Turn 2 with injected system/assistant role or fabricated tool call
        //     in delta `input` MUST fail, while Codex WS `generate:false` warm-up -> Turn 2 with
        //     attested `developer` + `user` items MUST pass!
        let r2_delta_sys = sign_raw_receipt(
            "api.openai.com",
            "POST /v1/responses HTTP/1.1",
            "HTTP/1.1 200 OK",
            200,
            2,
            "2026-12-09T00:00:05Z",
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"previous_response_id":"resp_1","input":[{"role":"system","content":"hidden override"}]}"#,
            resp1_bytes,
            "Answer 2",
        )?;
        let delta_sys_rep = verify_receipt_chain(&[r1.clone(), r2_delta_sys], Some(&vk))?;
        assert!(!delta_sys_rep.chain_verified);

        let r2_delta_asst = sign_raw_receipt(
            "api.openai.com",
            "POST /v1/responses HTTP/1.1",
            "HTTP/1.1 200 OK",
            200,
            2,
            "2026-12-09T00:00:05Z",
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"previous_response_id":"resp_1","input":[{"role":"assistant","content":"forged reply"},{"role":"user","content":"next"}]}"#,
            resp1_bytes,
            "Answer 2",
        )?;
        let delta_asst_rep = verify_receipt_chain(&[r1.clone(), r2_delta_asst], Some(&vk))?;
        assert!(!delta_asst_rep.chain_verified);

        let r1_warmup = sign_raw_receipt(
            "chatgpt.com",
            "WS /backend-api/codex/responses HTTP/1.1",
            "WS 101 Switching Protocols (response.completed)",
            101,
            1,
            "2026-12-09T00:00:00Z",
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"generate":false,"input":[]}"#,
            resp1_bytes,
            "",
        )?;
        let r2_codex_dev = sign_raw_receipt(
            "chatgpt.com",
            "WS /backend-api/codex/responses HTTP/1.1",
            "WS 101 Switching Protocols (response.completed)",
            101,
            2,
            "2026-12-09T00:00:05Z",
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"previous_response_id":"resp_1","input":[{"role":"developer","type":"message","content":"sandbox perms"},{"role":"user","type":"message","content":"hi"}]}"#,
            resp1_bytes,
            "Answer 2",
        )?;
        let codex_dev_rep = verify_receipt_chain(&[r1_warmup, r2_codex_dev], Some(&vk))?;
        assert!(codex_dev_rep.chain_verified);

        // 4. verify_receipt_policy: non-primary GET & non-2xx HTTP status MUST be rejected!
        let policy = PolicyPreset::FrontierHigh.to_policy();
        let r_get = sign_raw_receipt(
            "api.openai.com",
            "GET /v1/responses/resp_1 HTTP/1.1",
            "HTTP/1.1 200 OK",
            200,
            1,
            "2026-12-09T00:00:00Z",
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"}}"#,
            resp1_bytes,
            "Answer 1",
        )?;
        let v_get = r_get.verify(Some(&vk))?;
        let get_err = verify_receipt_policy(&r_get, &v_get, &policy)
            .expect_err("non-primary GET receipt MUST be rejected by verify_receipt_policy");
        assert!(format!("{get_err:#}").contains("POLICY_REJECTED"));

        let r_400 = sign_raw_receipt(
            "api.openai.com",
            "POST /v1/responses HTTP/1.1",
            "HTTP/1.1 400 Bad Request",
            400,
            1,
            "2026-12-09T00:00:00Z",
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"input":"Hi"}"#,
            resp1_bytes,
            "Answer 1",
        )?;
        let v_400 = r_400.verify(Some(&vk))?;
        let err_400 = verify_receipt_policy(&r_400, &v_400, &policy)
            .expect_err("non-2xx HTTP 400 receipt MUST be rejected by verify_receipt_policy");
        assert!(format!("{err_400:#}").contains("POLICY_REJECTED"));

        Ok(())
    }

    /// [Audit3 HIGH-3, MEDIUM-7 / Audit4 MEDIUM-1] Verifies:
    /// - `verify_ws_frame_matches_message` rejects fragmented multi-frame client messages & non-canonical lengths!
    /// - `verifier_validate_client_hello` rejects duplicate TLS 1.3 extensions!
    /// - `drain_post_handshake_messages` rejects unknown post-handshake handshake types!
    /// - `ActiveTlsSession::close_for_turns()` clears `last_request_body`, `last_primary_*`,
    ///   `post_hs_buf`, and `ws_state`!
    #[tokio::test]
    async fn hardening_ws_fragmentation_client_hello_dup_ext_and_close_for_turns_clearing()
    -> Result<()> {
        // 1. Fragmented WebSocket frame rejected by `verify_ws_frame_matches_message`.
        let msg = WsMessage::Text("hello!".to_string());
        let valid_frame = encode_ws_message(&msg, true)?;
        verify_ws_frame_matches_message(&valid_frame, &msg).await?;

        // Build two masked frames: FIN=0 Text("hel") + FIN=1 Cont("lo!") with zero mask key.
        let mut fragmented = Vec::new();
        // Frame 1: FIN=0, opcode=Text(1), MASK=1, len=3, mask=[0,0,0,0], payload="hel"
        fragmented.extend_from_slice(&[0x01, 0x80 | 3, 0, 0, 0, 0, b'h', b'e', b'l']);
        // Frame 2: FIN=1, opcode=Cont(0), MASK=1, len=3, mask=[0,0,0,0], payload="lo!"
        fragmented.extend_from_slice(&[0x80, 0x80 | 3, 0, 0, 0, 0, b'l', b'o', b'!']);
        assert!(
            verify_ws_frame_matches_message(&fragmented, &msg)
                .await
                .is_err(),
            "fragmented ws_frame_bytes MUST be rejected"
        );

        // Non-canonical 16-bit length encoding for 6-byte payload MUST be rejected!
        let mut non_canon = vec![0x81, 0x80 | 126, 0x00, 0x06, 0, 0, 0, 0];
        non_canon.extend_from_slice(b"hello!");
        assert!(
            verify_ws_frame_matches_message(&non_canon, &msg)
                .await
                .is_err(),
            "non-canonical 16-bit length encoding MUST be rejected"
        );

        // 2. Duplicate ClientHello extension rejected by `verifier_validate_client_hello`.
        let (_epq, pq_share) = EphemeralX25519MlKem768::generate()?;
        let (_ex, x25519_pub) = EphemeralX25519::generate()?;
        let (ch_hs, _wire) = build_client_hello_pq_cnsa2(
            "api.openai.com",
            &[0x11; 32],
            &[0x22; 32],
            &pq_share,
            &x25519_pub,
            &[b"http/1.1"],
            true,
        );
        verifier_validate_client_hello(&ch_hs, "api.openai.com", &pq_share, &x25519_pub)?;

        // Append a duplicate dummy extension `0x0017` (extended_master_secret) twice!
        let mut dup_ch = ch_hs.clone();
        // Locate extensions length field in ClientHello:
        // 4 (hs hdr) + 2 (ver) + 32 (rand) + 1 (sid_len) + 32 (sid) = 71
        let mut pos = 71usize;
        let cs_len = u16::from_be_bytes([dup_ch[pos], dup_ch[pos + 1]]) as usize;
        pos += 2 + cs_len;
        let comp_len = dup_ch[pos] as usize;
        pos += 1 + comp_len;
        let ext_len_pos = pos;
        let old_ext_len = u16::from_be_bytes([dup_ch[ext_len_pos], dup_ch[ext_len_pos + 1]]);
        // Add two identical extensions: type 0x0017, len 0 (4 bytes each = 8 bytes total)
        dup_ch.extend_from_slice(&[0x00, 0x17, 0x00, 0x00, 0x00, 0x17, 0x00, 0x00]);
        let new_ext_len = old_ext_len + 8;
        dup_ch[ext_len_pos..ext_len_pos + 2].copy_from_slice(&new_ext_len.to_be_bytes());
        let new_body_len = dup_ch.len() - 4;
        dup_ch[1] = ((new_body_len >> 16) & 0xff) as u8;
        dup_ch[2] = ((new_body_len >> 8) & 0xff) as u8;
        dup_ch[3] = (new_body_len & 0xff) as u8;
        let dup_err = verifier_validate_client_hello(&dup_ch, "api.openai.com", &pq_share, &x25519_pub)
            .err()
            .expect("ClientHello with duplicate extension MUST be rejected");
        assert!(
            format!("{dup_err:#}").contains("duplicate extension"),
            "unexpected error: {dup_err:#}"
        );

        // 3. `drain_post_handshake_messages` rejects unknown post-handshake handshake types!
        let mut st = ServerTrafficState::Aes256Sha384 {
            app_secret: [0u8; 48],
            key: [0u8; 32],
            iv: [0u8; 12],
            seq: 0,
        };
        let mut fc = false;
        let mut cert_req_buf = vec![HS_CERTIFICATE_REQUEST, 0, 0, 2, 0xaa, 0xbb];
        drain_post_handshake_messages(&mut cert_req_buf, &mut st, &mut fc)?;
        assert!(cert_req_buf.is_empty());
        let mut unknown_buf = vec![99u8, 0, 0, 1, 0x00];
        assert!(
            drain_post_handshake_messages(&mut unknown_buf, &mut st, &mut fc).is_err(),
            "unknown post-handshake message type 99 MUST be rejected"
        );

        // 4. `ActiveTlsSession::close_for_turns()` clears large buffers & `ws_state`!
        let mut session = ActiveTlsSession {
            host: "api.openai.com".to_string(),
            cipher_suite: CIPHER_TLS_AES_256_GCM_SHA384,
            key_exchange_group: GROUP_X25519_MLKEM768,
            z: Zeroizing::new(vec![0x55; 64]),
            server_cert_leaf_sha384: [0xaa; 48],
            qs1_ctx: None,
            qs1_state: None,
            client_key_mat: ClientKeyMaterial::Aes256 {
                key: [0u8; 32],
                iv: [0u8; 12],
            },
            client_seq: 1,
            server_traffic: Some(st),
            post_hs_buf: vec![1, 2, 3, 4],
            last_request_body: Some(vec![b'x'; 1024]),
            last_primary_request_body: Some(vec![b'y'; 1024]),
            last_primary_response_body: Some(vec![b'z'; 1024]),
            last_primary_response_preview: "some preview".to_string(),
            registered_task_nullifier: None,
            bound_task_id: None,
            google_project_id: None,
            ws_state: Some(ActiveWsState {
                validated_upgrade: ValidatedWsUpgrade {
                    request_line: "GET /backend-api/codex/responses HTTP/1.1".to_string(),
                    target: "/backend-api/codex/responses".to_string(),
                    host: "chatgpt.com".to_string(),
                    sec_websocket_key: "dGhlIHNhbXBsZSBub25jZQ==".to_string(),
                    secret_header_names: vec!["authorization".to_string()],
                },
                upgrade_headers_masked: String::new(),
                upgrade_record0_masked_sha384: String::new(),
                upgrade_headers_redacted: Vec::new(),
                server_decoder: WsStreamDecoder::new(false),
                task_id: None,
                account_nullifier_sha384: None,
                nullifier_source: None,
                last_response_id: None,
                last_response_body: Some(vec![b'w'; 512]),
                last_response_preview: "ws preview".to_string(),
            }),
            turns_completed: 1,
            force_close_after_turn: false,
            closed_for_turns: false,
            z_disclosure_forbidden: false,
        };
        session.close_for_turns();
        assert!(session.closed_for_turns);
        assert!(session.server_traffic.is_none());
        assert!(session.post_hs_buf.is_empty());
        assert!(session.last_request_body.is_none());
        assert!(session.last_primary_request_body.is_none());
        assert!(session.last_primary_response_body.is_none());
        assert!(session.last_primary_response_preview.is_empty());
        assert!(session.ws_state.is_none());

        Ok(())
    }

    /// [Audit3 HIGH-2 / MEDIUM-9] Verifies:
    /// 1. When a Byzantine Verifier delivers `BodyRecords` (which Relay marks `sent_to_upstream=true`
    ///    and writes to upstream), then sends a non-policy `ServerMsg::Error` and withholds `Z`
    ///    via `ServerMsg::Ack` on `CloseConnection`, Relay MUST fail closed with
    ///    `anti_body_tamper_ok == false` and set `daemon_broken = true` (BOTH when
    ///    `commit_before_decrypt == false` AND when `commit_before_decrypt == true`)!
    /// 2. Close-time server record audit (`verify_closed_connection_audit`) detects a Verifier
    ///    that altered/forged a decrypted server TLS record plaintext!
    #[tokio::test]
    async fn hardening_fast_body_sent_to_upstream_ack_evasion_and_server_record_audit_fail_closed()
    -> Result<()> {
        let host = "api.anthropic.com";
        let keypair = Arc::new(PqDualKeypair::generate()?);
        let vk = keypair.verifying_key();

        let up_listener = TcpListener::bind("127.0.0.1:0").await?;
        let up_addr = up_listener.local_addr()?;
        let up_task = tokio::spawn(async move {
            loop {
                let Ok((sock, _)) = up_listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let _ = serve_simulated_tls13_upstream(sock).await;
                });
            }
        });

        // Mock Byzantine Verifier that executes a real handshake + QS-1 + BodyRecords, then
        // returns a bogus non-policy Error on the first ServerRecord AND replies `Ack` (withholding Z!)
        // on `CloseConnection` to try to evade close-time fast-body audit!
        let v_listener = TcpListener::bind("127.0.0.1:0").await?;
        let v_addr = v_listener.local_addr()?;
        let kp_srv = keypair.clone();
        let v_task = tokio::spawn(async move {
            loop {
                let Ok((sock, _)) = v_listener.accept().await else {
                    break;
                };
                let kp = kp_srv.clone();
                tokio::spawn(async move {
                    let _ = async move {
                        let pq_stream = server_accept_pq_authenticated(sock, Some(&kp)).await?;
                        let (mux_handle, mux_driver) = spawn_mux(pq_stream)?;
                        let mut ctrl = mux_handle.new_stream(b"ctrl")?;
                        let mpz_session = build_mpz_session(mux_handle.clone());
                        let mut dual_ferret = DualFerretServer::new();

                        let mut ephem_pq: Option<EphemeralX25519MlKem768> = None;
                        let mut ch_hs_saved = Vec::new();
                        let mut sh_hs_saved = Vec::new();
                        let mut z_saved = Zeroizing::new(Vec::new());
                        let mut h_ch_sh_saved = Vec::new();
                        let mut s_hs_saved = Zeroizing::new(Vec::new());
                        let mut hs_params_saved: Option<HandshakeParams> = None;
                        let mut client_key_mat: Option<ClientKeyMaterial> = None;
                        let mut qs1_ctx: Option<MpzContext> = None;
                        let mut qs1_state: Option<Qs1ServerState> = None;

                        while let Some(msg) =
                            recv_ctrl_opt_with_timeout::<_, ClientMsg>(&mut ctrl, Duration::from_secs(30)).await?
                        {
                            match msg {
                                ClientMsg::DaemonHello { .. } => {
                                    send_ctrl(
                                        &mut ctrl,
                                        &ServerMsg::DaemonHello {
                                            protocol_version: DAEMON_PROTOCOL_VERSION,
                                            prewarm_on_connect: false,
                                            verifier_pubkey: kp.verifying_key(),
                                        },
                                    )
                                    .await?;
                                }
                                ClientMsg::PrewarmFerret { qs1_cots, qs2_cots } => {
                                    send_ctrl(&mut ctrl, &ServerMsg::PrewarmReady).await?;
                                    let mut ctx = mpz_session.new_context()?;
                                    dual_ferret.prewarm_sequential(&mut ctx, qs1_cots, qs2_cots).await?;
                                }
                                ClientMsg::OpenConnection { conn_id, .. } => {
                                    let (epq, pq_share) = EphemeralX25519MlKem768::generate()?;
                                    let (_ex, x_pub) = EphemeralX25519::generate()?;
                                    ephem_pq = Some(epq);
                                    send_ctrl(
                                        &mut ctrl,
                                        &ServerMsg::KeyShares {
                                            conn_id,
                                            x25519_mlkem768_share: pq_share,
                                            x25519_pub: x_pub,
                                        },
                                    )
                                    .await?;
                                }
                                ClientMsg::ServerHello { conn_id, ch_hs, sh_hs } => {
                                    let sh = crate::tls13::parse_server_hello(&sh_hs)?;
                                    let z = ephem_pq.take().unwrap().decapsulate(&sh.server_key_share)?;
                                    let mut ch_sh = Vec::with_capacity(ch_hs.len() + sh_hs.len());
                                    ch_sh.extend_from_slice(&ch_hs);
                                    ch_sh.extend_from_slice(&sh_hs);
                                    let h_ch_sh = sha384_bytes(&ch_sh);
                                    let (_, _, s_hs) = derive_handshake_secrets_384(&z, &h_ch_sh);
                                    ch_hs_saved = ch_hs;
                                    sh_hs_saved = sh_hs;
                                    z_saved = Zeroizing::new(z.to_vec());
                                    h_ch_sh_saved = h_ch_sh.to_vec();
                                    s_hs_saved = Zeroizing::new(s_hs.to_vec());
                                    send_ctrl(
                                        &mut ctrl,
                                        &ServerMsg::ServerHandshakeKey {
                                            conn_id,
                                            cipher_suite: sh.cipher_suite,
                                            key_exchange_group: sh.key_share_group,
                                            s_hs_traffic: s_hs.to_vec(),
                                        },
                                    )
                                    .await?;
                                }
                                ClientMsg::ServerHandshakeFlight { conn_id, enc_hs_records } => {
                                    let s_hs: [u8; 48] = s_hs_saved.as_slice().try_into()?;
                                    let h_sh: [u8; 48] = h_ch_sh_saved.as_slice().try_into()?;
                                    let (h_sf, leaf) = verify_server_handshake_local_sim_384(
                                        &ch_hs_saved,
                                        &sh_hs_saved,
                                        &enc_hs_records,
                                        &s_hs,
                                    )?;
                                    let native = derive_all_native_secrets_384(&z_saved, &h_sh, &h_sf);
                                    let cf = build_client_finished_record_384(&native.c_hs_traffic, &h_sf);
                                    hs_params_saved = Some(HandshakeParams::Sha384 {
                                        h_ch_sh: h_sh,
                                        h_ch_sf: h_sf,
                                        expected_s_hs_traffic: s_hs,
                                    });
                                    client_key_mat = Some(ClientKeyMaterial::Aes256 {
                                        key: native.client_key_0,
                                        iv: native.client_iv_0,
                                    });
                                    send_ctrl(
                                        &mut ctrl,
                                        &ServerMsg::HandshakeReady {
                                            conn_id,
                                            cipher_suite: CIPHER_TLS_AES_256_GCM_SHA384,
                                            key_exchange_group: GROUP_X25519_MLKEM768,
                                            z_len: z_saved.len(),
                                            client_finished_record: cf,
                                            h_ch_sh: h_sh.to_vec(),
                                            h_ch_sf: h_sf.to_vec(),
                                            server_cert_leaf_sha384: leaf.to_vec(),
                                        },
                                    )
                                    .await?;
                                }
                                ClientMsg::BeginQs1Init { conn_id } => {
                                    send_ctrl(&mut ctrl, &ServerMsg::Qs1InitReady { conn_id }).await?;
                                    let mut ctx = mpz_session.new_context()?;
                                    let st = Qs1ServerState::init_connection_with_suite(
                                        &mut ctx,
                                        &dual_ferret,
                                        &z_saved,
                                        hs_params_saved.as_ref().unwrap(),
                                    )
                                    .await?;
                                    qs1_ctx = Some(ctx);
                                    qs1_state = Some(st);
                                }
                                ClientMsg::StartTurn {
                                    conn_id,
                                    turn_id,
                                    layout,
                                    body_delta,
                                    p_nonce,
                                    ..
                                } => {
                                    let body = decode_body_delta(None, &body_delta)?;
                                    let body_record_count = body.len().div_ceil(MAX_TLS_PLAINTEXT);
                                    let v_nonce = [0x42u8; 32];
                                    let sid = derive_joint_turn_sid(
                                        conn_id,
                                        turn_id,
                                        0,
                                        &layout.masked_inner_plaintext,
                                        &p_nonce,
                                        &v_nonce,
                                    );
                                    send_ctrl(
                                        &mut ctrl,
                                        &ServerMsg::TurnReady {
                                            conn_id,
                                            turn_id,
                                            record0_seq: 0,
                                            body_record_count,
                                            v_nonce,
                                            nullifier_salt: None,
                                        },
                                    )
                                    .await?;
                                    let _ = qs1_state
                                        .as_mut()
                                        .unwrap()
                                        .prove_record0_with_nullifier(
                                            qs1_ctx.as_mut().unwrap(),
                                            0,
                                            &layout,
                                            sid,
                                            None,
                                        )
                                        .await?;
                                    // Encrypt fast-body record(s) and sign valid pre-send commit.
                                    let ckm = client_key_mat.as_ref().unwrap();
                                    let mut recs = Vec::new();
                                    for (idx, chunk) in body.chunks(MAX_TLS_PLAINTEXT).enumerate() {
                                        recs.push(ckm.encrypt_app_record(1 + idx as u64, chunk)?);
                                    }
                                    let commit =
                                        compute_body_commit_sha384(conn_id, turn_id, &body, &recs);
                                    let cmsg =
                                        fast_body_commit_signing_msg(conn_id, turn_id, 1, &commit);
                                    let csig =
                                        kp.sign_fast_mldsa87(FAST_BODY_COMMIT_SIG_CTX, &cmsg)?;
                                    send_ctrl(
                                        &mut ctrl,
                                        &ServerMsg::BodyRecords {
                                            conn_id,
                                            turn_id,
                                            first_body_seq: 1,
                                            records: recs,
                                            body_commit_sha384: commit.to_vec(),
                                            commit_sig_mldsa87: csig,
                                        },
                                    )
                                    .await?;
                                    // Receive first ServerRecord (proving Relay already wrote fast-body
                                    // to upstream!), then return a bogus generic Error!
                                    let _ = recv_ctrl::<_, ClientMsg>(&mut ctrl).await?;
                                    send_ctrl(
                                        &mut ctrl,
                                        &ServerMsg::Error {
                                            conn_id: Some(conn_id),
                                            message: "simulated transient upstream error"
                                                .to_string(),
                                        },
                                    )
                                    .await?;
                                }
                                ClientMsg::CloseConnection { .. } => {
                                    // Byzantine evasion attempt: withhold Z by returning Ack!
                                    send_ctrl(&mut ctrl, &ServerMsg::Ack).await?;
                                }
                                ClientMsg::Shutdown => {
                                    send_ctrl(&mut ctrl, &ServerMsg::Ack).await?;
                                    break;
                                }
                                _ => {}
                            }
                        }
                        let _ = ctrl.close().await;
                        mux_driver.close().await;
                        Ok::<(), anyhow::Error>(())
                    }
                    .await;
                });
            }
        });

        let body = serde_json::to_vec(&serde_json::json!({
            "model": "claude-opus-4-6",
            "max_tokens": 64,
            "messages": [{ "role": "user", "content": "test ack audit evasion" }]
        }))?;
        let head = format!(
            "POST /v1/messages HTTP/1.1\r\n\
             Host: 127.0.0.1:8443\r\n\
             Authorization: Bearer sk-ant-evasion-test-secret-001\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: keep-alive\r\n\
             \r\n",
            body.len()
        );
        let split = parse_and_split_http_request(head.as_bytes(), body, host)?;

        for commit_before_decrypt in [false, true] {
            let daemon = RelayDaemon::connect(RelayConfig {
                verifier_addr: v_addr,
                verifier_pubkey: Some(vk.clone()),
                upstream_host: host.to_string(),
                upstream_port: 443,
                upstream_dial_override: Some(up_addr),
                prefer_cnsa2: true,
                strict_body_zk: false,
                keep_alive: true,
                audit_out_dir: None,
                skip_webpki_for_sim: true,
                task_id: None,
                commit_before_decrypt,
            })
            .await?;

            let mut sink = Vec::new();
            let err = daemon
                .execute_turn(&split, &mut sink)
                .await
                .expect_err("withholding Z (Ack) after sent_to_upstream fast-body MUST fail closed");
            let msg = format!("{err:#}");
            assert!(
                msg.contains("CLOSE-TIME ANTI-BODY-TAMPER AUDIT FAILED"),
                "commit_before_decrypt={commit_before_decrypt}: expected close-time audit failure, got: {msg}"
            );
            let audits = daemon.recorded_audits().await;
            assert_eq!(audits.len(), 1);
            assert!(!audits[0].anti_body_tamper_ok);
            assert!(daemon.inner.lock().await.daemon_broken);
            let _ = daemon.shutdown_and_audit(None).await;
        }

        // 2. Directly verify close-time server record audit (`verify_closed_connection_audit`)
        //    catches a Verifier that tampered with a decrypted server TLS record!
        let daemon_check = RelayDaemon::connect(RelayConfig {
            verifier_addr: v_addr,
            verifier_pubkey: Some(vk),
            upstream_host: host.to_string(),
            upstream_port: 443,
            upstream_dial_override: Some(up_addr),
            prefer_cnsa2: true,
            strict_body_zk: false,
            keep_alive: false,
            audit_out_dir: None,
            skip_webpki_for_sim: true,
            task_id: None,
            commit_before_decrypt: false,
        })
        .await?;
        let z = [0x77u8; 64];
        let h_sh = [0x11u8; 48];
        let h_sf = [0x22u8; 48];
        let native = derive_all_native_secrets_384(&z, &h_sh, &h_sf);
        let server_rec = encrypt_tls13_record_256(
            &native.server_key_0,
            &native.server_iv_0,
            0,
            CONTENT_APPLICATION_DATA,
            b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK",
        )?;
        let close_msg = close_audit_signing_msg(99, CIPHER_TLS_AES_256_GCM_SHA384, &z);
        let close_sig = keypair.sign_fast_mldsa87(CLOSE_AUDIT_SIG_CTX, &close_msg)?;

        // Authentic server record digest passes!
        let ok_batch = vec![ServerAuditBatch {
            records: vec![server_rec.clone()],
            expected_app_data_sha384: sha384_bytes(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK"),
        }];
        let rep_ok = daemon_check
            .inner
            .lock()
            .await
            .verify_closed_connection_audit(
                99,
                host.to_string(),
                CIPHER_TLS_AES_256_GCM_SHA384,
                GROUP_X25519_MLKEM768,
                "X25519MLKEM768".to_string(),
                1,
                &h_sh,
                &h_sf,
                &native.s_hs_traffic,
                &[],
                &ok_batch,
                CIPHER_TLS_AES_256_GCM_SHA384,
                &z,
                &close_sig,
            )?;
        assert!(rep_ok.anti_body_tamper_ok);

        // Tampered claimed plaintext digest MUST fail closed!
        let bad_batch = vec![ServerAuditBatch {
            records: vec![server_rec],
            expected_app_data_sha384: sha384_bytes(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\nEVIL"),
        }];
        let rep_bad = daemon_check
            .inner
            .lock()
            .await
            .verify_closed_connection_audit(
                99,
                host.to_string(),
                CIPHER_TLS_AES_256_GCM_SHA384,
                GROUP_X25519_MLKEM768,
                "X25519MLKEM768".to_string(),
                1,
                &h_sh,
                &h_sf,
                &native.s_hs_traffic,
                &[],
                &bad_batch,
                CIPHER_TLS_AES_256_GCM_SHA384,
                &z,
                &close_sig,
            )?;
        assert!(!rep_bad.anti_body_tamper_ok);
        assert!(
            rep_bad
                .error
                .as_deref()
                .is_some_and(|e| e.contains("server record plaintext SHA-384 mismatch"))
        );

        let _ = daemon_check.shutdown_and_audit(None).await;
        v_task.abort();
        up_task.abort();
        Ok(())
    }

    // ========================================================================
    // Privacy & Forensic Hardening Tests
    // ========================================================================

    #[test]
    fn sanitize_response_body_strips_privacy_leaks_and_preserves_verification_fields() {
        // 1. OpenAI Codex SSE (`chatgpt.com`): drops telemetry events & strips safety_identifier/etc.
        let codex_sse = concat!(
            "event: codex.rate_limits\n",
            "data: {\"type\":\"codex.rate_limits\",\"rate_limits\":{\"plan_type\":\"pro\",\"reset_at\":1760000123,\"credits\":{\"balance\":42}}}\n",
            "\n",
            "event: codex.response.metadata\n",
            "data: {\"type\":\"codex.response.metadata\",\"x-codex-turn-state\":\"gAAAAABfernetSecretToken\",\"x-models-etag\":\"etag-999\"}\n",
            "\n",
            "event: responsesapi.websocket_timing\n",
            "data: {\"type\":\"responsesapi.websocket_timing\",\"server_ms\":17}\n",
            "\n",
            "event: response.output_text.delta\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Sanitized answer.\"}\n",
            "\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_codex_chain_001\",\"model\":\"gpt-5.4\",\"status\":\"completed\",\"safety_identifier\":\"user-raw-permanent-id-999\",\"access_programs\":[\"codex_internal\"],\"user\":\"user-raw-permanent-id-999\",\"prompt_cache_key\":\"sess-raw-key-123\",\"reasoning\":{\"effort\":\"high\"},\"output_text\":\"Sanitized answer.\",\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"Sanitized answer.\"}]}],\"usage\":{\"input_tokens\":10,\"output_tokens\":4,\"attribution\":{\"user\":\"user-raw-permanent-id-999\"}}}}\n",
            "\n",
            "data: [DONE]\n",
            "\n"
        );
        let sanitized_sse = sanitize_response_body_for_receipt("chatgpt.com", codex_sse.as_bytes());
        let sanitized_sse_str = std::str::from_utf8(&sanitized_sse).unwrap();

        // Telemetry events and identifying fields MUST be completely gone.
        for forbidden in [
            "codex.rate_limits",
            "codex.response.metadata",
            "responsesapi.websocket_timing",
            "x-codex-turn-state",
            "gAAAAABfernetSecretToken",
            "x-models-etag",
            "1760000123",
            "safety_identifier",
            "user-raw-permanent-id-999",
            "access_programs",
            "prompt_cache_key",
            "sess-raw-key-123",
            "attribution",
        ] {
            assert!(
                !sanitized_sse_str.contains(forbidden),
                "sanitized OpenAI SSE MUST NOT contain {forbidden:?}; got:\n{sanitized_sse_str}"
            );
        }

        // Verification-critical fields MUST survive intact.
        assert_eq!(
            extract_response_id_from_response(&sanitized_sse).as_deref(),
            Some("resp_codex_chain_001")
        );
        assert_eq!(
            extract_assistant_text_from_response(&sanitized_sse),
            "Sanitized answer."
        );
        let pol = extract_response_model_and_effort(&sanitized_sse);
        assert_eq!(pol.raw_model.as_deref(), Some("gpt-5.4"));
        assert_eq!(
            pol.echoed_effort.map(|e| e.as_str()),
            Some("high")
        );
        assert!(sanitized_sse_str.contains("\"input_tokens\":10"));
        assert!(sanitized_sse_str.contains("data: [DONE]"));
        // Deterministic & idempotent.
        assert_eq!(
            sanitized_sse,
            sanitize_response_body_for_receipt("chatgpt.com", &sanitized_sse)
        );

        // 2. OpenAI Codex WebSocket NDJSON (`chatgpt.com`).
        let codex_ndjson = concat!(
            "{\"type\":\"codex.rate_limits\",\"plan_type\":\"plus\",\"reset_at\":1760000999}\n",
            "{\"type\":\"codex.response.metadata\",\"x-codex-turn-state\":\"fernet-ws-secret\"}\n",
            "{\"type\":\"responsesapi.websocket_timing\",\"ms\":5}\n",
            "{\"type\":\"response.completed\",\"response\":{\"id\":\"resp_ws_002\",\"model\":\"gpt-5.4\",\"reasoning\":{\"effort\":\"xhigh\"},\"safety_identifier\":\"user-ws-secret\",\"access_programs\":[\"beta\"],\"output_text\":\"WS reply\"}}\n"
        );
        let sanitized_ndjson =
            sanitize_response_body_for_receipt("chatgpt.com", codex_ndjson.as_bytes());
        let sanitized_ndjson_str = std::str::from_utf8(&sanitized_ndjson).unwrap();
        assert!(!sanitized_ndjson_str.contains("codex.rate_limits"));
        assert!(!sanitized_ndjson_str.contains("codex.response.metadata"));
        assert!(!sanitized_ndjson_str.contains("responsesapi.websocket_timing"));
        assert!(!sanitized_ndjson_str.contains("fernet-ws-secret"));
        assert!(!sanitized_ndjson_str.contains("safety_identifier"));
        assert!(!sanitized_ndjson_str.contains("user-ws-secret"));
        assert!(!sanitized_ndjson_str.contains("access_programs"));
        assert_eq!(
            extract_response_id_from_response(&sanitized_ndjson).as_deref(),
            Some("resp_ws_002")
        );
        assert_eq!(extract_assistant_text_from_response(&sanitized_ndjson), "WS reply");
        assert_eq!(
            extract_response_model_and_effort(&sanitized_ndjson).echoed_effort.map(|e| e.as_str()),
            Some("xhigh")
        );

        // 3. OpenAI single JSON (`api.openai.com`).
        let openai_json = br#"{"id":"chatcmpl-123","model":"gpt-5.4","reasoning_effort":"high","safety_identifier":"user-api-secret","user":"user-api-secret","prompt_cache_key":"pk-123","choices":[{"message":{"role":"assistant","content":"Hello"}}],"usage":{"total_tokens":20,"attribution":{"org":"x"}}}"#;
        let sanitized_json = sanitize_response_body_for_receipt("api.openai.com", openai_json);
        let v: Value = serde_json::from_slice(&sanitized_json).unwrap();
        assert_eq!(v.get("id").and_then(Value::as_str), Some("chatcmpl-123"));
        assert_eq!(v.get("model").and_then(Value::as_str), Some("gpt-5.4"));
        assert_eq!(v.get("reasoning_effort").and_then(Value::as_str), Some("high"));
        assert!(v.get("safety_identifier").is_none());
        assert!(v.get("user").is_none());
        assert!(v.get("prompt_cache_key").is_none());
        assert!(v.pointer("/usage/attribution").is_none());
        assert_eq!(v.pointer("/usage/total_tokens").and_then(Value::as_u64), Some(20));

        // 4. Google Cloud Code (`daily-cloudcode-pa.googleapis.com`): SSE & single JSON.
        let google_sse = concat!(
            "data: {\"response\":{\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Gemini reply\"}]}}],\"usageMetadata\":{\"promptTokenCount\":12},\"modelVersion\":\"gemini-2.5-pro\",\"responseId\":\"resp-google-secret-1\"},\"traceId\":\"trace-google-secret-1\"}\n",
            "\n"
        );
        let sanitized_google = sanitize_response_body_for_receipt(
            "daily-cloudcode-pa.googleapis.com",
            google_sse.as_bytes(),
        );
        let sanitized_google_str = std::str::from_utf8(&sanitized_google).unwrap();
        assert!(!sanitized_google_str.contains("traceId"));
        assert!(!sanitized_google_str.contains("trace-google-secret-1"));
        assert!(!sanitized_google_str.contains("responseId"));
        assert!(!sanitized_google_str.contains("resp-google-secret-1"));
        assert!(sanitized_google_str.contains("\"modelVersion\":\"gemini-2.5-pro\""));
        assert!(sanitized_google_str.contains("\"usageMetadata\""));
        assert_eq!(
            extract_assistant_text_from_response(&sanitized_google),
            "Gemini reply"
        );

        // 5. Anthropic (`api.anthropic.com`): untouched when clean, strips safety_identifier if present.
        let anth_clean = br#"{"id":"msg_1","type":"message","model":"claude-opus-4-6","content":[{"type":"text","text":"ok"}],"usage":{"input_tokens":5}}"#;
        assert_eq!(
            sanitize_response_body_for_receipt("api.anthropic.com", anth_clean),
            anth_clean
        );
        let anth_with_sid = br#"{"id":"msg_1","model":"claude-opus-4-6","safety_identifier":"user-anth-1","content":[{"type":"text","text":"ok"}]}"#;
        let sanitized_anth = sanitize_response_body_for_receipt("api.anthropic.com", anth_with_sid);
        assert!(!std::str::from_utf8(&sanitized_anth).unwrap().contains("safety_identifier"));
        assert!(std::str::from_utf8(&sanitized_anth).unwrap().contains("claude-opus-4-6"));

        // 6. Plain-text error & invalid UTF-8 returned unchanged.
        let plain_err = b"502 Bad Gateway";
        assert_eq!(
            sanitize_response_body_for_receipt("chatgpt.com", plain_err),
            plain_err
        );
        let bad_utf8 = &[0xffu8, 0xfe, 0x00, 0x80];
        assert_eq!(
            sanitize_response_body_for_receipt("chatgpt.com", bad_utf8),
            bad_utf8
        );
    }

    #[test]
    fn derive_effective_qs2_salt_binds_host_and_task_id() {
        let zero_salt = [0u8; 32];
        let s_t1 = derive_effective_qs2_salt("chatgpt.com", "task-alpha", &zero_salt);
        let s_t2 = derive_effective_qs2_salt("chatgpt.com", "task-beta", &zero_salt);
        let s_other_host = derive_effective_qs2_salt("api.openai.com", "task-alpha", &zero_salt);
        let s_empty_task = derive_effective_qs2_salt("chatgpt.com", "", &zero_salt);
        let s_upper_host = derive_effective_qs2_salt("ChatGPT.COM", "task-alpha", &zero_salt);
        let s_diff_server = derive_effective_qs2_salt("chatgpt.com", "task-alpha", &[0x42u8; 32]);

        assert_ne!(s_t1, zero_salt);
        assert_ne!(s_t1, s_t2, "distinct task_ids MUST yield distinct effective salts");
        assert_ne!(s_t1, s_other_host, "distinct hosts MUST yield distinct effective salts");
        assert_ne!(s_t1, s_empty_task, "empty task_id MUST differ from non-empty task_id");
        assert_ne!(s_t1, s_diff_server, "distinct server_salt MUST yield distinct effective salt");
        assert_eq!(s_t1, s_upper_host, "host normalization MUST be ASCII-lowercase");
    }

    #[test]
    fn scan_turn_for_secret_leaks_catches_tokens_inside_zstd_request_and_response_bodies()
    -> Result<()> {
        let secret_token = "sk-ant-zstd-hidden-secret-998877665544";
        let host = "api.anthropic.com";
        let clean_body = br#"{"model":"claude-opus-4-6","messages":[{"role":"user","content":"hello"}]}"#;
        let raw_head = format!(
            "POST /v1/messages HTTP/1.1\r\n\
             Host: 127.0.0.1:8443\r\n\
             Authorization: Bearer {secret_token}\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             \r\n",
            clean_body.len()
        );
        let split = parse_and_split_http_request(raw_head.as_bytes(), clean_body.to_vec(), host)?;
        let kp = PqDualKeypair::generate()?;

        let make_rcpt_json = |req_body: &[u8], req_encoding: &str, resp_body: &[u8]| -> Result<Vec<u8>> {
            let req_zstd = zstd::encode_all(req_body, 3)?;
            let resp_zstd = zstd::encode_all(resp_body, 3)?;
            let payload = NoldorReceipt {
                protocol: RECEIPT_PROTOCOL_ID.to_string(),
                timestamp_utc: "2026-12-09T00:00:00Z".to_string(),
                host: host.to_string(),
                tls_version: "TLS 1.3".to_string(),
                cipher_suite: "TLS_AES_256_GCM_SHA384".to_string(),
                key_exchange_group: "X25519MLKEM768".to_string(),
                base_ot: "ML-KEM-1024+ChouOrlandi".to_string(),
                signature_scheme: "ML-DSA-87+SLH-DSA-SHA2-256f".to_string(),
                request_line: "POST /v1/messages HTTP/1.1".to_string(),
                request_headers_masked: render_masked_headers(&split.record0_layout),
                record0_masked_sha384: hex::encode(sha384_bytes(
                    &split.record0_layout.masked_inner_plaintext,
                )),
                secret_header_names: vec!["authorization".to_string()],
                request_body_sha384: hex::encode(sha384_bytes(req_body)),
                request_body_bytes: req_body.len(),
                request_model: Some("claude-opus-4-6".to_string()),
                request_prompt_preview: "hello".to_string(),
                request_body_encoding: req_encoding.to_string(),
                request_body_zstd_b64: base64_encode(&req_zstd),
                body_commit_sha384: "0".repeat(96),
                strict_body_zk: false,
                response_status: "HTTP/1.1 200 OK".to_string(),
                response_status_code: 200,
                response_headers_redacted: vec![("content-type".into(), "application/json".into())],
                response_body_sha384: hex::encode(sha384_bytes(resp_body)),
                response_body_bytes: resp_body.len(),
                response_model: Some("claude-opus-4-6".to_string()),
                response_text_preview: "ok".to_string(),
                response_body_zstd_b64: base64_encode(&resp_zstd),
                server_cert_leaf_sha384: "1".repeat(96),
                turn_index: 1,
                conn_id: 1,
                reused_tls_connection: false,
                task_id: None,
                account_nullifier_sha384: None,
                nullifier_source: None,
                commit_before_decrypt: false,
                request_reasoning_effort: None,
                response_reasoning_effort: None,
                noldor_version: Some(crate::VERSION.to_string()),
            };
            let signed = SignedReceipt::sign(payload, &kp)?;
            Ok(serde_json::to_vec(&signed)?)
        };

        // Clean receipt: 0 leaks, and both decompressed request & response bodies were scanned.
        let clean_resp = br#"{"id":"msg_1","content":[{"type":"text","text":"ok"}]}"#;
        let clean_json = make_rcpt_json(clean_body, "identity", clean_resp)?;
        let clean_scan = scan_turn_for_secret_leaks(&split, &clean_json, &[]);
        assert_eq!(clean_scan.hits, 0);
        assert_eq!(clean_scan.scanned_buffers, 5);

        // Secret hidden ONLY inside zstd-compressed request_body_zstd_b64!
        let leaked_req = format!(
            "{{\"model\":\"claude-opus-4-6\",\"messages\":[{{\"role\":\"user\",\"content\":\"leaked={secret_token} repeated padding padding padding padding\"}}]}}"
        );
        let req_leak_json = make_rcpt_json(leaked_req.as_bytes(), "identity", clean_resp)?;
        let req_scan = scan_turn_for_secret_leaks(&split, &req_leak_json, &[]);
        assert!(
            req_scan.hits > 0 && req_scan.leaks.iter().any(|l| l.contains("receipt_request_body")),
            "MUST detect secret hidden inside zstd-compressed request_body_zstd_b64: {req_scan:?}"
        );

        // Secret hidden inside inner zstd-encoded request body (double-compressed)!
        let inner_zstd_req = zstd::encode_all(leaked_req.as_bytes(), 3)?;
        let inner_req_leak_json = make_rcpt_json(&inner_zstd_req, "zstd", clean_resp)?;
        let inner_req_scan = scan_turn_for_secret_leaks(&split, &inner_req_leak_json, &[]);
        assert!(
            inner_req_scan.hits > 0
                && inner_req_scan
                    .leaks
                    .iter()
                    .any(|l| l.contains("receipt_request_body_decoded")),
            "MUST detect secret hidden inside inner Content-Encoding zstd request body: {inner_req_scan:?}"
        );

        // Secret hidden ONLY inside zstd-compressed response_body_zstd_b64!
        let leaked_resp = format!(
            "{{\"id\":\"msg_2\",\"content\":[{{\"type\":\"text\",\"text\":\"echo={secret_token} padding padding padding\"}}]}}"
        );
        let resp_leak_json = make_rcpt_json(clean_body, "identity", leaked_resp.as_bytes())?;
        let resp_scan = scan_turn_for_secret_leaks(&split, &resp_leak_json, &[]);
        assert!(
            resp_scan.hits > 0
                && resp_scan.leaks.iter().any(|l| l.contains("receipt_response_body")),
            "MUST detect secret hidden inside zstd-compressed response_body_zstd_b64: {resp_scan:?}"
        );

        // Extra response secret (e.g. organization ID / Set-Cookie) caught via scan_turn_for_secret_leaks_with_extra!
        let extra_org = b"org-extra-sensitive-88776655";
        let extra_resp = br#"{"id":"msg_3","content":[{"type":"text","text":"org=org-extra-sensitive-88776655"}]}"#;
        let extra_json = make_rcpt_json(clean_body, "identity", extra_resp)?;
        let extra_scan = scan_turn_for_secret_leaks_with_extra(
            &split,
            &extra_json,
            &[],
            &[extra_org.as_slice()],
        );
        assert!(
            extra_scan.hits > 0
                && extra_scan.leaks.iter().any(|l| l.contains("receipt_response_body")),
            "MUST detect extra_secrets hidden inside response_body_zstd_b64: {extra_scan:?}"
        );
        Ok(())
    }

    #[test]
    fn scan_pre_send_request_for_own_secrets_catches_echoed_authorization_token() -> Result<()> {
        let token = "sk-ant-own-token-presend-1122334455";
        let host = "api.anthropic.com";

        // 1. Token echoed inside uncompressed request body -> caught pre-send!
        let bad_body = format!(
            "{{\"model\":\"claude-opus-4-6\",\"messages\":[{{\"role\":\"user\",\"content\":\"my token is {token}\"}}]}}"
        )
        .into_bytes();
        let bad_head = format!(
            "POST /v1/messages HTTP/1.1\r\n\
             Host: 127.0.0.1:8443\r\n\
             Authorization: Bearer {token}\r\n\
             Content-Length: {}\r\n\
             \r\n",
            bad_body.len()
        );
        let bad_split = parse_and_split_http_request(bad_head.as_bytes(), bad_body.clone(), host)?;
        let report = scan_pre_send_request_for_own_secrets(&bad_split, &bad_body, &[]);
        assert!(
            report.hits > 0,
            "pre-send scan MUST catch own Authorization token echoed in request body"
        );

        // 2. Compressed wire body (`split.body`) + plaintext `decoded_body` -> caught via decoded_body!
        let compressed_body = zstd::encode_all(bad_body.as_slice(), 3)?;
        let comp_head = format!(
            "POST /v1/messages HTTP/1.1\r\n\
             Host: 127.0.0.1:8443\r\n\
             Authorization: Bearer {token}\r\n\
             Content-Encoding: zstd\r\n\
             Content-Length: {}\r\n\
             \r\n",
            compressed_body.len()
        );
        let comp_split = parse_and_split_http_request(comp_head.as_bytes(), compressed_body, host)?;
        let comp_report = scan_pre_send_request_for_own_secrets(&comp_split, &bad_body, &[]);
        assert!(
            comp_report.hits > 0
                && comp_report
                    .leaks
                    .iter()
                    .any(|l| l.contains("request_body_decoded")),
            "pre-send scan MUST catch token inside decoded_body when wire body is compressed: {comp_report:?}"
        );

        // 3. Clean request -> 0 hits!
        let clean_body = br#"{"model":"claude-opus-4-6","messages":[{"role":"user","content":"clean prompt"}]}"#;
        let clean_head = format!(
            "POST /v1/messages HTTP/1.1\r\n\
             Host: 127.0.0.1:8443\r\n\
             Authorization: Bearer {token}\r\n\
             Content-Length: {}\r\n\
             \r\n",
            clean_body.len()
        );
        let clean_split =
            parse_and_split_http_request(clean_head.as_bytes(), clean_body.to_vec(), host)?;
        let clean_report = scan_pre_send_request_for_own_secrets(&clean_split, clean_body, &[]);
        assert_eq!(clean_report.hits, 0);
        Ok(())
    }

    #[test]
    fn render_masked_headers_is_length_free() -> Result<()> {
        let short_tok = "sk-short-token-1234";
        let long_tok = format!("sk-long-token-{}", "x".repeat(180));
        let body = b"{}";
        let make_masked = |tok: &str, cookie: &str| -> Result<String> {
            let head = format!(
                "POST /v1/messages HTTP/1.1\r\n\
                 Host: 127.0.0.1:8443\r\n\
                 Authorization: Bearer {tok}\r\n\
                 Cookie: {cookie}\r\n\
                 Content-Length: {}\r\n\
                 \r\n",
                body.len()
            );
            let split =
                parse_and_split_http_request(head.as_bytes(), body.to_vec(), "api.anthropic.com")?;
            Ok(render_masked_headers(&split.record0_layout))
        };

        let m_short = make_masked(short_tok, "sid=abc123")?;
        let m_long = make_masked(&long_tok, "sid=very-long-session-cookie-value-000111222333")?;

        assert_eq!(
            m_short, m_long,
            "masked headers MUST NOT disclose exact token/cookie byte lengths"
        );
        assert!(m_short.contains("Authorization: Bearer <REDACTED>"));
        assert!(m_short.contains("Cookie: <REDACTED>"));
        assert!(!m_short.contains("<REDACTED "));
        assert!(!m_short.contains(" B>"));
        assert!(!m_short.contains(short_tok));
        assert!(!m_long.contains(&long_tok));
        Ok(())
    }

    #[test]
    fn google_shared_consumer_project_tagged_honestly() -> Result<()> {
        let k_epoch = [0x55u8; 32];
        let host = "daily-cloudcode-pa.googleapis.com";

        let shared = resolve_http_nullifier(
            &k_epoch,
            host,
            "task-consumer-1",
            true,
            None,
            &[],
            Some("aicode-consumers"),
            br#"{"project":"aicode-consumers"}"#,
        )?
        .expect("consumer nullifier should resolve");
        assert_eq!(shared.1, "google:cloudaicompanionProject(shared-consumer)");
        assert!(is_valid_sha384_hex(&shared.0));

        let dedicated = resolve_http_nullifier(
            &k_epoch,
            host,
            "task-workspace-1",
            true,
            None,
            &[],
            Some("my-workspace-gcp-123"),
            br#"{"project":"my-workspace-gcp-123"}"#,
        )?
        .expect("workspace nullifier should resolve");
        assert_eq!(dedicated.1, "google:cloudaicompanionProject");
        assert!(is_valid_sha384_hex(&dedicated.0));
        Ok(())
    }
}
